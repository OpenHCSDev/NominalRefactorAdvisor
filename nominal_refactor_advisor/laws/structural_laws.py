"""Orthogonal TOSEM Paper 1 Rungs 1-5 structural laws over ProgramGraph."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily
from python_introspect import (
    AttributeMember,
    FieldMember,
    MethodMember,
    StaticMemberDeclaration,
)
from python_introspect.program_graph import ProgramGraph, is_zero_arg_constant_method

from nominal_refactor_advisor.model import (
    Finding,
    SourceLocation,
    derive_declaration_free_class_name,
    has_declaration_class_token,
    strip_declaration_words,
)


class StructuralLaw(DeclaredFamily, affix="Law"):
    """Nominal base family for structural static-analysis laws."""

    pattern_id: ClassVar[str] = ""
    title: ClassVar[str] = ""
    blocks_gate: ClassVar[bool] = True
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
        for bundle in graph.compute_removable_class_ledger().biclique_bundles:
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
        for bundle in graph.compute_removable_class_ledger().biclique_bundles:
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
        for cluster in graph.compute_removable_class_ledger().duplicate_clusters:
            canon_q = cluster.anchor_qualname
            canon_decl = graph.declarations[canon_q]
            for dup_q in cluster.removable_qualnames:
                dup_decl = graph.declarations[dup_q]
                mod = graph.class_module[dup_q]
                rem_loc = max(dup_decl.end_lineno - dup_decl.lineno + 1, 2)
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{dup_decl.simple_name}` is extensionally identical (m_A = m_B) to "
                            f"`{canon_decl.simple_name}` (`{canon_q}`) with zero "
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
    """Paper 1 Prop. 4.23(2), Thm. 4.7 & Thm. 4.8: uninstantiated single-child base/mixin class."""

    pattern_id = "single_consumer_hierarchy"
    title = "Uninstantiated base or mixin class has only one live subclass (m_B = m_C)"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for (
            qual,
            child_q,
        ) in graph.compute_removable_class_ledger().single_consumer_pairs:
            decl = graph.declarations[qual]
            child_decl = graph.declarations[child_q]
            mod = graph.class_module[qual]
            rem_loc = max(2, min(decl.end_lineno - decl.lineno + 1, 6))
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` is inherited solely by `{child_decl.simple_name}` "
                        f"(`{child_q}`) with 0 runtime instantiations (m_B = m_C over all reachable "
                        f"states, Paper 1 Prop. 4.23(2) & Thm. 4.8); collapse into `{child_decl.simple_name}`."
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


class CartesianProductClassExplosionLaw(StructuralLaw):
    """Paper 1 Prop. 4.2, Thm. 4.5 & Prop. 4.9: pre-enumerated product leaves & crossing wrappers."""

    pattern_id = "cartesian_class_product"
    title = "Pre-enumerated product or constant-delta wrapper class multiplies nominal types (M x N)"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for cluster in graph.compute_removable_class_ledger().cartesian_clusters:
            k_total = len(cluster.member_qualnames)
            delta_names = [
                a.removeprefix("delta:")
                for a in cluster.auxiliary_names
                if a.startswith("delta:")
            ]
            axis_quals = [
                a for a in cluster.auxiliary_names if not a.startswith("delta:")
            ]
            axes_preview = ", ".join(
                graph.declarations[a].simple_name
                if a in graph.declarations
                else a.rsplit(".", 1)[-1]
                for a in axis_quals[:4]
            )
            extra_axes = (
                f" (+{len(axis_quals) - 4} more)" if len(axis_quals) > 4 else ""
            )
            delta_txt = ", ".join(delta_names[:4])
            for qual in cluster.removable_qualnames:
                decl = graph.declarations[qual]
                mod = graph.class_module[qual]
                rem_loc = max(decl.end_lineno - decl.lineno + 1, 1)
                if cluster.subkind == "constant_delta_wrappers":
                    msg = (
                        f"`{decl.simple_name}` is 1 of {k_total} zero-behavior wrapper classes "
                        f"stamping identical constant delta [{delta_txt}] across {len(axis_quals)} "
                        f"distinct bases ({axes_preview}{extra_axes}) with 0 G^req type tests; "
                        f"parameterize the owning nominal carrier instead of cloning {k_total} wrapper classes."
                    )
                else:
                    msg = (
                        f"`{decl.simple_name}` is 1 of {k_total} zero-behavior multi-base combination "
                        f"classes pre-enumerating [{axes_preview}{extra_axes}] with 0 G^req type tests "
                        f"(Paper 1 Prop. 4.2 / Prop. 4.9); compose the {len(axis_quals)} "
                        f"orthogonal component types without pre-enumerating M x N leaf classes."
                    )
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=msg,
                        location=SourceLocation(
                            mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                        ),
                        symbol=qual,
                        removable_loc=rem_loc,
                        removable_classes=1,
                    )
                )
        return tuple(findings)


class HomogeneousDataLeafFamilyLaw(StructuralLaw):
    """Paper 1 Thm. 3.2 (chi(G^req)=1 => n_id=0) & Thm. 4.8 (i_L = i_P): class-as-instance leaves."""

    pattern_id = "data_leaf_classitis"
    title = "Zero-computation leaf class manufactures a nominal type for an instance of its parent"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for cluster in graph.compute_removable_class_ledger().data_leaf_clusters:
            parent_q = cluster.anchor_qualname
            parent_short = (
                graph.declarations[parent_q].simple_name
                if parent_q in graph.declarations
                else parent_q.rsplit(".", 1)[-1]
            )
            parent_is_dc = (
                parent_q in graph.declarations
                and graph.declarations[parent_q].dataclass_policy.is_dataclass
                and not graph.resolved_classes[parent_q].has_registration_contract
            )
            keys_txt = (
                ", ".join(cluster.auxiliary_names[:5])
                if cluster.auxiliary_names
                else "marker-only"
            )
            fix_cmd = (
                f"nra codemod --root . dissolve-data-leaves {parent_q} --apply"
                if parent_is_dc
                else ""
            )
            k_total = len(cluster.member_qualnames)
            for qual in cluster.removable_qualnames:
                decl = graph.declarations[qual]
                mod = graph.class_module[qual]
                rem_loc = max(decl.end_lineno - decl.lineno + 1, 1)
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{decl.simple_name}` is 1 of {k_total} zero-method, zero-G^req sibling "
                            f"leaf classes under `{parent_short}` (`{parent_q}`, keys: [{keys_txt}], "
                            f"Paper 1 Thm. 3.2 chi=1 & Thm. 4.8 i_L=i_P); instantiate `{parent_short}` "
                            f"directly instead of manufacturing {k_total} separate class objects."
                        ),
                        location=SourceLocation(
                            mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                        ),
                        symbol=qual,
                        fix_command=fix_cmd,
                        removable_loc=rem_loc,
                        removable_classes=1,
                    )
                )
        return tuple(findings)


class SingleOwnerSliceClassLaw(StructuralLaw):
    """Paper 1 Thm. 4.6 ('Helpers don't help'): stateless namespaces, S in C/T, and W(r: T) wrappers."""

    pattern_id = "single_owner_slice_class"
    title = "Single-owner slice class, stateless namespace, or ephemeral wrapper adds nominal indirection"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for cluster in graph.compute_removable_class_ledger().single_owner_clusters:
            anchor_q = cluster.anchor_qualname
            anchor_short = (
                graph.declarations[anchor_q].simple_name
                if anchor_q in graph.declarations
                else anchor_q.rsplit(".", 1)[-1]
            )
            for qual in cluster.removable_qualnames:
                decl = graph.declarations[qual]
                mod = graph.class_module[qual]
                if cluster.subkind == "stateless_namespace":
                    msg = (
                        f"`{decl.simple_name}` bundles methods with 0 fields, 0 `self.*` state, "
                        f"and 0 base contracts (Paper 1 Thm. 4.6); hoist module-level functions "
                        f"in `{anchor_q}` instead of a stateless namespace class."
                    )
                elif cluster.subkind == "single_owner_slice":
                    msg = (
                        f"`{decl.simple_name}` lives solely inside `{anchor_short}`'s slice "
                        f"C/`{anchor_short}` (`{anchor_q}`) without escaping its public return "
                        f"contract (Paper 1 Thm. 4.6 S ->> T); fold directly onto `{anchor_short}`."
                    )
                else:
                    msg = (
                        f"`{decl.simple_name}` wraps sole first-party receiver `{anchor_short}` "
                        f"(`{anchor_q}`) with 0 external type annotations (Paper 1 Thm. 4.6 "
                        f"W(r: T) ->> T); move behavior directly onto `{anchor_short}`."
                    )
                fix_cmd = (
                    f"nra codemod --root . dissolve-single-owner {qual} --apply"
                    if cluster.subkind
                    in ("stateless_namespace", "single_receiver_wrapper")
                    else ""
                )
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=msg,
                        location=SourceLocation(
                            mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                        ),
                        symbol=qual,
                        fix_command=fix_cmd,
                        removable_loc=cluster.removable_loc,
                        removable_classes=1,
                    )
                )
        return tuple(findings)


class SemanticMirrorCarrierLaw(StructuralLaw):
    """Paper 1 Prop. 3.3 & §3.2: parallel shadow record/schema carrier mirroring fields without descent."""

    pattern_id = "semantic_mirror_without_descent"
    title = "Parallel record or field carrier mirrors typed fields without C3 inheritance descent"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for cluster in graph.compute_removable_class_ledger().mirror_clusters:
            canon_q = cluster.anchor_qualname
            mirror_q = cluster.member_qualnames[0]
            decl_a = graph.declarations[canon_q]
            decl_b = graph.declarations[mirror_q]
            mod_b = graph.class_module[mirror_q]
            shared_names = ", ".join(cluster.auxiliary_names[:5])
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl_b.simple_name}` mirrors {cluster.subkind} "
                        f"typed field(s) ({shared_names}) of `{decl_a.simple_name}` "
                        f"(`{canon_q}`) without sharing a field-owning C3 ancestor; "
                        f"factor or inherit one nominal carrier."
                    ),
                    location=SourceLocation(
                        mod_b.path, decl_b.lineno, decl_b.col_offset, decl_b.end_lineno
                    ),
                    symbol=mirror_q,
                    removable_loc=cluster.removable_loc,
                    removable_classes=len(cluster.removable_qualnames),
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
                if not graph.has_closed_first_party_mro(
                    recv_q
                ) or graph.class_has_dynamic_metaclass_getattr(recv_q):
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
            for site in mod.sites_of_kind("forwarding_method"):
                if site.owner_symbol in graph.declarations:
                    by_cls_field[(site.owner_symbol, site.secondary_name)].append(
                        (site.primary_name, site.lineno)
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
            for site in mod.sites_of_kind("callable_slot"):
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{site.owner_symbol}` stores `{site.primary_name}` ({site.secondary_name}), "
                            f"erasing nominal family membership (Paper 1 Prop. 3.3); "
                            f"declare concrete `DeclaredFamily` subclasses overriding a virtual method."
                        ),
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{site.owner_symbol}.{site.primary_name}",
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
            for st in mod.sites_of_kind("side_table"):
                fp_keys = [
                    graph.resolve_symbol(mod.module_name, k) for k in st.related_symbols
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
                                f"`{st.primary_name}` maps {len(fp_valid)} first-party classes "
                                f"({names}) in an external dict side-table; declare a `ClassVar` "
                                f"or virtual method directly on the owning class family."
                            ),
                            location=SourceLocation(
                                mod.path, st.lineno, 0, st.end_lineno
                            ),
                            symbol=f"{mod.module_name}.{st.primary_name}",
                        )
                    )
        for qual, pname, tq in _unary_companion_sidecars(graph):
            decl, mod, tname = (
                graph.declarations[qual],
                graph.class_module[qual],
                graph.declarations[tq].simple_name,
            )
            if not has_declaration_class_token(decl.simple_name):
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=f"`{decl.simple_name}` is a reified unary companion class for `{tname}` (`{pname} = {tname}`); fold onto `{tname}` or use `MroDispatch`.",
                        location=SourceLocation(mod.path, decl.lineno),
                        symbol=decl.simple_name,
                        fix_command=f"nra codemod eliminate-declaration-classes {qual}",
                        removable_classes=1,
                        d_down=1,
                    )
                )
        return tuple(findings)


class HorizontalC3ConflictLaw(StructuralLaw):
    """Paper 1 Thm. 4.18 & §6.5: contradictory horizontal C3 precedence inversion across joins."""

    pattern_id = "horizontal_c3_conflict"
    title = "Sibling C3 join classes invert horizontal precedence for incomparable concrete providers"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        orders_by_pair: dict[
            tuple[str, frozenset[str]], dict[tuple[str, str], list[str]]
        ] = defaultdict(lambda: defaultdict(list))
        raw_sites: list[tuple[str, str, str, str]] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual) or not rcls.lookup_conflicts:
                continue
            base_mros = [
                set(graph.resolved_classes[b].mro)
                for b in rcls.resolved_bases
                if b in graph.resolved_classes
            ]
            for conf in rcls.lookup_conflicts:
                if any(
                    conf.winning_provider in bm and conf.shadowed_provider in bm
                    for bm in base_mros
                ):
                    continue
                pair_key = (
                    conf.member_name,
                    frozenset((conf.winning_provider, conf.shadowed_provider)),
                )
                orders_by_pair[pair_key][
                    (conf.winning_provider, conf.shadowed_provider)
                ].append(qual)
                raw_sites.append(
                    (
                        qual,
                        conf.member_name,
                        conf.winning_provider,
                        conf.shadowed_provider,
                    )
                )

        findings: list[Finding] = []
        for qual, member_name, winner, shadowed in raw_sites:
            pair_orders = orders_by_pair[(member_name, frozenset((winner, shadowed)))]
            if (shadowed, winner) not in pair_orders:
                continue
            if len(pair_orders[(winner, shadowed)]) > len(
                pair_orders[(shadowed, winner)]
            ):
                continue
            inverters = ", ".join(
                graph.declarations[q].simple_name
                if q in graph.declarations
                else q.rsplit(".", 1)[-1]
                for q in pair_orders[(shadowed, winner)][:3]
            )
            mod = graph.class_module[qual]
            decl = graph.declarations[qual]
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}.{member_name}` orders `{winner}` before `{shadowed}`, "
                        f"contradicting inverted C3 precedence (`{shadowed}` before `{winner}`) on "
                        f"[{inverters}] (Paper 1 Thm. 4.18 & §6.5 inconsistent global partial order P); "
                        f"standardize base-list precedence or reconcile `{member_name}` explicitly."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=f"{qual}.{member_name}",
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
    """Transitive dead-tree closure of unreferenced non-exported classes & dead registries."""

    pattern_id = "dead_class"
    title = (
        "Class has zero live references, live subclasses, or active registry consumers"
    )

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual in graph.compute_removable_class_ledger().dead_qualnames:
            decl = graph.declarations[qual]
            mod = graph.class_module[qual]
            rem_loc = max(decl.end_lineno - decl.lineno + 1, 2)
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` has 0 live external references, 0 live subclasses, "
                        f"and no live registry or package `__init__.py` export obligation."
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
    blocks_gate = False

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
                        f"materialize as explicit `class {decl.simple_name}` when nominal subtype identity is earned."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                    fix_command=f"nra codemod --root . normalize-declarations {mod.rel_path} --apply",
                    blocks_gate=False,
                )
            )
        return tuple(findings)


class StratumDependencyViolationLaw(StructuralLaw):
    """Architectural stratum upward-import violation against ``[tool.nominal-refactor-advisor.strata.*]``."""

    pattern_id = "stratum_violation"
    title = "Module imports from an unpermitted higher or peer architectural stratum"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        if not graph.strata:
            return ()
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            src_stratum = graph.stratum_of(mod.module_name)
            if src_stratum is None:
                continue
            for target_mod in sorted(mod.imported_modules):
                dst_stratum = graph.stratum_of(target_mod)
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
            for site in mod.sites_of_kind("broad_swallow"):
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=f"`except {site.primary_name}:` — {site.secondary_name}.",
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{mod.module_name}:{site.lineno}",
                    )
                )
        return tuple(findings)


def _call_short_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ""


def _method_invokes_super(member: MethodMember, target_name: str) -> bool:
    try:
        tree = ast.parse(member.source_text)
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == target_name
            and isinstance(node.func.value, ast.Call)
            and _call_short_name(node.func.value.func) == "super"
        ):
            return True
        if (
            isinstance(node.func, ast.Call)
            and _call_short_name(node.func.func) == "getattr"
            and len(node.func.args) >= 2
            and isinstance(node.func.args[0], ast.Call)
            and _call_short_name(node.func.args[0].func) == "super"
        ):
            return True
    return False


def _is_non_callable_data_member(member: StaticMemberDeclaration) -> bool:
    if isinstance(member, FieldMember):
        ann = member.annotation.strip()
        return "Callable" not in ann
    if isinstance(member, AttributeMember):
        if not member.value_expr.strip():
            return False
        try:
            expr = ast.parse(member.value_expr, mode="eval").body
        except SyntaxError:
            return False
        return isinstance(
            expr,
            (
                ast.Constant,
                ast.Tuple,
                ast.List,
                ast.Dict,
                ast.Set,
                ast.UnaryOp,
                ast.BinOp,
            ),
        )
    return False


class SeveredCooperativeSuperLaw(StructuralLaw):
    """Paper 1 §4.5: override in cooperative C3 hierarchy omits ``super().m(...)``."""

    pattern_id = "severed_cooperative_super"
    title = "Method override severs a cooperative C3 super() chain across ancestor providers"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        super_cache: dict[tuple[str, str], bool] = {}

        def _calls_super(cls_q: str, m_obj: MethodMember) -> bool:
            key = (cls_q, m_obj.name)
            if key not in super_cache:
                super_cache[key] = _method_invokes_super(m_obj, m_obj.name)
            return super_cache[key]

        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            decl = rcls.declaration
            mod = graph.class_module[qual]
            for m in decl.members:
                if (
                    not isinstance(m, MethodMember)
                    or m.is_abstract
                    or m.is_staticmethod
                    or m.is_property
                ):
                    continue
                is_lifecycle = m.name in ("__init_subclass__", "__post_init__")
                if (
                    m.name.startswith("__")
                    and m.name.endswith("__")
                    and not is_lifecycle
                ):
                    continue
                if _calls_super(qual, m):
                    continue

                concrete_ancs: list[tuple[str, MethodMember]] = []
                for anc_q in rcls.mro[1:]:
                    anc_decl = graph.declarations.get(anc_q)
                    if anc_decl is None:
                        continue
                    anc_m = anc_decl.member_map().get(m.name)
                    if not isinstance(anc_m, MethodMember) or anc_m.is_abstract:
                        continue
                    concrete_ancs.append((anc_q, anc_m))

                if is_lifecycle:
                    if concrete_ancs or (
                        m.name == "__init_subclass__" and rcls.has_registration_contract
                    ):
                        anc_txt = ", ".join(
                            a for a, _ in concrete_ancs[:3]
                        ) or ", ".join(rcls.registration_reasons[:2])
                        findings.append(
                            Finding(
                                pattern_id=self.pattern_id,
                                title=self.title,
                                message=(
                                    f"`{decl.simple_name}.{m.name}` omits `super().{m.name}(...)`, "
                                    f"severing cooperative lifecycle dispatch for [{anc_txt}]."
                                ),
                                location=SourceLocation(mod.path, m.lineno),
                                symbol=f"{qual}.{m.name}",
                            )
                        )
                    continue

                anc_quals = [a for a, _ in concrete_ancs]
                incomparable = [
                    a
                    for a in anc_quals
                    if not any(
                        other != a and a in graph.resolved_classes[other].mro
                        for other in anc_quals
                    )
                ]
                if len(incomparable) >= 2 and any(
                    _calls_super(a, am) for a, am in concrete_ancs
                ):
                    branches_txt = ", ".join(
                        graph.declarations[a].simple_name for a in incomparable[:4]
                    )
                    findings.append(
                        Finding(
                            pattern_id=self.pattern_id,
                            title=self.title,
                            message=(
                                f"`{decl.simple_name}.{m.name}` overrides cooperative C3 branches "
                                f"[{branches_txt}] without calling `super().{m.name}(...)`, "
                                f"stranding downstream MRO providers."
                            ),
                            location=SourceLocation(mod.path, m.lineno),
                            symbol=f"{qual}.{m.name}",
                        )
                    )
        return tuple(findings)


class FieldShadowsParentMethodLaw(StructuralLaw):
    """Subclass data field or non-callable attribute shadows an inherited non-@property method."""

    pattern_id = "field_shadows_parent_method"
    title = "Subclass field or data attribute shadows an inherited callable method on its MRO"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            decl = rcls.declaration
            mod = graph.class_module[qual]
            own_map = decl.member_map()
            candidates: list[tuple[str, int]] = []
            for m in decl.members:
                if m.name.startswith("__") and m.name.endswith("__"):
                    continue
                if _is_non_callable_data_member(m):
                    candidates.append((m.name, m.lineno))
            for inst_attr in sorted(mod.class_instance_attrs.get(qual, ())):
                if inst_attr not in own_map and not (
                    inst_attr.startswith("__") and inst_attr.endswith("__")
                ):
                    candidates.append((inst_attr, decl.lineno))

            for attr_name, lineno in candidates:
                for anc_q in rcls.mro[1:]:
                    anc_decl = graph.declarations.get(anc_q)
                    if anc_decl is None:
                        continue
                    anc_m = anc_decl.member_map().get(attr_name)
                    if anc_m is None:
                        continue
                    if isinstance(anc_m, MethodMember) and not anc_m.is_property:
                        findings.append(
                            Finding(
                                pattern_id=self.pattern_id,
                                title=self.title,
                                message=(
                                    f"`{decl.simple_name}.{attr_name}` binds non-callable data over "
                                    f"inherited method `{anc_q}.{attr_name}`, causing `TypeError` "
                                    f"for callers invoking the base method contract."
                                ),
                                location=SourceLocation(mod.path, lineno),
                                symbol=f"{qual}.{attr_name}",
                            )
                        )
                    break
        return tuple(findings)


class NonExceptionHandlerLaw(StructuralLaw):
    """``except Cls:`` catches a closed first-party class outside ``BaseException`` lineage."""

    pattern_id = "non_exception_except_handler"
    title = "Exception handler catches a nominal class that does not inherit from BaseException"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.sites_of_kind("except_type"):
                caught_q = graph.resolve_symbol(mod.module_name, site.primary_name)
                if not graph.is_first_party_class(caught_q):
                    continue
                if not graph.has_closed_first_party_mro(caught_q):
                    continue
                if graph.is_exception_lineage(caught_q):
                    continue
                cls_simple = graph.declarations[caught_q].simple_name
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`except {site.primary_name}:` catches `{cls_simple}` (`{caught_q}`), "
                            f"whose closed C3 MRO does not inherit `BaseException` (runtime `TypeError`)."
                        ),
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=caught_q,
                    )
                )
        return tuple(findings)


class HiddenLocalImportLaw(StructuralLaw):
    """Function-local import of a first-party module that closes zero load-time import cycles."""

    pattern_id = "hidden_import"
    title = "Function-local first-party import hides module dependency without closing an import cycle"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        seen: set[tuple[str, int, str]] = set()
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.sites_of_kind("local_import"):
                sub_mods = [
                    r for r in site.related_symbols if r in graph.modules_by_name
                ]
                targets = (
                    sub_mods
                    if sub_mods
                    else (
                        [site.primary_name]
                        if site.primary_name in graph.modules_by_name
                        else []
                    )
                )
                for dst_mod in dict.fromkeys(targets):
                    if dst_mod == mod.module_name:
                        continue
                    if graph.top_level_import_reaches(dst_mod, mod.module_name):
                        continue
                    dedup = (mod.rel_path, site.lineno, dst_mod)
                    if dedup in seen:
                        continue
                    seen.add(dedup)
                    findings.append(
                        Finding(
                            pattern_id=self.pattern_id,
                            title=self.title,
                            message=(
                                f"`{site.owner_symbol}` locally imports `{dst_mod}`, which cannot "
                                f"reach `{mod.module_name}` along module-load-time imports (0 cycle closure); "
                                f"hoist the import to module top-level."
                            ),
                            location=SourceLocation(mod.path, site.lineno),
                            symbol=f"{site.owner_symbol}->{dst_mod}",
                        )
                    )
        return tuple(findings)


class SilentFallbackMaskingLaw(StructuralLaw):
    """``getattr`` / ``hasattr`` with a constant member name on a closed first-party receiver."""

    pattern_id = "silent_fallback"
    title = "getattr/hasattr on a closed first-party type masks nominal MRO contract or probes subclasses"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        seen: set[tuple[str, int, str]] = set()
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.sites_of_kind("silent_fallback"):
                if len(site.related_symbols) < 2:
                    continue
                raw_recv_t, recv_expr = site.related_symbols[0], site.related_symbols[1]
                recv_q = graph.resolve_symbol(mod.module_name, raw_recv_t)
                if not graph.is_first_party_class(recv_q):
                    continue
                if not graph.has_closed_first_party_mro(recv_q):
                    continue
                fam_members = graph.family_declared_members(recv_q)
                if "__getattr__" in fam_members or "__getattribute__" in fam_members:
                    continue
                dedup = (mod.rel_path, site.lineno, site.primary_name)
                if dedup in seen:
                    continue
                seen.add(dedup)
                rcls = graph.resolved_classes[recv_q]
                recv_simple = rcls.declaration.simple_name
                attr = site.primary_name
                callee = site.secondary_name
                if attr in rcls.winner_map() or attr in mod.class_instance_attrs.get(
                    recv_q, ()
                ):
                    reason = (
                        f"`{attr}` is statically guaranteed on `{recv_simple}`'s MRO; "
                        f"read `{recv_expr}.{attr}` directly"
                    )
                elif attr in fam_members:
                    reason = (
                        f"`{attr}` exists only on proper subclasses of `{recv_simple}` (foreign absence probe); "
                        f"declare a polymorphic member on `{recv_simple}` instead of `{callee}`"
                    )
                else:
                    reason = (
                        f"no class in `{recv_simple}`'s closed nominal family declares `{attr}`, "
                        f"silently fabricating a fallback value"
                    )
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=f"`{callee}({recv_expr}, {attr!r}, ...)` on `{recv_q}` — {reason}.",
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{recv_q}.{attr}",
                    )
                )
        return tuple(findings)


class DeferredCallbackKeyCollisionLaw(StructuralLaw):
    """Duplicate constant key overwrites a loop-drained ``self.<dict>[key] = callback`` table."""

    pattern_id = "deferred_callback_collision"
    title = "Duplicate or loop-invariant constant key silently overwrites a deferred callback slot"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.sites_of_kind("deferred_callback_collision"):
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{site.owner_symbol}` writes constant key `{site.secondary_name}` "
                            f"multiple times into loop-drained callback dict `self.{site.primary_name}`, "
                            f"silently overwriting earlier registered callbacks."
                        ),
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{site.owner_symbol}:{site.primary_name}[{site.secondary_name}]",
                    )
                )
        return tuple(findings)


def _class_is_stateless_meta_carrier(graph: ProgramGraph, qual: str) -> bool:
    """Return True when ``qual`` has zero dataclass/instance state and zero instance methods across MRO."""
    mro = (
        graph.resolved_classes[qual].mro if qual in graph.resolved_classes else (qual,)
    )
    for anc in mro:
        anc_decl = graph.declarations.get(anc)
        if anc_decl is None:
            continue
        if anc_decl.dataclass_policy.is_dataclass and any(
            isinstance(m, FieldMember) and not m.is_classvar for m in anc_decl.members
        ):
            return False
        for member in anc_decl.members:
            if (
                isinstance(member, MethodMember)
                and not member.is_classmethod
                and not member.is_staticmethod
                and member.name != "__init_subclass__"
            ):
                return False
    return True


def _resolve_class_level_project_pointer(
    graph: ProgramGraph,
    mod_name: str,
    expr_text: str,
) -> str:
    """Resolve ``TargetClass`` in a class attribute value to a project class qualname."""
    cleaned = expr_text.strip()
    if not cleaned or not cleaned.isidentifier():
        return ""
    mod = graph.modules_by_name.get(mod_name)
    if mod is None:
        return ""
    local_qual = f"{mod_name}.{cleaned}"
    if local_qual in graph.declarations:
        return local_qual
    if cleaned in mod.import_bindings:
        bound = graph._follow_reexports(mod.import_bindings[cleaned])
        if bound in graph.declarations:
            return bound
    return ""


def _unary_companion_sidecars(graph: ProgramGraph) -> list[tuple[str, str, str]]:
    by_parent: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for qual, decl in sorted(graph.declarations.items()):
        mod = graph.class_module.get(qual)
        rcls = graph.resolved_classes.get(qual)
        if (
            mod is None
            or rcls is None
            or not mod.is_writable
            or mod.is_test
            or decl.form.is_dynamic
            or graph.direct_subclasses_of.get(qual)
            or not _class_is_stateless_meta_carrier(graph, qual)
        ):
            continue
        parents = [b for b in rcls.resolved_bases if b in graph.declarations]
        eff_ptrs: dict[str, str] = {}
        type_slots: set[str] = set()
        for anc in reversed(rcls.mro):
            ad, am = graph.declarations.get(anc), graph.class_module.get(anc)
            if ad is None or am is None:
                continue
            for m in ad.members:
                if m.name.startswith("_"):
                    continue
                if (
                    isinstance(m, FieldMember)
                    and m.annotation
                    and "type[" in m.annotation
                ):
                    type_slots.add(m.name)
                ex = (
                    m.default_expr
                    if isinstance(m, FieldMember)
                    else m.value_expr
                    if isinstance(m, AttributeMember)
                    else None
                )
                if (
                    ex
                    and (
                        t := _resolve_class_level_project_pointer(
                            graph, am.module_name, ex
                        )
                    )
                    and t not in rcls.mro
                ):
                    eff_ptrs[m.name] = t
        own_ptrs = [k for k in eff_ptrs if any(m.name == k for m in decl.members)]
        if (
            parents
            and len(eff_ptrs) == 1
            and len(type_slots | eff_ptrs.keys()) == 1
            and len(own_ptrs) == 1
        ):
            k0 = own_ptrs[0]
            by_parent[parents[0]].append((qual, k0, eff_ptrs[k0]))
    return [
        row
        for p, rows in sorted(by_parent.items())
        if len(rows) >= 2
        and len({r[2] for r in rows}) == len(rows)
        and _class_is_stateless_meta_carrier(graph, p)
        for row in rows
    ]


def _is_trivial_triad_method(member: MethodMember) -> bool:
    if member.is_abstract or is_zero_arg_constant_method(member):
        return True
    try:
        mod_ast = ast.parse(member.source_text)
    except SyntaxError:
        return False
    if len(mod_ast.body) != 1 or not isinstance(mod_ast.body[0], ast.FunctionDef):
        return False
    fn = mod_ast.body[0]
    if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
        return False
    pos = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    if len(pos) != 1 or pos[0] != "self":
        return False
    stmts = [
        st
        for idx, st in enumerate(fn.body)
        if not (
            idx == 0
            and isinstance(st, ast.Expr)
            and isinstance(st.value, ast.Constant)
            and isinstance(st.value.value, str)
        )
    ]
    if (
        len(stmts) != 1
        or not isinstance(stmts[0], ast.Return)
        or stmts[0].value is None
    ):
        return False
    val = stmts[0].value
    if (
        isinstance(val, ast.Attribute)
        and isinstance(val.value, ast.Name)
        and val.value.id == "self"
    ):
        return True
    if (
        isinstance(val, ast.UnaryOp)
        and isinstance(val.op, ast.Not)
        and isinstance(val.operand, ast.Attribute)
        and isinstance(val.operand.value, ast.Name)
        and val.operand.value.id == "self"
    ):
        return True
    return (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Name)
        and val.func.id == "bool"
        and len(val.args) == 1
        and isinstance(val.args[0], ast.Attribute)
        and isinstance(val.args[0].value, ast.Name)
        and val.args[0].value.id == "self"
    )


class CargoCultDeclaredFamilyLaw(StructuralLaw):
    """Paper 1 §3.3 & §6.7: DeclaredFamily/AutoRegisterMeta root with <=1 child and 0 registry queries."""

    pattern_id = "cargo_cult_declared_family"
    title = "Class inherits DeclaredFamily/AutoRegisterMeta with <=1 subclass and zero registry consumers"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        already_removable = graph.compute_removable_class_ledger().removable_qualnames
        findings: list[Finding] = []
        for qual in sorted(graph.declarations):
            if (
                qual in already_removable
                or not graph.is_cargo_cult_declared_family_root(qual)
            ):
                continue
            decl = graph.declarations[qual]
            mod = graph.class_module[qual]
            sub_cnt = len(graph.subclasses_of.get(qual, ()))
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` attaches `DeclaredFamily`/`AutoRegisterMeta` machinery "
                        f"with {sub_cnt} subclass(es) and 0 registry queries anywhere in the codebase "
                        f"(Paper 1 §6.7 Cargo-Cult registry); strip the unused metaclass registration."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                    fix_command=f"nra codemod --root . strip-cargo-cult-registry {qual} --apply",
                )
            )
        return tuple(findings)


class IntraModuleParameterBagLaw(StructuralLaw):
    """Paper 1 Fig. 4(b): intra-module zero-behavior parameter-packing bag dataclass."""

    pattern_id = "intra_module_parameter_bag"
    title = "Zero-method intra-module parameter bag packs arguments for <=2 local functions (Fig. 4(b))"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        already_removable = graph.compute_removable_class_ledger().removable_qualnames
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if qual in already_removable or not graph.is_writable_prod_class(qual):
                continue
            if (
                qual in graph.public_reexports
                or graph.direct_subclasses_of.get(qual)
                or graph.is_exception_lineage(qual)
                or graph.has_direct_nominal_type_test(qual)
                or graph.has_behavioral_computation(qual)
                or graph.has_genuine_registration_contract(qual)
            ):
                continue
            if any(b in graph.declarations for b in rcls.resolved_bases):
                continue
            decl = rcls.declaration
            fields = [
                m
                for m in decl.members
                if isinstance(m, FieldMember) and "ClassVar" not in m.annotation
            ]
            if len(fields) < 4 or len(fields) != len(decl.members):
                continue
            mod = graph.class_module[qual]
            prod_mods = graph.qual_prod_modules.get(qual, set())
            if prod_mods - {mod.module_name}:
                continue
            owners = graph.qual_prod_owners.get(qual, set())
            if not (1 <= len(owners) <= 2):
                continue
            escapes_public_fn = any(
                not fn.is_method
                and not fn.is_nested
                and (
                    not fn.name.startswith("_")
                    or fn.qualname in graph.cross_module_imported_symbols
                )
                and decl.simple_name in fn.return_annotation
                for fn in mod.functions
            )
            if escapes_public_fn:
                continue
            rem_loc = max(decl.end_lineno - decl.lineno + 1, 2)
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` is a {len(fields)}-field zero-method parameter bag "
                        f"confined to `{mod.module_name}` ({len(owners)} local consumer(s), "
                        f"Paper 1 Fig. 4(b)); pass parameters directly or bind fields on the owning abstraction."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                    removable_loc=rem_loc,
                    removable_classes=1,
                )
            )
        return tuple(findings)


class BinaryNominalizationLaw(StructuralLaw):
    """Paper 1 §6.2 & Prop. 4.9: 1-root + 2-leaf 0/1-field trivial null-object / 1-bit boolean triad."""

    pattern_id = "binary_nominalization_triad"
    title = "Closed 3-class root + 2-leaf trivial triad manufactures nominal hierarchy for 1 bit (T | None / bool)"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        already_removable = graph.compute_removable_class_ledger().removable_qualnames
        findings: list[Finding] = []
        for root_q, root_rcls in sorted(graph.resolved_classes.items()):
            if root_q in already_removable or not graph.is_writable_prod_class(root_q):
                continue
            if root_q in graph.public_reexports or graph.is_exception_lineage(root_q):
                continue
            children = graph.direct_subclasses_of.get(root_q, [])
            if len(children) != 2:
                continue
            c1, c2 = sorted(children)
            if (
                c1 in already_removable
                or c2 in already_removable
                or not graph.is_writable_prod_class(c1)
                or not graph.is_writable_prod_class(c2)
                or c1 in graph.public_reexports
                or c2 in graph.public_reexports
                or graph.direct_subclasses_of.get(c1)
                or graph.direct_subclasses_of.get(c2)
            ):
                continue
            triad_quals = (root_q, c1, c2)
            if any(
                any(
                    k not in ("abstract", "declared_name", "metaclass", "register")
                    for k, _ in graph.declarations[q].class_keywords
                )
                for q in triad_quals
            ):
                continue
            if any(
                len(
                    [
                        b
                        for b in graph.resolved_classes[c].resolved_bases
                        if b in graph.declarations
                    ]
                )
                != 1
                for c in (c1, c2)
            ):
                continue
            root_fields = [
                m
                for m in root_rcls.declaration.members
                if isinstance(m, FieldMember) and "ClassVar" not in m.annotation
            ]
            if root_fields:
                continue
            f1 = [
                m
                for m in graph.declarations[c1].members
                if isinstance(m, FieldMember) and "ClassVar" not in m.annotation
            ]
            f2 = [
                m
                for m in graph.declarations[c2].members
                if isinstance(m, FieldMember) and "ClassVar" not in m.annotation
            ]
            if len(f1) + len(f2) > 1:
                continue
            all_trivial = all(
                _is_trivial_triad_method(m)
                for q in triad_quals
                for m in graph.declarations[q].members
                if isinstance(m, MethodMember)
            )
            if not all_trivial:
                continue
            root_decl = root_rcls.declaration
            mod = graph.class_module[root_q]
            d1 = graph.declarations[c1]
            d2 = graph.declarations[c2]
            rem_loc = sum(
                max(
                    graph.declarations[q].end_lineno - graph.declarations[q].lineno + 1,
                    2,
                )
                for q in (c1, c2)
            )
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"Triad `{root_decl.simple_name}` -> (`{d1.simple_name}`, `{d2.simple_name}`) "
                        f"manufactures 3 nominal classes with <=1 field and trivial constant/getter bodies "
                        f"to encode 1 bit (Paper 1 §6.2 & Prop. 4.9); use `T | None` or a boolean field."
                    ),
                    location=SourceLocation(
                        mod.path,
                        root_decl.lineno,
                        root_decl.col_offset,
                        root_decl.end_lineno,
                    ),
                    symbol=root_q,
                    removable_loc=rem_loc,
                    removable_classes=2,
                )
            )
        return tuple(findings)


class RestatedVariantPayloadLaw(StructuralLaw):
    """Paper 1 Thm. 4.3 (e_H > 0) & Thm. 4.14 (b >= 2): sibling subclasses restate identical payload fields."""

    pattern_id = "restated_variant_payload"
    title = "Sibling subclasses restate identical typed fields instead of inheriting once from their parent (b = 1)"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for parent_q, raw_children in sorted(graph.direct_subclasses_of.items()):
            if parent_q not in graph.declarations or not graph.is_writable_prod_class(
                parent_q
            ):
                continue
            children = sorted(
                c for c in raw_children if graph.is_writable_prod_class(c)
            )
            if len(children) < 2:
                continue
            parent_rcls = graph.resolved_classes[parent_q]
            inherited_field_names = {
                m.name
                for anc_q in parent_rcls.mro
                if anc_q in graph.declarations
                for m in graph.declarations[anc_q].members
                if isinstance(m, FieldMember)
            }
            field_holders: dict[tuple[str, str], list[str]] = defaultdict(list)
            for child_q in children:
                c_decl = graph.declarations[child_q]
                for m in c_decl.members:
                    if (
                        isinstance(m, FieldMember)
                        and not m.name.startswith("_")
                        and "ClassVar" not in m.annotation
                        and m.name not in inherited_field_names
                    ):
                        ann_short = (
                            m.annotation.split("[", 1)[0].strip().rsplit(".", 1)[-1]
                        )
                        field_holders[(m.name, ann_short)].append(child_q)

            parent_decl = parent_rcls.declaration
            restated = [
                (fname, fann, holders)
                for (fname, fann), holders in sorted(field_holders.items())
                if len(holders) >= 3
                or (
                    len(children) >= 2
                    and len(holders) == len(children)
                    and parent_decl.dataclass_policy.is_dataclass
                )
            ]
            if not restated:
                continue
            mod = graph.class_module[parent_q]
            field_desc = ", ".join(
                f"{fn}: {fa} (x{len(hs)})" for fn, fa, hs in restated[:5]
            )
            rem_loc = sum(len(hs) - 1 for _, _, hs in restated)
            all_universal = parent_decl.dataclass_policy.is_dataclass and all(
                len(hs) == len(children) for _, _, hs in restated
            )
            fix_cmd = (
                f"nra codemod --root . hoist-restated-payload {parent_q} --apply"
                if all_universal
                else ""
            )
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"Subclasses of `{parent_decl.simple_name}` restate shared payload field(s) "
                        f"[{field_desc}] across leaves (Paper 1 Thm. 4.3 e_H > 0 & Thm. 4.14 b >= 2); "
                        f"hoist shared fields onto `{parent_decl.simple_name}` so b = 1."
                    ),
                    location=SourceLocation(
                        mod.path,
                        parent_decl.lineno,
                        parent_decl.col_offset,
                        parent_decl.end_lineno,
                    ),
                    symbol=parent_q,
                    fix_command=fix_cmd,
                    removable_loc=max(rem_loc, 1),
                    e_excess=rem_loc,
                )
            )
        return tuple(findings)


class GetterSetterWrapperSlopLaw(StructuralLaw):
    """Paper 1 Prop. 4.22: trivial Java-style ``get_x`` / ``set_x`` methods instead of Python attributes/properties."""

    pattern_id = "java_getter_setter_slop"
    title = "Trivial Java-style get_x/set_x wrapper violates Python descriptor interface invariance (Prop. 4.22)"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.sites_of_kind("getter_setter_slop"):
                role = site.related_symbols[0] if site.related_symbols else "wrapper"
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{site.owner_symbol}.{site.primary_name}` is a trivial 1-statement "
                            f"Java-style {role} over `self.{site.secondary_name}` (Paper 1 Prop. 4.22); "
                            f"expose attribute/descriptor access directly at cost (0, 0, 0)."
                        ),
                        location=SourceLocation(
                            mod.path, site.lineno, 0, site.end_lineno
                        ),
                        symbol=f"{site.owner_symbol}.{site.primary_name}",
                        removable_loc=2,
                    )
                )
        return tuple(findings)


class HalfOverrideContractViolationLaw(StructuralLaw):
    """Paper 1 Thm. 4.14: class implements one half of a coupled Python dunder protocol pair."""

    pattern_id = "half_override_paired_contract"
    title = "Class implements only one half of an intrinsically coupled Python protocol pair"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(
                qual
            ) or not graph.has_closed_first_party_mro(qual):
                continue
            if rcls.uses_abc_meta and rcls.effective_abstract_methods:
                continue
            decl = rcls.declaration
            own_map = decl.member_map()
            fam_members = graph.family_declared_members(qual)
            mod = graph.class_module[qual]

            coupled_checks: list[tuple[str, str, str]] = []
            if "__enter__" in own_map and "__exit__" not in fam_members:
                coupled_checks.append(("__enter__", "__exit__", "context-manager"))
            elif "__exit__" in own_map and "__enter__" not in fam_members:
                coupled_checks.append(("__exit__", "__enter__", "context-manager"))
            if "__aenter__" in own_map and "__aexit__" not in fam_members:
                coupled_checks.append(
                    ("__aenter__", "__aexit__", "async context-manager")
                )
            elif "__aexit__" in own_map and "__aenter__" not in fam_members:
                coupled_checks.append(
                    ("__aexit__", "__aenter__", "async context-manager")
                )
            if "__next__" in own_map and "__iter__" not in fam_members:
                coupled_checks.append(("__next__", "__iter__", "iterator"))
            if "__anext__" in own_map and "__aiter__" not in fam_members:
                coupled_checks.append(("__anext__", "__aiter__", "async iterator"))
            if (
                "__hash__" in own_map
                and isinstance(own_map["__hash__"], MethodMember)
                and not decl.dataclass_policy.is_dataclass
                and "__eq__" not in rcls.winner_map()
            ):
                coupled_checks.append(("__hash__", "__eq__", "hash/equality"))

            for present_m, missing_m, proto_label in coupled_checks:
                lineno = own_map[present_m].lineno
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{decl.simple_name}` declares `{present_m}` without `{missing_m}` "
                            f"anywhere in its closed nominal family, leaving an incomplete "
                            f"{proto_label} configuration (Paper 1 Thm. 4.14)."
                        ),
                        location=SourceLocation(mod.path, lineno),
                        symbol=f"{qual}.{present_m}",
                    )
                )
        return tuple(findings)


class MetaSyntacticClassNameLaw(StructuralLaw):
    """Meta-syntactic `*Declaration*` class names and uncollapsed companion splits."""

    pattern_id: ClassVar[str] = "declaration_class_antipattern"
    title: ClassVar[str] = (
        "Class name embeds meta-syntactic `Declaration` or reifies a `b >= 2` companion split"
    )

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        flagged: set[str] = set()
        by_repo: dict[Path, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for q, d in graph.declarations.items():
            if (m := graph.class_module.get(q)) is not None:
                by_repo[m.repo_root][d.simple_name].append(q)
        for qual, pname, tq in _unary_companion_sidecars(graph):
            decl, mod, tname = (
                graph.declarations[qual],
                graph.class_module[qual],
                graph.declarations[tq].simple_name,
            )
            if not has_declaration_class_token(decl.simple_name):
                continue
            flagged.add(qual)
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=f"`{decl.simple_name}` is a `b = 2` unary companion for `{tname}` (`{pname} = {tname}`); fold onto `{tname}`.",
                    location=SourceLocation(mod.path, decl.lineno),
                    symbol=decl.simple_name,
                    fix_command=f"nra codemod eliminate-declaration-classes {qual}",
                    removable_classes=1,
                    d_down=1,
                    e_excess=1,
                )
            )
        for qual, decl in sorted(graph.declarations.items()):
            if (
                (mod_opt := graph.class_module.get(qual)) is None
                or not mod_opt.is_writable
                or mod_opt.is_test
                or qual in flagged
                or decl.form.is_dynamic
                or not has_declaration_class_token(decl.simple_name)
            ):
                continue
            mod = mod_opt
            same_repo = by_repo[mod.repo_root]
            pfx, kept = strip_declaration_words(decl.simple_name)
            raw = f"{pfx}{''.join(kept)}"
            rcls = graph.resolved_classes.get(qual)
            bases = tuple(
                graph.declarations[b].simple_name
                for b in (rcls.resolved_bases if rcls else ())
                if b in graph.declarations
            )
            suggested = derive_declaration_free_class_name(
                decl.simple_name,
                base_simple_names=bases,
                module_name=mod.module_name,
                taken_names={k for k in same_repo if k != decl.simple_name}
                | set(mod.import_bindings.keys())
                | (set(mod.name_uses.keys()) - {decl.simple_name}),
            )
            if not suggested:
                col = [q for q in same_repo.get(raw, ()) if q != qual]
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=f"`{decl.simple_name}` collides with `{col[0] if col else raw}` (`b = 2` split); fold companion/wrapper instead of renaming.",
                        location=SourceLocation(mod.path, decl.lineno),
                        symbol=decl.simple_name,
                        fix_command=f"nra codemod eliminate-declaration-classes {qual}",
                        removable_classes=1,
                        d_down=1,
                        e_excess=1,
                    )
                )
            else:
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=f"`{decl.simple_name}` embeds meta-syntactic `Declaration`; rename to `{suggested}`.",
                        location=SourceLocation(mod.path, decl.lineno),
                        symbol=decl.simple_name,
                        fix_command=f"nra codemod eliminate-declaration-classes {qual}",
                        e_excess=1,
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
            if include_advisory or finding.blocks_gate:
                out.append(finding)
    out.sort(
        key=lambda f: (str(f.location.path), f.location.lineno, f.pattern_id, f.symbol)
    )
    return out
