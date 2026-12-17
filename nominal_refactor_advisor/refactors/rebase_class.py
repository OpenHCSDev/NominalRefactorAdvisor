"""Rebase a class: replace one of its bases with another class, wiring imports."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_authority_claims import (
    ast_target_authority_claim_from_target,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceNodeSpan,
    SourceSpanEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.adopt_mixin import (
    MemberResolver,
    dataclass_mro_inheritance_violation,
)
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.import_pruning import (
    prune_unused_imports_for_removed_nodes,
)
from nominal_refactor_advisor.refactors.severed_cooperative_super import (
    _find_method_on_class,
    _is_abstract_method,
    _MethodBodyDefaultProbe,
)
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    SemanticAuthorityKind,
)


@dataclass(frozen=True, kw_only=True)
class RebaseClassOperation(RepositorySourceReprovedOperation):
    """Replace base `old_base` of the target class with `new_base` (both qualified
    class names, scanned or installed), import the new base, and drop the old
    import when nothing else reads it. A subscripted base keeps its type arguments;
    only the bound class reference changes.

    Proved before writing: C3 holds for the class and every descendant, every
    member the old base's MRO answered is answered by the new base's MRO, and
    every other member keeps the class that answered it."""

    old_base: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    new_base: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        self.source_edits_from_snapshot(snapshot)
        return (
            ast_target_authority_claim_from_target(
                ResolvedClassTarget.from_rewrite_target(snapshot, self.target),
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        target_symbol = target_class.required_symbol(snapshot)
        verdicts = snapshot.class_overlap_verdicts
        for spelled in (self.old_base, self.new_base):
            if verdicts.ancestor(spelled) is None:
                raise NeedsInput(
                    f"Rebasing {target_symbol!r} needs {spelled!r} declared in the scan "
                    "or an installed `.py` source",
                    NeededInput.PROOF,
                )
        current_bases = verdicts.bases(target_symbol)
        if self.old_base not in current_bases:
            raise ValueError(
                f"{target_symbol!r} does not list {self.old_base!r} as a direct base "
                f"(it lists {', '.join(current_bases)})"
            )
        if self.new_base in current_bases:
            raise ValueError(f"{target_symbol!r} already lists {self.new_base!r}")
        rebased = tuple(
            self.new_base if base == self.old_base else base for base in current_bases
        )
        self._prove_rebase(snapshot, target_symbol, current_bases, rebased)

        parsed = snapshot.parsed_module_for_source_path(target_class.file_path)
        header = ClassHeaderSpanSourceAuthority(
            target_class.node, snapshot.sources_by_file_path[target_class.file_path]
        )
        if not header.can_rewrite:
            raise ValueError(f"Class header for {target_class.qualname!r} is not reconstructible")
        proof = snapshot.module_binding_proof
        positions = tuple(
            index
            for index, base in enumerate(target_class.node.bases)
            if (witness := proof.reference_or_builtin_witness_at(
                parsed, ExpressionReference.decoded(base).referenced, line=base.lineno
            ))
            is not None
            and witness.qualified_name == self.old_base
        )
        if len(positions) != 1:
            raise NeedsInput(
                f"Rebasing {target_symbol!r} needs exactly one written base that resolves "
                f"to {self.old_base!r}; found {len(positions)}",
                NeededInput.PROOF,
            )
        new_name = self.new_base.rpartition(".")[2]
        old_node = ExpressionReference.decoded(
            target_class.node.bases[positions[0]]
        ).referenced
        bound_name = ExpressionReference.decoded(old_node).identifier
        if bound_name == new_name:
            return self._retarget_shared_name_import(snapshot, target_class, old_node, new_name)
        table = ModuleSymbolTable.indexed(snapshot, target_class.file_path)
        import_source = f"from {self.new_base.rpartition('.')[0]} import {new_name}"
        replacement = (
            ModuleNominalBindingAuthority(parsed)
            .snapshot_before(target_class.node.lineno)
            .reference_for((new_name,))
        )
        bindings = table.binding_statements(new_name)
        if bindings and not replacement.has_bound_name(self.new_base):
            binding_locations = ", ".join(
                f"{target_class.file_path}:{statement.lineno}" for statement in bindings
            )
            raise NeedsInput(
                f"Rebasing {target_symbol!r} needs {new_name!r} to resolve to "
                f"{self.new_base!r} before its class declaration: base use at "
                f"{target_class.file_path}:{old_node.lineno}; written module bindings "
                f"for {new_name!r} at {binding_locations}. Python evaluates bases "
                "when defining the class. An earlier declaration/binding is a "
                "separate source change; rebase-class does not perform or prove "
                "declaration reordering.",
                NeededInput.PROOF,
            )
        start, end = header.geometry.required_node_offsets(old_node)
        header_edits = header.geometry.physical_edits(
            file_path=target_class.file_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=new_name,
                ),
            ),
            rationale=self.rationale_text(
                f"Rebase {target_class.qualname!r} from {self.old_base!r} onto {self.new_base!r}."
            ),
        )
        import_edits = (
            ()
            if replacement.has_bound_name(self.new_base)
            else self.required_import_mutations(
                target_class.file_path,
                import_source=import_source,
                default_rationale=f"Import new base {new_name!r}.",
            )
        )
        old_name = bound_name or self.old_base.rpartition(".")[2]
        cleanup = prune_unused_imports_for_removed_nodes(
            snapshot,
            removed_root_names_by_file={target_class.file_path: {old_name}},
            removed_node_ids_by_file={target_class.file_path: {id(old_node)}},
            rationale_for_name=lambda bound_name: self.rationale_text(
                f"Remove import {bound_name!r}: the rebased class no longer reads it."
            ),
        )
        return (*import_edits, *header_edits, *cleanup)

    def _retarget_shared_name_import(
        self,
        snapshot: CodemodSourceSnapshot,
        target_class: ResolvedClassTarget,
        old_node: ast.expr,
        name: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """Both bases bind the same name: keep the header and point the one
        `from old import Name` at the new module, when the base is its only reader."""

        module = snapshot.module_nodes_by_file_path[target_class.file_path]
        imports = _SingleNameImportProbe.of(module, name)
        if len(imports) != 1:
            raise NeedsInput(
                f"Rebasing {target_class.qualname!r} needs {name!r} bound by exactly one "
                f"single-name `from ... import {name}` in {target_class.file_path!r}",
                NeededInput.SOURCE_CHANGE,
            )
        readers = tuple(
            node
            for node in snapshot.parsed_module_for_source_path(target_class.file_path).fact(ModuleNodeIndex).names(name)
            if node is not old_node and LoadContextProbe.is_load_context(node.ctx)
        )
        if readers:
            raise NeedsInput(
                f"Rebasing {target_class.qualname!r} would retarget every read of {name!r} "
                f"in {target_class.file_path!r}; line {readers[0].lineno} reads it too",
                NeededInput.SOURCE_CHANGE,
            )
        statement = imports[0]
        source = snapshot.sources_by_file_path[target_class.file_path]
        span = SourceTextGeometry(source).node_line_span(SourceNodeSpan(statement, Include))
        return (
            SourceSpanEdit.from_replacement_lines(
                file_path=target_class.file_path,
                start_line=span.start_line,
                end_line=span.end_line,
                replacement_lines=(
                    f"{' ' * statement.col_offset}from {self.new_base.rpartition('.')[0]} import {name}\n",
                ),
                rationale=self.rationale_text(
                    f"Rebase {target_class.qualname!r} onto {self.new_base!r}: its base name "
                    f"{name!r} now comes from the new module."
                ),
            ),
        )

    def _prove_rebase(
        self,
        snapshot: CodemodSourceSnapshot,
        target_symbol: str,
        current_bases: tuple[str, ...],
        rebased: tuple[str, ...],
    ) -> None:
        verdicts = snapshot.class_overlap_verdicts
        family_index = snapshot.required_class_family_index
        overrides = {target_symbol: rebased}
        try:
            new_order = verdicts.linearized_with(target_symbol, overrides)
            descendant_orders = tuple(
                verdicts.linearized_with(descendant, overrides)
                for descendant in sorted(family_index.descendant_symbols(target_symbol))
            )
        except (NeedsInput, ValueError) as refused:
            raise NeedsInput(
                f"Rebasing {target_symbol!r} onto {self.new_base!r} breaks C3: {refused}",
                NeededInput.PROOF,
            ) from refused
        dc_violation = next(
            (
                violation
                for order in (new_order, *descendant_orders)
                if (violation := dataclass_mro_inheritance_violation(snapshot, order)) is not None
            ),
            None,
        )
        if dc_violation is not None:
            raise NeedsInput(
                f"Rebasing {target_symbol!r} onto {self.new_base!r}: {dc_violation}",
                NeededInput.PROOF,
            )
        old_order = verdicts.linearized(target_symbol)
        old_lineage = frozenset(verdicts.linearized(self.old_base))
        new_lineage = frozenset(verdicts.linearized(self.new_base))
        kept_lineage = frozenset(
            symbol for base in current_bases if base != self.old_base
            for symbol in verdicts.linearized(base)
        )
        resolver = MemberResolver(snapshot)
        own = resolver.own_members(target_symbol)
        offered = resolver.offered_members(tuple(old_lineage | new_lineage))
        missing: list[str] = []
        moved: list[str] = []
        for member in sorted(offered):
            dropped = resolver.answer(member, old_order, own) in old_lineage - kept_lineage
            if not resolver.preserves(
                member,
                old_order=old_order,
                new_order=new_order,
                own_before=own,
                own_after=own,
                dropped=dropped,
                mixin_lineage=new_lineage,
            ):
                (missing if dropped else moved).append(member)
        if missing or moved:
            raise NeedsInput(
                f"Rebasing {target_symbol!r} from {self.old_base!r} onto {self.new_base!r} "
                + "; ".join(
                    part
                    for part in (
                        f"loses {', '.join(map(repr, missing))} (the new base does not declare them)"
                        if missing
                        else "",
                        f"changes which class answers {', '.join(map(repr, moved))}"
                        if moved
                        else "",
                    )
                    if part
                ),
                NeededInput.PROOF,
            )


def _is_shadowing_default_member(
    snapshot: CodemodSourceSnapshot,
    owner_symbol: str,
    member_name: str,
) -> bool:
    """True when `owner_symbol` declares `member_name` as an abstract or noop/default stub."""
    if owner_symbol not in snapshot.overlap_class_index.classes_by_symbol:
        return False
    class_node = OverlapClass.for_symbol(snapshot, owner_symbol).node
    func = _find_method_on_class(class_node, member_name)
    if func is None:
        return False
    if _is_abstract_method(func):
        return True
    return any(_MethodBodyDefaultProbe().classify(func))


@dataclass(frozen=True, kw_only=True)
class ReorderShadowedBasesOperation(RepositorySourceReprovedOperation):
    """Move a shadowed sibling mixin ahead of a shadowing no-op base in a class's base list.

    Proved before writing: C3 holds for the class and every descendant, `shadowed_mixin`
    precedes `shadowing_base` in the resulting C3 MRO, and every member whose winning class
    changes previously resolved to an abstract or no-op/default stub.
    """

    shadowing_base: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    shadowed_mixin: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        self.source_edits_from_snapshot(snapshot)
        return (
            ast_target_authority_claim_from_target(
                ResolvedClassTarget.from_rewrite_target(snapshot, self.target),
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        target_symbol = target_class.required_symbol(snapshot)
        verdicts = snapshot.class_overlap_verdicts
        parsed = snapshot.parsed_module_for_source_path(target_class.file_path)
        header = ClassHeaderSpanSourceAuthority(
            target_class.node, snapshot.sources_by_file_path[target_class.file_path]
        )
        if not header.can_rewrite:
            raise NeedsInput(
                f"Class header for {target_class.qualname!r} is not reconstructible",
                NeededInput.OPERATION,
            )
        proof = snapshot.module_binding_proof
        direct_symbols: list[str] = []
        for base in target_class.node.bases:
            witness = proof.reference_or_builtin_witness_at(
                parsed, ExpressionReference.decoded(base).referenced, line=base.lineno
            )
            if witness is None:
                raise NeedsInput(
                    f"Reordering bases of {target_symbol!r} needs every direct base statically resolved",
                    NeededInput.PROOF,
                )
            direct_symbols.append(witness.qualified_name)

        base_indices: list[int] = []
        mixin_indices: list[int] = []
        for idx, direct_sym in enumerate(direct_symbols):
            try:
                lineage = frozenset(verdicts.linearized(direct_sym))
            except (NeedsInput, ValueError):
                lineage = frozenset((direct_sym,))
            has_base = self.shadowing_base in lineage
            has_mixin = self.shadowed_mixin in lineage
            if has_base and not has_mixin:
                base_indices.append(idx)
            elif has_mixin and not has_base:
                mixin_indices.append(idx)

        if len(base_indices) != 1 or len(mixin_indices) != 1:
            raise NeedsInput(
                f"Reordering {target_symbol!r} needs distinct direct bases supplying "
                f"{self.shadowing_base!r} and {self.shadowed_mixin!r}",
                NeededInput.PROOF,
            )
        base_idx, mixin_idx = base_indices[0], mixin_indices[0]
        if mixin_idx < base_idx:
            raise NeedsInput(
                f"{target_symbol!r} already places {self.shadowed_mixin!r} ahead of {self.shadowing_base!r}",
                NeededInput.SOURCE_CHANGE,
            )

        reordered_indices = (
            *range(0, base_idx),
            mixin_idx,
            *range(base_idx, mixin_idx),
            *range(mixin_idx + 1, len(direct_symbols)),
        )
        reordered_symbols = tuple(direct_symbols[i] for i in reordered_indices)
        self._prove_reorder(snapshot, target_symbol, reordered_symbols)

        reordered_items = tuple(header.base_items[i] for i in reordered_indices)
        replacement_lines = header.with_base_items(reordered_items)
        return header.geometry.physical_edits(
            file_path=target_class.file_path,
            replacements=(header.header_replacement(replacement_lines),),
            rationale=self.rationale_text(
                f"Place {direct_symbols[mixin_idx].rpartition('.')[2]} ahead of "
                f"{direct_symbols[base_idx].rpartition('.')[2]} on {target_class.qualname!r} "
                f"so `{self.method_name}` resolves to the sibling mixin override."
            ),
        )

    def _prove_reorder(
        self,
        snapshot: CodemodSourceSnapshot,
        target_symbol: str,
        reordered_bases: tuple[str, ...],
    ) -> None:
        verdicts = snapshot.class_overlap_verdicts
        family_index = snapshot.required_class_family_index
        overrides = {target_symbol: reordered_bases}
        affected = (target_symbol, *sorted(family_index.descendant_symbols(target_symbol)))
        new_orders: dict[str, tuple[str, ...]] = {}
        try:
            for sym in affected:
                new_orders[sym] = verdicts.linearized_with(sym, overrides)
        except (NeedsInput, ValueError) as refused:
            raise NeedsInput(
                f"Reordering bases of {target_symbol!r} breaks C3 linearization: {refused}",
                NeededInput.PROOF,
            ) from refused
        target_new = new_orders[target_symbol]
        if self.shadowed_mixin not in target_new or self.shadowing_base not in target_new:
            raise NeedsInput(
                f"Reordering bases of {target_symbol!r} dropped {self.shadowed_mixin!r} "
                f"or {self.shadowing_base!r} from C3 MRO",
                NeededInput.PROOF,
            )
        if target_new.index(self.shadowed_mixin) > target_new.index(self.shadowing_base):
            raise NeedsInput(
                f"Reordering bases of {target_symbol!r} does not place "
                f"{self.shadowed_mixin!r} before {self.shadowing_base!r} in C3 MRO",
                NeededInput.PROOF,
            )
        resolver = MemberResolver(snapshot)
        for sym in affected:
            old_order = verdicts.linearized(sym)
            new_order = new_orders[sym]
            own = resolver.own_members(sym)
            offered = resolver.offered_members(old_order)
            unsafe_flips: list[str] = []
            for member in sorted(offered):
                old_winner = resolver.answer(member, old_order, own)
                new_winner = resolver.answer(member, new_order, own)
                if old_winner == new_winner:
                    continue
                if old_winner is None or not _is_shadowing_default_member(
                    snapshot, old_winner, member
                ):
                    unsafe_flips.append(f"{member} ({old_winner} -> {new_winner})")
            if unsafe_flips:
                raise NeedsInput(
                    f"Reordering bases of {target_symbol!r} would flip non-stub resolution on "
                    f"{sym!r}: {', '.join(unsafe_flips[:4])}",
                    NeededInput.PROOF,
                )


class _SingleNameImportProbe(ShallowAstNodeProbe):
    """Module-level `from module import name` statements binding exactly `name`."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.found: list[ast.ImportFrom] = []

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if [alias.asname or alias.name for alias in node.names] == [self.name] and not node.level:
            self.found.append(node)

    @classmethod
    def of(cls, module: ast.Module, name: str) -> tuple[ast.ImportFrom, ...]:
        probe = cls(name)
        for statement in module.body:
            probe.visit(statement)
        return tuple(probe.found)
