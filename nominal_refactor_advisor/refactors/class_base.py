from __future__ import annotations

import ast
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, TypeVar

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    ROOT_NAME_PROJECTION,
    ParsedModule,
)
from nominal_refactor_advisor.class_authority_collapse import (
    IntermediateClassAuthorityCollapseProof,
    RedundantClassAuthorityCollapseProof,
)
from nominal_refactor_advisor.class_body import ClassBodyDeclaration
from nominal_refactor_advisor.class_families.parsed_index import (
    ModuleClassReferenceResolver,
)
from nominal_refactor_advisor.class_index import declared_nominal_base_count
from nominal_refactor_advisor.class_mro import NativeMroBase
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.declared_c3 import BASES_READ_AT_CREATION
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.public_exports import ModulePublicExportSourceAuthority
from nominal_refactor_advisor.refactors.target_deletion import DeleteTargetOperation
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_module_declarations import (
    ModuleSymbolTable,
    MovedTopLevelDeclarationSource,
    SourceTopLevelDeclarationIndex,
)
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
    SourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceInsertion,
)
from nominal_refactor_advisor.codemod_spacing import SourceInsertionBoundary
from nominal_refactor_advisor.codemod_target_selectors import ClassFamilyTargetSelector
from nominal_refactor_advisor.declaration_dependencies import (
    DeclarationDependencyProjection,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.refactor_concepts import (
    PartialSiblingCapabilityConcept,
    UnreadCapabilityMarkerConcept,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    SemanticAuthorityKind,
)


@dataclass(frozen=True, kw_only=True)
class ClassBaseMutationOperationABC(SourceReprovedOperation):
    """Source-proved mutation of one class declaration's direct bases."""

    base_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _target_identifier, target, node = self.target_node_from_context(snapshot)
        if not isinstance(node, ast.ClassDef):
            raise ValueError(f"Target {target.qualname!r} is not a class definition")
        header_authority = ClassHeaderSpanSourceAuthority(
            node=node,
            source=snapshot.sources_by_file_path[target.file_path],
        )
        return header_authority.source_edits(
            self.replacement_header_lines(header_authority),
            file_path=target.file_path,
            rationale=self.rationale or f"Update direct bases of {target.qualname!r}.",
        )

    @abstractmethod
    def replacement_header_lines(
        self,
        header_authority: ClassHeaderSpanSourceAuthority,
    ) -> tuple[str, ...]:
        """Return the leaf operation's complete replacement class header."""

        raise NotImplementedError


@dataclass(frozen=True)
class ClassAuthorityReferenceProof:
    """Prove one generated class-authority reference at a module boundary."""

    authority: ResolvedClassTarget
    authority_symbol: str
    projection_module: ParsedModule
    resolver: ModuleClassReferenceResolver
    symbol_table: ModuleSymbolTable

    @classmethod
    def from_native_declaration(
        cls,
        context: CodemodSelectorContext,
        declaration: type,
        projection_path: str,
    ) -> ClassAuthorityReferenceProof:
        native = NativeDeclaration(declaration)
        targets = context.source_index.targets_matching_repository_symbol(
            native.qualified_name
        )
        if len(targets) != 1 or not targets[0].node_kind.is_class:
            raise ValueError(
                f"Native class authority {native.qualified_name!r} requires one source declaration"
            )
        target = targets[0]
        node = context.ast_target_nodes_by_id[target.target_id]
        if not isinstance(node, ast.ClassDef):
            raise ValueError("Native class authority is not a class declaration")
        native.require_source_matches(node)
        return cls.from_context(
            context, ResolvedClassTarget(target, node), projection_path
        )

    @classmethod
    def from_context(
        cls,
        context: CodemodSelectorContext,
        authority: ResolvedClassTarget,
        projection_path: str,
    ) -> ClassAuthorityReferenceProof:
        projection_module = context.parsed_module_for_source_path(projection_path)
        authority_symbol = authority.required_symbol(context)
        return cls(
            authority=authority,
            authority_symbol=authority_symbol,
            projection_module=projection_module,
            resolver=context.class_reference_resolver_for_source_path(projection_path),
            symbol_table=ModuleSymbolTable(
                file_path=projection_module.file_path,
                source=projection_module.source,
                module=projection_module.module,
            ),
        )

    @property
    def unavailable_builtin_names(self) -> frozenset[str]:
        return frozenset(
            (
                *self.symbol_table.top_level_names,
                *self.symbol_table.import_sources_by_name,
            )
        )

    def required_import_source(
        self,
        context: CodemodSelectorContext,
    ) -> str | None:
        authority_name = self.authority.name
        declaration_bindings = self.symbol_table.binding_statements(authority_name)
        import_binding = self.symbol_table.import_sources_by_name.get(authority_name)
        if self.projection_module.file_path == self.authority.file_path:
            authority_binding_is_exact = (
                len(declaration_bindings) == 1
                and isinstance(declaration_bindings[0], ast.ClassDef)
                and declaration_bindings[0].lineno == self.authority.target.line
                and declaration_bindings[0].name == authority_name
            )
            if not authority_binding_is_exact or import_binding is not None:
                raise ValueError(f"Class authority name {authority_name!r} is rebound")
            return None
        if declaration_bindings:
            raise ValueError(f"Class authority name {authority_name!r} is rebound")
        reference = ast.Name(id=authority_name, ctx=ast.Load())
        if self.resolver.symbol_for_reference(reference) == self.authority_symbol:
            return None
        if import_binding is not None:
            raise ValueError(
                f"Class authority name {authority_name!r} is imported from another "
                "declaration"
            )
        return context.module_import_graph.required_import_source(
            importing_file_path=self.projection_module.file_path,
            imported_file_path=self.authority.file_path,
            imported_name=authority_name,
        )


@dataclass(frozen=True, kw_only=True)
class AddClassBaseOperation(ClassBaseMutationOperationABC):
    """Add one base class to a class declaration."""

    def replacement_header_lines(
        self,
        header_authority: ClassHeaderSpanSourceAuthority,
    ) -> tuple[str, ...]:
        return header_authority.with_added_base(self.base_name)


@dataclass(frozen=True, kw_only=True)
class RemoveClassBaseOperation(ClassBaseMutationOperationABC):
    """Remove one base class from a class declaration."""

    def replacement_header_lines(
        self,
        header_authority: ClassHeaderSpanSourceAuthority,
    ) -> tuple[str, ...]:
        return header_authority.without_base(self.base_name)


@dataclass(frozen=True, kw_only=True)
class ReplaceClassBaseOperation(ClassBaseMutationOperationABC):
    """Replace one authored direct base while preserving direct-base precedence."""

    replacement_base_name: str = codemod_payload_field(
        RequiredStringPayloadValueCodec()
    )

    def replacement_header_lines(
        self,
        header_authority: ClassHeaderSpanSourceAuthority,
    ) -> tuple[str, ...]:
        return header_authority.with_replaced_base(
            self.base_name, self.replacement_base_name
        )


@dataclass(frozen=True, kw_only=True)
class DirectClassBaseReplacementOperationABC(RepositorySourceReprovedOperation):
    """Shared source proof for replacing one complete direct-child cohort."""

    replacement_base: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )

    def direct_class_base_source_edits(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        replaced = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        replacement = ResolvedClassTarget.from_rewrite_target(
            snapshot,
            self.replacement_base,
        )
        replaced_symbol = replaced.required_symbol(snapshot)
        replacement_symbol = replacement.required_symbol(snapshot)
        if replaced_symbol == replacement_symbol:
            raise ValueError("Direct class-base replacement requires distinct classes")
        if "." in replacement.qualname:
            raise ValueError("Replacement class base must be a top-level declaration")
        if (
            replacement_symbol
            in snapshot.required_class_family_index.descendant_symbols(replaced_symbol)
        ):
            raise ValueError(
                "Direct class-base replacement cannot introduce an inheritance cycle"
            )
        child_symbols = snapshot.required_class_family_index.children_by_symbol.get(
            replaced_symbol,
            (),
        )
        if not child_symbols:
            raise ValueError("Replaced class base has no direct children")
        child_target_ids = ClassFamilyTargetSelector.target_ids_for_symbols(
            snapshot.source_index,
            snapshot.required_class_family_index,
            child_symbols,
        )
        if len(child_target_ids) != len(child_symbols):
            raise ValueError("Direct-child class targets are incomplete")
        return tuple(
            edit
            for child_target_id in child_target_ids
            for edit in self.child_source_edits(
                snapshot,
                replaced_symbol,
                replacement_symbol,
                replacement,
                child_target_id,
            )
        )

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        self.source_edits_from_snapshot(snapshot)
        replacement = ResolvedClassTarget.from_rewrite_target(
            snapshot,
            self.replacement_base,
        )
        return (
            AstTargetAuthorityClaim.from_target(
                replacement.target,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )

    def child_source_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        replaced_symbol: str,
        replacement_symbol: str,
        replacement: ResolvedClassTarget,
        child_target_id: str,
    ) -> tuple[NominalSourceEdit, ...]:
        child_target = snapshot.source_index.target_by_id[child_target_id]
        child_node = snapshot.ast_target_nodes_by_id[child_target_id]
        if not isinstance(child_node, ast.ClassDef):
            raise ValueError("Direct-child source target is not a class")
        indexed_child = snapshot.required_class_family_index.class_for(
            snapshot.source_index.symbol_for_target(child_target)
        )
        if indexed_child is None:
            raise ValueError("Direct-child class is absent from the family index")
        if len(indexed_child.resolved_base_symbols) != declared_nominal_base_count(
            indexed_child
        ):
            raise ValueError(
                f"Direct child {child_target.qualname!r} has unresolved nominal bases"
            )
        replacement_relatives = frozenset(
            (
                replacement_symbol,
                *snapshot.required_class_family_index.ancestor_symbols(
                    replacement_symbol
                ),
                *snapshot.required_class_family_index.descendant_symbols(
                    replacement_symbol
                ),
            )
        )
        if (
            frozenset(indexed_child.resolved_base_symbols) - {replaced_symbol}
        ) & replacement_relatives:
            raise ValueError(
                f"Direct child {child_target.qualname!r} has a replacement-related "
                "sibling base"
            )
        resolver = snapshot.class_reference_resolver_for_source_path(
            child_target.file_path
        )
        replaced_bases = tuple(
            base
            for base in child_node.bases
            if resolver.symbol_for_reference(base) == replaced_symbol
        )
        if len(replaced_bases) != 1:
            raise ValueError(
                f"Direct child {child_target.qualname!r} has {len(replaced_bases)} "
                "source-resolved replaced bases"
            )
        header = ClassHeaderSpanSourceAuthority(
            child_node,
            snapshot.sources_by_file_path[child_target.file_path],
        )
        if not header.can_rewrite:
            raise ValueError(
                f"Class header for {child_target.qualname!r} is not reconstructible"
            )
        import_source = ClassAuthorityReferenceProof.from_context(
            snapshot,
            replacement,
            child_target.file_path,
        ).required_import_source(snapshot)
        import_edits = (
            ()
            if import_source is None
            else self.required_import_mutations(
                child_target.file_path,
                import_source=import_source,
                default_rationale="Import the replacement class authority.",
            )
        )
        return (
            *import_edits,
            *header.source_edits(
                header.with_replaced_base(
                    ast.unparse(replaced_bases[0]),
                    replacement.target.name,
                ),
                file_path=child_target.file_path,
                rationale=self.rationale_text(
                    f"Replace direct base {ast.unparse(replaced_bases[0])!r} with "
                    f"{replacement.target.name!r}."
                ),
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        return (
            *self.direct_class_base_source_edits(snapshot),
            *self.post_replacement_edits(snapshot),
        )

    def post_replacement_edits(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        del snapshot
        return ()


@dataclass(frozen=True, kw_only=True)
class ReplaceDirectClassBaseOperation(DirectClassBaseReplacementOperationABC):
    """Replace one class authority across its complete direct-child cohort."""


@dataclass(frozen=True, kw_only=True)
class CollapseClassAuthorityOperationABC(DirectClassBaseReplacementOperationABC):
    """Replace one displaced class authority, prune obsolete imports, and delete it."""

    collapse_proof_type: ClassVar[
        type[RedundantClassAuthorityCollapseProof]
        | type[IntermediateClassAuthorityCollapseProof]
    ]
    obsolete_import_rationale: ClassVar[str]
    delete_target_rationale: ClassVar[str]

    def post_replacement_edits(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        displaced = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        replacement = ResolvedClassTarget.from_rewrite_target(
            snapshot,
            self.replacement_base,
        )
        proof = self.collapse_proof_type.require(
            snapshot.parsed_modules,
            snapshot.required_class_family_index,
            displaced_symbol=displaced.required_symbol(snapshot),
            replacement_symbol=replacement.required_symbol(snapshot),
        )
        return (
            *(
                ModuleImportMutation.remove_names(
                    file_path=displaced.file_path,
                    module_name=obsolete_import.module_name,
                    names=(obsolete_import.imported_name,),
                    rationale=self.rationale_text(self.obsolete_import_rationale),
                )
                for obsolete_import in proof.obsolete_imports
            ),
            *DeleteTargetOperation(
                target=self.target,
                rationale=self.rationale_text(self.delete_target_rationale),
            ).source_edits(snapshot),
        )


@dataclass(frozen=True, kw_only=True)
class CollapseRedundantClassAuthorityOperation(CollapseClassAuthorityOperationABC):
    """Replace and delete one behaviorally redundant local class authority."""

    collapse_proof_type: ClassVar[
        type[RedundantClassAuthorityCollapseProof]
        | type[IntermediateClassAuthorityCollapseProof]
    ] = RedundantClassAuthorityCollapseProof
    obsolete_import_rationale: ClassVar[str] = (
        "Remove an import used only by the displaced class authority."
    )
    delete_target_rationale: ClassVar[str] = (
        "Delete the displaced redundant class authority."
    )


@dataclass(frozen=True, kw_only=True)
class CollapseIntermediateClassAuthorityOperation(CollapseClassAuthorityOperationABC):
    """Delete one behavior-free class between its children and direct ancestor."""

    collapse_proof_type: ClassVar[
        type[RedundantClassAuthorityCollapseProof]
        | type[IntermediateClassAuthorityCollapseProof]
    ] = IntermediateClassAuthorityCollapseProof
    obsolete_import_rationale: ClassVar[str] = (
        "Remove an import used only by the displaced intermediary."
    )
    delete_target_rationale: ClassVar[str] = (
        "Delete the behavior-free intermediate class authority."
    )


class _RemainingNameReferenceCollector(ast.NodeVisitor):
    """Collect references to `target_names` outside import statements and removed base nodes."""

    def __init__(
        self,
        *,
        target_names: frozenset[str],
        excluded_node_ids: frozenset[int],
        target_attribute: str = "",
    ) -> None:
        self._target_names = target_names
        self._excluded_node_ids = excluded_node_ids
        self._target_attribute = target_attribute
        self.remaining: set[str] = set()
        self.remaining_attribute_refs = False

    def visit(self, node: ast.AST) -> None:
        if id(node) in self._excluded_node_ids:
            return
        super().visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        return

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._target_names:
            self.remaining.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self._target_attribute and node.attr == self._target_attribute:
            self.remaining_attribute_refs = True
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value in self._target_names:
            self.remaining.add(str(node.value))


_BaseEntryT = TypeVar("_BaseEntryT")
_INERT_EXTERNAL_BASES = frozenset((NativeMroBase.OBJECT.value, "abc.ABC"))


@dataclass(frozen=True)
class _MroWinnerShift:
    subject: str
    member: str
    before_owner: str
    after_owner: str
    via_super_of: str = ""

    def describe(self) -> str:
        subject_short = self.subject.rpartition(".")[2]
        before_short = self.before_owner.rpartition(".")[2]
        after_short = self.after_owner.rpartition(".")[2]
        if self.via_super_of:
            caller_short = self.via_super_of.rpartition(".")[2]
            return (
                f"`super().{self.member}` in `{caller_short}` (via `{subject_short}`) "
                f"shifts from `{before_short}` to `{after_short}`"
            )
        return (
            f"`{subject_short}.{self.member}` shifts from `{before_short}` to `{after_short}`"
        )


@dataclass(frozen=True)
class _PrunedDescendantTarget:
    symbol: str
    file_path: str
    qualname: str
    node: ast.ClassDef
    header: ClassHeaderSpanSourceAuthority
    base_symbols: tuple[str, ...]
    matching_bases: tuple[ast.expr, ...]

    def dropped_base_items(self, hoisted_symbol: str) -> tuple[str, ...]:
        return tuple(
            item
            for item, base_symbol in zip(self.header.base_items, self.base_symbols, strict=True)
            if base_symbol != hoisted_symbol
        )

    def relocated_base_items(
        self,
        *,
        hoisted_symbol: str,
        carrying_symbols: frozenset[str],
    ) -> tuple[str, ...]:
        return _relocate_carrying_bases(
            self.header.base_items,
            hoisted_flags=tuple(sym == hoisted_symbol for sym in self.base_symbols),
            carrying_flags=tuple(sym in carrying_symbols for sym in self.base_symbols),
        )


class _SuperCallProbe(ShallowAstNodeProbe):
    """Detect whether an AST expression is a `super(...)` call."""

    def __init__(self) -> None:
        self.call_id = 0

    def visit_Call(self, node: ast.Call) -> None:
        if ExpressionReference.decoded(node.func).identifier == "super":
            self.call_id = id(node)


class _SuperLookupCollector(ast.NodeVisitor):
    """Collect direct `super().<attr>` names and dynamic `super()` calls in one class body."""

    def __init__(self, root: ast.ClassDef) -> None:
        self._root = root
        self.attrs: set[str] = set()
        self.dynamic = False
        self._attribute_super_ids: set[int] = set()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node is self._root:
            for stmt in node.body:
                self.visit(stmt)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        probe = _SuperCallProbe()
        probe.visit(node.value)
        if probe.call_id:
            self.attrs.add(node.attr)
            self._attribute_super_ids.add(probe.call_id)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            ExpressionReference.decoded(node.func).identifier == "super"
            and id(node) not in self._attribute_super_ids
        ):
            self.dynamic = True
        self.generic_visit(node)


def _relocate_carrying_bases(
    entries: tuple[_BaseEntryT, ...],
    *,
    hoisted_flags: tuple[bool, ...],
    carrying_flags: tuple[bool, ...],
) -> tuple[_BaseEntryT, ...]:
    """Move `target`-carrying bases into `hoisted`'s slot and drop `hoisted` entries."""

    first_hoisted_idx = next(
        (idx for idx, is_hoisted in enumerate(hoisted_flags) if is_hoisted),
        None,
    )
    if first_hoisted_idx is None:
        return entries
    carrying = tuple(
        entry
        for idx, entry in enumerate(entries)
        if carrying_flags[idx] and not hoisted_flags[idx]
    )
    if not carrying:
        return tuple(
            entry for idx, entry in enumerate(entries) if not hoisted_flags[idx]
        )
    prefix = tuple(
        entry
        for idx, entry in enumerate(entries)
        if idx < first_hoisted_idx and not carrying_flags[idx] and not hoisted_flags[idx]
    )
    suffix = tuple(
        entry
        for idx, entry in enumerate(entries)
        if idx > first_hoisted_idx and not carrying_flags[idx] and not hoisted_flags[idx]
    )
    return (*prefix, *carrying, *suffix)


def _mro_member_winners(
    verdicts: ClassOverlapVerdicts,
    mro: tuple[str, ...],
) -> dict[str, tuple[str, ClassBodyDeclaration]]:
    """Map each scanned member name to its winning `(owner_symbol, declaration)` along `mro`."""

    classes = verdicts.bodies.classes_by_symbol
    winners: dict[str, tuple[str, ClassBodyDeclaration]] = {}
    for symbol in mro:
        if symbol not in classes:
            continue
        for name, declaration in verdicts.bodies.declarations_of(symbol).items():
            if name == "__slots__":
                continue
            winners.setdefault(name, (symbol, declaration))
    return winners


def _same_winner_entry(
    before: tuple[str, ClassBodyDeclaration],
    after: tuple[str, ClassBodyDeclaration],
) -> bool:
    return before[0] == after[0] or before[1].same_declaration_as(after[1])


def _compare_winner_maps(
    subject: str,
    before_winners: Mapping[str, tuple[str, ClassBodyDeclaration]],
    after_winners: Mapping[str, tuple[str, ClassBodyDeclaration]],
    *,
    require_no_new_members: bool,
    names: tuple[str, ...] = (),
    via_super_of: str = "",
) -> tuple[_MroWinnerShift, ...]:
    if names:
        candidate_names = names
    elif require_no_new_members:
        candidate_names = tuple(sorted(before_winners.keys() | after_winners.keys()))
    else:
        candidate_names = tuple(sorted(before_winners.keys()))
    shifts: list[_MroWinnerShift] = []
    for name in candidate_names:
        was = before_winners.get(name)
        becomes = after_winners.get(name)
        if was is None:
            if require_no_new_members and becomes is not None:
                shifts.append(
                    _MroWinnerShift(
                        subject=subject,
                        member=name,
                        before_owner="<none>",
                        after_owner=becomes[0],
                        via_super_of=via_super_of,
                    )
                )
            continue
        if becomes is None:
            shifts.append(
                _MroWinnerShift(
                    subject=subject,
                    member=name,
                    before_owner=was[0],
                    after_owner="<none>",
                    via_super_of=via_super_of,
                )
            )
            continue
        if not _same_winner_entry(was, becomes):
            shifts.append(
                _MroWinnerShift(
                    subject=subject,
                    member=name,
                    before_owner=was[0],
                    after_owner=becomes[0],
                    via_super_of=via_super_of,
                )
            )
    return tuple(shifts)


def _hoist_mro_shifts_for_class(
    snapshot: CodemodSourceSnapshot,
    verdicts: ClassOverlapVerdicts,
    *,
    subject: str,
    before_mro: tuple[str, ...],
    after_mro: tuple[str, ...],
    hoisted_symbol: str,
    hoisted_lineage: frozenset[str],
    super_cache: dict[str, tuple[frozenset[str], bool]],
) -> tuple[_MroWinnerShift, ...]:
    """Return every member-lookup or `super()` winner shift introduced on `subject`."""

    already_inherited_hoisted = hoisted_symbol in before_mro
    before_winners = _mro_member_winners(verdicts, before_mro)
    after_winners = _mro_member_winners(verdicts, after_mro)
    shifts = list(
        _compare_winner_maps(
            subject,
            before_winners,
            after_winners,
            require_no_new_members=already_inherited_hoisted,
        )
    )

    after_positions = {sym: idx for idx, sym in enumerate(after_mro)}
    classes = verdicts.bodies.classes_by_symbol
    sources_by_file_path = snapshot.sources_by_file_path

    for before_idx, cls_sym in enumerate(before_mro):
        after_idx = after_positions.get(cls_sym)
        if after_idx is None:
            continue
        before_tail = before_mro[before_idx + 1 :]
        after_tail = after_mro[after_idx + 1 :]
        if before_tail == after_tail:
            continue
        super_info = super_cache.get(cls_sym)
        if super_info is None:
            indexed = classes.get(cls_sym)
            if indexed is None or indexed.file_path not in sources_by_file_path:
                super_info = (frozenset(), False)
            else:
                resolved = ResolvedClassTarget.from_rewrite_target(
                    snapshot,
                    SourceRewriteTarget(
                        file_path=indexed.file_path,
                        qualname=indexed.qualname,
                    ),
                )
                collector = _SuperLookupCollector(resolved.node)
                collector.visit(resolved.node)
                super_info = (frozenset(collector.attrs), collector.dynamic)
            super_cache[cls_sym] = super_info
        attrs, is_dynamic = super_info
        if not attrs and not is_dynamic:
            continue
        before_tail_winners = _mro_member_winners(verdicts, before_tail)
        after_tail_winners = _mro_member_winners(verdicts, after_tail)
        names = () if is_dynamic else tuple(sorted(attrs))
        shifts.extend(
            _compare_winner_maps(
                subject,
                before_tail_winners,
                after_tail_winners,
                require_no_new_members=already_inherited_hoisted,
                names=names,
                via_super_of=cls_sym,
            )
        )

    before_positions = {sym: idx for idx, sym in enumerate(before_mro)}
    for hoisted_anc in hoisted_lineage:
        if hoisted_anc not in before_positions or hoisted_anc not in after_positions:
            continue
        if not verdicts.bodies.declarations_of(hoisted_anc):
            continue
        for other in before_mro:
            if other in classes or other in _INERT_EXTERNAL_BASES:
                continue
            other_after = after_positions.get(other)
            if (
                other_after is not None
                and before_positions[hoisted_anc] < before_positions[other]
                and other_after < after_positions[hoisted_anc]
            ):
                shifts.append(
                    _MroWinnerShift(
                        subject=subject,
                        member="<external-mro>",
                        before_owner=hoisted_anc,
                        after_owner=other,
                    )
                )
    return tuple(shifts)


@dataclass(frozen=True, kw_only=True)
class HoistSharedBaseOperation(RepositorySourceReprovedOperation):
    """Hoist a capability base onto a common ancestor and prune redundant direct
    descendant bases and now-unused imports atomically (edit location = 1)."""

    hoisted_base: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    prepend: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=False)

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        self.source_edits_from_snapshot(snapshot)
        hoisted = ResolvedClassTarget.from_rewrite_target(snapshot, self.hoisted_base)
        return (
            AstTargetAuthorityClaim.from_target(
                hoisted.target,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )

    def _prove_and_plan_descendants(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        target_symbol: str,
        hoisted_symbol: str,
        pruned_targets: tuple[_PrunedDescendantTarget, ...],
        all_descendant_symbols: tuple[str, ...],
    ) -> frozenset[str]:
        """Prove C3 linearization and Paper 1 Theorem 4.17 MRO lookup-winner preservation,
        returning pruned descendant symbols that need `target` relocated into `hoisted`'s slot."""

        verdicts = snapshot.class_overlap_verdicts
        try:
            current_target_bases = verdicts.bases(target_symbol)
            before_target_mro = verdicts.linearized(target_symbol)
            _ = verdicts.linearized(hoisted_symbol)
        except NeedsInput:
            return frozenset()
        kept_target_bases = tuple(
            base
            for base in current_target_bases
            if base != NativeMroBase.OBJECT.value
        )
        new_target_bases = (
            (hoisted_symbol, *kept_target_bases)
            if self.prepend
            else (*kept_target_bases, hoisted_symbol)
        )
        family_index = snapshot.required_class_family_index
        carrying_symbols = frozenset((target_symbol, *all_descendant_symbols))
        hoisted_lineage = frozenset(
            sym
            for sym in (hoisted_symbol, *family_index.ancestor_symbols(hoisted_symbol))
            if sym in verdicts.bodies.classes_by_symbol
        )

        overrides: dict[str, tuple[str, ...]] = {target_symbol: new_target_bases}
        before_mros: dict[str, tuple[str, ...]] = {target_symbol: before_target_mro}
        verifiable_descendants: list[str] = []
        pruned_by_symbol = {item.symbol: item for item in pruned_targets}
        desc_bases_by_symbol: dict[str, tuple[str, ...]] = {}
        ordered_descendants = tuple(
            sorted(
                all_descendant_symbols,
                key=lambda sym: (len(family_index.ancestor_symbols(sym)), sym),
            )
        )
        for desc_symbol in ordered_descendants:
            try:
                before_mros[desc_symbol] = verdicts.linearized(desc_symbol)
                desc_bases = verdicts.bases(desc_symbol)
            except NeedsInput:
                continue
            verifiable_descendants.append(desc_symbol)
            desc_bases_by_symbol[desc_symbol] = desc_bases
            if desc_symbol in pruned_by_symbol:
                overrides[desc_symbol] = tuple(
                    base for base in desc_bases if base != hoisted_symbol
                ) or (NativeMroBase.OBJECT.value,)

        super_cache: dict[str, tuple[frozenset[str], bool]] = {}
        relocated_symbols: set[str] = set()
        for desc_symbol in verifiable_descendants:
            if desc_symbol not in pruned_by_symbol:
                continue
            desc_bases = desc_bases_by_symbol[desc_symbol]
            drop_ok = False
            try:
                after_drop_mro = verdicts.linearized_with(desc_symbol, overrides)
            except (NeedsInput, ValueError):
                after_drop_mro = ()
            else:
                drop_ok = not _hoist_mro_shifts_for_class(
                    snapshot,
                    verdicts,
                    subject=desc_symbol,
                    before_mro=before_mros[desc_symbol],
                    after_mro=after_drop_mro,
                    hoisted_symbol=hoisted_symbol,
                    hoisted_lineage=hoisted_lineage,
                    super_cache=super_cache,
                )
            if drop_ok:
                continue
            relocated_bases = _relocate_carrying_bases(
                desc_bases,
                hoisted_flags=tuple(base == hoisted_symbol for base in desc_bases),
                carrying_flags=tuple(base in carrying_symbols for base in desc_bases),
            ) or (NativeMroBase.OBJECT.value,)
            if relocated_bases == overrides[desc_symbol]:
                continue
            candidate_overrides = {**overrides, desc_symbol: relocated_bases}
            try:
                after_reloc_mro = verdicts.linearized_with(desc_symbol, candidate_overrides)
            except (NeedsInput, ValueError):
                continue
            if not _hoist_mro_shifts_for_class(
                snapshot,
                verdicts,
                subject=desc_symbol,
                before_mro=before_mros[desc_symbol],
                after_mro=after_reloc_mro,
                hoisted_symbol=hoisted_symbol,
                hoisted_lineage=hoisted_lineage,
                super_cache=super_cache,
            ):
                overrides[desc_symbol] = relocated_bases
                relocated_symbols.add(desc_symbol)

        all_shifts: list[_MroWinnerShift] = []
        for check_symbol in (target_symbol, *verifiable_descendants):
            try:
                after_mro = verdicts.linearized_with(check_symbol, overrides)
            except (NeedsInput, ValueError) as exc:
                hint = (
                    " (try prepend=True if the hoisted base shares an ancestor with the target)"
                    if not self.prepend
                    else ""
                )
                raise NeedsInput(
                    f"Hoisting {hoisted_symbol!r} onto {target_symbol!r} breaks C3/class "
                    f"creation for {check_symbol!r}: {exc}{hint}",
                    NeededInput.PROOF,
                ) from exc
            all_shifts.extend(
                _hoist_mro_shifts_for_class(
                    snapshot,
                    verdicts,
                    subject=check_symbol,
                    before_mro=before_mros[check_symbol],
                    after_mro=after_mro,
                    hoisted_symbol=hoisted_symbol,
                    hoisted_lineage=hoisted_lineage,
                    super_cache=super_cache,
                )
            )
        if all_shifts:
            first = all_shifts[0]
            if first.after_owner == target_symbol and first.before_owner == hoisted_symbol:
                target_short = target_symbol.rpartition(".")[2]
                action_hint = (
                    f" Hoist in the opposite direction or remove the shadowed default on "
                    f"{target_short!r} first."
                )
            elif not self.prepend:
                action_hint = " Try prepend=True or resolve the conflicting override explicitly."
            else:
                action_hint = " Resolve the conflicting override explicitly first."
            raise NeedsInput(
                f"Hoisting {hoisted_symbol!r} onto {target_symbol!r} changes "
                f"{len(all_shifts)} MRO lookup(s) (first: {first.describe()}; "
                f"Paper 1 Theorem 4.17).{action_hint}",
                NeededInput.PROOF,
            )
        return frozenset(relocated_symbols)

    def _relocate_hoisted_above_target_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        module: ast.Module,
        target_idx: int,
        hoisted_idx: int,
        target_class: ResolvedClassTarget,
        hoisted_class: ResolvedClassTarget,
        target_header: ClassHeaderSpanSourceAuthority,
        new_target_header: tuple[str, ...],
    ) -> tuple[NominalSourceEdit, ...] | None:
        """Relocate `hoisted_class` (and any pure intervening dependencies) immediately
        above `target_class` when dependency-safe and registration-order-safe."""

        decl_index = SourceTopLevelDeclarationIndex(
            source_path=target_class.file_path,
            module=module,
        )
        between_stmts = tuple(module.body[target_idx:hoisted_idx])
        between_ids = frozenset(id(stmt) for stmt in between_stmts)
        stmt_index_by_id = {id(stmt): idx for idx, stmt in enumerate(module.body)}
        bound_between_by_name: dict[str, tuple[ast.stmt, ...]] = {
            name: stmts
            for name, stmts in decl_index.binding_statements_by_name.items()
            if any(id(stmt) in between_ids for stmt in stmts)
        }
        hoisted_deps = (
            DeclarationDependencyProjection.from_declarations((hoisted_class.node,)).names
            - {hoisted_class.name}
        )
        pending_names = sorted(hoisted_deps & bound_between_by_name.keys())
        moved_names: list[str] = [hoisted_class.name]
        seen_names: set[str] = {hoisted_class.name}
        while pending_names:
            dep_name = pending_names.pop()
            if dep_name in seen_names:
                continue
            if dep_name == target_class.name:
                return None
            dep_decl = decl_index.declaration_if_unambiguous(dep_name)
            if dep_decl is None:
                return None
            dep_stmts = bound_between_by_name.get(dep_name, ())
            if not dep_stmts or any(
                stmt_index_by_id.get(id(stmt), -1) < target_idx
                or stmt_index_by_id.get(id(stmt), -1) >= hoisted_idx
                for stmt in dep_stmts
            ):
                return None
            seen_names.add(dep_name)
            moved_names.append(dep_name)
            dep_deps = (
                DeclarationDependencyProjection.from_declarations(dep_stmts).names
                - {dep_name}
            )
            for next_dep in sorted(dep_deps & bound_between_by_name.keys()):
                if next_dep not in seen_names:
                    pending_names.append(next_dep)

        moved_decls = tuple(
            sorted(
                (decl_index.required_declaration(name) for name in moved_names),
                key=lambda decl: decl.source_spans[0].start_line,
            )
        )
        moved_stmt_ids = frozenset(
            id(stmt) for decl in moved_decls for stmt in decl.statements
        )
        verdicts = snapshot.class_overlap_verdicts
        compact_index = verdicts.class_index
        compact_classes = compact_index.classes_by_symbol
        module_name = hoisted_class.required_symbol(snapshot).rpartition(".")[0]

        def _registration_ancestors(symbol: str) -> frozenset[str]:
            if symbol not in compact_classes:
                return frozenset()
            ancs = (symbol, *compact_index.ancestor_symbols(symbol))
            return frozenset(
                anc
                for anc in ancs
                if anc in compact_classes
                and (
                    compact_classes[anc].is_registration_authority
                    or (
                        anc in verdicts.bodies.classes_by_symbol
                        and "__init_subclass__" in verdicts.bodies.declarations_of(anc)
                    )
                )
            )

        moved_reg_ancestors: set[str] = set()
        for name in moved_names:
            moved_reg_ancestors.update(_registration_ancestors(f"{module_name}.{name}"))
        if moved_reg_ancestors:
            skipped_reg_ancestors: set[str] = set()
            for name, stmts in bound_between_by_name.items():
                if any(id(stmt) in moved_stmt_ids for stmt in stmts):
                    continue
                skipped_reg_ancestors.update(_registration_ancestors(f"{module_name}.{name}"))
            if moved_reg_ancestors & skipped_reg_ancestors:
                return None

        target_decl = decl_index.required_declaration(target_class.name)
        target_block = MovedTopLevelDeclarationSource.from_declaration(
            target_decl,
            snapshot.sources_by_file_path,
        )
        source = snapshot.sources_by_file_path[target_class.file_path]
        deletions: list[NominalSourceEdit] = []
        moved_sources: list[str] = []
        rationale = self.rationale_text(
            f"Hoist shared base {hoisted_class.name!r} onto {target_class.name!r} "
            f"and place {hoisted_class.name!r} above {target_class.name!r}."
        )
        for decl in moved_decls:
            moved_block = MovedTopLevelDeclarationSource.from_declaration(
                decl,
                snapshot.sources_by_file_path,
            )
            block_start_offset = target_header.geometry.line_anchor_offset(
                moved_block.source_start_line
            )
            _, block_end_offset = target_header.geometry.node_span_offsets(
                moved_block.declaration.source_spans[-1]
            )
            moved_sources.append(source[block_start_offset:block_end_offset].rstrip("\n"))
            deletions.extend(moved_block.deletion_replacements(rationale=rationale))

        combined_source = "\n\n\n".join(moved_sources)
        inserted_lines = (
            *(f"{line}\n" for line in combined_source.splitlines()),
            "\n",
            "\n",
        )
        header_edits = target_header.source_edits(
            new_target_header,
            file_path=target_class.file_path,
            rationale=self.rationale_text(
                f"Hoist shared base {hoisted_class.name!r} onto {target_class.name!r}."
            ),
        )
        return (
            *deletions,
            SourceInsertion(
                file_path=target_class.file_path,
                insertion_line=target_block.source_start_line,
                inserted_lines=inserted_lines,
                leading_boundary=SourceInsertionBoundary.TWO_BLANK_LINES,
                rationale=rationale,
            ),
            *header_edits,
        )

    def _same_file_relocation_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        target_class: ResolvedClassTarget,
        hoisted_class: ResolvedClassTarget,
        target_header: ClassHeaderSpanSourceAuthority,
        new_target_header: tuple[str, ...],
    ) -> tuple[NominalSourceEdit, ...]:
        """Relocate `target_class` below `hoisted_class` or `hoisted_class` above
        `target_class` in the same module when dependency-safe."""

        module = snapshot.module_nodes_by_file_path[target_class.file_path]
        target_idx = next(
            (i for i, stmt in enumerate(module.body) if stmt is target_class.node),
            None,
        )
        hoisted_idx = next(
            (i for i, stmt in enumerate(module.body) if stmt is hoisted_class.node),
            None,
        )
        if target_idx is None or hoisted_idx is None:
            raise ValueError(
                f"Cannot hoist {hoisted_class.qualname!r} (line {hoisted_class.node.lineno}) "
                f"onto {target_class.qualname!r} (line {target_class.node.lineno}) in the same "
                f"module because {hoisted_class.name!r} is declared below {target_class.name!r}"
            )
        between_stmts = tuple(module.body[target_idx + 1 : hoisted_idx + 1])
        between_deps = DeclarationDependencyProjection.from_declarations(between_stmts).names
        if target_class.name in between_deps:
            upward_edits = self._relocate_hoisted_above_target_edits(
                snapshot,
                module=module,
                target_idx=target_idx,
                hoisted_idx=hoisted_idx,
                target_class=target_class,
                hoisted_class=hoisted_class,
                target_header=target_header,
                new_target_header=new_target_header,
            )
            if upward_edits is not None:
                return upward_edits
            raise NeedsInput(
                f"Cannot reorder {target_class.qualname!r} (line {target_class.node.lineno}) "
                f"below {hoisted_class.qualname!r} (line {hoisted_class.node.lineno}) because "
                f"declarations between them reference {target_class.name!r}, and cannot move "
                f"{hoisted_class.qualname!r} above {target_class.qualname!r} due to intervening "
                f"dependencies or registration order",
                NeededInput.SOURCE_CHANGE,
            )
        declaration = SourceTopLevelDeclarationIndex(
            source_path=target_class.file_path,
            module=module,
        ).required_declaration(target_class.name)
        moved_block = MovedTopLevelDeclarationSource.from_declaration(
            declaration,
            snapshot.sources_by_file_path,
        )
        source = snapshot.sources_by_file_path[target_class.file_path]
        block_start_offset = target_header.geometry.line_anchor_offset(
            moved_block.source_start_line
        )
        _, block_end_offset = target_header.geometry.node_span_offsets(
            moved_block.declaration.source_spans[-1]
        )
        header_rep = target_header.header_replacement(new_target_header)
        updated_block_source = (
            source[block_start_offset : header_rep.start_offset]
            + header_rep.replacement_source
            + source[header_rep.end_offset : block_end_offset]
        )
        relocated_lines = (
            "\n",
            "\n",
            *(f"{line}\n" for line in updated_block_source.splitlines()),
        )
        insertion_line = (hoisted_class.node.end_lineno or hoisted_class.node.lineno) + 1
        rationale = self.rationale_text(
            f"Hoist shared base {hoisted_class.name!r} onto {target_class.name!r} "
            f"and place {target_class.name!r} below {hoisted_class.name!r}."
        )
        return (
            *moved_block.deletion_replacements(rationale=rationale),
            SourceInsertion(
                file_path=target_class.file_path,
                insertion_line=insertion_line,
                inserted_lines=relocated_lines,
                leading_boundary=SourceInsertionBoundary.TWO_BLANK_LINES,
                rationale=rationale,
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        hoisted_class = ResolvedClassTarget.from_rewrite_target(
            snapshot,
            self.hoisted_base,
        )
        target_symbol = target_class.required_symbol(snapshot)
        hoisted_symbol = hoisted_class.required_symbol(snapshot)
        if target_symbol == hoisted_symbol:
            raise ValueError("Hoisting a base onto itself is invalid")
        if "." in hoisted_class.qualname:
            raise ValueError("Hoisted base class must be a top-level declaration")
        if hoisted_symbol in BASES_READ_AT_CREATION:
            raise ValueError(
                f"Cannot hoist creation-time direct base {hoisted_symbol!r} onto {target_symbol!r}"
            )
        family_index = snapshot.required_class_family_index
        if hoisted_symbol in family_index.ancestor_symbols(target_symbol):
            raise ValueError(
                f"{target_symbol!r} already inherits {hoisted_symbol!r}"
            )
        if hoisted_symbol in family_index.descendant_symbols(target_symbol):
            raise ValueError(
                f"Hoisting {hoisted_symbol!r} onto {target_symbol!r} would create an inheritance cycle"
            )
        needs_same_file_reorder = (
            target_class.file_path == hoisted_class.file_path
            and hoisted_class.node.lineno > target_class.node.lineno
        )
        target_header = ClassHeaderSpanSourceAuthority(
            target_class.node,
            snapshot.sources_by_file_path[target_class.file_path],
        )
        if not target_header.can_rewrite:
            raise ValueError(
                f"Class header for {target_class.qualname!r} is not reconstructible"
            )
        import_source = ClassAuthorityReferenceProof.from_context(
            snapshot,
            hoisted_class,
            target_class.file_path,
        ).required_import_source(snapshot)
        if import_source is not None and snapshot.module_import_graph.import_would_create_cycle(
            importing_file_path=target_class.file_path,
            imported_file_path=hoisted_class.file_path,
        ):
            raise ValueError(
                f"Hoisting {hoisted_symbol!r} onto {target_symbol!r} would create a runtime "
                f"import cycle between {target_class.file_path!r} and {hoisted_class.file_path!r}; "
                f"move {hoisted_class.name!r} below {target_class.name!r} first"
            )

        all_descendants = tuple(sorted(family_index.descendant_symbols(target_symbol)))
        descendant_target_ids = ClassFamilyTargetSelector.target_ids_for_symbols(
            snapshot.source_index,
            family_index,
            all_descendants,
        )
        pruned_targets: list[_PrunedDescendantTarget] = []
        for desc_target_id in descendant_target_ids:
            desc_target = snapshot.source_index.target_by_id[desc_target_id]
            desc_class = ResolvedClassTarget.from_rewrite_target(
                snapshot,
                SourceRewriteTarget(
                    file_path=desc_target.file_path,
                    qualname=desc_target.qualname,
                ),
            )
            desc_node = desc_class.node
            desc_symbol = snapshot.source_index.symbol_for_target(desc_target)
            resolver = snapshot.class_reference_resolver_for_source_path(
                desc_target.file_path
            )
            base_symbols = tuple(
                resolver.symbol_for_reference(base) or "" for base in desc_node.bases
            )
            matching_bases = tuple(
                base
                for base, base_symbol in zip(desc_node.bases, base_symbols, strict=True)
                if base_symbol == hoisted_symbol
            )
            if not matching_bases:
                continue
            desc_header = ClassHeaderSpanSourceAuthority(
                desc_node,
                snapshot.sources_by_file_path[desc_target.file_path],
            )
            if not desc_header.can_rewrite:
                raise ValueError(
                    f"Descendant class header for {desc_target.qualname!r} is not reconstructible"
                )
            pruned_targets.append(
                _PrunedDescendantTarget(
                    symbol=desc_symbol,
                    file_path=desc_target.file_path,
                    qualname=desc_target.qualname,
                    node=desc_node,
                    header=desc_header,
                    base_symbols=base_symbols,
                    matching_bases=matching_bases,
                )
            )

        relocated_symbols = self._prove_and_plan_descendants(
            snapshot,
            target_symbol=target_symbol,
            hoisted_symbol=hoisted_symbol,
            pruned_targets=tuple(pruned_targets),
            all_descendant_symbols=all_descendants,
        )

        carrying_symbols = frozenset((target_symbol, *all_descendants))
        pruned_header_edits: list[NominalSourceEdit] = []
        removed_base_node_ids_by_file: dict[str, set[int]] = {}
        removed_root_names_by_file: dict[str, set[str]] = {}
        for pruned in pruned_targets:
            for base in pruned.matching_bases:
                removed_base_node_ids_by_file.setdefault(pruned.file_path, set()).add(
                    id(base)
                )
                removed_root_names_by_file.setdefault(pruned.file_path, set()).update(
                    ROOT_NAME_PROJECTION.root_names(base)
                )
            if pruned.symbol in relocated_symbols:
                kept_base_items = pruned.relocated_base_items(
                    hoisted_symbol=hoisted_symbol,
                    carrying_symbols=carrying_symbols,
                )
                desc_rationale = self.rationale_text(
                    f"Relocate {target_class.name!r} into {hoisted_class.name!r}'s base slot "
                    f"to preserve MRO precedence after hoisting {hoisted_class.name!r} onto "
                    f"{target_class.name!r}."
                )
            else:
                kept_base_items = pruned.dropped_base_items(hoisted_symbol)
                desc_rationale = self.rationale_text(
                    f"Remove redundant direct base {hoisted_class.name!r} now inherited "
                    f"through {target_class.name!r}."
                )
            pruned_header_edits.extend(
                pruned.header.source_edits(
                    pruned.header.with_base_items(kept_base_items),
                    file_path=pruned.file_path,
                    rationale=desc_rationale,
                )
            )

        target_import_edits = (
            ()
            if import_source is None
            else self.required_import_mutations(
                target_class.file_path,
                import_source=import_source,
                default_rationale=f"Import hoisted base {hoisted_class.name!r}.",
            )
        )
        new_target_base_items = (
            (hoisted_class.name, *target_header.base_items)
            if self.prepend
            else (*target_header.base_items, hoisted_class.name)
        )
        verdicts = snapshot.class_overlap_verdicts
        class_index = verdicts.class_index
        hoisted_lineage_symbols = (
            hoisted_symbol,
            *family_index.ancestor_symbols(hoisted_symbol),
        )
        target_lineage_symbols = (
            target_symbol,
            *family_index.ancestor_symbols(target_symbol),
        )

        declared_family_name = DeclaredFamily.__name__

        def _lineage_uses_declared_family(symbols: tuple[str, ...]) -> bool:
            for sym in symbols:
                if sym.rpartition(".")[2] == declared_family_name:
                    return True
                cls_info = class_index.class_for(sym)
                if cls_info is not None and any(
                    base.rpartition(".")[2] == declared_family_name
                    for base in cls_info.declared_base_names
                ):
                    return True
            return False

        def _lineage_auto_registers(symbols: tuple[str, ...]) -> bool:
            for sym in symbols:
                cls_info = class_index.class_for(sym)
                if cls_info is not None and (
                    cls_info.declares_autoregister_meta
                    or cls_info.is_registration_authority
                ):
                    return True
            return False

        target_keyword_items = target_header.keyword_items
        hoisted_is_declared_family = _lineage_uses_declared_family(
            hoisted_lineage_symbols
        )
        target_is_declared_family = _lineage_uses_declared_family(
            target_lineage_symbols
        )
        target_indexed = class_index.class_for(target_symbol)
        target_is_intermediate = bool(all_descendants) or (
            target_indexed is not None and target_indexed.is_abstract
        )
        if target_is_intermediate:
            if hoisted_is_declared_family and not target_is_declared_family:
                has_declared_name_kw = any(
                    kw.arg == "declared_name" for kw in target_class.node.keywords
                )
                if not has_declared_name_kw:
                    target_keyword_items = (*target_keyword_items, "declared_name=None")
            elif not hoisted_is_declared_family:
                hoisted_registers = _lineage_auto_registers(hoisted_lineage_symbols)
                target_registers = _lineage_auto_registers(target_lineage_symbols)
                if hoisted_registers and not target_registers:
                    raise NeedsInput(
                        f"Hoisting registering base {hoisted_symbol!r} onto intermediate "
                        f"{target_symbol!r} would register {target_class.name!r} as a concrete "
                        "registry member at import time",
                        NeededInput.SOURCE_CHANGE,
                    )

        if target_keyword_items != target_header.keyword_items:
            new_target_header = target_header.with_items(
                new_target_base_items,
                target_keyword_items,
            )
        else:
            new_target_header = (
                target_header.with_prepended_base(hoisted_class.name)
                if self.prepend
                else target_header.with_added_base(hoisted_class.name)
            )
        target_header_edits = (
            self._same_file_relocation_edits(
                snapshot,
                target_class=target_class,
                hoisted_class=hoisted_class,
                target_header=target_header,
                new_target_header=new_target_header,
            )
            if needs_same_file_reorder
            else target_header.source_edits(
                new_target_header,
                file_path=target_class.file_path,
                rationale=self.rationale_text(
                    f"Hoist shared base {hoisted_class.name!r} onto {target_class.name!r}."
                ),
            )
        )

        import_cleanup_edits: list[NominalSourceEdit] = []
        for desc_path in sorted(removed_root_names_by_file):
            if desc_path in (target_class.file_path, hoisted_class.file_path):
                continue
            desc_module = snapshot.module_nodes_by_file_path[desc_path]
            desc_table = ModuleSymbolTable(
                file_path=desc_path,
                source=snapshot.sources_by_file_path[desc_path],
                module=desc_module,
            )
            candidate_names = frozenset(removed_root_names_by_file[desc_path])
            collector = _RemainingNameReferenceCollector(
                target_names=candidate_names,
                excluded_node_ids=frozenset(removed_base_node_ids_by_file[desc_path]),
            )
            collector.visit(desc_module)
            public_export = ModulePublicExportSourceAuthority.from_module(desc_module)
            for bound_name in sorted(candidate_names):
                if (
                    bound_name in collector.remaining
                    or bound_name in desc_table.explicit_reexport_bound_names
                ):
                    continue
                if public_export is not None and bool(
                    public_export.name_references(bound_name)
                ):
                    continue
                bindings = desc_table.import_bindings_by_name.get(bound_name, ())
                if not bindings:
                    continue
                for scope in dict.fromkeys(binding.request.scope for binding in bindings):
                    import_cleanup_edits.append(
                        ModuleImportMutation.remove_bound_names(
                            file_path=desc_path,
                            names=(bound_name,),
                            scope=scope,
                            rationale=self.rationale_text(
                                f"Remove unused import {bound_name!r} after hoisting "
                                f"{hoisted_class.name!r} onto {target_class.name!r}."
                            ),
                        )
                    )

        return (
            *target_import_edits,
            *target_header_edits,
            *pruned_header_edits,
            *import_cleanup_edits,
        )


class PartialSiblingCapabilityFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PartialSiblingCapabilityConcept,
):
    """Synthesize a supply-preserving `HoistSharedBaseOperation` making a dedicated
    sibling capability mixin inherit its shared base (`class Mixin(Base): ...`) and
    pruning redundant `Base` from every leaf header that repeats `(Base, Mixin)`."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "hoisting a shared base onto a partial sibling capability mixin requires source context",
                (NeededInput.PROOF,),
            )
        evidence_items = finding.evidence
        if len(evidence_items) < 2:
            return self.rejected_evaluation(
                "partial sibling capability synthesis requires base and mixin evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev = evidence_items[0]
        mixin_ev = evidence_items[1]
        base_sym = index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol)
        mixin_sym = index.symbol_for(
            file_path=mixin_ev.file_path, qualname=mixin_ev.symbol
        )
        if base_sym is None or mixin_sym is None:
            return self.rejected_evaluation(
                f"`{base_ev.symbol}` or `{mixin_ev.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        base_cls = index.classes_by_symbol[base_sym]
        mixin_cls = index.classes_by_symbol[mixin_sym]
        family_index = snapshot.required_class_family_index
        base_descendants = frozenset(family_index.descendant_symbols(base_sym))
        mixin_descendants = frozenset(family_index.descendant_symbols(mixin_sym))
        outside_leaves = tuple(
            sorted(
                desc
                for desc in mixin_descendants
                if desc not in base_descendants
                and desc in index.classes_by_symbol
                and not index.classes_by_symbol[desc].is_abstract
                and not family_index.descendant_symbols(desc)
            )
        )
        if outside_leaves:
            return self.rejected_evaluation(
                f"`{mixin_cls.qualname}` also serves concrete leaves outside `{base_cls.qualname}` "
                f"({', '.join(outside_leaves[:3])}); crossing MI cannot fold into "
                f"`{mixin_cls.qualname}({base_cls.simple_name})`",
                (NeededInput.PROOF,),
            )
        operation = HoistSharedBaseOperation(
            target=SourceRewriteTarget(
                file_path=mixin_cls.file_path,
                qualname=mixin_cls.qualname,
            ),
            hoisted_base=SourceRewriteTarget(
                file_path=base_cls.file_path,
                qualname=base_cls.qualname,
            ),
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Make `{mixin_cls.qualname}` inherit `{base_cls.qualname}` and prune redundant "
                    f"`{base_cls.simple_name}` from leaf headers so edit locations drop to 1 "
                    "without adding the mixin to omitted siblings."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class _EllipsisConstantProbe(ShallowAstNodeProbe):
    """Whether an expression is the literal ellipsis `...`."""

    is_ellipsis: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_ellipsis = node.value is Ellipsis


class _MemberlessStatementProbe(ShallowAstNodeProbe):
    """Whether a class-body statement is `pass` or a bare `...` expression."""

    is_empty: bool = False

    def visit_Pass(self, node: ast.Pass) -> None:
        self.is_empty = True

    def visit_Expr(self, node: ast.Expr) -> None:
        probe = _EllipsisConstantProbe()
        probe.visit(node.value)
        self.is_empty = probe.is_ellipsis


def _is_memberless_class_node(class_node: ast.ClassDef) -> bool:
    start_idx = 1 if ast.get_docstring(class_node) is not None else 0
    for stmt in class_node.body[start_idx:]:
        probe = _MemberlessStatementProbe()
        probe.visit(stmt)
        if not probe.is_empty:
            return False
    return True


def _matched_base_expr_for_symbol(
    class_node: ast.ClassDef,
    resolver: ModuleClassReferenceResolver,
    target_symbol: str,
) -> ast.expr | None:
    for base_expr in class_node.bases:
        if resolver.symbol_for_reference(base_expr) == target_symbol:
            return base_expr
    return None


@dataclass(frozen=True, kw_only=True)
class DeleteUnusedBaseOperation(RepositorySourceReprovedOperation):
    """Delete an empty capability marker class that nothing queries, remove it from
    every subclass base list, and prune now-unused imports atomically."""

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        return (
            AstTargetAuthorityClaim.from_target(
                target_class.target,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        target_node = target_class.node
        target_symbol = target_class.required_symbol(snapshot)
        if "." in target_class.qualname:
            raise NeedsInput(
                f"delete_unused_base requires a module-level class; got {target_class.qualname!r}",
                NeededInput.PROOF,
            )
        if target_node.decorator_list or target_node.keywords:
            raise NeedsInput(
                f"`{target_class.qualname}` declares decorators or class keywords and is not a plain marker base",
                NeededInput.PROOF,
            )
        if not _is_memberless_class_node(target_node):
            raise NeedsInput(
                f"`{target_class.qualname}` declares members and is not an empty marker base",
                NeededInput.PROOF,
            )
        overlap_index = snapshot.overlap_class_index
        target_indexed = overlap_index.classes_by_symbol.get(target_symbol)
        if target_indexed is None:
            raise NeedsInput(
                f"`{target_class.qualname}` is absent from the class index",
                NeededInput.PROOF,
            )
        neutral_declared = frozenset(("object", "ABC", "abc.ABC"))
        non_neutral_bases = tuple(
            base
            for base in target_indexed.resolved_base_symbols
            if base not in _INERT_EXTERNAL_BASES
        )
        non_neutral_external = tuple(
            base
            for base in target_indexed.declared_base_names
            if base not in neutral_declared
        )
        if non_neutral_bases:
            raise NeedsInput(
                f"`{target_class.qualname}` inherits non-neutral base(s) "
                f"{', '.join(non_neutral_bases)}; use collapse_intermediate_class_authority",
                NeededInput.SOURCE_CHANGE,
            )
        if non_neutral_external:
            raise NeedsInput(
                f"`{target_class.qualname}` inherits external base(s) "
                f"{', '.join(non_neutral_external)} and is not an empty marker base",
                NeededInput.PROOF,
            )
        abc_base_names = ("ABC", "abc.ABC")
        inherits_abc = any(
            base in abc_base_names for base in target_indexed.declared_base_names
        )

        subclass_edits: list[NominalSourceEdit] = []
        excluded_ids_by_file: dict[str, set[int]] = {
            target_class.file_path: {id(target_node)}
        }
        verdicts = snapshot.class_overlap_verdicts
        for candidate_symbol in sorted(overlap_index.classes_by_symbol):
            if candidate_symbol == target_symbol:
                continue
            candidate_cls = overlap_index.classes_by_symbol[candidate_symbol]
            if target_symbol not in candidate_cls.resolved_base_symbols:
                continue
            if candidate_cls.file_path not in snapshot.sources_by_file_path:
                raise NeedsInput(
                    f"subclass `{candidate_cls.qualname}` lives outside the indexed source snapshot",
                    NeededInput.PROOF,
                )
            sub_target = ResolvedClassTarget.from_rewrite_target(
                snapshot,
                SourceRewriteTarget(
                    file_path=candidate_cls.file_path,
                    qualname=candidate_cls.qualname,
                ),
            )
            resolver = snapshot.class_reference_resolver_for_source_path(
                candidate_cls.file_path
            )
            matched_base = _matched_base_expr_for_symbol(
                sub_target.node, resolver, target_symbol
            )
            if matched_base is None:
                raise NeedsInput(
                    f"could not locate `{target_class.name}` in `{candidate_cls.qualname}` base list",
                    NeededInput.PROOF,
                )
            if inherits_abc and candidate_cls.abstract_method_names:
                other_declared_abc = any(
                    base in abc_base_names
                    for base in candidate_cls.declared_base_names
                )
                other_bases = tuple(
                    base
                    for base in candidate_cls.resolved_base_symbols
                    if base != target_symbol
                )
                other_supplies_abc = other_declared_abc or any(
                    any(
                        anc_base in abc_base_names
                        for anc_base in overlap_index.classes_by_symbol[anc].declared_base_names
                    )
                    for base in other_bases
                    if base in overlap_index.classes_by_symbol
                    for anc in verdicts.linearized(base)
                    if anc in overlap_index.classes_by_symbol
                )
                if not other_supplies_abc:
                    raise NeedsInput(
                        f"subclass `{candidate_cls.qualname}` declares abstract methods that "
                        f"depend on `{target_class.name}` inheriting `ABC`",
                        NeededInput.SOURCE_CHANGE,
                    )
            header = ClassHeaderSpanSourceAuthority(
                node=sub_target.node,
                source=snapshot.sources_by_file_path[candidate_cls.file_path],
            )
            base_spelling = ast.unparse(matched_base)
            replacement_lines = header.without_base(base_spelling)
            if replacement_lines == header.current_header_lines:
                raise NeedsInput(
                    f"could not remove base `{base_spelling}` from `{candidate_cls.qualname}`",
                    NeededInput.PROOF,
                )
            subclass_edits.extend(
                header.source_edits(
                    replacement_lines,
                    file_path=candidate_cls.file_path,
                    rationale=self.rationale_text(
                        f"Drop unread marker base {target_class.name!r} from {candidate_cls.qualname!r}."
                    ),
                )
            )
            excluded_ids_by_file.setdefault(candidate_cls.file_path, set()).add(
                id(matched_base)
            )

        target_module_name = snapshot.module_import_graph.module_name_for_file_path(
            target_class.file_path
        )
        import_cleanup_edits: list[NominalSourceEdit] = []
        for file_path in sorted(snapshot.sources_by_file_path):
            module = snapshot.module_nodes_by_file_path[file_path]
            table = ModuleSymbolTable(
                file_path=file_path,
                source=snapshot.sources_by_file_path[file_path],
                module=module,
            )
            excluded_ids = frozenset(excluded_ids_by_file.get(file_path, ()))
            if file_path == target_class.file_path:
                bound_names = frozenset((target_class.name,))
                check_attr = ""
            else:
                imported_names: set[str] = set()
                check_attr = ""
                for binding in table.import_bindings:
                    identity = binding.identity(snapshot.module_import_graph, file_path)
                    if identity is None:
                        continue
                    if target_module_name is not None and identity.module_name != target_module_name:
                        continue
                    if identity.imported_name == target_class.name:
                        imported_names.add(binding.name)
                    elif target_module_name is not None:
                        attr_ref = identity.attribute_reference_for_symbol(
                            target_module_name, target_class.name
                        )
                        if attr_ref:
                            check_attr = attr_ref
                bound_names = frozenset(imported_names)
                if not bound_names and not check_attr:
                    continue
            collector = _RemainingNameReferenceCollector(
                target_names=bound_names,
                excluded_node_ids=excluded_ids,
                target_attribute=check_attr,
            )
            collector.visit(module)
            if collector.remaining or collector.remaining_attribute_refs:
                raise NeedsInput(
                    f"`{target_class.qualname}` is still referenced outside subclass base lists in {file_path!r}",
                    NeededInput.PROOF,
                )
            public_export = ModulePublicExportSourceAuthority.from_module(module)
            for bound_name in sorted(bound_names):
                if public_export is not None and bool(
                    public_export.name_references(bound_name)
                ):
                    raise NeedsInput(
                        f"`{target_class.qualname}` is listed in `__all__` in {file_path!r}",
                        NeededInput.SOURCE_CHANGE,
                    )
                if file_path == target_class.file_path:
                    continue
                if bound_name in table.explicit_reexport_bound_names:
                    raise NeedsInput(
                        f"`{target_class.qualname}` is explicitly re-exported in {file_path!r}",
                        NeededInput.SOURCE_CHANGE,
                    )
                bindings = table.import_bindings_by_name.get(bound_name, ())
                for scope in dict.fromkeys(binding.request.scope for binding in bindings):
                    import_cleanup_edits.append(
                        ModuleImportMutation.remove_bound_names(
                            file_path=file_path,
                            names=(bound_name,),
                            scope=scope,
                            rationale=self.rationale_text(
                                f"Remove unused import {bound_name!r} after deleting "
                                f"unread marker {target_class.name!r}."
                            ),
                        )
                    )

        target_module = snapshot.module_nodes_by_file_path[target_class.file_path]
        target_table = ModuleSymbolTable(
            file_path=target_class.file_path,
            source=snapshot.sources_by_file_path[target_class.file_path],
            module=target_module,
        )
        base_dep_names = DeclarationDependencyProjection.from_declarations(
            (target_node,)
        ).names
        if base_dep_names:
            target_collector = _RemainingNameReferenceCollector(
                target_names=frozenset(base_dep_names),
                excluded_node_ids=frozenset((id(target_node),)),
            )
            target_collector.visit(target_module)
            target_public = ModulePublicExportSourceAuthority.from_module(target_module)
            for dep_name in sorted(base_dep_names):
                if (
                    dep_name in target_collector.remaining
                    or dep_name in target_table.explicit_reexport_bound_names
                    or (
                        target_public is not None
                        and bool(target_public.name_references(dep_name))
                    )
                ):
                    continue
                bindings = target_table.import_bindings_by_name.get(dep_name, ())
                for scope in dict.fromkeys(binding.request.scope for binding in bindings):
                    import_cleanup_edits.append(
                        ModuleImportMutation.remove_bound_names(
                            file_path=target_class.file_path,
                            names=(dep_name,),
                            scope=scope,
                            rationale=self.rationale_text(
                                f"Remove import {dep_name!r} used only by deleted marker {target_class.name!r}."
                            ),
                        )
                    )

        delete_edits = DeleteTargetOperation(
            target=self.target,
            rationale=self.rationale_text(
                f"Delete unread capability marker {target_class.name!r}."
            ),
        ).source_edits(snapshot)
        return (
            *subclass_edits,
            *import_cleanup_edits,
            *delete_edits,
        )


class UnreadCapabilityMarkerFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    UnreadCapabilityMarkerConcept,
):
    """Delete empty unread capability marker classes (dropping them from subclass base
    lists and pruning dead imports, or collapsing through a non-neutral sole parent)."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "deleting an unread capability marker requires source context and marker evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        family_index = snapshot.required_class_family_index
        index = snapshot.overlap_class_index
        operations: list[RepositorySourceReprovedOperation] = []
        for location in finding.evidence:
            marker_sym = index.symbol_for(
                file_path=location.file_path, qualname=location.symbol
            )
            if marker_sym is None or marker_sym not in family_index.classes_by_symbol:
                return self.rejected_evaluation(
                    f"`{location.symbol}` left the source",
                    (NeededInput.PROOF,),
                )
            marker_cls = family_index.classes_by_symbol[marker_sym]
            non_neutral = tuple(
                base
                for base in marker_cls.resolved_base_symbols
                if base not in _INERT_EXTERNAL_BASES
            )
            target = SourceRewriteTarget(
                file_path=marker_cls.file_path,
                qualname=marker_cls.qualname,
            )
            if not non_neutral:
                operations.append(
                    DeleteUnusedBaseOperation(
                        target=target,
                        rationale=(
                            f"Delete unread capability marker `{marker_cls.qualname}` "
                            "and drop it from subclass base lists."
                        ),
                    )
                )
            elif len(non_neutral) == 1 and non_neutral[0] in family_index.classes_by_symbol:
                parent_cls = family_index.classes_by_symbol[non_neutral[0]]
                operations.append(
                    CollapseIntermediateClassAuthorityOperation(
                        target=target,
                        replacement_base=SourceRewriteTarget(
                            file_path=parent_cls.file_path,
                            qualname=parent_cls.qualname,
                        ),
                        rationale=(
                            f"Collapse unread intermediate marker `{marker_cls.qualname}` "
                            f"into `{parent_cls.qualname}`."
                        ),
                    )
                )
            else:
                return self.rejected_evaluation(
                    f"`{marker_cls.qualname}` inherits non-neutral base(s) {', '.join(non_neutral)}",
                    (NeededInput.SOURCE_CHANGE,),
                )
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-delete-unused-base",
            reason="Delete empty capability marker(s) that nothing queries and drop them from subclass headers.",
        )
        try:
            for operation in operations:
                recipe = recipe.with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
