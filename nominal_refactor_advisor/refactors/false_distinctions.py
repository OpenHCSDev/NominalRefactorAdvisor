from __future__ import annotations

import ast
import re
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import (
    ClassVar,
    TypeVar,
    cast,
)

from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_foreign_family_source import RewrittenLineFit
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    RequiredIntegerPayloadValueCodec,
    StringArrayPayloadValueCodec,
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
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanDeletion,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.declaration_authority_rename import (
    DeclarationAuthorityModuleRedirectProof,
    DeclarationAuthorityModuleRenameProof,
    DeclarationAuthorityRenameProof,
    DeclarationRedirectProof,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.public_exports import ModulePublicExportSourceAuthority
from nominal_refactor_advisor.enum_semantics import PythonEnumBaseKind
from nominal_refactor_advisor.false_distinction_observations import (
    EmptySubclass,
    EmptySubclassIndex,
    EnumClassUse,
    EnumMemberIndex,
    EnumMemberUse,
    EnumMembers,
    EnumUseKind,
    IdenticalArms,
    MemberGroup,
    MentioningSiblingTests,
    NameUse,
    NameUseKind,
    Scope,
    ScopeNode,
    SiblingTestModules,
    UndistinguishedTypeArms,
    enum_uses,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactor_concepts import FalseDistinctionErasureConcept
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.stored_records import StoredRecords

FoundT = TypeVar("FoundT")


@dataclass(frozen=True, kw_only=True)
class ScopeBranchOperation(SourceReprovedOperation):
    """Rewrite the branch at `line` of the scope the target names."""

    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    target_description: ClassVar[str]

    @abstractmethod
    def matching_targets(self, scope: Scope) -> list[object]:
        """Candidate branch targets at `self.line` inside `scope`."""

        raise NotImplementedError

    @abstractmethod
    def collapse_target(
        self, target: object, geometry: SourceTextGeometry, fit: RewrittenLineFit
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """Collapse the single validated branch target into span replacements."""

        raise NotImplementedError

    def replacements(
        self, scope: Scope, geometry: SourceTextGeometry, fit: RewrittenLineFit
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """The edits for the one branch at `line`; a ValueError when it is gone or unsafe."""

        target = self.only(self.matching_targets(scope), self.target_description)
        return self.collapse_target(target, geometry, fit)

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[target.file_path])
        fit = RewrittenLineFit(
            geometry, DeclaredRoot.line_length_for(Path(target.file_path))
        )
        return geometry.physical_edits(
            file_path=target.file_path,
            replacements=self.replacements(
                Scope(cast(ScopeNode, node).body), geometry, fit
            ),
            rationale=self.rationale
            or f"Delete the distinction at line {self.line} that the code treats identically.",
        )

    def only(self, found: list[FoundT], what: str) -> FoundT:
        """The one `what` at `line`; current source must still hold exactly one."""

        if len(found) != 1:
            raise ValueError(f"{len(found)} {what} at line {self.line} of the target scope")
        return found[0]


@dataclass(frozen=True, kw_only=True)
class CollapseIdenticalArmsOperation(ScopeBranchOperation):
    """Replace the branch at `line`, whose arms are all the same code, with that code."""

    target_description: ClassVar[str] = "branch(es) with identical arms"

    def matching_targets(self, scope: Scope) -> list[object]:
        return [arms for arms in IdenticalArms.in_scope(scope) if arms.node.lineno == self.line]

    def collapse_target(
        self, target: object, geometry: SourceTextGeometry, fit: RewrittenLineFit
    ) -> tuple[SourceTextSpanReplacement, ...]:
        del fit
        return (cast(IdenticalArms, target).collapse(geometry),)


@dataclass(frozen=True, kw_only=True)
class MergeTypeTestArmsOperation(ScopeBranchOperation):
    """Merge `isinstance` rungs at `line` that run the same code into one test,
    or delete trailing rungs that run the `else` body."""

    target_description: ClassVar[str] = "undistinguished type test group(s)"

    def matching_targets(self, scope: Scope) -> list[object]:
        return [
            arms
            for arms in UndistinguishedTypeArms.in_scope(scope)
            if arms.line == self.line
        ]

    def collapse_target(
        self, target: object, geometry: SourceTextGeometry, fit: RewrittenLineFit
    ) -> tuple[SourceTextSpanReplacement, ...]:
        return cast(UndistinguishedTypeArms, target).collapse(geometry, fit)


class ScopeBranchFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    FalseDistinctionErasureConcept,
):
    """One operation on the branch the finding's primary witness names, in its scope."""

    operation_type: ClassVar[type[ScopeBranchOperation]]
    recipe_reason: ClassVar[str]

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "deleting a false distinction requires source context and a primary witness",
                (NeededInput.PROOF,),
            )
        selector = (
            SourceIndexTargetSelector(
                node_kinds=(AstTargetNodeKind.MODULE,), file_paths=(evidence.file_path,)
            )
            if evidence.symbol == "<module>"
            else SourceIndexTargetSelector.for_function_or_method(
                evidence.file_path, evidence.symbol
            )
        )
        target_ids = selector.target_ids(context)
        if len(target_ids) != 1:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` is not one function, method or module",
                (NeededInput.PROOF,),
            )
        operation = self.operation_type(
            target=SourceRewriteTarget(target_id=target_ids[0]), line=evidence.line
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=self.recipe_reason,
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class IdenticalArmsFindingRecipeSynthesizer(ScopeBranchFindingRecipeSynthesizer):
    operation_type = CollapseIdenticalArmsOperation
    recipe_reason = "Every arm runs the same code; the branch becomes that code."


class UndistinguishedTypeTestFindingRecipeSynthesizer(
    ScopeBranchFindingRecipeSynthesizer,
):
    operation_type = MergeTypeTestArmsOperation
    recipe_reason = (
        "Type tests whose arms run the same code become one test; "
        "rungs that run the else body are deleted."
    )


@dataclass(frozen=True, kw_only=True)
class ClassRedirectOperationABC(RepositorySourceReprovedOperation):
    """Delete one top-level class and point every consumer in the repository at
    another name its module binds, through `DeclarationRedirectProof`."""

    @staticmethod
    def test_refusals(tests: SiblingTestModules, name: str) -> Iterator[str]:
        """A test spelling the class: the redirect rewrites scanned modules only."""

        for test in tests.modules:
            for spelled, kind, line in NameUse.spellings(test):
                if spelled == name:
                    yield (
                        f"{test.file_path}:{line} spells `{spelled}` in a test ({kind}); "
                        "the redirect rewrites scanned modules only"
                    )

    @classmethod
    def module_edits(
        cls,
        module: DeclarationAuthorityModuleRenameProof,
        redirect_name: str,
        rationale: str,
    ) -> Iterator[NominalSourceEdit]:
        """The module's reads, imports and export strings of the deleted class,
        read as `redirect_name`; an export list already naming `redirect_name`
        loses the deleted entry instead."""

        geometry = SourceTextGeometry(module.module.source)
        file_path = module.module.file_path
        exports = ModulePublicExportSourceAuthority.from_module(module.module.module)
        already_exported = bool(exports and exports.name_references(redirect_name))
        replacements = [
            *(
                module._name_replacement(geometry.required_node_offsets(reference), redirect_name)
                for reference in module.direct_references
            ),
            *(
                module._name_replacement(
                    module.qualified_reference_offsets(geometry, reference), redirect_name
                )
                for reference in module.qualified_references
            ),
            *(
                cls.export_deletion(geometry, export.literal)
                if already_exported
                else module._public_export_replacement(geometry, export, redirect_name)
                for export in (*module.public_exports, *module.stable_public_exports)
            ),
        ]
        match module:
            case DeclarationAuthorityModuleRedirectProof(redirected_imports_are_removed=True):
                for reference in module.imports:
                    yield ModuleImportMutation.remove_names(
                        file_path=file_path,
                        module_name="." * reference.statement.level
                        + (reference.statement.module or ""),
                        names=(reference.alias.name,),
                        rationale=rationale,
                    )
            case _:
                replacements.extend(
                    module._import_replacement(geometry, reference, redirect_name)
                    for reference in module.imports
                )
        if replacements:
            yield from geometry.physical_edits(
                file_path=file_path, replacements=replacements, rationale=rationale
            )

    @staticmethod
    def export_deletion(
        geometry: SourceTextGeometry, literal: ast.Constant
    ) -> SourceTextSpanReplacement:
        """Delete one export string with its separator: its whole line when it
        stands alone on one, else the comma after it, or before it when last."""

        source = geometry.source
        start, end = geometry.required_node_offsets(literal)
        trailing = _EXPORT_SEPARATOR.match(source, end)
        if trailing is not None:
            end = trailing.end()
            line_start = source.rfind("\n", 0, start) + 1
            if not source[line_start:start].strip() and source[end : end + 1] in ("\n", ""):
                start, end = line_start, min(end + 1, len(source))
        else:
            leading = source[:start].rstrip()
            if leading.endswith(","):
                start = len(leading) - 1
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start, end_offset=end, replacement_source=""
        )


_EXPORT_SEPARATOR = re.compile(r"[ \t]*,[ \t]*")


@dataclass(frozen=True, kw_only=True)
class RedirectEmptySubclassOperation(ClassRedirectOperationABC):
    """Delete an empty subclass and point every consumer in the repository at its base.

    The repository proof is the declaration-rename proof with the base's name
    as the new name (`DeclarationRedirectProof`): imports, direct and
    qualified references are the rename's surfaces, and a string or comment
    spelling the class refuses. Every reference must construct or raise the
    class; any other use tells it apart from its base, so the operation refuses
    and names the site.
    """

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        found = list(EmptySubclass.decoded(node))
        if len(found) != 1:
            raise ValueError(
                f"`{target.qualname}` is not one undecorated class with a single named base and no body"
            )
        (subclass,) = found
        index = snapshot.compact_class_index
        symbol = index.symbol_for(file_path=target.file_path, qualname=target.qualname)
        if symbol is not None:
            indexed = index.classes_by_symbol.get(symbol)
            if indexed is not None and len(indexed.resolved_base_symbols) == 1:
                base_symbol = indexed.resolved_base_symbols[0]
                base_name = base_symbol.rpartition(".")[2]
                base_uses = frozenset(
                    use.kind
                    for module in snapshot.parsed_modules
                    for use in NameUse.in_module(module)
                    if use.name == base_name
                )
                if EmptySubclassIndex.is_unconstructed_polymorphic_base(
                    index, base_symbol, symbol, {base_name: base_uses}
                ):
                    raise ValueError(
                        f"`{subclass.name}` is the default empty member of unconstructed "
                        f"polymorphic family `{base_name}`; redirecting it would force "
                        f"direct `{base_name}()` instantiation beside overriding siblings"
                    )
            StoredRecords.of(snapshot, target.file_path).require_unstored(
                frozenset((symbol, *index.ancestor_symbols(symbol))), f"`{subclass.name}`"
            )
        proof = DeclarationRedirectProof.require_redirect(
            snapshot.parsed_modules, target, node, bound_name=subclass.base.id
        )
        tests = SiblingTestModules.beside(
            snapshot.module_set,
            test_filter=MentioningSiblingTests.for_names(frozenset((subclass.name,))),
        )
        refusals = (*self.refusals(proof, subclass), *self.test_refusals(tests, subclass.name))
        if refusals:
            raise ValueError("; ".join(dict.fromkeys(refusals)))
        rationale = self.rationale or (
            f"Delete `{subclass.name}`: it differs from `{subclass.base.id}` only by name."
        )
        return (
            SourceSpanDeletion.for_statement(snapshot, target, rationale=rationale),
            *(
                edit
                for module in proof.modules
                for edit in self.module_edits(module, subclass.base.id, rationale)
            ),
        )

    @staticmethod
    def refusals(
        proof: DeclarationAuthorityRenameProof, subclass: EmptySubclass
    ) -> Iterator[str]:
        for module in proof.modules:
            parents = module.module.syntax_index.parent_by_node
            for reference in (*module.direct_references, *module.qualified_references):
                kind = NameUseKind.of(reference, parents)
                if kind not in NameUseKind.only_builds():
                    yield (
                        f"{module.module.file_path}:{reference.lineno} uses "
                        f"`{subclass.name}` as more than a constructor"
                    )
            for annotation in module.annotation_references:
                yield (
                    f"{module.module.file_path}:{annotation.literal.lineno} spells "
                    f"`{subclass.name}` in a string annotation"
                )
            for export in (*module.public_exports, *module.stable_public_exports):
                yield (
                    f"{module.module.file_path}:{export.literal.lineno} spells "
                    f"`{subclass.name}` in a public export string"
                )


class ClassTargetFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    FalseDistinctionErasureConcept,
):
    """One operation on the top-level class the finding's primary witness names."""

    prefers_parallel_synthesis = True
    recipe_reason: ClassVar[str]

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        _ = snapshot.source_index
        _ = snapshot.compact_class_index
        seen_paths: set[str] = set()
        for finding in findings:
            evidence = finding.primary_evidence
            if evidence is not None and evidence.file_path not in seen_paths:
                seen_paths.add(evidence.file_path)
                _ = StoredRecords.of(snapshot, evidence.file_path).records

    @abstractmethod
    def operation_for(
        self, target: SourceRewriteTarget, context: CodemodSelectorContext
    ) -> RefactorRecipeOperation:
        """The operation on `target`; a ValueError when current source admits none."""

        raise NotImplementedError

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "deleting a false distinction requires source context and a primary witness",
                (NeededInput.PROOF,),
            )
        target_ids = SourceIndexTargetSelector(
            node_kinds=(AstTargetNodeKind.CLASS,),
            file_paths=(evidence.file_path,),
            qualnames=(evidence.symbol,),
        ).target_ids(context)
        if len(target_ids) != 1:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` is not one class",
                (NeededInput.PROOF,),
            )
        try:
            operation = self.operation_for(SourceRewriteTarget(target_id=target_ids[0]), context)
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=self.recipe_reason,
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class EmptySubclassFindingRecipeSynthesizer(ClassTargetFindingRecipeSynthesizer):
    recipe_reason = "The subclass differs from its base only by name; its consumers use the base."

    def operation_for(
        self, target: SourceRewriteTarget, context: CodemodSelectorContext
    ) -> RefactorRecipeOperation:
        del context
        return RedirectEmptySubclassOperation(target=target)


@dataclass(frozen=True)
class EnumFoldProof:
    """Every spelling of one plain Enum in the repository, read for a fold."""

    name: str
    members: EnumMembers
    uses: tuple[tuple[ParsedModule, list[EnumMemberUse], list[EnumClassUse], list[MemberGroup]], ...]
    tests: tuple[tuple[ParsedModule, list[EnumMemberUse], list[EnumClassUse], list[MemberGroup]], ...]

    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, node: ast.AST, file_path: str) -> EnumFoldProof:
        found = list(EnumMembers.decoded(node))
        if len(found) != 1:
            raise ValueError("The target is not a class whose body only binds names to constants")
        (members,) = found
        module = snapshot.parsed_module_for_source_path(file_path)
        match members.node.bases:
            case [spelled] if cls.binds_plain_enum(module, spelled):
                pass
            case _:
                raise ValueError(f"`{members.node.name}` is not a plain Enum")
        name = members.node.name
        return cls(
            name,
            members,
            tuple(
                (parsed, *enum_uses(parsed, name.__eq__))
                for parsed in snapshot.parsed_modules
            ),
            tuple(
                (test, *enum_uses(test, name.__eq__))
                for test in SiblingTestModules.beside(
                    snapshot.module_set,
                    test_filter=MentioningSiblingTests.for_names(frozenset((name,))),
                ).modules
            ),
        )

    @staticmethod
    def binds_plain_enum(module: ParsedModule, spelled: ast.expr) -> bool:
        snapshot = ModuleNominalBindingAuthority(module).snapshot_before()
        match spelled:
            case ast.Name(id=bound):
                binding = snapshot.binding_for(bound)
                return (
                    binding is not None
                    and binding.qualified_name == PythonEnumBaseKind.ENUM.qualified_name
                )
            case ast.Attribute(value=ast.Name(id=bound), attr=attribute):
                binding = snapshot.binding_for(bound)
                return (
                    binding is not None
                    and f"{binding.qualified_name}.{attribute}"
                    == PythonEnumBaseKind.ENUM.qualified_name
                )
        return False

    def folds(self) -> tuple[tuple[str, ...], ...]:
        return EnumMemberIndex.undistinguished(
            [
                use
                for _parsed, member_uses, _classes, _groups in (*self.uses, *self.tests)
                for use in member_uses
            ]
        )

    def refusals(self, folded: tuple[str, ...]) -> Iterator[str]:
        for parsed, member_uses, class_uses, _groups in self.uses:
            for class_use in class_uses:
                if class_use.kind is EnumUseKind.OTHER:
                    yield (
                        f"{parsed.file_path}:{class_use.line} uses `{self.name}` other than "
                        "by a member or as a type (calling, indexing or iterating it reads members by value, name or order)"
                    )
            for use in member_uses:
                yield from use.refusals(parsed.file_path, folded)
        for test, member_uses, class_uses, _groups in self.tests:
            for class_use in class_uses:
                if class_use.kind is EnumUseKind.OTHER:
                    yield (
                        f"{test.file_path}:{class_use.line} uses `{self.name}` other than "
                        "by a member or as a type in a test"
                    )
            for use in member_uses:
                if use.member in folded:
                    yield (
                        f"{test.file_path}:{use.line} spells `{self.name}.{use.member}` in a "
                        "test; the fold rewrites scanned modules only"
                    )


@dataclass(frozen=True, kw_only=True)
class FoldEnumMembersOperation(RepositorySourceReprovedOperation):
    """Fold plain-Enum members that every spelling names together into the first of them.

    The folded members' declarations are deleted and each grouped test drops
    their spellings: `x in (E.A, E.B)` keeps `E.A`, `case E.A | E.B` becomes
    `case E.A`, `x is E.A or x is E.B` becomes `x is E.A`. The enum class must
    be a plain `Enum` with literal values, spelled only by member accesses
    and type uses, and every spelling of a folded member must be grouped with
    all of them.
    """

    members: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        proof = EnumFoldProof.of(snapshot, node, target.file_path)
        statements = proof.members.statements_by_member
        if len(self.members) < 2 or not set(self.members) <= set(statements):
            raise ValueError(f"`{proof.name}` does not declare the members {self.members!r}")
        kept, *folded = sorted(self.members, key=list(statements).index)
        enum_symbol = snapshot.compact_class_index.symbol_for(
            file_path=target.file_path, qualname=target.qualname
        )
        if enum_symbol is not None:
            StoredRecords.of(snapshot, target.file_path).require_unstored(
                frozenset((enum_symbol,)),
                ", ".join(f"`{proof.name}.{name}`" for name in folded),
            )
        refusals = tuple(proof.refusals(tuple(self.members)))
        if refusals:
            raise ValueError("; ".join(dict.fromkeys(refusals)))
        rationale = self.rationale or (
            f"Fold {', '.join(f'`{proof.name}.{name}`' for name in folded)} into "
            f"`{proof.name}.{kept}`: nothing tells them apart."
        )
        source = snapshot.sources_by_file_path[target.file_path]
        return (
            *(
                SourceSpanDeletion.for_statement_node(
                    file_path=target.file_path,
                    source=source,
                    statement=statements[name],
                    rationale=rationale,
                )
                for name in folded
            ),
            *(
                edit
                for parsed, _members, _classes, groups in proof.uses
                for edit in self.group_edits(parsed, groups, proof.name, frozenset(folded), rationale)
            ),
        )

    @staticmethod
    def group_edits(
        parsed: ParsedModule,
        groups: list[MemberGroup],
        owner: str,
        folded: frozenset[str],
        rationale: str,
    ) -> Iterator[NominalSourceEdit]:
        geometry = SourceTextGeometry(parsed.source)
        unique = {tuple(map(id, group.members)): group for group in groups}
        replacements = [
            replacement
            for group in unique.values()
            for replacement in group.folded(geometry, owner, folded, parsed.file_path)
        ]
        if replacements:
            yield from geometry.physical_edits(
                file_path=parsed.file_path, replacements=replacements, rationale=rationale
            )


class EnumFoldFindingRecipeSynthesizer(ClassTargetFindingRecipeSynthesizer):
    recipe_reason = "The members are only ever named together; one member is all the code distinguishes."

    def operation_for(
        self, target: SourceRewriteTarget, context: CodemodSelectorContext
    ) -> RefactorRecipeOperation:
        snapshot = context.execution_snapshot()
        _, digest, node = snapshot.target_node_for_rewrite_target(target)
        folds = EnumFoldProof.of(snapshot, node, digest.file_path).folds()
        if not folds:
            raise ValueError(f"`{digest.qualname}` has no members that are only named together")
        return FoldEnumMembersOperation(target=target, members=folds[0])
