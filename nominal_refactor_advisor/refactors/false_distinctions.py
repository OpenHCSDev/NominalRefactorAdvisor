from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import re
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, TypeVar, cast
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_foreign_family_source import RewrittenLineFit
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation, SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewritePlanItem, SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanDeletion, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.declaration_authority_rename import DeclarationAuthorityModuleRedirectProof, DeclarationAuthorityModuleRenameProof, DeclarationAuthorityRenameProof, DeclarationRedirectProof
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.public_exports import ModulePublicExportSourceAuthority
from nominal_refactor_advisor.enum_semantics import PythonEnumBaseKind
from nominal_refactor_advisor.false_distinction_observations import EmptySubclass, EmptySubclassIndex, EnumClassUse, EnumMemberIndex, EnumMemberUse, EnumMembers, EnumUseKind, IdenticalArms, MemberGroup, MentioningSiblingTests, NameUse, NameUseKind, Scope, ScopeNode, SiblingTestModules, UndistinguishedTypeArms, enum_uses
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactor_concepts import FalseDistinctionErasureConcept
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.stored_records import StoredRecords
from nominal_refactor_advisor.refactors.finding_recipes import SourceContextFindingRecipeSynthesizer
FoundT = TypeVar('FoundT')

@dataclass(frozen=True, kw_only=True)
class ScopeBranchOperation(SourceReprovedOperation):
    line: int
    target_description: ClassVar[str]
    @abstractmethod
    def matching_targets(self, scope: Scope) -> list[object]: raise NotImplementedError
    @abstractmethod
    def collapse_target(self, target: object, geometry: SourceTextGeometry, fit: RewrittenLineFit) -> tuple[SourceTextSpanReplacement, ...]: raise NotImplementedError
    def replacements(self, scope: Scope, geometry: SourceTextGeometry, fit: RewrittenLineFit) -> tuple[SourceTextSpanReplacement, ...]: return self.collapse_target(self.only(self.matching_targets(scope), self.target_description), geometry, fit)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[target.file_path])
        return geometry.physical_edits(file_path=target.file_path, replacements=self.replacements(Scope(cast(ScopeNode, node).body), geometry, RewrittenLineFit(geometry, DeclaredRoot.line_length_for(Path(target.file_path)))), rationale=self.rationale or f'Delete the distinction at line {self.line} that the code treats identically.')
    def only(self, found: list[FoundT], what: str) -> FoundT:
        if len(found) != 1: raise ValueError(f'{len(found)} {what} at line {self.line} of the target scope')
        return found[0]
CollapseIdenticalArmsOperation = declare_record('CollapseIdenticalArmsOperation', [('target_description', 'ClassVar[str]', 'branch(es) with identical arms')], _bases=(ScopeBranchOperation,), kw_only=True, namespace={'matching_targets': lambda self, scope: [arms for arms in IdenticalArms.in_scope(scope) if arms.node.lineno == self.line], 'collapse_target': lambda self, target, geometry, fit: (cast(IdenticalArms, target).collapse(geometry),)})
MergeTypeTestArmsOperation = declare_record('MergeTypeTestArmsOperation', [('target_description', 'ClassVar[str]', 'undistinguished type test group(s)')], _bases=(ScopeBranchOperation,), kw_only=True, namespace={'matching_targets': lambda self, scope: [arms for arms in UndistinguishedTypeArms.in_scope(scope) if arms.line == self.line], 'collapse_target': lambda self, target, geometry, fit: cast(UndistinguishedTypeArms, target).collapse(geometry, fit)})

class ScopeBranchFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, FalseDistinctionErasureConcept):
    operation_type: ClassVar[type[ScopeBranchOperation]]
    recipe_reason: ClassVar[str]
    missing_context_reason: ClassVar[str] = 'deleting a false distinction requires source context and a primary witness'
    min_evidence_count = 1
    missing_evidence_reason = 'deleting a false distinction requires source context and a primary witness'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        evidence = finding.evidence[0]
        return self.rejected_evaluation(f'`{evidence.symbol}` is not one function, method or module', (NeededInput.PROOF,)) if len((target_ids := (SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.MODULE,), file_paths=(evidence.file_path,)) if evidence.symbol == '<module>' else SourceIndexTargetSelector.for_function_or_method(evidence.file_path, evidence.symbol)).target_ids(context))) != 1 else self.prove_operation_for_finding(finding, context, (operation := self.operation_type(target=SourceRewriteTarget(target_id=target_ids[0]), line=evidence.line)), self.recipe_reason, recipe_id=f'{finding.stable_id}-{operation.operation_key()}')

@dataclass(frozen=True, kw_only=True)
class ClassRedirectOperationABC(RepositorySourceReprovedOperation):
    @staticmethod
    def test_refusals(tests: SiblingTestModules, name: str) -> Iterator[str]:
        for test in tests.modules:
            for spelled, kind, line in NameUse.spellings(test):
                if spelled == name: yield f'{test.file_path}:{line} spells `{spelled}` in a test ({kind}); the redirect rewrites scanned modules only'
    @classmethod
    def module_edits(cls, module: DeclarationAuthorityModuleRenameProof, redirect_name: str, rationale: str) -> Iterator[NominalSourceEdit]:
        geometry = SourceTextGeometry(module.module.source)
        file_path = module.module.file_path
        exports = ModulePublicExportSourceAuthority.from_module(module.module.module)
        already_exported = bool(exports and exports.name_references(redirect_name))
        replacements = [*(module._name_replacement(geometry.required_node_offsets(reference), redirect_name) for reference in module.direct_references), *(module._name_replacement(module.qualified_reference_offsets(geometry, reference), redirect_name) for reference in module.qualified_references), *(cls.export_deletion(geometry, export.literal) if already_exported else module._public_export_replacement(geometry, export, redirect_name) for export in (*module.public_exports, *module.stable_public_exports))]
        match module:
            case DeclarationAuthorityModuleRedirectProof(redirected_imports_are_removed=True):
                for reference in module.imports:
                    yield ModuleImportMutation.remove_names(file_path=file_path, module_name='.' * reference.statement.level + (reference.statement.module or ''), names=(reference.alias.name,), rationale=rationale)
            case _: replacements.extend((module._import_replacement(geometry, reference, redirect_name) for reference in module.imports))
        if replacements: yield from geometry.physical_edits(file_path=file_path, replacements=replacements, rationale=rationale)
    @staticmethod
    def export_deletion(geometry: SourceTextGeometry, literal: ast.Constant) -> SourceTextSpanReplacement:
        source = geometry.source
        start, end = geometry.required_node_offsets(literal)
        if (trailing := _EXPORT_SEPARATOR.match(source, end)) is not None:
            end = trailing.end()
            if not source[(line_start := (source.rfind('\n', 0, start) + 1)):start].strip() and source[end:end + 1] in ('\n', ''): start, end = (line_start, min(end + 1, len(source)))
        elif (leading := source[:start].rstrip()).endswith(','): start = len(leading) - 1
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source='')
_EXPORT_SEPARATOR = re.compile('[ \\t]*,[ \\t]*')

@dataclass(frozen=True, kw_only=True)
class RedirectEmptySubclassOperation(ClassRedirectOperationABC):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        if len((found := list(EmptySubclass.decoded(node)))) != 1: raise ValueError(f'`{target.qualname}` is not one undecorated class with a single named base and no body')
        subclass, = found
        if (symbol := (index := snapshot.compact_class_index).symbol_for(file_path=target.file_path, qualname=target.qualname)) is not None:
            if (indexed := index.classes_by_symbol.get(symbol)) is not None and len(indexed.resolved_base_symbols) == 1:
                base_symbol = indexed.resolved_base_symbols[0]
                base_name = base_symbol.rpartition('.')[2]
                if EmptySubclassIndex.is_unconstructed_polymorphic_base(index, base_symbol, symbol, {base_name: frozenset((use.kind for module in snapshot.parsed_modules for use in NameUse.in_module(module) if use.name == base_name))}):
                    raise ValueError(f'`{subclass.name}` is the default empty member of unconstructed polymorphic family `{base_name}`; redirecting it would force direct `{base_name}()` instantiation beside overriding siblings')
            StoredRecords.of(snapshot, target.file_path).require_unstored(frozenset((symbol, *index.ancestor_symbols(symbol))), f'`{subclass.name}`')
        proof = DeclarationRedirectProof.require_redirect(snapshot.parsed_modules, target, node, bound_name=subclass.base.id)
        if (refusals := (*self.refusals(proof, subclass), *self.test_refusals(SiblingTestModules.beside(snapshot.module_set, test_filter=MentioningSiblingTests.for_names(frozenset((subclass.name,)))), subclass.name))):
            raise ValueError('; '.join(dict.fromkeys(refusals)))
        rationale = self.rationale or f'Delete `{subclass.name}`: it differs from `{subclass.base.id}` only by name.'
        return (SourceSpanDeletion.for_statement(snapshot, target, rationale=rationale), *(edit for module in proof.modules for edit in self.module_edits(module, subclass.base.id, rationale)))
    @staticmethod
    def refusals(proof: DeclarationAuthorityRenameProof, subclass: EmptySubclass) -> Iterator[str]:
        for module in proof.modules:
            parents = module.module.syntax_index.parent_by_node
            for reference in (*module.direct_references, *module.qualified_references):
                if NameUseKind.of(reference, parents) not in NameUseKind.only_builds(): yield f'{module.module.file_path}:{reference.lineno} uses `{subclass.name}` as more than a constructor'
            for annotation in module.annotation_references: yield f'{module.module.file_path}:{annotation.literal.lineno} spells `{subclass.name}` in a string annotation'
            for export in (*module.public_exports, *module.stable_public_exports): yield f'{module.module.file_path}:{export.literal.lineno} spells `{subclass.name}` in a public export string'

class ClassTargetFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, FalseDistinctionErasureConcept):
    prefers_parallel_synthesis = True
    recipe_reason: ClassVar[str]
    @classmethod
    def prewarm_parallel_synthesis(cls, snapshot: CodemodSourceSnapshot, findings: Sequence[RefactorFinding]) -> None:
        _ = snapshot.source_index
        _ = snapshot.compact_class_index
        seen_paths: set[str] = set()
        for finding in findings:
            if (evidence := finding.primary_evidence) is not None and evidence.file_path not in seen_paths:
                seen_paths.add(evidence.file_path)
                _ = StoredRecords.of(snapshot, evidence.file_path).records
    collapse_operation_type: ClassVar[type[SourceRewritePlanItem] | None] = None
    def operation_for(self, target: SourceRewriteTarget, context: CodemodSelectorContext) -> RefactorRecipeOperation:
        if (op_type := self.collapse_operation_type) is None: raise NotImplementedError
        return cast(RefactorRecipeOperation, op_type(target=target, rationale=self.recipe_reason))
    missing_context_reason: ClassVar[str] = 'deleting a false distinction requires source context and a primary witness'
    min_evidence_count = 1
    missing_evidence_reason = 'deleting a false distinction requires source context and a primary witness'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        evidence = finding.evidence[0]
        if len((target_ids := SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.CLASS,), file_paths=(evidence.file_path,), qualnames=(evidence.symbol,)).target_ids(context))) != 1:
            return self.rejected_evaluation(f'`{evidence.symbol}` is not one class', (NeededInput.PROOF,))
        try:
            operation = self.operation_for(SourceRewriteTarget(target_id=target_ids[0]), context)
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=self.recipe_reason).with_proved_operation(operation, context)
        except ValueError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

@dataclass(frozen=True)
class EnumFoldProof:
    name: str
    members: EnumMembers
    uses: tuple[tuple[ParsedModule, list[EnumMemberUse], list[EnumClassUse], list[MemberGroup]], ...]
    tests: tuple[tuple[ParsedModule, list[EnumMemberUse], list[EnumClassUse], list[MemberGroup]], ...]
    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, node: ast.AST, file_path: str) -> EnumFoldProof:
        if len((found := list(EnumMembers.decoded(node)))) != 1: raise ValueError('The target is not a class whose body only binds names to constants')
        members, = found
        module = snapshot.parsed_module_for_source_path(file_path)
        match members.node.bases:
            case [spelled] if cls.binds_plain_enum(module, spelled): pass
            case _: raise ValueError(f'`{members.node.name}` is not a plain Enum')
        name = members.node.name
        return cls(name, members, tuple(((parsed, *enum_uses(parsed, name.__eq__)) for parsed in snapshot.parsed_modules)), tuple(((test, *enum_uses(test, name.__eq__)) for test in SiblingTestModules.beside(snapshot.module_set, test_filter=MentioningSiblingTests.for_names(frozenset((name,)))).modules)))
    @staticmethod
    def binds_plain_enum(module: ParsedModule, spelled: ast.expr) -> bool:
        snapshot = ModuleNominalBindingAuthority(module).snapshot_before()
        match spelled:
            case ast.Name(id=bound): return (binding := snapshot.binding_for(bound)) is not None and binding.qualified_name == PythonEnumBaseKind.ENUM.qualified_name
            case ast.Attribute(value=ast.Name(id=bound), attr=attribute): return (binding := snapshot.binding_for(bound)) is not None and f'{binding.qualified_name}.{attribute}' == PythonEnumBaseKind.ENUM.qualified_name
        return False
    def folds(self) -> tuple[tuple[str, ...], ...]: return EnumMemberIndex.undistinguished([use for _parsed, member_uses, _classes, _groups in (*self.uses, *self.tests) for use in member_uses])
    def refusals(self, folded: tuple[str, ...]) -> Iterator[str]:
        for parsed, member_uses, class_uses, _groups in self.uses:
            for class_use in class_uses:
                if class_use.kind is EnumUseKind.OTHER:
                    yield f'{parsed.file_path}:{class_use.line} uses `{self.name}` other than by a member or as a type (calling, indexing or iterating it reads members by value, name or order)'
            for use in member_uses: yield from use.refusals(parsed.file_path, folded)
        for test, member_uses, class_uses, _groups in self.tests:
            for class_use in class_uses:
                if class_use.kind is EnumUseKind.OTHER: yield f'{test.file_path}:{class_use.line} uses `{self.name}` other than by a member or as a type in a test'
            for use in member_uses:
                if use.member in folded: yield f'{test.file_path}:{use.line} spells `{self.name}.{use.member}` in a test; the fold rewrites scanned modules only'

@dataclass(frozen=True, kw_only=True)
class FoldEnumMembersOperation(RepositorySourceReprovedOperation):
    members: tuple[str, ...]
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        proof = EnumFoldProof.of(snapshot, node, target.file_path)
        if len(self.members) < 2 or not set(self.members) <= set((statements := proof.members.statements_by_member)): raise ValueError(f'`{proof.name}` does not declare the members {self.members!r}')
        kept, *folded = sorted(self.members, key=list(statements).index)
        if (enum_symbol := snapshot.compact_class_index.symbol_for(file_path=target.file_path, qualname=target.qualname)) is not None:
            StoredRecords.of(snapshot, target.file_path).require_unstored(frozenset((enum_symbol,)), ', '.join((f'`{proof.name}.{name}`' for name in folded)))
        if (refusals := tuple(proof.refusals(tuple(self.members)))): raise ValueError('; '.join(dict.fromkeys(refusals)))
        rationale = self.rationale or f"Fold {', '.join((f'`{proof.name}.{name}`' for name in folded))} into `{proof.name}.{kept}`: nothing tells them apart."
        source = snapshot.sources_by_file_path[target.file_path]
        return (*(SourceSpanDeletion.for_statement_node(file_path=target.file_path, source=source, statement=statements[name], rationale=rationale) for name in folded), *(edit for parsed, _members, _classes, groups in proof.uses for edit in self.group_edits(parsed, groups, proof.name, frozenset(folded), rationale)))
    @staticmethod
    def group_edits(parsed: ParsedModule, groups: list[MemberGroup], owner: str, folded: frozenset[str], rationale: str) -> Iterator[NominalSourceEdit]:
        geometry = SourceTextGeometry(parsed.source)
        if (replacements := [replacement for group in {tuple(map(id, group.members)): group for group in groups}.values() for replacement in group.folded(geometry, owner, folded, parsed.file_path)]):
            yield from geometry.physical_edits(file_path=parsed.file_path, replacements=replacements, rationale=rationale)
