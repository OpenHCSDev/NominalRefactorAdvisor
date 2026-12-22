from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.class_identity_observations import ClassNameSpelling, DeclaredIdentities, EnumValueSpelling, IdentityPositions, LookupSpelling, IdentitySpelling, MemberSpelling, ModuleSpelling, NameImport, TypeSpelling
from nominal_refactor_advisor.ast_projection import ATOM_EXPRESSION_NODES
from nominal_refactor_advisor.ast_tools import ParsedModule, rewrite_ast
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.models import DeclarationReferenceMetrics, RefactorFinding
from nominal_refactor_advisor.quoted_reference import DeclaredInterpreter, ModuleReferenceScope, QuotedTypeName, SpelledModules
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import SourceContextFindingRecipeSynthesizer

@dataclass(frozen=True)
class SpanRewrite:
    node: ast.AST
    replacement_source: str
    def offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]: return geometry.required_node_offsets(self.node)
    def replacement(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement:
        start_offset, end_offset = self.offsets(geometry)
        return SourceTextSpanReplacement.from_offsets(start_offset=start_offset, end_offset=end_offset, replacement_source=self.replacement_source)
    @staticmethod
    def span(node: ast.AST) -> tuple[str, int, int, int | None, int | None]: return (type(node).__name__, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)
    @property
    def reference(self) -> ast.expr: return ast.parse(self.replacement_source, mode='eval').body
    def expected(self, node: ast.AST) -> ast.AST: return self.reference
ImportSpanRewrite = declare_record('ImportSpanRewrite', _bases=(SpanRewrite,), namespace={'expected': lambda self, node: node})

@dataclass(frozen=True)
class ImportedNamesRewrite(ImportSpanRewrite):
    statement: ast.ImportFrom
    added: tuple[str, ...]
    @classmethod
    def of(cls, source: str, statement: ast.ImportFrom, added: tuple[str, ...]) -> ImportedNamesRewrite:
        last = statement.names[-1]
        start, end = SourceTextGeometry(source).required_node_offsets(last)
        return cls(last, ', '.join((source[start:end], *added)), statement, added)
    def extended(self, statement: ast.ImportFrom) -> ast.ImportFrom:
        statement.names = [*statement.names, *(ast.alias(name) for name in self.added)]
        return statement

@dataclass(frozen=True)
class InsertedImportsRewrite(ImportSpanRewrite):
    inserted: tuple[ast.ImportFrom, ...]
    @classmethod
    def of(cls, statement: ast.stmt, imports: dict[str, tuple[str, ...]]) -> InsertedImportsRewrite:
        ordered = sorted(imports.items())
        return cls(statement, ''.join((f"\nfrom {module} import {', '.join(names)}" for module, names in ordered)), tuple((ast.ImportFrom(module=module, names=[ast.alias(name) for name in names], level=0) for module, names in ordered)))
    def offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]: return ((end := geometry.required_node_offsets(self.node)[1]), end)

@dataclass(frozen=True, kw_only=True)
class DeclarationReferenceOperation(SourceReprovedOperation):
    position_tags: ClassVar[frozenset[str]] = frozenset()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if(not (rewrites := self.proved_rewrites(snapshot, (path := self.required_source_path(snapshot, type(self).__name__)))), f'{path} spells no declaration this operation can reference', NeededInput.PROOF)
        return ((geometry := SourceTextGeometry(snapshot.sources_by_file_path[path])).nominal_edit(file_path=path, replacements=tuple((rewrite.replacement(geometry) for rewrite in rewrites)), rationale=self.rationale_text(self.default_rationale)),)
    def rewritten_lines(self, snapshot: CodemodSelectorContext) -> tuple[int, ...]: return tuple(sorted({rewrite.node.lineno for rewrite in self.proved_rewrites(snapshot, self.required_source_path(snapshot, type(self).__name__))}))
    default_rationale: ClassVar[str]
    position_tags: ClassVar[frozenset[str]]
    def proved_rewrites(self, context: CodemodSelectorContext, path: str) -> tuple[SpanRewrite, ...]:
        rewrites = self.rewrites(context, context.parsed_module_for_source_path(path), path)
        self.require_only_replaced(context.sources_by_file_path[path], rewrites)
        return rewrites
    @abstractmethod
    def rewrites(self, context: CodemodSelectorContext, parsed: ParsedModule, path: str) -> tuple[SpanRewrite, ...]: raise NotImplementedError
    @staticmethod
    def require_only_replaced(source: str, rewrites: tuple[SpanRewrite, ...]) -> None:
        if not rewrites: return
        geometry = SourceTextGeometry(source)
        rewritten = source
        for start, end, replacement in sorted(((*rewrite.offsets(geometry), rewrite.replacement_source) for rewrite in rewrites), reverse=True): rewritten = rewritten[:start] + replacement + rewritten[end:]
        references = {SpanRewrite.span(rewrite.node): rewrite for rewrite in rewrites if not isinstance(rewrite, (ImportedNamesRewrite, InsertedImportsRewrite))}
        imports = {SpanRewrite.span(rewrite.statement): rewrite for rewrite in rewrites if isinstance(rewrite, ImportedNamesRewrite)}
        insertions = {SpanRewrite.span(rewrite.node): rewrite for rewrite in rewrites if isinstance(rewrite, InsertedImportsRewrite)}
        def _substitute(node: ast.AST) -> ast.AST | list[ast.AST] | None:
            if isinstance(node, ast.expr) and (rewrite := references.get(SpanRewrite.span(node))) is not None: return rewrite.expected(node)
            if not isinstance(node, ast.stmt): return None
            added = imports.get(SpanRewrite.span(node))
            visited = added.extended(node) if isinstance(node, ast.ImportFrom) and added is not None else rewrite_ast(node, _substitute, preorder=True) if (inserted := insertions.get(SpanRewrite.span(node))) is not None else None
            if visited is None: return None
            return visited if (inserted := insertions.get(SpanRewrite.span(node))) is None else [visited, *inserted.inserted]
        expected = ast.dump(rewrite_ast(ast.parse(source), _substitute, preorder=True))  # type: ignore[arg-type]
        NeedsInput.fail_if(ast.dump(ast.parse(rewritten)) != expected, 'the rewrite would change more than the spelled declarations', NeededInput.PROOF)

@dataclass(frozen=True, kw_only=True)
class UnquoteResolvedTypeNamesOperation(DeclarationReferenceOperation):
    position_tags: ClassVar[frozenset[str]] = frozenset((TypeSpelling.tag,))
    default_rationale: ClassVar[str] = 'Write quoted type names as the references they spell.'
    OPERAND_PARENTS: ClassVar[tuple[type[ast.AST], ...]] = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Attribute, ast.Subscript, ast.Call, ast.Await, ast.Starred)
    def rewrites(self, context, parsed, path):
        parents = parsed.syntax_index.parent_by_node
        return tuple((SpanRewrite(quoted.node, self.reference_source(quoted, parents.get(quoted.node))) for quoted in ModuleReferenceScope(parsed.module).unquotable(DeclaredInterpreter.of(Path(path)))))
    @classmethod
    def reference_source(cls, quoted: QuotedTypeName, parent: ast.AST | None) -> str:
        if '\n' in (text := quoted.node.value.strip()): text = ast.unparse(quoted.expression)
        return text if isinstance(quoted.expression, ATOM_EXPRESSION_NODES) else f'({text})' if isinstance(parent, cls.OPERAND_PARENTS) and (not (isinstance(parent, ast.Subscript) and parent.slice is quoted.node)) else text

@dataclass(frozen=True, kw_only=True)
class ReferenceImportedModuleOperation(DeclarationReferenceOperation):
    position_tags: ClassVar[frozenset[str]] = frozenset((ModuleSpelling.tag,))
    default_rationale: ClassVar[str] = 'Reference the imported module instead of spelling its name.'
    def rewrites(self, context, parsed, path):
        scope = ModuleReferenceScope(parsed.module, package=IdentityPositions.package_of(parsed))
        return tuple((SpanRewrite(spelled.replaced, reference) for spelled in SpelledModules(parsed.module) if spelled.replaced is not None and (reference := scope.module_reference(spelled)) is not None))

@dataclass(frozen=True, kw_only=True)
class ReferenceNamedClassOperation(DeclarationReferenceOperation):
    def rewrites(self, context, parsed, path):
        module = parsed.module
        identities = context.declared_identities
        positions = IdentitySpelling.positions()
        found: dict[int, SpanRewrite] = {}
        imported: dict[int, dict[str, None]] = {}
        created: dict[str, dict[str, None]] = {}
        for node, detail in IdentityPositions(parsed).spellings():
            if not ((position := positions[detail[0]]).rewrite(detail, identities, path).rewritable(DeclaredInterpreter.of(Path(path))) and position.rewrite_kind_for(detail, identities, path).tag in self.position_tags) or (named := self.named(detail, identities, path)) is None:
                continue
            replacement, how = named
            found[id(node)] = SpanRewrite(self.replaced(node, parsed), replacement)
            if how.statement is not None: imported.setdefault(how.statement, {})[how.name] = None
            elif how.created: created.setdefault(how.created, {})[how.name] = None
        source = context.sources_by_file_path[path]
        return (*found.values(), *(ImportedNamesRewrite.of(source, module.body[index], tuple(names)) for index, names in sorted(imported.items())), *((InsertedImportsRewrite.of(module.body[identities.class_names.by_path[path].last_import], {owner: tuple(names) for owner, names in created.items()}),) if created else ()))
    @abstractmethod
    def named(self, detail: tuple[str, ...], identities: DeclaredIdentities, path: str) -> tuple[str, NameImport] | None: raise NotImplementedError
    def replaced(self, node: ast.expr, parsed: ParsedModule) -> ast.expr: return node

@dataclass(frozen=True, kw_only=True)
class ReferenceClassNameOperation(ReferenceNamedClassOperation):
    position_tags: ClassVar[frozenset[str]] = frozenset((ClassNameSpelling.tag,))
    default_rationale: ClassVar[str] = "Name the class object's __name__ instead of spelling the class name."
    NAME_OF_CLASS: ClassVar[str] = '__name__'
    def named(self, detail, identities, path):
        binding, holding, literal = detail[-3:]
        reference = f'{literal}.{self.NAME_OF_CLASS}'
        return (reference, NameImport(literal)) if binding else (reference, NameImport(literal, statement=statement.index)) if (statement := (owners := identities.class_names).importable(path, int(holding), literal)) is not None else (reference, NameImport(literal, created=owner)) if (owner := owners.new_import(path, int(holding), literal)) is not None else None

@dataclass(frozen=True, kw_only=True)
class ReferenceEnumMemberOperation(ReferenceNamedClassOperation):
    position_tags: ClassVar[frozenset[str]] = frozenset((EnumValueSpelling.tag,))
    default_rationale: ClassVar[str] = 'Reference the enum member instead of spelling its value. The value becomes the member its declaration types the position as: ==, hash(), str() and format() answer as before; type(), repr(), pickling and `is` see the member, not the string.'
    def named(self, detail, identities, path):
        _tag, _holding, name, literal = detail
        return None if (member := identities.typed_member(path, name, literal)) is None else (f'{name}.{member.member}', NameImport(name))

@dataclass(frozen=True, kw_only=True)
class ReferenceLookedUpMemberOperation(ReferenceNamedClassOperation):
    position_tags: ClassVar[frozenset[str]] = frozenset((LookupSpelling.tag,))
    default_rationale: ClassVar[str] = 'Name the member class instead of looking it up by its spelling.'
    def named(self, detail, identities, path):
        _tag, receiver, _method, holding, _reads, literal = detail
        return None if (member := identities.own_member(receiver, literal)) is None else None if (how := identities.class_import(path, int(holding), member)) is None else (how.name, how)
    def replaced(self, node, parsed): return parsed.syntax_index.parent_by_node[node]
ReferenceMemberSpellingOperation = declare_record('ReferenceMemberSpellingOperation', [('position_tags', 'ClassVar[frozenset[str]]', frozenset((MemberSpelling.tag,))), ('default_rationale', 'ClassVar[str]', "Reference the declaring class's spelling attribute instead of restating the string literal.")], _bases=(ReferenceNamedClassOperation,), kw_only=True, namespace={'named': lambda self, detail, identities, path: identities.member_spelling_reference(detail, path)})

class DeclarationReferenceFindingRecipeSynthesizer(SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept):
    @classmethod
    def reference_operations(cls) -> tuple[type[DeclarationReferenceOperation], ...]:
        collected: list[type[DeclarationReferenceOperation]] = []
        pending: list[type[DeclarationReferenceOperation]] = list(DeclarationReferenceOperation.__subclasses__())
        while pending:
            if (candidate := pending.pop(0)).position_tags: collected.append(candidate)
            pending.extend(candidate.__subclasses__())
        return tuple(collected)
    @classmethod
    def prewarm_parallel_synthesis(cls, snapshot: CodemodSourceSnapshot, findings: Sequence[RefactorFinding]) -> None:
        if any((isinstance(finding.metrics, DeclarationReferenceMetrics) and finding.metrics.carried_rewrites for finding in findings)): _ = snapshot.declared_identities
    @staticmethod
    def reference_metrics(finding: RefactorFinding) -> DeclarationReferenceMetrics: return metrics if isinstance((metrics := finding.metrics), DeclarationReferenceMetrics) else DeclarationReferenceMetrics()
    def carried(self, finding: RefactorFinding) -> tuple[tuple[type[DeclarationReferenceOperation], tuple[str, ...]], ...]: return tuple(((operation, files) for kind, files in self.reference_metrics(finding).carried_rewrites for operation in self.reference_operations() if kind in operation.position_tags))
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return () if (evidence := finding.primary_evidence) is None else FindingRecipeActionKey.from_finding_file_subjects(finding, tuple(((evidence.file_path, f'<{operation.operation_key()}>') for operation, _files in self.carried(finding))))
    missing_context_reason: ClassVar[str] = 'a declaration reference needs the current source and a primary witness'
    min_evidence_count = 1
    missing_evidence_reason = 'a declaration reference needs the current source and a primary witness'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if not (carried := self.carried(finding)): return self.reference_metrics(finding).uncarried_evaluation(reject=self.rejected_evaluation, cover=self.covered_evaluation)
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-declaration-references', reason="Write the scan's spelled declarations as the references they spell.")
        for operation_type, files in carried:
            for file_path in files:
                operation = operation_type(target=SourceRewriteTarget(file_path=file_path))
                try: rewritten = operation.rewritten_lines(context)
                except SyntaxError as error: return self.rejected_evaluation(f'{operation_type.__name__} on {file_path}: {error}', (NeededInput.SOURCE_CHANGE,))
                except ValueError as error: return self.rejected_evaluation(f'{operation_type.__name__} on {file_path}: {error}', NeedsInput.needs_of(error))
                if not rewritten: return self.rejected_evaluation(f'{operation_type.__name__} no longer rewrites {file_path}', (NeededInput.PROOF,))
                recipe = recipe.with_operation(operation)
        return self.executable_evaluation(recipe)
