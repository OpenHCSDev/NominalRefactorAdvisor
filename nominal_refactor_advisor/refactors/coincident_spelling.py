"""Realign declared-name comparisons onto the family that owns the compared value (BOUND-8).

A consumer that compares one value with ``A.declared_name`` and ``C.declared_name``,
where ``A`` and ``C`` belong to families that share no abstract ancestor, names at
least one class only because its spelling coincides with the value's. When exactly
one of those families has a member for every spelling compared, that family owns
the value: each comparison is retargeted to the owning family's member that
declares the same spelling. The spelling text is unchanged, so behaviour is too.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declared_family import DECLARED_NAME
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_families import TypeArgumentResolver
from nominal_refactor_advisor.refactor_concepts import CoincidentSpellingConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeActionKey,
    FindingRecipeEvaluation,
    FindingRecipeSynthesizer,
)


@dataclass(frozen=True)
class SpelledComparison:
    """One ``X.declared_name`` read inside a comparison: the consumer it sits in,
    the class expression, and the class that expression resolves to."""

    consumer: str
    expression: ast.expr
    symbol: str


@dataclass(frozen=True)
class ModuleSpellings:
    """Every declared-name comparison in one module, resolved by the resolver the
    type-test detectors use, so the detector and the fold agree on what each names."""

    parsed: ParsedModule

    @cached_property
    def resolver(self) -> TypeArgumentResolver:
        return TypeArgumentResolver(self.parsed)

    @cached_property
    def comparisons(self) -> tuple[SpelledComparison, ...]:
        return tuple(self._comparisons())

    def _comparisons(self) -> Iterator[SpelledComparison]:
        index = self.parsed.syntax_index
        for node_index, node in index.indexed_nodes_of_type(ast.Attribute):
            if node.attr != DECLARED_NAME:
                continue
            ancestors = index.ancestor_nodes(node_index)
            if not self.compared(ancestors):
                continue
            names = self.resolver.qualified_names(node.value, self.resolver.scope_at(ancestors))
            if names is None or len(names) != 1:
                continue
            yield SpelledComparison(index.lexical_symbol(node_index), node.value, names[0])

    def in_consumer(self, consumer: str) -> tuple[SpelledComparison, ...]:
        return tuple(comparison for comparison in self.comparisons if comparison.consumer == consumer)

    @staticmethod
    def compared(ancestors: tuple[ast.AST, ...]) -> bool:
        """Whether the read is a side of a comparison, or an element of a tuple that is."""

        match ancestors[-1:], ancestors[-2:-1]:
            case [ast.Compare()], _:
                return True
            case [ast.Tuple()], [ast.Compare()]:
                return True
        return False


@dataclass(frozen=True)
class SpellingOwner:
    """A family that may own a compared value, and its members by the spelling each declares."""

    snapshot: CodemodSourceSnapshot
    family_symbol: str

    @cached_property
    def members(self) -> frozenset[str]:
        index = self.snapshot.compact_class_index
        return frozenset((self.family_symbol, *index.descendant_symbols(self.family_symbol)))

    @cached_property
    def by_spelling(self) -> Mapping[str, str]:
        """Each spelling exactly one member declares, and that member."""

        owners: dict[str, list[str]] = {}
        for symbol in sorted(self.members):
            spelling = declared_spelling(self.snapshot, symbol)
            if spelling is not None:
                owners.setdefault(spelling, []).append(symbol)
        return {spelling: symbols[0] for spelling, symbols in owners.items() if len(symbols) == 1}

    def owner_of(self, symbol: str) -> str:
        """The member spelled as `symbol` is."""

        spelling = declared_spelling(self.snapshot, symbol)
        if spelling is None:
            raise NeedsInput(
                f"`{symbol}` declares no literal `{DECLARED_NAME}`; its spelling is not proved",
                NeededInput.PROOF,
            )
        owner = self.by_spelling.get(spelling)
        if owner is None:
            raise NeedsInput(
                f"`{self.family_symbol}` has no single member spelled {spelling!r} for `{symbol}`",
                NeededInput.SOURCE_CHANGE,
            )
        return owner


def declared_spelling(snapshot: CodemodSourceSnapshot, symbol: str) -> str | None:
    """The literal a class header passes as its declared name, or None."""

    indexed = snapshot.compact_class_index.classes_by_symbol.get(symbol)
    if indexed is None:
        return None
    node = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)
    ).node
    for keyword in node.keywords:
        match keyword:
            case ast.keyword(arg=arg, value=ast.Constant(value=str() as spelling)) if arg == DECLARED_NAME:
                return spelling
    return None


def class_target(snapshot: CodemodSourceSnapshot, symbol: str) -> SourceRewriteTarget:
    indexed = snapshot.compact_class_index.classes_by_symbol[symbol]
    return SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)


@dataclass(frozen=True, kw_only=True)
class RealignCoincidentSpellingOperation(RepositorySourceReprovedOperation):
    """Retarget one module's declared-name comparisons of `coincident` classes onto `family`.

    The target is the module. Every ``C.declared_name`` compared in it, for each
    `coincident` class ``C``, is replaced by the member of `family` whose header
    declares the same literal spelling. Proof: both headers pass the same string
    constant, so every comparison sees the same text. Each consumer that compares
    ``C`` must also compare a member of `family`; a consumer that compares ``C``
    only among its own family keeps meaning ``C`` and refuses the fold. The owning
    member is imported from its own module, and ``C``'s import is dropped once
    nothing else in the module reads it.
    """

    operation_key_value: ClassVar[str] = "realign_coincident_spelling"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    family: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    coincident: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        parsed = snapshot.parsed_module_for_source_path(source_path)
        spellings = ModuleSpellings(parsed)
        owner = SpellingOwner(
            snapshot,
            ResolvedClassTarget.from_rewrite_target(snapshot, self.family).required_symbol(snapshot),
        )
        coincident = frozenset(
            ResolvedClassTarget.from_rewrite_target(snapshot, target).required_symbol(snapshot)
            for target in self.coincident
        )
        realigned = tuple(
            (comparison, owner.owner_of(comparison.symbol))
            for comparison in spellings.comparisons
            if comparison.symbol in coincident
        )
        if not realigned:
            raise NeedsInput(
                f"`{source_path}` compares no declared name of {sorted(coincident)}",
                NeededInput.PROOF,
            )
        for consumer in dict.fromkeys(comparison.consumer for comparison, _member in realigned):
            if not any(other.symbol in owner.members for other in spellings.in_consumer(consumer)):
                raise NeedsInput(
                    f"`{consumer}` compares {sorted(coincident)} without any `{owner.family_symbol}` "
                    "member, so its spelling may be its own family's",
                    NeededInput.SOURCE_CHANGE,
                )
        classes = snapshot.compact_class_index.classes_by_symbol
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[source_path])
        rationale = self.rationale_text(
            f"Comparisons in `{parsed.module_name}` spell `{owner.family_symbol}` members; each names its own member."
        )
        edits: list[NominalSourceEdit] = [
            geometry.nominal_edit(
                file_path=source_path,
                replacements=tuple(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start,
                        end_offset=end,
                        replacement_source=classes[member].simple_name,
                    )
                    for comparison, member in realigned
                    for start, end in (geometry.required_node_offsets(comparison.expression),)
                ),
                rationale=rationale,
            )
        ]
        edits.extend(self.imports(snapshot, spellings, source_path, realigned, rationale))
        return tuple(edits)

    def imports(
        self,
        snapshot: CodemodSourceSnapshot,
        spellings: ModuleSpellings,
        source_path: str,
        realigned: tuple[tuple[SpelledComparison, str], ...],
        rationale: str,
    ) -> Iterator[ModuleImportMutation]:
        """Import each owning member the module does not bind; drop each replaced
        class whose name nothing else in the module reads."""

        classes = snapshot.compact_class_index.classes_by_symbol
        module_scope = spellings.resolver.scope_at(())
        for member in dict.fromkeys(member for _comparison, member in realigned):
            name = classes[member].simple_name
            bound = spellings.resolver.qualified_name(ast.Name(id=name, ctx=ast.Load()), module_scope)
            if bound == member:
                continue
            if bound is not None:
                raise NeedsInput(
                    f"`{name}` is already bound in `{source_path}` to `{bound}`",
                    NeededInput.SOURCE_CHANGE,
                )
            yield from self.required_import_mutations(
                source_path,
                import_source=snapshot.module_import_graph.required_import_source(
                    importing_file_path=source_path,
                    imported_file_path=classes[member].file_path,
                    imported_name=name,
                ),
                default_rationale=rationale,
            )
        replaced = {id(comparison.expression) for comparison, _member in realigned}
        read_names = {
            node.id
            for node in ast.walk(spellings.parsed.module)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and id(node) not in replaced
        }
        orphaned = tuple(
            dict.fromkeys(
                comparison.expression.id
                for comparison, _member in realigned
                if isinstance(comparison.expression, ast.Name)
                and comparison.expression.id not in read_names
            )
        )
        if orphaned:
            yield ModuleImportMutation.remove_bound_names(
                file_path=source_path, names=orphaned, rationale=rationale
            )


class CoincidentSpellingFindingRecipeSynthesizer(
    FindingRecipeSynthesizer,
    CoincidentSpellingConcept,
):
    """Offer `realign_coincident_spelling` when exactly one family spells every name
    a consumer compares; one recipe per module, family and coincident set."""

    def action_keys_for_finding(
        self, finding: RefactorFinding
    ) -> tuple[FindingRecipeActionKey, ...]:
        if not finding.evidence:
            return ()
        site = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding, ((site.file_path, site.symbol),)
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "realigning spellings needs source context and the consumer's location",
                (NeededInput.PROOF,),
            )
        site = finding.evidence[0]
        snapshot = context.execution_snapshot()
        try:
            source_path = SourceRewriteTarget(file_path=site.file_path).required_file_path(
                snapshot.source_index
            )
            spellings = ModuleSpellings(snapshot.parsed_module_for_source_path(source_path))
            compared = frozenset(comparison.symbol for comparison in spellings.in_consumer(site.symbol))
            family = self.owning_family(snapshot, compared)
            operation = RealignCoincidentSpellingOperation(
                target=SourceRewriteTarget(file_path=site.file_path),
                family=class_target(snapshot, family.family_symbol),
                coincident=tuple(
                    class_target(snapshot, symbol)
                    for symbol in sorted(compared - family.members)
                ),
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Name `{family.family_symbol}` members in `{site.symbol}`'s declared-name "
                    "comparisons, where the spelling coincides with another family's."
                ),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    @staticmethod
    def owning_family(snapshot: CodemodSourceSnapshot, compared: frozenset[str]) -> SpellingOwner:
        """The one abstract family, among the compared classes' ancestors, with a
        member for every spelling compared and no covering ancestor of its own."""

        index = snapshot.compact_class_index
        classes = index.classes_by_symbol
        wanted = {declared_spelling(snapshot, symbol) for symbol in compared}
        if not compared or None in wanted:
            raise NeedsInput("a compared class declares no literal spelling", NeededInput.PROOF)
        candidates = {
            ancestor
            for symbol in compared
            for ancestor in index.ancestor_symbols(symbol)
            if ancestor in classes and classes[ancestor].is_abstract
        }
        covering = {
            family: SpellingOwner(snapshot, family)
            for family in sorted(candidates)
            if wanted <= SpellingOwner(snapshot, family).by_spelling.keys()
        }
        topmost = tuple(
            owner
            for family, owner in covering.items()
            if not any(ancestor in covering for ancestor in index.ancestor_symbols(family))
        )
        if len(topmost) != 1:
            raise NeedsInput(
                f"{len(topmost)} families spell every compared name "
                f"({', '.join(owner.family_symbol for owner in topmost) or 'none'})",
                NeededInput.OWNER_PICK,
            )
        return topmost[0]


__all__ = (
    "CoincidentSpellingFindingRecipeSynthesizer",
    "ModuleSpellings",
    "RealignCoincidentSpellingOperation",
    "SpelledComparison",
    "SpellingOwner",
    "class_target",
    "declared_spelling",
)
