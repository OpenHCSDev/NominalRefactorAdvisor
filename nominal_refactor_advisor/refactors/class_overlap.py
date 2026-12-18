from __future__ import annotations

import ast
import re
import builtins
import collections
import dataclasses
import difflib
import inspect
import keyword as keyword_module
import tokenize
import typing
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    field,
    replace,
)
from functools import cached_property
from itertools import chain
from importlib import import_module
from pathlib import Path
from typing import ClassVar, Self, cast

from nominal_refactor_advisor.ast_field_decoders import (
    optional_values,
    statement_start_line,
)
from nominal_refactor_advisor.declared_c3 import BASES_READ_AT_CREATION
from nominal_refactor_advisor.declared_receivers import TYPED_DECODE_METHODS
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.foreign_family import (
    AssignmentStatement,
    FunctionDefinition,
    NestedScope,
)
from nominal_refactor_advisor.probe_owner import InferredReceiverType, ReceiverSpan
from nominal_refactor_advisor.refactors.class_attribute_reads import BasesReaders
from nominal_refactor_advisor.refactors.class_creation import (
    ClassCreationProof,
    MroWalk,
    declared_names,
    installed_class_node,
)
from nominal_refactor_advisor.refactors.class_member_authority import (
    ClassMemberMoveProofContext,
    ClassMemberPromotionStatement,
    ModuleDeclarationRelocation,
)
from nominal_refactor_advisor.finding_recipe_actions import (
    FindingRecipeActionKey,
    ReadOnlyFindingRecipeActionKey,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.ast_projection import (
    SCOPE_DECLARATION_NODES,
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    is_docstring_statement,
)
from nominal_refactor_advisor.class_body import ProvedClassBodyDeclaration
from nominal_refactor_advisor.class_index import (
    PER_CLASS_NAMES,
    BoundNominalReference,
    ClassBodyDeclarationKind,
    CompactClassFamilyIndex,
    CompactDataclassFieldRole,
    CompactIndexedClass,
    CompactNominalBinding,
    CompactNominalBindingKind,
    module_import_aliases,
    native_identity,
)
from nominal_refactor_advisor.class_mro import (
    NativeMroBase,
    namespace_read_native,
    native_declared_names,
    native_root_type,
)
from nominal_refactor_advisor.field_order_reads import DeclaringClass
from nominal_refactor_advisor.class_overlap import (
    AnswersFor,
    ClassOverlapCandidate,
    ClassOverlapMetrics,
    ClassOverlapMove,
    ClassOverlapVerdicts,
    ComposeExisting,
    ExtractMixin,
    PromoteToSharedBase,
    REPORTED,
    SubclassAnswers,
)
from nominal_refactor_advisor.class_references import (
    ClassReferenceRole,
    reads_as_type,
    subclass_test_subject,
)
from nominal_refactor_advisor.class_symbols import referenced_bases
from nominal_refactor_advisor.overlap_receipts import OverlapReceiptKind
from nominal_refactor_advisor.codemod_authority_claims import (
    ast_target_authority_claim_from_target,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassBodySourceAuthority,
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    CodemodPlanDocument,
    RefactorRecipe,
    RefactorRecipeSimulation,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceInsertion,
    SourceTextGeometry,
    SourceTextSpanReplacement,
    TextFileChange,
)
from nominal_refactor_advisor.codemod_statement_source import (
    StatementDeletionSource,
    StatementSource,
)
from nominal_refactor_advisor.lexical_bindings import (
    ImportBoundNameProjection,
    LEXICAL_SCOPE_BINDING_AUTHORITY,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.module_node_index import ScopedImportBindings
from nominal_refactor_advisor.native_declarations import DataclassRuntimeDeclaration
from nominal_refactor_advisor.read_sources import EmbeddedSources, ModuleSource, ReadSource
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.owner_candidates import (
    ComposeExistingOwner,
    ExistingClassOwner,
    HoldSourceOwner,
    HoistingMixinOwner,
    ModuleImportGraph,
    NewMixinOwner,
    NewModuleMixinOwner,
    OwnerCandidate,
    PickedOwner,
    SharedBaseOwner,
    common_package,
)
from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.refactor_concepts import ClassBodyCompositionConcept
from nominal_refactor_advisor.refactors.carrier_fields import (
    CarrierFieldProjection,
    ReplaceFieldsWithCarrierOperation,
)
from nominal_refactor_advisor.refactors.module_move import (
    ImportedNameOwner,
    RelocateSymbolsToModuleOperation,
    RelocateSymbolsToNewModuleOperation,
)
from nominal_refactor_advisor.ast_tools import ModuleAnnotationEvaluationMode
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelSymbolMoveSelection
from nominal_refactor_advisor.declaration_dependencies import DeclarationDependencyProjection
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    SemanticAuthorityKind,
)


TYPING_SELF_QUALIFIED_NAMES: frozenset[str] = frozenset(
    {"typing.Self", "typing_extensions.Self"}
)


def is_typing_self_qualified_name(qualified_name: str) -> bool:
    """Whether `qualified_name` resolves to `typing.Self` or `typing_extensions.Self`."""

    return qualified_name in TYPING_SELF_QUALIFIED_NAMES


class _DataclassFieldDefaultProbe(ShallowAstNodeProbe):
    """Whether an `AnnAssign` value supplies a dataclass default (`= val`, `field(default=...)`,
    `field(default_factory=...)`, or `field(**kwargs)` — NOT `field(repr=False)`)."""

    def __init__(self) -> None:
        self.has_default = True

    def visit_Call(self, node: ast.Call) -> None:
        if ExpressionReference.decoded(node.func).terminal_name != "field":
            return
        keywords = CallKeywords.of(node.keywords)
        if keywords.splats:
            return
        named_names = frozenset(keywords.names)
        self.has_default = bool(
            node.args
            or "default" in named_names
            or "default_factory" in named_names
        )


class _AnnAssignDefaultsProbe(ShallowAstNodeProbe):
    """Collect `{field_name: has_default}` for dataclass `AnnAssign` statements in one class body."""

    def __init__(self) -> None:
        self.defaults_by_name: dict[str, bool] = {}

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if name is None:
            return
        has_default = False
        for value in optional_values(node):
            value_probe = _DataclassFieldDefaultProbe()
            value_probe.visit(value)
            has_default = value_probe.has_default
        self.defaults_by_name[name] = has_default


def _dataclass_mro_breaks_default_order(
    snapshot: CodemodSourceSnapshot,
    mro: tuple[str, ...],
    composer: OverlapClass,
    moved_set: frozenset[str],
) -> bool:
    """Simulate Python `dataclasses` reverse-MRO field collection and report whether any
    positional non-default field ends up after a positional defaulted field."""

    class_index = snapshot.class_overlap_verdicts.class_index
    field_specs: dict[str, tuple[bool, bool]] = {}
    for symbol in reversed(mro):
        if class_index.class_for(symbol) is None:
            continue
        ancestor = (
            composer
            if symbol == composer.symbol
            else OverlapClass.for_symbol(snapshot, symbol)
        )
        if not ancestor.dataclass_options_key:
            continue
        defaults_probe = _AnnAssignDefaultsProbe()
        for statement in ancestor.node.body:
            defaults_probe.visit(statement)
        for declared_field in ancestor.facts.dataclass_declaration.fields:
            if symbol == composer.symbol and declared_field.name in moved_set:
                continue
            field_specs[declared_field.name] = (
                declared_field.binding.allows_positional,
                defaults_probe.defaults_by_name.get(declared_field.name, False),
            )
    seen_positional_default = False
    for allows_positional, has_default in field_specs.values():
        if not allows_positional:
            continue
        if has_default:
            seen_positional_default = True
        elif seen_positional_default:
            return True
    return False


def _composing_breaks_dataclass_default_order(
    snapshot: CodemodSourceSnapshot,
    composer: OverlapClass,
    owners: tuple[OverlapClass, ...],
    moved_fields: tuple[str, ...],
) -> bool:
    """Whether prepending `owners` to `composer`'s bases produces an invalid Python
    dataclass positional field order (non-default after default) on `composer` or a
    dataclass descendant."""

    verdicts = snapshot.class_overlap_verdicts
    owner_symbols = frozenset(owner.symbol for owner in owners)
    existing_bases = tuple(
        base
        for base in verdicts.bases(composer.symbol)
        if base != NativeMroBase.OBJECT.value and base not in owner_symbols
    )
    composed_bases = (*(owner.symbol for owner in owners), *existing_bases)
    overrides = {composer.symbol: composed_bases}
    moved_set = frozenset(moved_fields)
    try:
        post_mro = verdicts.linearized_with(composer.symbol, overrides)
    except (NeedsInput, ValueError):
        return True
    if _dataclass_mro_breaks_default_order(snapshot, post_mro, composer, moved_set):
        return True
    for desc_symbol in verdicts.class_index.descendant_symbols(composer.symbol):
        desc = OverlapClass.for_symbol(snapshot, desc_symbol)
        if not desc.dataclass_options_key:
            continue
        try:
            desc_mro = verdicts.linearized_with(desc_symbol, overrides)
        except (NeedsInput, ValueError):
            return True
        if _dataclass_mro_breaks_default_order(snapshot, desc_mro, composer, moved_set):
            return True
    return False


@dataclass(frozen=True)
class DeclaredIntermediateBaseMixin:
    """Shared declaration identity for codemods introducing a new intermediate base class."""

    base_name: str
    docstring: str
    creation_keywords: tuple[str, ...]

    def class_header_lines(self, parent_spelling: str, indent: str) -> tuple[str, str]:
        """Render the `class Name(Parent, kw=None):` header and docstring line."""

        keywords = "".join(f", {keyword}=None" for keyword in self.creation_keywords)
        return (
            f"class {self.base_name}({parent_spelling}{keywords}):",
            f'{indent}"""{self.docstring}"""',
        )


@dataclass(frozen=True, kw_only=True)
class OverlapClass(ResolvedClassTarget):
    """One class of an overlap: its current source node and its compact facts."""

    facts: CompactIndexedClass

    @staticmethod
    def of(target: ResolvedClassTarget, facts: CompactIndexedClass) -> OverlapClass:
        """The decorator's dataclass arguments, read once, pick the class kind."""

        options = target.dataclass_argument_sources
        if options is None:
            return PlainOverlapClass(
                target_id=target.target_id,
                file_id=target.file_id,
                file_path=target.file_path,
                node_kind=target.node_kind,
                name=target.name,
                qualname=target.qualname,
                line=target.line,
                end_line=target.end_line,
                parameters=target.parameters,
                decorators=target.decorators,
                base_names=target.base_names,
                node=target.node,
                facts=facts,
            )
        return DataclassOverlapClass(
            target_id=target.target_id,
            file_id=target.file_id,
            file_path=target.file_path,
            node_kind=target.node_kind,
            name=target.name,
            qualname=target.qualname,
            line=target.line,
            end_line=target.end_line,
            parameters=target.parameters,
            decorators=target.decorators,
            base_names=target.base_names,
            node=target.node,
            facts=facts,
            options=options,
        )

    @classmethod
    def require(
        cls, snapshot: CodemodSourceSnapshot, reference: SourceRewriteTarget
    ) -> OverlapClass:
        target = ResolvedClassTarget.from_rewrite_target(snapshot, reference)
        symbol = target.required_symbol(snapshot)
        facts = snapshot.class_overlap_verdicts.class_index.class_for(symbol)
        if facts is None:
            raise ValueError(f"Class {target.qualname!r} has no compact class facts")
        return cls.of(target, facts)

    @classmethod
    def for_symbol(cls, snapshot: CodemodSourceSnapshot, symbol: str) -> OverlapClass:
        facts = snapshot.class_overlap_verdicts.class_index.class_for(symbol)
        if facts is None:
            raise ValueError(f"Class {symbol!r} has no compact class facts")
        return cls.require(snapshot, source_rewrite_target(facts))

    @property
    def symbol(self) -> str:
        return self.facts.symbol

    @property
    def header_line(self) -> int:
        """First line of this class declaration, including any leading decorators."""

        return Include.start_line(self.node)

    def header_indentation(self, source: str) -> str:
        """Leading whitespace of this class's first header line in `source`."""

        header = source.splitlines(keepends=True)[self.header_line - 1]
        return header[: len(header) - len(header.lstrip())]

    def declaration(
        self, snapshot: CodemodSourceSnapshot, name: str
    ) -> ProvedClassBodyDeclaration:
        """The class's own declaration of `name`, as the class-body index sees it."""

        declaration = snapshot.class_overlap_verdicts.bodies.declarations_of(
            self.symbol
        ).get(name)
        if declaration is None:
            raise ValueError(f"`{self.qualname}` does not declare `{name}` itself")
        return declaration.require_proved(f"`{self.qualname}.{name}`")

    def resolved_declaration(
        self, snapshot: CodemodSourceSnapshot, name: str
    ) -> ProvedClassBodyDeclaration:
        """The class's resolved declaration of `name` (own or inherited)."""

        own = snapshot.class_overlap_verdicts.bodies.declarations_of(self.symbol).get(
            name
        )
        if own is not None:
            return own.require_proved(f"`{self.qualname}.{name}`")
        resolved = snapshot.class_overlap_verdicts.resolved_declarations(
            self.symbol
        ).get(name)
        if resolved is None:
            raise ValueError(f"`{self.qualname}` does not resolve `{name}`")
        return resolved.declaration.require_proved(f"`{self.qualname}.{name}`")

    def resolved_dataclass_field_names(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[str, ...]:
        """Dataclass fields contributed by this class and its scanned dataclass
        ancestors in Python's reverse-MRO collection order."""

        verdicts = snapshot.class_overlap_verdicts
        class_index = verdicts.class_index
        fields: list[str] = []
        for symbol in reversed(verdicts.linearized(self.symbol)):
            if class_index.class_for(symbol) is None:
                continue
            ancestor = (
                self
                if symbol == self.symbol
                else OverlapClass.for_symbol(snapshot, symbol)
            )
            if ancestor.dataclass_options_key:
                fields.extend(ancestor.own_field_names)
        return tuple(dict.fromkeys(fields))

    def attribute_docstring(self, statement: ast.stmt) -> ast.Expr | None:
        """The string statement right after a field, which documents it."""

        if not isinstance(statement, (ast.AnnAssign, ast.Assign)):
            return None
        body = self.node.body
        index = next(position for position, member in enumerate(body) if member is statement)
        following = body[index + 1] if index + 1 < len(body) else None
        return following if following is not None and is_docstring_statement(following) else None

    def documentation(self, name: str) -> str | None:
        """What the class documents a member with: a definition's own docstring,
        or the string statement after a field."""

        for statement in self.node.body:
            if name not in declared_names(statement):
                continue
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return ast.get_docstring(statement, clean=False)
            documented = self.attribute_docstring(statement)
            return None if documented is None else cast(ast.Constant, documented.value).value
        return None

    def statements_declaring(self, names: Iterable[str]) -> tuple[ast.stmt, ...]:
        """The body statements that declare exactly these names, each wholly."""

        wanted = frozenset(names)
        statements: list[ast.stmt] = []
        found: set[str] = set()
        for statement in self.node.body:
            bound = declared_names(statement)
            if not bound & wanted:
                continue
            if not bound <= wanted:
                raise NeedsInput(
                    f"`{self.qualname}` binds {sorted(bound - wanted)} in the same "
                    "statement as a moved declaration", NeededInput.SOURCE_CHANGE
                )
            statements.append(statement)
            found |= bound
        if found != wanted:
            raise ValueError(
                f"`{self.qualname}` has no statement for {sorted(wanted - found)}"
            )
        return tuple(statements)

    @property
    def own_field_names(self) -> tuple[str, ...]:
        """The class's own dataclass fields in declaration order; ClassVars excluded."""

        names = self.facts.own_dataclass_field_names
        if names is None:
            unplaced = [
                field.name
                for field in self.facts.dataclass_declaration.fields
                if not field.role.has_known_field_position
            ]
            raise NeedsInput(
                f"`{self.qualname}` has {unplaced} with no known field position", NeededInput.PROOF
            )
        return names

    def _require_single_decorator(self) -> None:
        decorators = self.node.decorator_list
        if len(decorators) > 1:
            raise NeedsInput(f"`{self.qualname}` has {len(decorators)} decorators", NeededInput.PROOF)

    @property
    def lays_out_instance_dict(self) -> bool:
        """Its instances get a `__dict__` from it: it neither declares
        `__slots__` nor is a slotted dataclass."""

        return self.option("slots") != "True" and not any(
            isinstance(statement, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "__slots__" for target in statement.targets)
            for statement in self.node.body
        )

    def require_dataclass_base(self, base: OverlapClass, moved: Iterable[str]) -> None:
        """Composing `base` for the `moved` declarations leaves this class's
        generated methods, its frozenness and its instance layout as they were.

        A dataclass collects fields and generated methods only from dataclass
        bases, so a plain base serves any class, dataclass or not, unless the
        move takes one of the class's own fields into it: that field would stop
        being one.
        """

        layout_changes = base.lays_out_instance_dict and not self.lays_out_instance_dict
        if not base.dataclass_options_key:
            taken = (
                sorted(frozenset(moved) & frozenset(self.own_field_names))
                if self.dataclass_options_key
                else ()
            )
            if taken:
                raise NeedsInput(
                    f"`{base.qualname}` is no dataclass, so moving {taken} into it ends "
                    f"them as fields of `{self.qualname}`",
                    NeededInput.SOURCE_CHANGE,
                )
            if layout_changes:
                raise NeedsInput(
                    f"`{base.qualname}` gives slotted `{self.qualname}` an instance `__dict__`",
                    NeededInput.SOURCE_CHANGE,
                )
            return
        if not self.dataclass_options_key or any(
            not role.base_serves(base.option(name), self.option(name))
            for name, role in DATACLASS_OPTION_ROLES.items()
        ) or layout_changes:
            raise NeedsInput(
                f"`{base.qualname}` and `{self.qualname}` differ as dataclasses",
                NeededInput.SOURCE_CHANGE,
            )

    def preserves_dataclass_kw_only_from(
        self,
        snapshot: CodemodSourceSnapshot,
        owners: tuple[OverlapClass, ...],
        moved_fields: tuple[str, ...],
    ) -> bool:
        """Whether composing `owners` preserves this dataclass's keyword-only contract
        and Python `dataclasses` non-default-after-default positional field ordering
        when field order (`before == after`) is unchanged."""

        if not moved_fields:
            return True
        if _composing_breaks_dataclass_default_order(
            snapshot, self, owners, moved_fields
        ):
            return False
        moved_set = frozenset(moved_fields)
        if all(owner.option("kw_only") == self.option("kw_only") for owner in owners):
            if not self.facts.dataclass_declaration.moves_keyword_only_field(moved_fields):
                return True
            if self.option("kw_only") == "True" and all(
                not field.binding.allows_positional
                for owner in owners
                for field in owner.facts.dataclass_declaration.fields
                if field.name in moved_set
            ):
                return True
            return False
        if self.option("kw_only") != "True" or any(
            owner.option("kw_only") == "True" for owner in owners
        ):
            return False
        verdicts = snapshot.class_overlap_verdicts
        class_index = verdicts.class_index
        if any(
            OverlapClass.for_symbol(
                snapshot, symbol
            ).facts.dataclass_declaration.generates_construction
            and OverlapClass.for_symbol(snapshot, symbol).option("kw_only") != "True"
            for symbol in class_index.descendant_symbols(self.symbol)
        ):
            return False
        return True

    @property
    def dataclass_options_key(self) -> tuple[tuple[str, ...], ...]:
        """The dataclass decorator's arguments, if decorated, for kind comparison."""
        self._require_single_decorator()
        return self._checked_dataclass_options_key()

    @abstractmethod
    def _checked_dataclass_options_key(self) -> tuple[tuple[str, ...], ...]:
        raise NotImplementedError

    @abstractmethod
    def keyword_only_composed_by(
        self, composition: ClassComposition
    ) -> KeywordOnlyComposition | None:
        """The keyword-only proof composing this class needs; a plain class has
        no field order, so it needs none."""
        raise NotImplementedError

    @abstractmethod
    def require_order_kept_by(self, composition: CoveringComposition) -> None:
        """Composing the covering owners keeps this composer's field order; a
        plain class has none."""
        raise NotImplementedError

    @abstractmethod
    def require_construction_extended_by(self, extension: OwnerExtension) -> None:
        """Every construction of this owner's family still binds once the
        extension adds its members; a plain class binds no fields."""
        raise NotImplementedError

    @abstractmethod
    def require_accepts_moved_fields(self, frozen: str) -> None:
        """As a fold base, this class can hold the moved fields with this frozen-ness."""
        raise NotImplementedError

    @abstractmethod
    def decorator_edits_for(
        self, fold: BaseFold, indentation: str, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        """The edits that make this fold base a dataclass, if it is not one."""
        raise NotImplementedError

    @abstractmethod
    def option(self, name: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def require_dataclass(self) -> None:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class PlainOverlapClass(OverlapClass):
    """An overlap class with no dataclass decorator."""

    def _checked_dataclass_options_key(self) -> tuple[tuple[str, ...], ...]:
        if self.node.decorator_list:
            raise NeedsInput(f"`{self.qualname}` has a non-dataclass decorator", NeededInput.PROOF)
        return ()

    def keyword_only_composed_by(
        self, composition: ClassComposition
    ) -> KeywordOnlyComposition | None:
        self.dataclass_options_key
        return None

    def require_order_kept_by(self, composition: CoveringComposition) -> None:
        self.dataclass_options_key

    def require_construction_extended_by(self, extension: OwnerExtension) -> None:
        self.dataclass_options_key

    def decorator_edits_for(
        self, fold: BaseFold, indentation: str, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        self.dataclass_options_key
        return (
            SourceInsertion(
                file_path=self.file_path,
                insertion_line=self.node.lineno,
                inserted_lines=(
                    f"{indentation}@dataclass(frozen={fold.frozen}, kw_only=True)\n",
                ),
                enclosing_header_lines=(self.node.lineno,),
                rationale=rationale,
            ),
            *fold.dataclass_import_edits(rationale),
        )

    def require_accepts_moved_fields(self, frozen: str) -> None:
        self.dataclass_options_key
        if any(isinstance(statement, ast.AnnAssign) for statement in self.node.body):
            raise NeedsInput(
                f"`{self.qualname}` annotates names that would become fields", NeededInput.SOURCE_CHANGE
            )

    def option(self, name: str) -> str:
        self.dataclass_options_key
        return "False"

    def require_dataclass(self) -> None:
        self.dataclass_options_key
        raise NeedsInput(f"`{self.qualname}` is not a dataclass", NeededInput.SOURCE_CHANGE)


@dataclass(frozen=True, kw_only=True)
class DataclassOverlapClass(OverlapClass):
    """An overlap class decorated `@dataclass(...)`, with its argument sources."""

    options: tuple[str, ...]

    def _checked_dataclass_options_key(self) -> tuple[tuple[str, ...], ...]:
        return (self.options,)

    def keyword_only_composed_by(
        self, composition: ClassComposition
    ) -> KeywordOnlyComposition | None:
        self._require_single_decorator()
        return composition.dataclass_keyword_only()

    def require_order_kept_by(self, composition: CoveringComposition) -> None:
        self._require_single_decorator()
        composition.require_dataclass_order(self)

    def require_construction_extended_by(self, extension: OwnerExtension) -> None:
        self._require_single_decorator()
        extension.require_dataclass_construction()

    def decorator_edits_for(
        self, fold: BaseFold, indentation: str, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        self._require_single_decorator()
        return ()

    def require_accepts_moved_fields(self, frozen: str) -> None:
        if self.option("kw_only") != "True" or self.option("frozen") != frozen:
            raise NeedsInput(f"`{self.qualname}` is a dataclass of another kind", NeededInput.SOURCE_CHANGE)

    def option(self, name: str) -> str:
        self._require_single_decorator()
        for option in self.options:
            key, separator, value = option.partition("=")
            if separator and key.strip() == name:
                return value.strip()
        return DATACLASS_OPTION_DEFAULTS.get(name, "False")

    def require_dataclass(self) -> None:
        self._require_single_decorator()


def source_rewrite_target(indexed_class: CompactIndexedClass) -> SourceRewriteTarget:
    return SourceRewriteTarget(
        file_path=indexed_class.file_path, qualname=indexed_class.qualname
    )


class DataclassOptionRole(ABC):
    """What one `dataclass` option means to a class that inherits a dataclass base.

    The subclass's own decorator decides its methods, except one it does not
    generate: that it inherits. So a base serves a composer only if every method
    the base generates the composer generates too, the two agree on what Python
    requires them to share, and the base adds no instance `__dict__` to a
    composer that has none.
    """

    @abstractmethod
    def base_serves(self, base_value: str, composer_value: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def mixin_value(self, name: str, values: frozenset[str]) -> str:
        """The value a new mixin declares, given every composer's."""
        raise NotImplementedError


class GeneratedMethodOption(DataclassOptionRole):
    """`init`, `repr`, `eq`, ...: a method the decorator writes on its own class."""

    def base_serves(self, base_value: str, composer_value: str) -> bool:
        return base_value in ("False", composer_value)

    def mixin_value(self, name: str, values: frozenset[str]) -> str:
        (value,) = values if len(values) == 1 else ("False",)
        return value


class SharedOption(DataclassOptionRole):
    """`frozen`: Python refuses a frozen dataclass over a non-frozen dataclass base
    and the reverse."""

    def base_serves(self, base_value: str, composer_value: str) -> bool:
        return base_value == composer_value

    def mixin_value(self, name: str, values: frozenset[str]) -> str:
        if len(values) != 1:
            raise NeedsInput(
                f"the composers differ in `{name}` ({', '.join(sorted(values))}): "
                "Python lets no dataclass serve both as a base",
                NeededInput.SOURCE_CHANGE,
            )
        (value,) = values
        return value


class OwnLayoutOption(DataclassOptionRole):
    """`kw_only`, `slots`, `weakref_slot`: each class's own fields and layout.
    Field order has its own proof and the layout is compared as a whole; a new
    mixin lays out nothing and gets its keyword-only-ness from that proof."""

    def base_serves(self, base_value: str, composer_value: str) -> bool:
        return True

    def mixin_value(self, name: str, values: frozenset[str]) -> str:
        return DATACLASS_OPTION_DEFAULTS[name]


DATACLASS_OPTION_DEFAULTS: dict[str, str] = {
    name: repr(parameter.default)
    for name, parameter in inspect.signature(dataclass).parameters.items()
    if parameter.kind is parameter.KEYWORD_ONLY
}
"""Each `dataclass` option with the value its own signature gives an unwritten one."""

DATACLASS_OPTION_ROLES: dict[str, DataclassOptionRole] = {
    name: {
        "frozen": SharedOption(),
        "kw_only": OwnLayoutOption(),
        "slots": OwnLayoutOption(),
        "weakref_slot": OwnLayoutOption(),
    }.get(name, GeneratedMethodOption())
    for name in DATACLASS_OPTION_DEFAULTS
}


@dataclass(frozen=True)
class RestatedDeclarations:
    """Declarations a restating class makes exactly as a source class does.

    Equal means equal class-body normal form: kind, name, syntax and the
    declaration every free name is bound to.
    """

    source: OverlapClass
    restating: OverlapClass
    names: tuple[str, ...]

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        source: OverlapClass,
        restating: OverlapClass,
        names: Iterable[str],
    ) -> Self:
        names = tuple(names)
        if not names:
            raise ValueError("A restatement needs at least one declaration")
        for name in names:
            if name.startswith("__") and not name.endswith("__"):
                raise NeedsInput(f"`{name}` is name-mangled by its owner", NeededInput.PROOF)
            mine = source.resolved_declaration(snapshot, name)
            theirs = restating.declaration(snapshot, name)
            if not mine.same_declaration_as(theirs):
                raise NeedsInput(
                    f"`{restating.qualname}.{name}` differs from "
                    f"`{source.qualname}.{name}`", NeededInput.SOURCE_CHANGE
                )
        return cls(source, restating, names)

    @cached_property
    def deleted_names(self) -> tuple[str, ...]:
        """The restated names the restating class stops declaring: all but the
        ones class creation reads from each class's own body."""

        return tuple(name for name in self.names if name not in PER_CLASS_NAMES)

    @cached_property
    def statements(self) -> tuple[ast.stmt, ...]:
        return self.restating.statements_declaring(self.deleted_names)

    @cached_property
    def written_statements(self) -> tuple[ast.stmt, ...]:
        """The statements as written: each field followed by the docstring after it,
        which moves and goes with the field."""

        return tuple(
            written
            for statement in self.statements
            for written in (statement, self.restating.attribute_docstring(statement))
            if written is not None
        )

    def member_sources(
        self, snapshot: CodemodSourceSnapshot, indentation: str, documentation: KeptDocumentation
    ) -> tuple[tuple[str, bool], ...]:
        """Each moved statement as the restating class writes it, into `indentation`,
        carrying the docstring `documentation` keeps and no other; each with whether
        it is a function, which a blank line separates from what comes before."""

        source = snapshot.sources_by_file_path[self.restating.file_path]
        members: list[tuple[str, bool]] = []
        for statement in self.statements:
            keeps = documentation.kept(min(declared_names(statement))) is not None
            written = StatementSource(source=source, node=statement).member_source(indentation)
            function = isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                members.append((written if keeps else self.undocumented(source, statement, written), function))
                continue
            members.append((written, function))
            literal = self.restating.attribute_docstring(statement)
            if keeps and literal is not None:
                members.append((StatementSource(source=source, node=literal).member_source(indentation), False))
        return tuple(members)

    def undocumented(
        self, source: str, statement: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, written: str
    ) -> str:
        """`written`, the rendering of `statement` from its first decorator, without
        its own docstring; `...` stands for a body that was only the docstring."""

        docstring, *rest = statement.body
        if not is_docstring_statement(docstring):
            return written
        lines = source.splitlines(keepends=True)
        before = lines[docstring.lineno - 1].encode()[: docstring.col_offset].decode()
        after = lines[cast(int, docstring.end_lineno) - 1].encode()[cast(int, docstring.end_col_offset) :].decode()
        if before.strip() or after.strip():
            raise NeedsInput(
                f"`{self.restating.qualname}.{statement.name}`'s docstring shares a line with "
                "other source: put it on lines of its own", NeededInput.SOURCE_CHANGE
            )
        first_line = statement_start_line(statement)
        rendered = written.splitlines(keepends=True)
        start, end = docstring.lineno - first_line, cast(int, docstring.end_lineno) - first_line + 1
        while rest and end < len(rendered) and not rendered[end].strip():
            end += 1
        indentation = rendered[start][: len(rendered[start]) - len(rendered[start].lstrip())]
        return "".join((*rendered[:start], *(() if rest else (f"{indentation}...\n",)), *rendered[end:]))

    _NO_SET_NAME_BASES: ClassVar[frozenset[str]] = frozenset(
        (
            "typing.NamedTuple",
            "builtins.object",
            "builtins.tuple",
            "builtins.int",
            "builtins.float",
            "builtins.str",
            "builtins.bytes",
            "builtins.frozenset",
            "builtins.bool",
        )
    )

    @staticmethod
    def _class_ast_node(snapshot: CodemodSourceSnapshot, indexed: CompactIndexedClass) -> ast.ClassDef:
        if snapshot.class_overlap_verdicts.class_index.class_for(indexed.symbol) is None:
            return installed_class_node(indexed)
        return ResolvedClassTarget.from_rewrite_target(
            snapshot,
            SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname),
        ).node

    @staticmethod
    def _own_returns(function: ast.FunctionDef) -> list[ast.Return]:
        """Collect `ast.Return` nodes belonging to `function`'s own scope (skipping nested defs/classes/lambdas)."""
        returns: list[ast.Return] = []
        pending: list[ast.AST] = list(function.body)
        while pending:
            current = pending.pop()
            if isinstance(current, NestedScope.members):
                continue
            if isinstance(current, ast.Return):
                returns.append(current)
            pending.extend(ast.iter_child_nodes(current))
        return returns

    @classmethod
    def _is_self_constructing_classmethod(
        cls, snapshot: CodemodSourceSnapshot, owner: CompactIndexedClass, method_name: str
    ) -> bool:
        """Whether `owner.method_name` is a `@classmethod` whose every return in its own
        scope constructs and returns `cls(...)` without rebinding `cls`."""
        class_def = cls._class_ast_node(snapshot, owner)
        method = next(
            (
                stmt
                for stmt in class_def.body
                if isinstance(stmt, ast.FunctionDef) and stmt.name == method_name
            ),
            None,
        )
        if method is None:
            return False
        if not any(
            isinstance(dec, ast.Name) and dec.id == "classmethod"
            for dec in method.decorator_list
        ):
            return False
        params = (*method.args.posonlyargs, *method.args.args)
        if not params:
            return False
        cls_param = params[0].arg
        # Refuse if `cls_param` is rebound anywhere in the method body.
        for node in ast.walk(method):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == cls_param:
                return False
        returns = cls._own_returns(method)
        if not returns:
            return False
        return all(
            isinstance(ret.value, ast.Call)
            and isinstance(ret.value.func, ast.Name)
            and ret.value.func.id == cls_param
            for ret in returns
        )

    @classmethod
    def _constructed_class_symbol(
        cls,
        snapshot: CodemodSourceSnapshot,
        resolver,
        callee: ast.AST,
    ) -> str | None:
        """Resolve the class symbol whose instance `callee(...)` constructs: either a direct
        scanned/installed class call or a `@classmethod` constructor returning `cls(...)`."""
        verdicts = snapshot.class_overlap_verdicts
        direct = resolver.symbol_for_node(callee) or resolver.imported_name_for_node(callee)
        if direct is not None and (
            verdicts.ancestor(direct) is not None or native_root_type(direct) is not None
        ):
            return direct
        if isinstance(callee, ast.Attribute):
            owner_symbol = resolver.symbol_for_node(callee.value) or resolver.imported_name_for_node(callee.value)
            if owner_symbol is not None:
                owner = verdicts.ancestor(owner_symbol)
                if owner is not None and cls._is_self_constructing_classmethod(snapshot, owner, callee.attr):
                    return owner.symbol
        return None

    @classmethod
    def _require_class_has_no_set_name(cls, snapshot: CodemodSourceSnapshot, symbol: str) -> None:
        """Prove `symbol` and every ancestor in its closed MRO declare no `__set_name__`."""
        verdicts = snapshot.class_overlap_verdicts
        pending = [symbol]
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in cls._NO_SET_NAME_BASES:
                continue
            native = native_root_type(current)
            if native is not None:
                if hasattr(native, "__set_name__"):
                    raise NeedsInput(
                        f"`{symbol}` learns its owner class through `__set_name__`", NeededInput.PROOF
                    )
                continue
            indexed = verdicts.ancestor(current)
            if indexed is None or not indexed.base_references_are_complete:
                raise NeedsInput(f"`{symbol}` has an open MRO", NeededInput.PROOF)
            if not indexed.class_decorators_are_promotion_safe:
                raise NeedsInput(f"`{symbol}` has a class decorator NRA cannot prove free of `__set_name__`", NeededInput.PROOF)
            if any(
                declaration.name == "__set_name__"
                for declaration in indexed.body_declarations
            ):
                raise NeedsInput(
                    f"`{symbol}` learns its owner class through `__set_name__`", NeededInput.PROOF
                )
            for ref in indexed.base_references:
                pending.append(ref.qualified_name)

    def require_no_owner_bound_values(self, snapshot: CodemodSourceSnapshot) -> None:
        """A value built by a class with `__set_name__` learns the class it sits in.

        Moving it changes which class that hook receives, so a moved value that
        calls anything is admitted only when the callee constructs a class (directly
        or via a `@classmethod` returning `cls(...)`) whose whole ancestor graph is
        closed (scanned, installed, or known builtin/NamedTuple base) and declares no
        `__set_name__`. `dataclasses.field` is also admitted: the dataclass decorator
        consumes its `Field`, whose own `__set_name__` only forwards to its `default`,
        and a default that calls anything is a call this walk checks.
        """

        resolver = snapshot.class_reference_resolver_for_source_path(
            self.restating.file_path
        ).reference_resolution
        for statement in self.statements:
            assigned = AssignmentStatement.decoded(statement)
            value = None if assigned is None else assigned.value
            for call in () if value is None else ast.walk(value):
                if not isinstance(call, ast.Call):
                    continue
                callee = (
                    call.func.value if isinstance(call.func, ast.Subscript) else call.func
                )
                if DataclassRuntimeDeclaration.FIELD.matches(
                    resolver.imported_name_for_node(callee)
                ):
                    continue
                symbol = self._constructed_class_symbol(snapshot, resolver, callee)
                if symbol is None:
                    raise NeedsInput(
                        f"`{ast.unparse(call.func)}` builds a moved value; "
                        "its callee is no indexed class", NeededInput.PROOF
                    )
                self._require_class_has_no_set_name(snapshot, symbol)


@dataclass(frozen=True)
class KeptDocumentation:
    """The docstring each member keeps when one copy replaces several classes' copies.

    Declarations are judged equal without their docstrings, so the copies a move
    replaces can be documented differently. An existing owner keeps its own copy,
    docstring and all. A copy written anew keeps a docstring only when every copy
    carries it, worded the same: one only some copies carry, or worded otherwise,
    describes one class's copy, and the shared declaration keeps only what every
    copy agrees on. Each docstring the kept copy does not carry is dropped, and the
    step's rationale names it, so whoever picked the owner sees what went.
    """

    copies: tuple[OverlapClass, ...]
    """Every class whose copy is replaced; for a copy written anew, the copy written is one."""
    names: tuple[str, ...]
    owner: OverlapClass | None = None
    """The existing owner whose own copy stays, or none when the copy is written anew."""

    @classmethod
    def composing(cls, restated: RestatedDeclarations) -> Self:
        """The restating class composes the existing class it restates, which keeps its copy."""

        return cls((restated.restating,), restated.deleted_names, restated.source)

    def kept(self, name: str) -> str | None:
        if self.owner is not None:
            return self.owner.documentation(name)
        text, *others = {copy.documentation(name) for copy in self.copies}
        return None if others else text

    @cached_property
    def dropped(self) -> tuple[str, ...]:
        return tuple(
            f"{copy.qualname}.{name}"
            for name in self.names
            for copy in self.copies
            if (text := copy.documentation(name)) is not None and text != self.kept(name)
        )

    def rationale(self, rationale: str) -> str:
        return " ".join(
            (
                rationale,
                *(f"Drops the docstring of `{qualname}`, which the kept copy does not carry." for qualname in self.dropped),
            )
        )


@dataclass(frozen=True)
class ClassReferenceSite:
    """One read of a class in the repository and the syntax around it."""

    source: ReadSource
    node: ast.expr
    parent: ast.AST | None
    role: ClassReferenceRole
    is_annotation: bool
    is_base: bool
    symbol: str
    """The class the read resolves to."""
    tested_subclass: str | None
    """For an `issubclass` test, the scanned class it asks about."""

    @property
    def file_path(self) -> str:
        return self.source.file_path

    @property
    def location(self) -> str:
        return f"{self.file_path}:{self.source.line_of(self.node)}"

    @property
    def enclosing_statement(self) -> ast.stmt:
        """The statement in the same parsed source that contains this read."""

        node: ast.AST = self.node
        parents = self.source.parsed_module.syntax_index.parent_by_node
        while not isinstance(node, ast.stmt):
            node = parents[node]
        return node


@dataclass(frozen=True)
class KeywordBinders:
    """Which calls a class handed on as a value reaches only to be built by field
    name, or never built.

    A callee the repository declares a keyword binder (`keyword-binders`) is one:
    an encoder, a decoder, a query binding its filters. So is a scanned top-level
    function whose parameter the class binds is only compared, tested as a type,
    or handed to a keyword binder in turn. The class may travel inside a type
    form (`tuple[X, ...]`), as a decoder's target does.
    """

    snapshot: CodemodSourceSnapshot
    _dataclass_field_cache: dict[tuple[str, str], bool] = field(default_factory=dict, repr=False, compare=False)
    DEPTH: ClassVar[int] = 8
    SUPER: ClassVar[str] = f"{builtins.__name__}.{super.__name__}"
    """`super(C, obj)` reads `C`'s MRO to look names up; it never calls `C`."""
    DATACLASS_READERS: ClassVar[frozenset[str]] = frozenset(
        (
            f"{dataclasses.__name__}.{dataclasses.fields.__name__}",
            f"{dataclasses.__name__}.{dataclasses.is_dataclass.__name__}",
            f"{typing.__name__}.{typing.get_type_hints.__name__}",
        )
    )
    """Stdlib introspection functions that inspect `C` without constructing it."""
    DATACLASS_FIELD: ClassVar[str] = f"{dataclasses.__name__}.{dataclasses.field.__name__}"
    """`dataclasses.field(default_factory=C)` invokes `C()` with zero arguments."""
    DEFAULTDICT: ClassVar[str] = f"{collections.__name__}.{collections.defaultdict.__name__}"
    """`collections.defaultdict(C)` invokes `C()` with zero arguments on missing keys."""
    KEYWORD_DECODERS: ClassVar[frozenset[str]] = TYPED_DECODE_METHODS
    """External nominal decoders whose `decode(target, data)` constructs dataclasses strictly by keyword."""

    @staticmethod
    def receiving_call(site: ClassReferenceSite) -> tuple[ast.Call, ast.expr] | None:
        """The call the class is handed to, with the argument that carries it:
        directly, inside a type form (`tuple[X, ...]`), or by keyword."""

        module = site.source.parsed_module
        parents = module.syntax_index.parent_index
        argument: ast.AST = site.node
        parent = parents.get(argument)
        while isinstance(parent, ast.Tuple) or (
            isinstance(parent, ast.Subscript) and parent.slice is argument
        ):
            argument, parent = parent, parents.get(parent)
        if isinstance(parent, ast.keyword):
            argument, parent = parent.value, parents.get(parent)
        if isinstance(parent, ast.Call) and isinstance(argument, ast.expr) and argument is not parent.func:
            return parent, argument
        return None

    def _is_unreferenced_module_alias(self, site: ClassReferenceSite) -> bool:
        """True when `site` is the RHS of a top-level `Alias = Cls` statement whose
        alias name has no read, attribute lookup, or import anywhere in the scanned tree."""

        module = site.source.parsed_module
        parent = module.syntax_index.parent_index.get(site.node)
        if not (
            isinstance(parent, ast.Assign)
            and parent.value is site.node
            and len(parent.targets) == 1
            and isinstance(parent.targets[0], ast.Name)
            and parent in module.module.body
        ):
            return False
        alias_name = parent.targets[0].id
        for parsed in self.snapshot.parsed_modules:
            if alias_name not in parsed.source and parsed.file_path != module.file_path:
                continue
            for node in ast.walk(parsed.module):
                match node:
                    case ast.Name(id=name, ctx=ast.Load()) if name == alias_name:
                        return False
                    case ast.Attribute(attr=attr) if attr == alias_name:
                        return False
                    case ast.ImportFrom(names=names):
                        if any(imported.name in (alias_name, "*") for imported in names):
                            return False
                    case ast.Constant(value=val) if (
                        parsed.file_path == module.file_path
                        and isinstance(val, str)
                        and val == alias_name
                    ):
                        return False
        return True

    def binds_by_keyword(self, site: ClassReferenceSite) -> bool:
        if self._is_unreferenced_module_alias(site):
            return True
        received = self.receiving_call(site)
        return received is not None and self.call_binds_by_keyword(site.source.parsed_module, *received, 0)

    @cached_property
    def _parsed_by_path(self) -> dict[str, ParsedModule]:
        return {parsed.file_path: parsed for parsed in self.snapshot.parsed_modules}

    @cached_property
    def _scanned_method_names(self) -> frozenset[str]:
        class_index = self.snapshot.class_overlap_verdicts.class_index
        return frozenset(
            name
            for cls in class_index.classes_by_symbol.values()
            for name in cls.method_names
        )

    def _method_declaration_node(
        self, declaring_symbol: str, method_name: str
    ) -> tuple[ParsedModule, ast.FunctionDef | ast.AsyncFunctionDef] | None:
        class_index = self.snapshot.class_overlap_verdicts.class_index
        declaring_class = class_index.class_for(declaring_symbol)
        if declaring_class is None:
            return None
        declaring_module = self._parsed_by_path.get(declaring_class.file_path)
        if declaring_module is None:
            return None
        class_node = next(
            (
                node
                for node in ast.walk(declaring_module.module)
                if isinstance(node, ast.ClassDef)
                and node.name == declaring_class.simple_name
                and node.lineno == declaring_class.line
            ),
            None,
        )
        if class_node is None:
            return None
        for statement in class_node.body:
            if (
                isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                and statement.name == method_name
            ):
                return declaring_module, statement
        return None

    @staticmethod
    def _is_transparent_decorator(decorator: ast.expr) -> str | None:
        match decorator:
            case ast.Name(id=name) if name in (
                "classmethod",
                "staticmethod",
                "abstractmethod",
                "override",
                "cache",
                "lru_cache",
            ):
                return name
            case ast.Attribute(value=ast.Name(id="abc"), attr="abstractmethod"):
                return "abstractmethod"
            case ast.Attribute(value=ast.Name(id="typing"), attr="override"):
                return "override"
            case ast.Attribute(value=ast.Name(id="functools"), attr=attr) if attr in ("cache", "lru_cache"):
                return attr
            case ast.Call(func=ast.Name(id="lru_cache")):
                return "lru_cache"
            case ast.Call(func=ast.Attribute(value=ast.Name(id="functools"), attr="lru_cache")):
                return "lru_cache"
            case _:
                return None

    def _scanned_callable(
        self, qualified_name: str
    ) -> tuple[ParsedModule, ast.FunctionDef | ast.AsyncFunctionDef, bool, str | None] | None:
        """Resolve a scanned top-level function or classmethod/staticmethod.

        Returns `(declaring_module, function_node, skips_first_parameter, owner_class)`.
        """

        owner, _, name = qualified_name.rpartition(".")
        if not owner or not name:
            return None
        for parsed in self.snapshot.parsed_modules:
            if parsed.module_name == owner:
                for statement in parsed.module.body:
                    if (
                        isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and statement.name == name
                    ):
                        if any(
                            self._is_transparent_decorator(dec) is None
                            for dec in statement.decorator_list
                        ):
                            return None
                        return parsed, statement, False, None
                break
        class_index = self.snapshot.class_overlap_verdicts.class_index
        if class_index.class_for(owner) is None:
            return None
        declaring = class_index.declared_member(owner, name).answer(DeclaringClass())
        if len(declaring) != 1:
            return None
        method_decl = self._method_declaration_node(declaring[0], name)
        if method_decl is None:
            return None
        declaring_module, statement = method_decl
        decorator_kinds: set[str] = set()
        for dec in statement.decorator_list:
            kind = self._is_transparent_decorator(dec)
            if kind is None:
                return None
            decorator_kinds.add(kind)
        if classmethod.__name__ in decorator_kinds:
            return declaring_module, statement, True, owner
        if staticmethod.__name__ in decorator_kinds:
            return declaring_module, statement, False, None
        return None

    def _scanned_instance_methods(
        self, module: ParsedModule, call: ast.Call
    ) -> tuple[tuple[ParsedModule, ast.FunctionDef | ast.AsyncFunctionDef, bool], ...] | None:
        """Resolve every concrete scanned implementation of `receiver.method(...)`."""

        if not isinstance(call.func, ast.Attribute):
            return None
        method_name = call.func.attr
        if method_name not in self._scanned_method_names:
            return None
        class_index = self.snapshot.class_overlap_verdicts.class_index
        receiver_classes: tuple[str, ...] = ()
        if isinstance(call.func.value, ast.Call):
            ctor_witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
                module, call.func.value.func, line=len(module.source.splitlines()) + 1
            )
            if (
                ctor_witness is not None
                and class_index.class_for(ctor_witness.qualified_name) is not None
            ):
                receiver_classes = (ctor_witness.qualified_name,)
        if not receiver_classes:
            span = ReceiverSpan.of(module.file_path, call.func.value)
            answer = self.snapshot.type_checker.receiver_types((span,)).get(span)
            if answer is None:
                return None
            receiver_classes = answer.inferred_instance_classes()
        if not receiver_classes:
            return None
        declaring_symbols: list[str] = []
        seen_declaring: set[str] = set()
        for receiver_sym in receiver_classes:
            if class_index.class_for(receiver_sym) is None:
                return None
            for target_sym in (receiver_sym, *class_index.descendant_symbols(receiver_sym)):
                if class_index.class_for(target_sym) is None:
                    return None
                declaring = class_index.declared_member(target_sym, method_name).answer(
                    DeclaringClass()
                )
                if len(declaring) != 1:
                    return None
                declaring_sym = declaring[0]
                if declaring_sym not in seen_declaring:
                    seen_declaring.add(declaring_sym)
                    declaring_symbols.append(declaring_sym)
        implementations: list[
            tuple[ParsedModule, ast.FunctionDef | ast.AsyncFunctionDef, bool]
        ] = []
        for declaring_sym in declaring_symbols:
            method_decl = self._method_declaration_node(declaring_sym, method_name)
            if method_decl is None:
                return None
            declaring_module, statement = method_decl
            if statement.decorator_list:
                decorator_kinds = [
                    self._is_transparent_decorator(dec) for dec in statement.decorator_list
                ]
                if any(kind is None for kind in decorator_kinds):
                    return None
                skips_first = staticmethod.__name__ not in decorator_kinds
            else:
                skips_first = True
            implementations.append((declaring_module, statement, skips_first))
        return tuple(implementations) if implementations else None

    def _function_binds_parameter_by_keyword(
        self,
        reader: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        call: ast.Call,
        argument: ast.expr,
        *,
        skips_first: bool,
        depth: int,
        owner_class: str | None = None,
        seen_dataclass_fields: frozenset[tuple[str, str]] = frozenset(),
    ) -> bool:
        parameter = self.parameter(
            function, call, argument, skip_first_positional=skips_first
        )
        if parameter is None:
            return False
        cls_param = (
            function.args.args[0].arg
            if owner_class is not None and skips_first and function.args.args
            else None
        )
        parents = reader.syntax_index.parent_index
        for node in ast.walk(function):
            if not (isinstance(node, ast.Name) and node.id == parameter):
                continue
            if not isinstance(node.ctx, ast.Load):
                return False
            parent = parents.get(node)
            if isinstance(parent, ast.keyword) and isinstance(parents.get(parent), ast.Call):
                parent = parents.get(parent)
            match parent:
                case ast.arg() | ast.Compare():
                    continue
                case ast.Attribute(value=value, attr=attr, ctx=ast.Load()) if (
                    value is node
                    and attr not in ("__init__", "__new__", "__call__")
                ):
                    grandparent = parents.get(parent)
                    if isinstance(grandparent, ast.Call) and grandparent.func is parent:
                        if self._target_classmethod_safe(attr, depth + 1, seen_dataclass_fields):
                            continue
                        return False
                    continue
                case ast.Call(func=ast.Name(id="isinstance" | "issubclass")):
                    continue
                # Built by name alone: no position for a reordered field to shift.
                case ast.Call(func=func, args=[]) if func is node:
                    continue
                case ast.Call() if self.call_binds_by_keyword(
                    reader,
                    parent,
                    node,
                    depth + 1,
                    owner_class=owner_class,
                    cls_param=cls_param,
                    seen_dataclass_fields=seen_dataclass_fields,
                ):
                    continue
            return False
        return True

    def _dataclass_field_for_argument(
        self, class_symbol: str, call: ast.Call, argument: ast.expr
    ) -> str | None:
        for keyword in call.keywords:
            if keyword.value is argument and keyword.arg is not None:
                return keyword.arg
        if argument in call.args:
            position = call.args.index(argument)
            params = self.snapshot.class_overlap_verdicts.class_index.construction_parameters(
                class_symbol
            )
            if position < len(params):
                return params[position]
        return None

    def _dataclass_stores_without_positional_call(
        self,
        class_symbol: str,
        call: ast.Call,
        argument: ast.expr,
        depth: int,
        seen_dataclass_fields: frozenset[tuple[str, str]],
    ) -> bool:
        """Prove a scanned `@dataclass` constructor stores `argument` in a field that is never
        called positionally or handed to an unproved callee."""

        class_index = self.snapshot.class_overlap_verdicts.class_index
        indexed = class_index.class_for(class_symbol)
        if indexed is None or indexed.dataclass_declaration is None:
            return False
        verdicts = self.snapshot.class_overlap_verdicts
        mro = verdicts.linearized(class_symbol)
        if any(
            (cls_facts := class_index.class_for(sym)) is not None
            and any(member in cls_facts.method_names for member in ("__init__", "__new__"))
            for sym in mro
        ):
            return False
        field_name = self._dataclass_field_for_argument(class_symbol, call, argument)
        if field_name is None:
            return False
        cache_key = (class_symbol, field_name)
        if cache_key in seen_dataclass_fields:
            return True
        cached = self._dataclass_field_cache.get(cache_key)
        if cached is not None:
            return cached
        next_seen = seen_dataclass_fields | {cache_key}
        related_symbols = (
            frozenset(sym for sym in mro if sym in class_index.classes_by_symbol)
            | frozenset(class_index.descendant_symbols(class_symbol))
        )
        related_simple_names = frozenset(
            sym.rpartition(".")[2] for sym in related_symbols
        )
        related_modules = frozenset(
            sym.rpartition(".")[0] for sym in related_symbols
        )
        suspect_sites: list[tuple[ParsedModule, ast.Attribute, ast.AST | None, ReceiverSpan]] = []
        related_name_pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(name) for name in sorted(related_simple_names)) + r")\b"
        )
        for parsed in self.snapshot.parsed_modules:
            if parsed.module_name not in related_modules and not related_name_pattern.search(
                parsed.source
            ):
                continue
            parents = parsed.syntax_index.parent_index
            for idx in parsed.syntax_index.node_indices_by_type.get(ast.Attribute, ()):
                attr_node = parsed.syntax_index.depth_first_nodes[idx]
                assert isinstance(attr_node, ast.Attribute)
                if attr_node.attr != field_name or not isinstance(attr_node.ctx, ast.Load):
                    continue
                if isinstance(attr_node.value, ast.Name) and attr_node.value.id == "self":
                    cur: ast.AST | None = parents.get(attr_node)
                    enclosing_cls: ast.ClassDef | None = None
                    while cur is not None:
                        if isinstance(cur, ast.ClassDef):
                            enclosing_cls = cur
                            break
                        cur = parents.get(cur)
                    if enclosing_cls is not None and f"{parsed.module_name}.{enclosing_cls.name}" not in related_symbols:
                        continue
                parent = parents.get(attr_node)
                if isinstance(parent, ast.Compare):
                    continue
                if isinstance(parent, ast.Call) and parent.func is attr_node and not parent.args:
                    continue
                if (
                    isinstance(parent, ast.Attribute)
                    and parent.value is attr_node
                    and isinstance(parent.ctx, ast.Load)
                    and parent.attr not in ("__init__", "__new__", "__call__")
                ):
                    grandparent = parents.get(parent)
                    if not (isinstance(grandparent, ast.Call) and grandparent.func is parent):
                        continue
                suspect_sites.append(
                    (parsed, attr_node, parent, ReceiverSpan.of(parsed.file_path, attr_node.value))
                )
        if not suspect_sites:
            return True
        receiver_answers = self.snapshot.type_checker.receiver_types(
            tuple(span for _, _, _, span in suspect_sites)
        )
        has_dynamic_getattr = any(
            class_index.declared_member(sym, "__getattr__").answer(DeclaringClass())
            or class_index.declared_member(sym, "__getattribute__").answer(DeclaringClass())
            for sym in related_symbols
        )
        known_related_attr_set: set[str] = set()
        for sym in related_symbols:
            known_related_attr_set.update(class_index.construction_parameters(sym))
            cls_info = class_index.class_for(sym)
            if cls_info is not None:
                known_related_attr_set.update(cls_info.member_binding_names)
        known_related_attrs = frozenset(known_related_attr_set)
        for parsed, attr_node, parent, span in suspect_sites:
            answer = receiver_answers.get(span)
            if isinstance(answer, InferredReceiverType):
                candidates = (*answer.classes, *answer.families)
                if candidates and not any(sym in related_symbols for sym in candidates):
                    continue
                if not candidates and answer.spelled and not any(
                    tok in answer.spelled for tok in ("Any", "Unknown", "object")
                ):
                    continue
                if not candidates and not has_dynamic_getattr and isinstance(attr_node.value, ast.Name):
                    # Unannotated/Any local variable: if the same scope accesses an attribute on it
                    # that does not exist anywhere on `related_symbols`, it cannot be one of them.
                    parents = parsed.syntax_index.parent_index
                    scope: ast.AST | None = parents.get(attr_node)
                    while scope is not None and not isinstance(
                        scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
                    ):
                        scope = parents.get(scope)
                    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        var_name = attr_node.value.id
                        param_ann = next(
                            (
                                arg.annotation
                                for arg in (
                                    *scope.args.posonlyargs,
                                    *scope.args.args,
                                    *scope.args.kwonlyargs,
                                )
                                if arg.arg == var_name and arg.annotation is not None
                            ),
                            None,
                        )
                        if param_ann is not None:
                            ann_text = ast.unparse(param_ann)
                            if not related_name_pattern.search(ann_text) and not re.search(
                                r"\b(?:Any|object|Protocol|TypeVar)\b", ann_text
                            ):
                                continue
                        accessed = {
                            node.attr
                            for node in ast.walk(scope)
                            if isinstance(node, ast.Attribute)
                            and isinstance(node.value, ast.Name)
                            and node.value.id == var_name
                        }
                        if any(
                            a not in known_related_attrs and not a.startswith("__")
                            for a in accessed
                        ):
                            continue
            # Receiver is (or may be) an instance of `class_symbol` / its hierarchy.
            parents = parsed.syntax_index.parent_index
            call_parent = parent
            if isinstance(call_parent, ast.keyword) and isinstance(parents.get(call_parent), ast.Call):
                call_parent = parents.get(call_parent)
            if isinstance(call_parent, ast.Call):
                if call_parent.func is attr_node:
                    if call_parent.args:
                        return False
                    continue
                if self.call_binds_by_keyword(
                    parsed, call_parent, attr_node, depth + 1, seen_dataclass_fields=next_seen
                ):
                    continue
                return False
            if isinstance(parent, ast.Compare) and all(
                isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq, ast.In, ast.NotIn))
                for op in parent.ops
            ):
                continue
            if (
                isinstance(parent, ast.Attribute)
                and parent.value is attr_node
                and parent.attr not in ("__init__", "__new__", "__call__")
            ):
                grandparent = parents.get(parent)
                if isinstance(grandparent, ast.Call) and grandparent.func is parent:
                    # Calling a classmethod on `self.<field>` (e.g. `self.target._column_list(...)`):
                    # safe if the method on the receiver hierarchy never calls `cls(...)` positionally.
                    if self._target_classmethod_safe(parent.attr, depth + 1, next_seen):
                        continue
                    return False
                continue
            self._dataclass_field_cache[cache_key] = False
            return False
        self._dataclass_field_cache[cache_key] = True
        return True

    def _target_classmethod_safe(
        self, method_name: str, depth: int, seen_dataclass_fields: frozenset[tuple[str, str]]
    ) -> bool:
        if depth > self.DEPTH:
            return False
        class_index = self.snapshot.class_overlap_verdicts.class_index
        implementations: list[tuple[ParsedModule, ast.FunctionDef | ast.AsyncFunctionDef, str]] = []
        seen_decl: set[str] = set()
        for sym in class_index.classes_by_symbol:
            declaring = class_index.declared_member(sym, method_name).answer(DeclaringClass())
            for decl_sym in declaring:
                if decl_sym in seen_decl:
                    continue
                seen_decl.add(decl_sym)
                method_decl = self._method_declaration_node(decl_sym, method_name)
                if method_decl is None:
                    continue
                mod, fn = method_decl
                kinds = [self._is_transparent_decorator(d) for d in fn.decorator_list]
                if classmethod.__name__ not in kinds:
                    continue
                if any(k is None for k in kinds):
                    return False
                implementations.append((mod, fn, decl_sym))
        if not implementations:
            return False
        for mod, fn, decl_sym in implementations:
            if not fn.args.args:
                return False
            cls_name = fn.args.args[0].arg
            parents = mod.syntax_index.parent_index
            for node in ast.walk(fn):
                if not (isinstance(node, ast.Name) and node.id == cls_name and isinstance(node.ctx, ast.Load)):
                    continue
                parent = parents.get(node)
                if isinstance(parent, ast.Call) and parent.func is node and parent.args:
                    return False
        return True

    @staticmethod
    def _forwarded_call_for(
        qualified_name: str, call: ast.Call, argument: ast.expr
    ) -> ast.Call | None:
        if qualified_name not in ("asyncio.to_thread", "functools.partial"):
            return None
        if not call.args or argument is call.args[0]:
            return None
        return ast.Call(func=call.args[0], args=call.args[1:], keywords=call.keywords)

    def call_binds_by_keyword(
        self,
        module: ParsedModule,
        call: ast.Call,
        argument: ast.expr,
        depth: int,
        *,
        owner_class: str | None = None,
        cls_param: str | None = None,
        seen_dataclass_fields: frozenset[tuple[str, str]] = frozenset(),
    ) -> bool:
        if depth > self.DEPTH or argument is call.func:
            return False
        if owner_class is not None and cls_param is not None:
            if isinstance(call.func, ast.Name) and call.func.id == cls_param:
                return self._dataclass_stores_without_positional_call(
                    owner_class, call, argument, depth, seen_dataclass_fields
                )
            if (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == cls_param
            ):
                resolved_cls_method = self._scanned_callable(f"{owner_class}.{call.func.attr}")
                if resolved_cls_method is not None:
                    reader, function, skips_first, method_owner = resolved_cls_method
                    return self._function_binds_parameter_by_keyword(
                        reader,
                        function,
                        call,
                        argument,
                        skips_first=skips_first,
                        depth=depth,
                        owner_class=method_owner,
                        seen_dataclass_fields=seen_dataclass_fields,
                    )
        # A function body looks a global up when it runs: the module's final binding.
        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            module, call.func, line=len(module.source.splitlines()) + 1
        )
        if witness is None:
            instance_methods = self._scanned_instance_methods(module, call)
            return instance_methods is not None and all(
                self._function_binds_parameter_by_keyword(
                    reader,
                    function,
                    call,
                    argument,
                    skips_first=skips_first,
                    depth=depth,
                    seen_dataclass_fields=seen_dataclass_fields,
                )
                for reader, function, skips_first in instance_methods
            )
        if witness.qualified_name == self.SUPER and call.args[:1] == [argument]:
            return True
        if (forwarded := self._forwarded_call_for(witness.qualified_name, call, argument)) is not None:
            return self.call_binds_by_keyword(
                module,
                forwarded,
                argument,
                depth + 1,
                owner_class=owner_class,
                cls_param=cls_param,
                seen_dataclass_fields=seen_dataclass_fields,
            )
        if witness.qualified_name in self.DATACLASS_READERS and (
            call.args[:1] == [argument]
            or any(
                kw.arg in ("class_or_instance", "obj") and kw.value is argument
                for kw in call.keywords
            )
        ):
            return True
        if witness.qualified_name == self.DATACLASS_FIELD and any(
            kw.arg == "default_factory" and kw.value is argument
            for kw in call.keywords
        ):
            return True
        if witness.qualified_name == self.DEFAULTDICT and (
            call.args[:1] == [argument]
            or any(
                kw.arg == "default_factory" and kw.value is argument
                for kw in call.keywords
            )
        ):
            return True
        if witness.qualified_name in self.KEYWORD_DECODERS and (
            call.args[:1] == [argument]
            or any(
                kw.arg == "target" and kw.value is argument
                for kw in call.keywords
            )
        ):
            return True
        if self.declared_binder(module, call.func, witness.qualified_name):
            return True
        resolved = self._scanned_callable(witness.qualified_name)
        if resolved is None:
            return self._dataclass_stores_without_positional_call(
                witness.qualified_name, call, argument, depth, seen_dataclass_fields
            )
        reader, function, skips_first, method_owner = resolved
        return self._function_binds_parameter_by_keyword(
            reader,
            function,
            call,
            argument,
            skips_first=skips_first,
            depth=depth,
            owner_class=method_owner,
            seen_dataclass_fields=seen_dataclass_fields,
        )

    def declared(self, module: ParsedModule) -> frozenset[str]:
        """The repository's keyword binders, each naming a function that exists: a
        stale entry would silently prove nothing, so it refuses instead."""

        names = DeclaredRoot.keyword_binders_for(Path(module.file_path))
        for name in sorted(names):
            if not self.names_a_function(name):
                raise NeedsInput(
                    f"keyword-binders names `{name}`, which no scanned or importable "
                    "class or module defines", NeededInput.SOURCE_CHANGE
                )
        return names

    def names_a_function(self, name: str) -> bool:
        owner, _, attribute = name.rpartition(".")
        class_index = self.snapshot.class_overlap_verdicts.class_index
        if class_index.class_for(owner) is not None:
            return bool(class_index.declared_member(owner, attribute).answer(DeclaringClass()))
        if any(
            parsed.module_name == owner
            and any(
                isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == attribute
                for statement in parsed.module.body
            )
            for parsed in self.snapshot.parsed_modules
        ):
            return True
        try:
            return callable(getattr(import_module(owner), attribute))
        except (ImportError, AttributeError, ValueError):
            return False

    def declared_binder(self, module: ParsedModule, func: ast.expr, qualified_name: str) -> bool:
        """Whether the repository declares this callee a keyword binder: by its
        own name, or, for a method looked up on a scanned class, by the name of
        the class that declares the method."""

        readers = self.declared(module)
        if qualified_name in readers:
            return True
        class_name, _, attribute = qualified_name.rpartition(".")
        class_index = self.snapshot.class_overlap_verdicts.class_index
        if not isinstance(func, ast.Attribute) or class_index.class_for(class_name) is None:
            return False
        declaring = class_index.declared_member(class_name, attribute).answer(DeclaringClass())
        return any(f"{symbol}.{attribute}" in readers for symbol in declaring)

    @staticmethod
    def parameter(
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        call: ast.Call,
        argument: ast.expr,
        *,
        skip_first_positional: bool = False,
    ) -> str | None:
        """The parameter of a function or classmethod that `argument` binds at `call`."""

        positional = [item.arg for item in (*function.args.posonlyargs, *function.args.args)]
        if skip_first_positional:
            positional = positional[1:]
        if argument in call.args:
            index = call.args.index(argument)
            return positional[index] if index < len(positional) else None
        for keyword in call.keywords:
            if keyword.value is argument and keyword.arg in (*positional, *(item.arg for item in function.args.kwonlyargs)):
                return keyword.arg
        return None


@dataclass(frozen=True)
class ClassReferenceSites:
    """Every read of some classes in the current source, by role.

    A read is found by resolving each name or attribute chain whose last
    identifier is a class's name or an import alias of it, so a reference
    through an alias assignment shows up as a read of the class in that
    assignment.
    """

    snapshot: CodemodSourceSnapshot
    symbols: frozenset[str]

    @cached_property
    def binders(self) -> KeywordBinders:
        return KeywordBinders(self.snapshot)

    @cached_property
    def sites(self) -> tuple[ClassReferenceSite, ...]:
        terminal_names = frozenset(symbol.rsplit(".", 1)[-1] for symbol in self.symbols)
        return tuple(
            site
            for parsed_module in self.snapshot.parsed_modules
            if any(name in parsed_module.source for name in terminal_names)
            for source in (ModuleSource(parsed_module), *parsed_module.fact(EmbeddedSources).sources)
            for site in self._source_sites(source, terminal_names)
        )

    def _source_sites(
        self, source: ReadSource, terminal_names: frozenset[str]
    ) -> Iterable[ClassReferenceSite]:
        parsed_module = source.parsed_module
        aliases = module_import_aliases(parsed_module)
        identifiers = terminal_names | frozenset(
            alias
            for alias, qualified_name in (
                *aliases.items(),
                *ScopedImportBindings.inner_import_aliases(parsed_module),
            )
            if qualified_name.rsplit(".", 1)[-1] in terminal_names
        )
        syntax_index = parsed_module.syntax_index
        nodes = syntax_index.depth_first_nodes
        parents = syntax_index.parent_indices
        resolver = self.snapshot.class_reference_resolver_for_module(source.parsed_module).reference_resolution
        for node_type in (ast.Name, ast.Attribute):
            for index in syntax_index.node_indices_by_type.get(node_type, ()):
                node = nodes[index]
                identifier = node.id if isinstance(node, ast.Name) else node.attr
                if identifier not in identifiers or not isinstance(node.ctx, ast.Load):
                    continue
                parent = nodes[parents[index]] if parents[index] >= 0 else None
                if isinstance(parent, ast.Attribute) and parent.value is node:
                    continue
                symbol = resolver.symbol_for_node(node)
                if symbol not in self.symbols:
                    continue
                grandparent = (
                    nodes[parents[parents[index]]]
                    if parent is not None and parents[parents[index]] >= 0
                    else None
                )
                as_type = reads_as_type(index, nodes, parents)
                subject = subclass_test_subject(node, parent, grandparent)
                yield ClassReferenceSite(
                    source=source,
                    node=node,
                    parent=parent,
                    role=ClassReferenceRole.of_reference(
                        node, parent, grandparent, aliases, as_type
                    ),
                    is_annotation=as_type,
                    is_base=(
                        (isinstance(parent, ast.ClassDef) and node in parent.bases)
                        or (
                            isinstance(parent, ast.Subscript)
                            and parent.value is node
                            and isinstance(grandparent, ast.ClassDef)
                            and parent in grandparent.bases
                        )
                    ),
                    symbol=symbol,
                    tested_subclass=None if subject is None else resolver.symbol_for_node(subject),
                )

    def require_no_identity_reads(self, answers: Mapping[str, SubclassAnswers]) -> None:
        """No type test, class pattern or type key reads these classes with an
        answer the move changes; `answers` says, per class, which it changes."""

        for site in self.sites:
            if site.role.distinguishes_identity and answers[site.symbol].changes(site.tested_subclass):
                raise NeedsInput(
                    f"{site.location} reads `{ast.unparse(site.node)}` as a "
                    f"{site.role.value}: the move changes what it answers", NeededInput.SOURCE_CHANGE
                )

    def require_keyword_construction(self) -> None:
        """Every read builds the class by keyword, tests it, annotates or subclasses."""

        for site in self.sites:
            positional = site.role.positional_bindings(site.parent)
            if positional:
                raise NeedsInput(
                    f"{site.location} binds {positional} field(s) of "
                    f"`{ast.unparse(site.node)}` by position, as a {site.role.value}", NeededInput.SOURCE_CHANGE
                )
        self.require_no_value_hand_on()

    def require_no_value_hand_on(self) -> None:
        """No read hands the class on as a value: whoever calls that value may
        bind fields by position, and no keyword rewrite reaches that caller,
        unless the class binds none: a call to one whose fields are all
        keyword-only already names every field, so a move that keeps them
        keyword-only cannot shift it."""

        for site in self.sites:
            if (
                site.role.binds_fields
                or site.role.distinguishes_identity
                or site.is_annotation
                or site.is_base
                or self.binders.binds_by_keyword(site)
                or not proved_construction_parameters(self.snapshot, site.symbol)
            ):
                continue
            received = self.binders.receiving_call(site)
            raise NeedsInput(
                f"{site.location} passes `{ast.unparse(site.node)}` on as a value"
                + ("" if received is None else f" to `{ast.unparse(received[0].func)}`")
                + "; how its callers bind fields is unproved\n"
                + f"Location basis: codemod source snapshot {self.snapshot.source_state_id}; "
                + "the line refers to staged source, not a live-file lookup.\n"
                + f"Enclosing statement: {ast.unparse(site.enclosing_statement)}",
                NeededInput.PROOF,
            )


def proved_construction_parameters(snapshot: CodemodSourceSnapshot, symbol: str) -> tuple[str, ...]:
    """The fields a call to `symbol` binds by position, once its creation is
    proved to keep what its declarations bind; refuses when that is unproved."""

    indexed = OverlapClass.for_symbol(snapshot, symbol).facts
    ClassCreationProof.constructing(
        snapshot, indexed, require_static_c3(snapshot, indexed)
    ).require_construction_kept()
    return snapshot.class_overlap_verdicts.class_index.construction_parameters(symbol)


def require_static_c3(
    snapshot: CodemodSourceSnapshot, indexed_class: CompactIndexedClass
) -> tuple[CompactIndexedClass, ...]:
    """The class and its ancestors, when type's own C3 orders them all.

    Every base resolves to a native root (`NativeMroBase`, or one whose
    namespace NRA reads, `NAMESPACE_READ_NATIVES`), a scanned class, or a class an
    installed module declares in `.py` source (`ClassOverlapVerdicts.ancestor`),
    and creating the class keeps that order (`ClassCreationOrderProof`, the proof
    the MRO authority reads). Class keywords and `__init_subclass__` leave the
    order to type's C3; what they read as a class is created is
    `ClassCreationProof`'s. Returns the closed ancestry.
    """

    verdicts = snapshot.class_overlap_verdicts
    reached: dict[str, CompactIndexedClass] = {}
    pending = [indexed_class]
    while pending:
        current = pending.pop()
        if current.symbol in reached:
            continue
        reached[current.symbol] = current
        if not current.base_references_are_complete:
            raise NeedsInput(f"`{current.qualname}` has unresolved bases", NeededInput.PROOF)
        for reference in current.base_references:
            qualified_name = ".".join(reference.resolved_parts)
            if NativeMroBase.for_qualified_name(qualified_name) is not None or namespace_read_native(qualified_name):
                continue
            base = verdicts.ancestor(qualified_name)
            if base is None:
                raise NeedsInput(
                    f"`{current.qualname}` has base `{qualified_name}`, which neither the scan "
                    "nor an installed `.py` source declares", NeededInput.PROOF
                )
            pending.append(base)
    ancestry = tuple(reached.values())
    verdicts.creation.require_order(ancestry)
    return ancestry


def _direct_pair_verdicts(
    verdicts: ClassOverlapVerdicts, first: str, second: str
) -> tuple[ClassOverlapCandidate, ...]:
    """The `REPORTED` verdict rungs for one exact class pair (own overlap, or
    inheriting overlap when own overlap produces no verdict)."""

    if (
        first not in verdicts.bodies.classes_by_symbol
        or second not in verdicts.bodies.classes_by_symbol
    ):
        return ()
    own_overlap = verdicts.bodies.overlap(first, second)
    candidate = verdicts.verdict(own_overlap)
    if candidate is not None:
        return candidate.rungs
    first_resolved = verdicts.resolved_declarations(first)
    second_resolved = verdicts.resolved_declarations(second)
    shared_names = first_resolved.keys() & second_resolved.keys()
    if not shared_names:
        return ()
    inheriting_overlap = own_overlap.with_inherited(
        first_resolved,
        second_resolved,
        first_ancestors=verdicts.class_index.ancestor_symbols(first),
        second_ancestors=verdicts.class_index.ancestor_symbols(second),
    )
    if (
        inheriting_overlap.inherited
        and (
            inheriting_overlap.first_is_contained
            or inheriting_overlap.second_is_contained
            or len(inheriting_overlap.shared) >= REPORTED.declarations
        )
        and not verdicts._restated_through_an_ancestor(inheriting_overlap)
    ):
        candidate = verdicts.verdict(inheriting_overlap)
        if candidate is not None:
            return candidate.rungs
    return ()


def require_verdict(
    snapshot: CodemodSourceSnapshot,
    classes: Iterable[str],
    move: type[ClassOverlapMove],
    *,
    owner_symbol: str | None = None,
) -> ClassOverlapCandidate:
    """The scan's verdict for this move over these classes, with no guard fired.

    With `owner_symbol`, `classes` restate that owner, possibly in several
    pair verdicts that must all permit the move; when the scan reports none,
    each pair is judged on its own, below the reporting floor. Without it,
    `classes` are exactly one overlap's two classes.
    """

    wanted = frozenset(classes)
    verdicts = snapshot.class_overlap_verdicts
    if "candidates" not in verdicts.__dict__ and owner_symbol is None and len(wanted) == 2:
        first, second = sorted(wanted)
        pool = _direct_pair_verdicts(verdicts, first, second)
    elif (
        "candidates" not in verdicts.__dict__
        and owner_symbol is not None
        and len(wanted) == 1
        and not verdicts.class_index.children_by_symbol.get(owner_symbol)
    ):
        (restating_symbol,) = wanted
        first, second = sorted((owner_symbol, restating_symbol))
        pool = _direct_pair_verdicts(verdicts, first, second)
    else:
        pool = verdicts.candidates_touching(
            wanted if owner_symbol is None else frozenset((owner_symbol,))
        )
    matches = tuple(
        candidate
        for candidate in pool
        if candidate.move is move
        and (
            wanted <= candidate.restating_symbols
            if owner_symbol is not None
            else frozenset((candidate.owner.symbol, *candidate.restating_symbols))
            == wanted
        )
        and owner_symbol in (None, candidate.owner.symbol)
    )
    if not matches and owner_symbol is not None:
        requested = tuple(
            verdicts.requested_verdict(owner_symbol, symbol)
            for symbol in sorted(wanted)
        )
        if not all(
            candidate is not None
            and candidate.move is move
            and candidate.owner.symbol == owner_symbol
            for candidate in requested
        ):
            requested = tuple(
                verdicts.requested_as(owner_symbol, symbol, move)
                for symbol in sorted(wanted)
            )
        if all(
            candidate is not None
            and candidate.move is move
            and candidate.owner.symbol == owner_symbol
            for candidate in requested
        ):
            matches = tuple(candidate for candidate in requested if candidate is not None)
    if not matches and owner_symbol is None and len(wanted) == 2:
        first, second = sorted(wanted)
        judged = verdicts.requested_as(first, second, move)
        matches = () if judged is None or judged.move is not move else (judged,)
    if not matches or (owner_symbol is None and len(matches) != 1):
        raise NeedsInput(
            f"The current source has {len(matches)} `{move.value}` verdicts over "
            f"{sorted(wanted)}",
            NeededInput.PROOF,
        )
    blocking = tuple(receipt for candidate in matches for receipt in candidate.refusals)
    if blocking:
        raise NeedsInput(
            "The move needs: "
            + "; ".join(dict.fromkeys(receipt.detail for receipt in blocking)),
            *(receipt.kind.needs for receipt in blocking),
        )
    return matches[0]


def obsolete_import_edits(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    deleted: tuple[ast.AST, ...],
    rationale: str,
    *,
    retained_names: frozenset[str] = frozenset(),
) -> tuple[ModuleImportMutation, ...]:
    """Drop `from` imports that only the deleted statements and bases read.

    A name stays when anything else in the module reads it, when `__all__`
    names it, when another module imports it from this one, or when the
    replacement source still reads it (`retained_names`).
    """

    parsed_module = snapshot.parsed_module_for_source_path(file_path)
    deleted_nodes = frozenset(
        id(node) for statement in deleted for node in ast.walk(statement)
    )
    loads = tuple(
        node
        for node in ast.walk(parsed_module.module)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    )
    read_by_deleted = frozenset(node.id for node in loads if id(node) in deleted_nodes)
    still_read = frozenset(node.id for node in loads if id(node) not in deleted_nodes)
    exported = frozenset(
        element.value
        for statement in parsed_module.module.body
        if isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in statement.targets
        )
        and isinstance(statement.value, (ast.List, ast.Tuple))
        for element in statement.value.elts
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    )
    imported = frozenset(
        alias.name
        for statement in parsed_module.module.body
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
        if ImportBoundNameProjection(statement).alias_bound_name(alias) == alias.name
    )
    candidates = (read_by_deleted & imported) - still_read - exported - retained_names
    if not candidates:
        return ()
    reexported = snapshot.names_imported_from_module(
        parsed_module.file_path, parsed_module.module_name
    )
    obsolete = sorted(candidates - reexported)
    if not obsolete:
        return ()
    return (
        ModuleImportMutation.remove_bound_names(
            file_path=file_path, names=obsolete, rationale=rationale
        ),
    )


def _loads_name(node: ast.AST | None, name: str) -> bool:
    if node is None:
        return False
    return any(
        isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load) and item.id == name
        for item in ast.walk(node)
    )


def _has_future_annotations(module_tree: ast.Module) -> bool:
    for statement in module_tree.body:
        match statement:
            case ast.ImportFrom(module="__future__", names=aliases):
                if any(alias.name == "annotations" for alias in aliases):
                    return True
    return False


def _name_only_used_in_deferred_positions(
    statements: tuple[ast.stmt, ...],
    name: str,
    *,
    deferred_annotations: bool,
) -> bool:
    for statement in statements:
        match statement:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                eager_nodes: list[ast.AST | None] = [
                    *statement.decorator_list,
                    *statement.args.defaults,
                    *statement.args.kw_defaults,
                    *statement.type_params,
                ]
                if not deferred_annotations:
                    eager_nodes.append(statement.returns)
                    for arg in (
                        *statement.args.posonlyargs,
                        *statement.args.args,
                        *statement.args.kwonlyargs,
                        statement.args.vararg,
                        statement.args.kwarg,
                    ):
                        if arg is not None:
                            eager_nodes.append(arg.annotation)
                if any(_loads_name(node, name) for node in eager_nodes):
                    return False
            case ast.AnnAssign(annotation=annotation, value=value):
                if _loads_name(value, name):
                    return False
                if not deferred_annotations and _loads_name(annotation, name):
                    return False
            case _:
                if _loads_name(statement, name):
                    return False
    return True


def _external_import_source_for_name(
    source_module: ParsedModule,
    name: str,
    before_line: int,
    expected_qualified_name: str,
    repository_root_packages: frozenset[str],
) -> str | None:
    """Return the single absolute external/stdlib import statement from `source_module`
    that binds `name` to `expected_qualified_name`, or `None` if it belongs to a
    repository package or is not a direct top-level absolute import."""

    if expected_qualified_name.partition(".")[0] in repository_root_packages:
        return None
    found: str | None = None
    for stmt in source_module.module.body:
        if stmt.lineno >= before_line:
            break
        match stmt:
            case ast.Import(names=aliases):
                for alias in aliases:
                    bound = alias.asname or alias.name
                    if bound == name and alias.name == expected_qualified_name:
                        found = (
                            f"import {alias.name} as {alias.asname}\n"
                            if alias.asname
                            else f"import {alias.name}\n"
                        )
            case ast.ImportFrom(module=str(mod), names=aliases, level=0):
                for alias in aliases:
                    bound = alias.asname or alias.name
                    if bound == name and f"{mod}.{alias.name}" == expected_qualified_name:
                        found = (
                            f"from {mod} import {alias.name} as {alias.asname}\n"
                            if alias.asname
                            else f"from {mod} import {alias.name}\n"
                        )
    return found


def required_name_imports(
    snapshot: CodemodSourceSnapshot,
    statements: tuple[ast.stmt, ...],
    source: OverlapClass,
    destination: OverlapClass,
    rationale: str,
) -> tuple[ModuleImportMutation, ...]:
    """Bind every free name of moved statements at the destination as at the source.

    A name already bound to the same declaration needs nothing; one declared later
    in the destination module itself needs no import when every reference sits in a
    deferred position (function body, or annotation under `from __future__ import
    annotations`); an unbound name from another module is imported from the
    repository module declaring it, refused when that import would close a module
    cycle; one bound to something else refuses.
    """

    bindings = snapshot.module_binding_proof
    source_module = snapshot.parsed_module_for_source_path(source.file_path)
    destination_module = snapshot.parsed_module_for_source_path(destination.file_path)
    importing_module = snapshot.module_import_graph.module_name_for_file_path(
        destination.file_path
    )
    module_end = max(
        (stmt.end_lineno or stmt.lineno for stmt in destination_module.module.body),
        default=destination.node.lineno,
    )
    deferred_annotations = _has_future_annotations(destination_module.module)
    imports: list[ModuleImportMutation] = []
    names = sorted(
        {
            node.id
            for statement in statements
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
    )
    repository_root_packages = frozenset(
        module.module_name.partition(".")[0]
        for module in snapshot.parsed_modules
        if module.module_name
    )
    for name in names:
        reference = ast.Name(id=name, ctx=ast.Load())
        expected = bindings.reference_or_builtin_witness_at(
            source_module, reference, line=source.node.lineno
        )
        if expected is None:
            continue  # bound inside the moved statement itself: a parameter or local
        actual = bindings.reference_or_builtin_witness_at(
            destination_module, reference, line=destination.node.lineno
        )
        if actual is not None:
            if actual.qualified_name != expected.qualified_name:
                raise NeedsInput(
                    f"`{name}` is `{actual.qualified_name}` in "
                    f"{destination.file_path}, not `{expected.qualified_name}`", NeededInput.SOURCE_CHANGE
                )
            continue
        targets = snapshot.source_index.targets_matching_repository_symbol(
            expected.qualified_name
        )
        if len(targets) != 1:
            if not targets:
                external_import = _external_import_source_for_name(
                    source_module,
                    name,
                    source.node.lineno,
                    expected.qualified_name,
                    repository_root_packages,
                )
                if external_import is not None:
                    imports.append(
                        ModuleImportMutation.from_source(
                            file_path=destination.file_path,
                            import_source=external_import,
                            rationale=rationale,
                        )
                    )
                    continue
            raise NeedsInput(f"`{expected.qualified_name}` has no single declaration", NeededInput.PROOF)
        imported_module = snapshot.module_import_graph.module_name_for_file_path(
            targets[0].file_path
        )
        if targets[0].file_path == destination.file_path or (
            importing_module is not None and importing_module == imported_module
        ):
            end_actual = bindings.reference_or_builtin_witness_at(
                destination_module, reference, line=module_end
            )
            if end_actual is None or end_actual.qualified_name != expected.qualified_name:
                raise NeedsInput(
                    f"`{name}` is declared in {destination.file_path} but not bound to "
                    f"`{expected.qualified_name}` at module end",
                    NeededInput.SOURCE_CHANGE,
                )
            if not _name_only_used_in_deferred_positions(
                statements, name, deferred_annotations=deferred_annotations
            ):
                raise NeedsInput(
                    f"`{name}` is declared later in {destination.file_path} and evaluated "
                    f"before its definition",
                    NeededInput.PROOF,
                )
            continue
        introduced = snapshot.module_import_graph.introduced_external_roots(
            importing_file_path=destination.file_path,
            imported_file_path=targets[0].file_path,
        )
        if introduced:
            raise NeedsInput(
                f"importing `{name}` from `{targets[0].file_path}` into "
                f"`{destination.file_path}` would introduce third-party dependency {introduced!r}",
                NeededInput.SOURCE_CHANGE,
            )
        imports.append(
            ModuleImportMutation.from_source(
                file_path=destination.file_path,
                import_source=snapshot.module_import_graph.required_import_source(
                    importing_file_path=destination.file_path,
                    imported_file_path=targets[0].file_path,
                    imported_name=name,
                ),
                rationale=rationale,
            )
        )
    return tuple(imports)


def _super_looked_up_names_in_statements(
    statements: Sequence[ast.stmt],
) -> tuple[frozenset[str], bool]:
    """Direct `super().<attr>` names in `statements`, and whether any non-attribute `super()` use exists."""

    attrs: set[str] = set()
    dynamic = False
    attribute_super_ids: set[int] = set()
    for statement in statements:
        for item in ast.walk(statement):
            match item:
                case ast.Attribute(value=ast.Call(func=ast.Name(id="super")) as call):
                    attrs.add(item.attr)
                    attribute_super_ids.add(id(call))
    for statement in statements:
        for item in ast.walk(statement):
            match item:
                case ast.Call(func=ast.Name(id="super")) if id(item) not in attribute_super_ids:
                    dynamic = True
                    break
        if dynamic:
            break
    return frozenset(attrs), dynamic


def _super_looked_up_names(
    node: ast.ClassDef, *, exclude_methods: frozenset[str] = frozenset()
) -> tuple[frozenset[str], bool]:
    """Direct `super().<attr>` names in `node`, skipping methods in `exclude_methods`."""

    statements = tuple(
        statement
        for statement in node.body
        if not (
            isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
            and statement.name in exclude_methods
        )
    )
    return _super_looked_up_names_in_statements(statements)


def _super_looked_up_names_in_methods(
    node: ast.ClassDef, method_names: frozenset[str]
) -> tuple[frozenset[str], bool]:
    """Direct `super().<attr>` names inside `node`'s direct methods in `method_names`."""

    statements = tuple(
        statement
        for statement in node.body
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
        and statement.name in method_names
    )
    return _super_looked_up_names_in_statements(statements)


def _has_super_call(node: ast.ClassDef) -> bool:
    attrs, dynamic = _super_looked_up_names(node)
    return bool(attrs) or dynamic


@dataclass(frozen=True)
class DescendantBaseDrop:
    """Direct owner bases dropped from a descendant of the composer so C3
    still orders the descendant once the composer inherits those owners."""

    descendant: OverlapClass
    dropped: tuple[tuple[ast.expr, str], ...]

    def header_edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        node = self.descendant.node
        header = ClassHeaderSpanSourceAuthority(
            node, snapshot.sources_by_file_path[self.descendant.file_path]
        )
        dropped = frozenset(id(base) for base, _supplier in self.dropped)
        return header.source_edits(
            header.with_base_items(
                tuple(
                    header.item_source_in(header.source, base)
                    for base in node.bases
                    if id(base) not in dropped
                )
            ),
            file_path=self.descendant.file_path,
            rationale=rationale,
        )

    def rationale(self) -> str:
        return " ".join(
            f"Drops `{ast.unparse(base)}` from `{self.descendant.qualname}`'s bases: "
            f"`{supplier.rpartition('.')[2]}` now supplies it."
            for base, supplier in self.dropped
        )


def emit_descendant_drop_edits(
    snapshot: CodemodSourceSnapshot,
    drops: Sequence[DescendantBaseDrop],
    rationale: str,
    *,
    skip_obsolete_import_paths: frozenset[str] = frozenset(),
) -> tuple[NominalSourceEdit, ...]:
    """Header edits and per-file obsolete import removals for descendant drops."""

    if not drops:
        return ()
    edits: list[NominalSourceEdit] = []
    dropped_by_file: dict[str, list[ast.expr]] = {}
    for drop in drops:
        edits.extend(drop.header_edits(snapshot, rationale))
        if drop.descendant.file_path not in skip_obsolete_import_paths:
            dropped_by_file.setdefault(drop.descendant.file_path, []).extend(
                base for base, _supplier in drop.dropped
            )
    for file_path, dropped_nodes in dropped_by_file.items():
        edits.extend(
            obsolete_import_edits(snapshot, file_path, tuple(dropped_nodes), rationale)
        )
    return tuple(edits)


@dataclass(frozen=True)
class ComposedAncestry:
    """A composer's C3 order before and after its owners become its first bases.

    Python looks every name up along the class's C3 order, and the specified
    lookup winners are fixed by the requirement, whatever the representation
    (paper1 Theorem 4.17). So composing keeps the class's behaviour exactly
    when every name keeps its winner: a name the class keeps resolves where it
    did, a name it deletes resolves to its owner's equal declaration, and it
    gains no name. The old ancestors keep their order, so dataclass collection
    walks them as before. An ancestor the class gains besides its owners adds
    no fields or metaclass and is read as no identity: a type test of it would
    answer differently for the class. Its creation hook, `__init_subclass__`,
    is a name like any other, so the composer's creation runs the same hook.
    Every scanned descendant of the composer is proved by the same C3 order and
    lookup check; when a descendant already listed an owner directly ahead of
    the composer, dropping that now-redundant direct base is proved and emitted
    with the composition.
    """

    snapshot: CodemodSourceSnapshot
    composer: OverlapClass
    owners: tuple[OverlapClass, ...]
    deleted: frozenset[str]
    peer_overrides: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    peer_deleted: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def creation(self) -> ClassCreationProof:
        """What the composer's creation reads. An abstract method moved to an owner
        `ABCMeta` creates stays abstract: `ABCMeta` takes each base's abstract
        names and keeps those the class still resolves to an abstract function,
        which is the owner's equal declaration."""

        proof = ClassCreationProof.composing(
            self.snapshot,
            self.composer.facts,
            self.ancestry,
            tuple((owner.qualname, owner.node) for owner in self.owners),
            MroWalk(self.before, self.after, self.composer.symbol, self.deleted),
        )
        abstract_owners = (
            self.owners
            if proof.preserves_plain_abstract_methods()
            else tuple(
                owner
                for owner in self.owners
                if NativeMroBase.ABSTRACT_ROOT.value in self.c3.linearized(owner.symbol)
            )
        )
        kept = frozenset(
            name for owner in abstract_owners for name in self.names(owner.symbol, composed=False)
        ) - frozenset(
            name
            for owner in self.owners
            if owner not in abstract_owners
            for name in self.names(owner.symbol, composed=False)
        )
        return replace(proof, abstract_moved=proof.abstract_moved - kept)

    @property
    def c3(self) -> ClassOverlapVerdicts:
        """The C3 orders of the ancestry, scanned or installed: `require_static_c3`
        read every one of them through this same lookup."""

        return self.snapshot.class_overlap_verdicts

    def names(self, symbol: str, *, composed: bool) -> frozenset[str]:
        """What a class declares; the composer, once composed, without its deleted names."""

        if NativeMroBase.for_qualified_name(symbol) is not None:
            return frozenset()
        if (native := namespace_read_native(symbol)) is not None:
            return native_declared_names(native)
        declared = self.c3.declared(symbol).body_declaration_names
        if composed:
            if symbol == self.composer.symbol:
                return declared - self.deleted
            if symbol in self.peer_deleted:
                return declared - self.peer_deleted[symbol]
        return declared

    @cached_property
    def before(self) -> tuple[str, ...]:
        """The composer's C3 order as declared."""

        return self.c3.linearized(self.composer.symbol)

    @cached_property
    def kept_bases(self) -> tuple[str, ...]:
        return tuple(
            base for base in self.c3.bases(self.composer.symbol) if base != NativeMroBase.OBJECT.value
        )

    @cached_property
    def after(self) -> tuple[str, ...]:
        """The composer's C3 order with its owners as its first bases."""

        owner_symbols = tuple(owner.symbol for owner in self.owners)
        return self.c3.linearized(self.composer.symbol, (*owner_symbols, *self.kept_bases))

    @cached_property
    def restated(self) -> tuple[tuple[ast.expr, str], ...]:
        """Each direct base of the composer another of its bases, its owners first,
        already supplies, with that base (`DeclaredC3.restated_bases`)."""

        referenced = tuple(referenced_bases(self.composer.node))
        if len(referenced) != len(self.composer.node.bases):
            return ()
        restated = self.c3.restated_bases(
            self.composer.symbol,
            tuple(isinstance(node, (ast.Name, ast.Attribute)) for node, _parts in referenced),
            tuple(owner.symbol for owner in self.owners),
        )
        return tuple((referenced[index][0], supplier) for index, supplier in restated)

    @cached_property
    def redundant_bases(self) -> tuple[ast.expr, ...]:
        return tuple(node for node, _supplier in self.restated)

    def header_bases(self, header: ClassHeaderSpanSourceAuthority) -> tuple[str, ...]:
        """The composer's new base list: its owners first, then every base it
        lists that is not redundant, as the header spells it."""

        dropped = frozenset(id(node) for node in self.redundant_bases)
        return (
            *(owner.name for owner in self.owners),
            *(header.item_source_in(header.source, base) for base in self.composer.node.bases if id(base) not in dropped),
        )

    def rationale(self, rationale: str) -> str:
        """The step's rationale, naming each base the composer or a descendant no longer lists."""

        return " ".join(
            (
                rationale,
                *(
                    f"Drops `{ast.unparse(node)}` from `{self.composer.qualname}`'s bases: "
                    f"`{supplier.rpartition('.')[2]}` already supplies it."
                    for node, supplier in self.restated
                ),
                *(drop.rationale() for drop in self.descendant_drops),
            )
        )

    def descendant_edits(
        self,
        rationale: str,
        *,
        skip_obsolete_import_paths: frozenset[str] = frozenset(),
    ) -> tuple[NominalSourceEdit, ...]:
        return emit_descendant_drop_edits(
            self.snapshot,
            self.descendant_drops,
            rationale,
            skip_obsolete_import_paths=skip_obsolete_import_paths,
        )

    @cached_property
    def descendant_drops(self) -> tuple[DescendantBaseDrop, ...]:
        """Prove every scanned descendant of the composer still linearizes and
        keeps its lookups; drop any direct plain owner base whose presence ahead
        of the composer breaks C3 when dropping it is proved behaviour-preserving."""

        class_index = self.snapshot.class_overlap_verdicts.class_index
        descendant_set = frozenset(class_index.descendant_symbols(self.composer.symbol))
        if not descendant_set:
            return ()
        owner_symbols = tuple(owner.symbol for owner in self.owners)
        owner_set = frozenset(owner_symbols)
        ordered = sorted(
            descendant_set,
            key=lambda sym: (
                len(frozenset(class_index.ancestor_symbols(sym)) & descendant_set),
                sym,
            ),
        )
        overrides: dict[str, tuple[str, ...]] = {
            **self.peer_overrides,
            self.composer.symbol: (*owner_symbols, *self.kept_bases),
        }
        dropped_by_symbol: dict[str, frozenset[str]] = {}
        drops: list[DescendantBaseDrop] = []
        for symbol in ordered:
            descendant = OverlapClass.for_symbol(self.snapshot, symbol)
            d_ancestry = require_static_c3(self.snapshot, descendant.facts)
            before_d = self.c3.linearized(symbol)
            dropped_symbols: tuple[str, ...] = ()
            try:
                after_d = self.c3.linearized_with(symbol, overrides)
            except NeedsInput:
                referenced = tuple(referenced_bases(descendant.node))
                if len(referenced) != len(descendant.node.bases):
                    raise
                listed = self.c3.bases(symbol)
                drop_indices = tuple(
                    index
                    for index, ((base_node, _parts), base_symbol) in enumerate(
                        zip(referenced, listed)
                    )
                    if isinstance(base_node, (ast.Name, ast.Attribute))
                    and base_symbol in owner_set
                    and base_symbol not in BASES_READ_AT_CREATION
                )
                if not drop_indices:
                    raise
                drop_index_set = frozenset(drop_indices)
                new_d_bases = tuple(
                    base for index, base in enumerate(listed) if index not in drop_index_set
                ) or (NativeMroBase.OBJECT.value,)
                after_d = self.c3.linearized_with(symbol, {**overrides, symbol: new_d_bases})
                require_rewritable_header(self.snapshot, descendant)
                dropped_symbols = tuple(listed[index] for index in drop_indices)
                creation = ClassCreationProof.dropping(
                    self.snapshot, descendant.facts, d_ancestry, dropped_symbols
                )
                creation.require_unchanged()
                BasesReaders(self.snapshot).require_unread(
                    descendant.facts, dropped_symbols, creation.installed_packages()
                )
                if descendant.facts.dataclass_declaration.generates_construction and any(
                    owner.own_field_names
                    for owner in self.owners
                    if owner.symbol in dropped_symbols
                ):
                    dropped_names = ", ".join(
                        f"`{item.rpartition('.')[2]}`" for item in dropped_symbols
                    )
                    raise NeedsInput(
                        f"Dropping {dropped_names} "
                        f"from dataclass `{descendant.qualname}` may reorder its fields",
                        NeededInput.PROOF,
                    )
                overrides[symbol] = new_d_bases
                dropped_by_symbol[symbol] = frozenset(dropped_symbols)
                drops.append(
                    DescendantBaseDrop(
                        descendant,
                        tuple(
                            (referenced[index][0], self.composer.symbol)
                            for index in drop_indices
                        ),
                    )
                )
            ancestor_dropped: set[str] = set()
            for ancestor in before_d[1:]:
                ancestor_dropped |= dropped_by_symbol.get(ancestor, frozenset())
            shifted = frozenset(dropped_symbols) | (frozenset(before_d) & ancestor_dropped)
            kept_before = tuple(item for item in before_d if item not in shifted)
            kept_after = tuple(
                item for item in after_d if item in before_d and item not in shifted
            )
            if kept_after != kept_before:
                raise NeedsInput(
                    f"Composing reorders `{descendant.qualname}`'s ancestors: "
                    f"{[item.rpartition('.')[2] for item in before_d]} becomes "
                    f"{[item.rpartition('.')[2] for item in after_d]}",
                    NeededInput.PROOF,
                )
            for shifted_owner in sorted(shifted):
                before_pos = before_d.index(shifted_owner)
                after_pos = after_d.index(shifted_owner)
                passed = tuple(
                    item
                    for item in before_d
                    if before_d.index(item) > before_pos
                    and item in after_d
                    and after_d.index(item) < after_pos
                )
                for checked in (shifted_owner, *passed):
                    if class_index.class_for(checked) is None or _has_super_call(
                        OverlapClass.for_symbol(self.snapshot, checked).node
                    ):
                        raise NeedsInput(
                            f"Dropping `{shifted_owner.rpartition('.')[2]}` shifts "
                            f"`{checked.rpartition('.')[2]}` in `{descendant.qualname}`'s MRO "
                            "across a `super()` call",
                            NeededInput.PROOF,
                        )
                owner_names = self.names(shifted_owner, composed=False) - {"__slots__"}
                for item in passed:
                    overlap = sorted(owner_names & (self.names(item, composed=True) - {"__slots__"}))
                    if overlap:
                        raise NeedsInput(
                            f"Dropping `{shifted_owner.rpartition('.')[2]}` from "
                            f"`{descendant.qualname}` reorders {overlap} with "
                            f"`{item.rpartition('.')[2]}`",
                            NeededInput.PROOF,
                        )
            d_names = frozenset().union(
                *(self.names(item, composed=False) for item in before_d),
                *(self.names(item, composed=False) for item in after_d),
            )
            for name in sorted(d_names):
                was = next(
                    (item for item in before_d if name in self.names(item, composed=False)),
                    None,
                )
                becomes = next(
                    (item for item in after_d if name in self.names(item, composed=True)),
                    None,
                )
                if was == becomes:
                    continue
                if was == self.composer.symbol and name in self.deleted and (
                    becomes in owner_set or becomes in self._owner_providers_for(name)
                ):
                    continue
                if (
                    was is not None
                    and was in self.peer_deleted
                    and name in self.peer_deleted[was]
                    and (becomes in owner_set or becomes in self._owner_providers_for(name))
                ):
                    continue
                if name == "__slots__" and was in shifted and becomes == self.composer.symbol:
                    continue
                if (
                    was is not None
                    and becomes is not None
                    and self._is_identical_field_shift(name, was, becomes, owner_set)
                ):
                    continue
                raise NeedsInput(
                    f"Composing makes `{descendant.qualname}.{name}` resolve to "
                    f"`{becomes or 'nothing'}` instead of `{was or 'nothing'}`",
                    NeededInput.PROOF,
                )
            self.require_super_lookups(descendant.qualname, before_d, after_d)
            d_bases = overrides.get(symbol, self.c3.bases(symbol))
            non_object_bases = tuple(
                base for base in d_bases if base != NativeMroBase.OBJECT.value
            )
            if len(non_object_bases) > 1:
                self.require_slots_fit(non_object_bases)
        return tuple(drops)

    def _is_identical_field_shift(
        self,
        name: str,
        was: str,
        becomes: str,
        owner_symbols: Iterable[str],
    ) -> bool:
        """Whether shifting `name` from `was` to `becomes` swaps two proved-identical
        dataclass field declarations (e.g., an inherited mixin field and an identical
        field declared on the composed owner)."""

        if becomes not in owner_symbols and becomes not in self._owner_providers_for(name):
            return False
        if NativeMroBase.for_qualified_name(was) is not None:
            return False
        if NativeMroBase.for_qualified_name(becomes) is not None:
            return False
        if namespace_read_native(was) is not None or namespace_read_native(becomes) is not None:
            return False
        if (
            was not in self.c3.bodies.classes_by_symbol
            or becomes not in self.c3.bodies.classes_by_symbol
        ):
            return False
        was_decl = self.c3.bodies.declarations_of(was).get(name)
        becomes_decl = self.c3.bodies.declarations_of(becomes).get(name)
        return (
            was_decl is not None
            and becomes_decl is not None
            and was_decl.kind.is_field
            and was_decl.same_declaration_as(becomes_decl)
        )

    def _owner_providers_for(self, name: str) -> frozenset[str]:
        """The declaring class(es) in each owner's MRO that supply `name`."""

        providers: list[str] = []
        for owner in self.owners:
            provider = next(
                (
                    symbol
                    for symbol in self.c3.linearized(owner.symbol)
                    if name in self.names(symbol, composed=False)
                ),
                None,
            )
            if provider is not None:
                providers.append(provider)
        return frozenset(providers)

    @cached_property
    def ancestry(self) -> tuple[CompactIndexedClass, ...]:
        """The composed class's closed ancestry."""

        composer = self.composer
        ancestry = {
            indexed.symbol: indexed
            for start in (composer, *self.owners)
            for indexed in require_static_c3(self.snapshot, start.facts)
        }
        owner_symbols = tuple(owner.symbol for owner in self.owners)
        before = self.before
        for owner in self.owners:
            if owner.symbol in before:
                raise ValueError(f"`{owner.qualname}` is already an ancestor")
        kept_bases = self.kept_bases
        after = self.after
        if tuple(symbol for symbol in after if symbol in before) != before:
            raise NeedsInput(
                f"Composing reorders `{composer.qualname}`'s ancestors: "
                f"{[symbol.rpartition('.')[2] for symbol in before]} becomes "
                f"{[symbol.rpartition('.')[2] for symbol in after]}",
                NeededInput.PROOF,
            )
        gained = tuple(
            symbol for symbol in after if symbol not in before and symbol not in owner_symbols
        )
        for symbol in gained:
            self.require_inert_gain(symbol)
        names = frozenset().union(
            *(self.names(symbol, composed=False) for symbol in after)
        )
        for name in sorted(names):
            was = next(
                (symbol for symbol in before if name in self.names(symbol, composed=False)), None
            )
            becomes = next(
                (symbol for symbol in after if name in self.names(symbol, composed=True)), None
            )
            if name in self.deleted and (
                becomes in owner_symbols or becomes in self._owner_providers_for(name)
            ):
                continue
            if (
                was is not None
                and becomes is not None
                and self._is_identical_field_shift(name, was, becomes, owner_symbols)
            ):
                continue
            if was != becomes:
                raise NeedsInput(
                    f"Composing makes `{composer.qualname}.{name}` resolve to "
                    f"`{becomes or 'nothing'}` instead of `{was or 'nothing'}`",
                    NeededInput.PROOF,
                )
        self.require_super_lookups(composer.qualname, before, after)
        self.require_slots_fit(kept_bases)
        self.descendant_drops
        class_index = self.snapshot.class_overlap_verdicts.class_index
        ClassReferenceSites(self.snapshot, frozenset(gained)).require_no_identity_reads(
            {symbol: AnswersFor.gaining(symbol, (composer.symbol,), class_index) for symbol in gained}
        )
        return tuple(ancestry.values())

    @cached_property
    def construction_index(self) -> CompactClassFamilyIndex:
        """Project the composed declarations through the existing constructor index."""

        original = self.c3.class_index
        declaration = self.composer.facts
        owners = tuple(owner.symbol for owner in self.owners)
        references = tuple(
            BoundNominalReference(
                (owner.name,),
                CompactNominalBinding(
                    owner.symbol, CompactNominalBindingKind.LOCAL_DECLARATION
                ),
            )
            for owner in self.owners
        )
        facet = declaration.dataclass_declaration.require_standard(
            "Composed construction requires a standard dataclass"
        )
        projected = replace(
            declaration,
            declared_base_names=(*owners, *declaration.declared_base_names),
            base_references=(*references, *declaration.base_references),
            resolved_base_symbols=(*owners, *declaration.resolved_base_symbols),
            direct_base_count=len(owners) + declaration.direct_base_count,
            base_key_type_names=(
                *(None for _owner in owners), *declaration.base_key_type_names
            ),
            subscripted_base_positions=tuple(
                position + len(owners) for position in declaration.subscripted_base_positions
            ),
            dataclass_declaration=replace(
                facet,
                fields=tuple(
                    field for field in facet.fields if field.name not in self.deleted
                ),
            ),
        )
        return CompactClassFamilyIndex(
            {**original.classes_by_symbol, declaration.symbol: projected}
        )

    def preserves_construction(self) -> bool:
        """Keep positional binding when only inert keyword-only fields move.

        The normal constructor authority checks every descendant, including
        field overrides. InitVar order and default-factory execution must not
        change merely because a class's stored field order changes.
        """

        original = self.c3.class_index
        if any(
            field.name in self.deleted
            and field.role is CompactDataclassFieldRole.KEYWORD_ONLY_SENTINEL
            for field in self.composer.facts.dataclass_declaration.fields
        ):
            return False
        projected = self.construction_index
        family = (
            self.composer.symbol,
            *original.descendant_symbols(self.composer.symbol),
        )
        for symbol in family:
            before_mro = original.declared_mro_type(symbol)
            after_mro = projected.declared_mro_type(symbol)
            if before_mro is None or after_mro is None:
                return False
            before = original.dataclass_fields(before_mro)
            after = projected.dataclass_fields(after_mro)
            if {
                name: (field.role, field.binding) for name, field in before.items()
            } != {
                name: (field.role, field.binding) for name, field in after.items()
            }:
                return False
            if proved_construction_parameters(
                self.snapshot, symbol
            ) != projected.construction_parameters(symbol):
                return False
            if tuple(
                name
                for name, field in before.items()
                if field.role is CompactDataclassFieldRole.INIT_ONLY
            ) != tuple(
                name
                for name, field in after.items()
                if field.role is CompactDataclassFieldRole.INIT_ONLY
            ):
                return False
            for name in self.deleted:
                field = before.get(name)
                if field is None:
                    continue
                if field.binds_by_position(symbol):
                    return False
                call = field.declaration_call
                if call is not None and (
                    call.callee != "dataclasses.field"
                    or call.splats
                    or "default_factory" in call.keywords
                ):
                    return False
        return True

    def require_super_lookups(
        self,
        subject_qualname: str,
        before: tuple[str, ...],
        after: tuple[str, ...],
    ) -> None:
        """Every `super().<attr>` lookup along `before -> after` keeps its next-MRO winner."""

        class_index = self.snapshot.class_overlap_verdicts.class_index
        owner_set = frozenset(owner.symbol for owner in self.owners)
        before_set = frozenset(before)
        all_names = frozenset().union(
            *(self.names(item, composed=False) for item in after)
        )

        # 1. Existing classes in `before` whose post-class MRO tail changed.
        for index_before, cls_sym in enumerate(before):
            if cls_sym not in after:
                continue
            b_tail = before[index_before + 1 :]
            a_tail = after[after.index(cls_sym) + 1 :]
            if a_tail == b_tail:
                continue
            if class_index.class_for(cls_sym) is not None:
                excluded = (
                    self.deleted
                    if cls_sym == self.composer.symbol
                    else self.peer_deleted.get(cls_sym, frozenset())
                )
                attrs, dynamic = _super_looked_up_names(
                    OverlapClass.for_symbol(self.snapshot, cls_sym).node,
                    exclude_methods=excluded,
                )
                check_names = all_names if dynamic else attrs
            elif any(item not in before_set for item in a_tail):
                check_names = all_names
            else:
                continue
            for name in sorted(check_names):
                was = next(
                    (s for s in b_tail if name in self.names(s, composed=False)), None
                )
                becomes = next(
                    (s for s in a_tail if name in self.names(s, composed=True)), None
                )
                if was == becomes:
                    continue
                if (
                    was == self.composer.symbol
                    and name in self.deleted
                    and becomes in owner_set
                ):
                    continue
                if (
                    was is not None
                    and was in self.peer_deleted
                    and name in self.peer_deleted[was]
                    and becomes in owner_set
                ):
                    continue
                raise NeedsInput(
                    f"Composing makes `super().{name}` in `{cls_sym.rpartition('.')[2]}` "
                    f"(via `{subject_qualname}`) resolve to `{becomes or 'nothing'}` "
                    f"instead of `{was or 'nothing'}`",
                    NeededInput.PROOF,
                )

        # 2. Newly inserted owners and gained ancestors calling `super()` into the composed tail.
        composer_tail = (
            before[before.index(self.composer.symbol) + 1 :]
            if self.composer.symbol in before
            else ()
        )
        for index_after, ins in enumerate(after):
            if ins in before_set or class_index.class_for(ins) is None:
                continue
            ins_node = OverlapClass.for_symbol(self.snapshot, ins).node
            moved_methods = (
                frozenset(
                    statement.name
                    for statement in ins_node.body
                    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
                    and statement.name in self.deleted
                )
                if ins in owner_set and self.composer.symbol in before
                else frozenset()
            )
            a_tail = after[index_after + 1 :]
            attrs, dynamic = _super_looked_up_names(ins_node, exclude_methods=moved_methods)
            check_names = all_names if dynamic else attrs
            if check_names:
                ins_tail = self.c3.linearized(ins)[1:]
                for name in sorted(check_names):
                    was = next(
                        (s for s in ins_tail if name in self.names(s, composed=False)), None
                    )
                    becomes = next(
                        (s for s in a_tail if name in self.names(s, composed=True)), None
                    )
                    if was != becomes:
                        raise NeedsInput(
                            f"Composing makes `super().{name}` in `{ins.rpartition('.')[2]}` "
                            f"(via `{subject_qualname}`) resolve to `{becomes or 'nothing'}` "
                            f"instead of `{was or 'nothing'}`",
                            NeededInput.PROOF,
                        )
            if moved_methods:
                moved_attrs, moved_dynamic = _super_looked_up_names_in_methods(
                    ins_node, moved_methods
                )
                moved_check_names = all_names if moved_dynamic else moved_attrs
                for name in sorted(moved_check_names):
                    was = next(
                        (s for s in composer_tail if name in self.names(s, composed=False)),
                        None,
                    )
                    becomes = next(
                        (s for s in a_tail if name in self.names(s, composed=True)),
                        None,
                    )
                    if was != becomes:
                        raise NeedsInput(
                            f"Composing makes `super().{name}` in `{ins.rpartition('.')[2]}` "
                            f"(via `{subject_qualname}`) resolve to `{becomes or 'nothing'}` "
                            f"instead of `{was or 'nothing'}`",
                            NeededInput.PROOF,
                        )

    def require_inert_gain(self, symbol: str) -> None:
        if NativeMroBase.for_qualified_name(symbol) is not None:
            raise NeedsInput(
                f"Composing makes `{self.composer.qualname}` a `{symbol}`", NeededInput.PROOF
            )
        if namespace_read_native(symbol) is not None:
            return
        indexed = self.c3.declared(symbol)
        if indexed.metaclass_names or "metaclass" in indexed.class_keyword_names:
            raise NeedsInput(
                f"Composing gives `{self.composer.qualname}` the metaclass of `{indexed.qualname}`",
                NeededInput.PROOF,
            )
        if any(
            declaration.kind.is_field and declaration.name not in self.deleted
            for declaration in indexed.body_declarations
        ):
            raise NeedsInput(
                f"Composing gives `{self.composer.qualname}` the fields of `{indexed.qualname}`",
                NeededInput.PROOF,
            )

    def require_slots_fit(self, kept_bases: tuple[str, ...]) -> None:
        """Two bases with non-empty instance slots cannot share one layout."""

        if not kept_bases:
            return
        for owner in self.owners:
            declared = any(
                isinstance(statement, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "__slots__"
                    for target in statement.targets
                )
                and not (isinstance(statement.value, (ast.Tuple, ast.List)) and not statement.value.elts)
                for statement in owner.node.body
            )
            if declared or (owner.option("slots") == "True" and owner.own_field_names):
                raise NeedsInput(
                    f"`{owner.qualname}` lays out instance slots beside "
                    f"`{self.composer.qualname}`'s other bases",
                    NeededInput.PROOF,
                )


def require_no_creation_keywords(owner: OverlapClass) -> None:
    if owner.node.keywords:
        raise NeedsInput(
            f"`{owner.qualname}` passes class creation keywords: NRA needs a proof "
            "that the new base leaves what its class creation sees unchanged",
            NeededInput.PROOF,
        )


def require_rewritable_header(snapshot: CodemodSourceSnapshot, composer: OverlapClass) -> None:
    header = ClassHeaderSpanSourceAuthority(composer.node, snapshot.sources_by_file_path[composer.file_path])
    if not header.can_rewrite:
        raise NeedsInput(f"`{composer.qualname}` has an unrewritable header", NeededInput.OPERATION)


def require_declared_before(owner: OverlapClass, composer: OverlapClass) -> None:
    if owner.file_path == composer.file_path and owner.node.lineno > composer.node.lineno:
        raise NeedsInput(f"`{owner.qualname}` is declared after `{composer.qualname}`", NeededInput.SOURCE_CHANGE)


@dataclass(frozen=True)
class ClassComposition:
    """A class restates an existing class's whole body; it composes that class instead.

    The owner becomes the first base and the restated declarations go. With
    the owner's own C3 order `[owner, object]`, or `[owner, ABC, object]` for a
    class already an `ABC`, and the owner not already an ancestor, C3 places it
    right after the class and leaves every other ancestor in order, so a name the class kept resolves as before and a
    deleted name resolves to the owner's equal declaration. Dataclass
    collection then walks the old ancestors, the owner, the class: the field
    order is compared, not assumed.
    """

    snapshot: CodemodSourceSnapshot
    owner: OverlapClass
    restating: OverlapClass
    restated: RestatedDeclarations

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        owner_reference: SourceRewriteTarget,
        restating_reference: SourceRewriteTarget,
    ) -> Self:
        owner = OverlapClass.require(snapshot, owner_reference)
        restating = OverlapClass.require(snapshot, restating_reference)
        require_verdict(
            snapshot, (restating.symbol,), ComposeExisting, owner_symbol=owner.symbol
        )
        body = owner.node.body[1:] if is_docstring_statement(owner.node.body[0]) else owner.node.body
        # A string statement documents the field before it and runs nothing;
        # `pass` and `...` are empty-body placeholders for inherited owners.
        if any(
            not declared_names(statement)
            and not is_docstring_statement(statement)
            and not isinstance(statement, ast.Pass)
            and not (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
                and statement.value.value is Ellipsis
            )
            for statement in body
        ):
            raise NeedsInput(f"`{owner.qualname}` runs statements beyond declarations", NeededInput.SOURCE_CHANGE)
        verdicts = snapshot.class_overlap_verdicts
        class_index = verdicts.class_index
        restating_own = verdicts.bodies.declarations_of(restating.symbol)
        owner_own = verdicts.bodies.declarations_of(owner.symbol)
        candidate_names: list[str] = [
            name for name in owner_own if name in restating_own
        ]
        for ancestor_symbol in class_index.ancestor_symbols(owner.symbol):
            if class_index.class_for(ancestor_symbol) is None:
                continue
            for name, anc_decl in verdicts.bodies.declarations_of(ancestor_symbol).items():
                rest_decl = restating_own.get(name)
                if (
                    rest_decl is not None
                    and name not in owner_own
                    and anc_decl.same_declaration_as(rest_decl)
                ):
                    candidate_names.append(name)
        restated_names = tuple(dict.fromkeys(candidate_names))
        if not restated_names:
            raise NeedsInput(
                f"`{restating.qualname}` declares none of `{owner.qualname}`'s body itself",
                NeededInput.SOURCE_CHANGE,
            )
        restated = RestatedDeclarations.require(
            snapshot,
            owner,
            restating,
            restated_names,
        )
        composition = cls(snapshot, owner, restating, restated)
        NeedsInput.every(
            composition.require_owner_is_a_root,
            composition.require_resolved_declarations_match,
            composition.require_field_order,
            lambda: restated.require_no_owner_bound_values(snapshot),
            composition.require_no_gained_identity_reads,
            lambda: owner.file_path != restating.file_path or composition.relocation.require_safe(snapshot),
        )
        return composition

    def require_resolved_declarations_match(self) -> None:
        verdicts = self.snapshot.class_overlap_verdicts
        owner_resolved = verdicts.resolved_declarations(self.owner.symbol)
        restating_resolved = verdicts.resolved_declarations(self.restating.symbol)
        for name, owner_entry in owner_resolved.items():
            rest_entry = restating_resolved.get(name)
            if rest_entry is None or not owner_entry.declaration.require_proved(
                f"`{self.owner.qualname}.{name}`"
            ).same_declaration_as(
                rest_entry.declaration.require_proved(f"`{self.restating.qualname}.{name}`")
            ):
                raise NeedsInput(
                    f"`{self.restating.qualname}.{name}` differs from `{self.owner.qualname}.{name}`",
                    NeededInput.SOURCE_CHANGE,
                )

    def require_no_gained_identity_reads(self) -> None:
        verdicts = self.snapshot.class_overlap_verdicts
        class_index = verdicts.class_index
        restating_ancestors = frozenset(class_index.ancestor_symbols(self.restating.symbol))
        gained_ancestors = frozenset(
            symbol
            for symbol in verdicts.linearized(self.owner.symbol)
            if class_index.class_for(symbol) is not None
            and symbol not in restating_ancestors
        )
        ClassReferenceSites(self.snapshot, gained_ancestors).require_no_identity_reads(
            {
                symbol: AnswersFor.gaining(symbol, (self.restating.symbol,), class_index)
                for symbol in gained_ancestors
            }
        )

    def require_owner_is_a_root(self) -> None:
        owner, restating = self.owner, self.restating
        NeedsInput.every(
            lambda: require_no_creation_keywords(owner),
            lambda: self.composed.creation().require_unchanged(),
            lambda: restating.require_dataclass_base(owner, self.restated.names),
            lambda: require_rewritable_header(self.snapshot, restating),
        )

    def require_field_order(self) -> None:
        """Old and new dataclass collection bind the same values.

        Either the class's own new field names keep their order (the class's
        own fields before; the owner's, then the class's remaining ones,
        after), or the owner is keyword-only and the class becomes so too,
        which `KeywordOnlyComposition` proves safe.
        """

        if self.keyword_only is not None:
            self.keyword_only.require()

    @cached_property
    def composed(self) -> ComposedAncestry:
        """The composer's C3 order with the owner first."""

        return ComposedAncestry(
            self.snapshot, self.restating, (self.owner,), frozenset(self.restated.deleted_names)
        )

    @cached_property
    def keyword_only(self) -> KeywordOnlyComposition | None:
        """The keyword-only proof this composition needs, if its order or its
        keyword-only-ness changes."""

        return self.restating.keyword_only_composed_by(self)

    def dataclass_keyword_only(self) -> KeywordOnlyComposition | None:
        """The keyword-only proof a dataclass composer needs."""

        restating = self.restating
        owner_fields = self.owner.resolved_dataclass_field_names(self.snapshot)
        before, after = composed_field_order(
            self.snapshot,
            owner_fields,
            restating,
        )
        if before == after and restating.preserves_dataclass_kw_only_from(
            self.snapshot,
            (self.owner,),
            owner_fields,
        ):
            return None
        if self.composed.preserves_construction():
            KeywordOnlyComposition(self.snapshot, restating).require_field_order_safety()
            return None
        if self.owner.option("kw_only") != "True":
            raise NeedsInput(
                f"Composing `{self.owner.qualname}` reorders the fields of "
                f"`{restating.qualname}`: {before} becomes {after}, and the owner "
                "is not keyword-only", NeededInput.SOURCE_CHANGE
            )
        return KeywordOnlyComposition(self.snapshot, restating)

    @cached_property
    def relocation(self) -> ModuleDeclarationRelocation:
        return ModuleDeclarationRelocation.before_user(
            self.snapshot, declaration=self.owner, user=self.restating
        )

    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        restating = self.restating
        rationale = self.composed.rationale(
            KeptDocumentation.composing(self.restated).rationale(rationale)
        )
        source = self.snapshot.sources_by_file_path[restating.file_path]
        header = ClassHeaderSpanSourceAuthority(restating.node, source)
        deletion = StatementDeletionSource(
            source=source, node=restating.node, file_path=restating.file_path
        )
        same_module = self.owner.file_path == restating.file_path
        return (
            *(
                self.relocation.source_edits(
                    f"Declare `{self.owner.qualname}` before `{restating.qualname}` "
                    "composes it."
                )
                if same_module
                else self.owner_import_edits(rationale)
            ),
            *header.source_edits(
                header.with_base_items(self.composed.header_bases(header)),
                file_path=restating.file_path,
                rationale=rationale,
            ),
            *(
                ()
                if self.keyword_only is None
                else self.keyword_only.decorator_edits(rationale)
            ),
            *deletion.physical_edits(
                file_path=restating.file_path,
                replacements=deletion.replacements_for_statements(
                    self.restated.written_statements
                ),
                rationale=rationale,
            ),
            *obsolete_import_edits(
                self.snapshot,
                restating.file_path,
                (*self.restated.statements, *self.composed.redundant_bases),
                rationale,
            ),
            *self.composed.descendant_edits(
                rationale,
                skip_obsolete_import_paths=frozenset((restating.file_path,)),
            ),
        )

    def owner_import_edits(self, rationale: str) -> tuple[ModuleImportMutation, ...]:
        return owner_import(self.snapshot, self.owner, self.restating, rationale).edits()


@dataclass(frozen=True)
class CoveringComposition:
    """Classes restating a block that existing classes already own between them
    compose those classes instead (#96).

    The proof is the extract-mixin verdict's permitted `compose_existing`
    owner on the current source. Each composer restates every owner's whole
    body, so deleting its copies loses nothing; each owner is a root, or an
    `ABC` composed into an `ABC`, so C3 places the owners right after the composer, in the given order, ahead of
    its old ancestors. The owners are declared in other modules or before
    every composer, and the composers' dataclass field order must come out
    the same: no keyword-only route is taken for owners other classes use.
    """

    snapshot: CodemodSourceSnapshot
    owners: tuple[OverlapClass, ...]
    composers: tuple[OverlapClass, ...]
    restated: tuple[tuple[RestatedDeclarations, ...], ...]

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        owner_references: Sequence[SourceRewriteTarget],
        composer_references: Sequence[SourceRewriteTarget],
    ) -> Self:
        owners = tuple(OverlapClass.require(snapshot, reference) for reference in owner_references)
        composers = tuple(
            OverlapClass.require(snapshot, reference) for reference in composer_references
        )
        if len(owners) < 2 or not composers:
            raise ValueError("A covering composition needs two owners and a composer")
        block = tuple(
            declaration.name for owner in owners for declaration in owner.facts.body_declarations
        )
        require_owner_candidate(
            snapshot,
            composers[0].symbol,
            ComposeExistingOwner,
            tuple(owner.symbol for owner in owners),
            block,
        )
        restated = tuple(
            tuple(
                RestatedDeclarations.require(
                    snapshot,
                    owner,
                    composer,
                    (declaration.name for declaration in owner.facts.body_declarations),
                )
                for owner in owners
            )
            for composer in composers
        )
        composition = cls(snapshot, owners, composers, restated)
        composition.require_roots()
        composition.require_field_order()
        for restatements in restated:
            for restatement in restatements:
                restatement.require_no_owner_bound_values(snapshot)
        class_index = snapshot.class_overlap_verdicts.class_index
        ClassReferenceSites(
            snapshot, frozenset(owner.symbol for owner in owners)
        ).require_no_identity_reads(
            {
                owner.symbol: AnswersFor.gaining(
                    owner.symbol, (composer.symbol for composer in composers), class_index
                )
                for owner in owners
            }
        )
        return composition

    def require_roots(self) -> None:
        NeedsInput.every(
            *(lambda owner=owner: require_no_creation_keywords(owner) for owner in self.owners),
            *(
                check
                for composer, composed, restatements in zip(
                    self.composers, self.composed, self.restated, strict=True
                )
                for check in (
                    lambda composed=composed: composed.creation().require_unchanged(),
                    *(
                        lambda composer=composer, owner=owner, restatement=restatement: (
                            composer.require_dataclass_base(owner, restatement.names)
                        )
                        for owner, restatement in zip(self.owners, restatements, strict=True)
                    ),
                    *(
                        lambda composer=composer, owner=owner: require_declared_before(owner, composer)
                        for owner in self.owners
                    ),
                    lambda composer=composer: require_rewritable_header(self.snapshot, composer),
                )
            ),
        )

    @cached_property
    def composed(self) -> tuple[ComposedAncestry, ...]:
        """Each composer's C3 order with the owners first."""

        owner_symbols = tuple(owner.symbol for owner in self.owners)
        verdicts = self.snapshot.class_overlap_verdicts
        all_overrides = {
            composer.symbol: (
                *owner_symbols,
                *(
                    base
                    for base in verdicts.bases(composer.symbol)
                    if base != NativeMroBase.OBJECT.value
                ),
            )
            for composer in self.composers
        }
        all_deleted = {
            composer.symbol: frozenset(
                name for restatement in restatements for name in restatement.deleted_names
            )
            for composer, restatements in zip(self.composers, self.restated, strict=True)
        }
        return tuple(
            ComposedAncestry(
                self.snapshot,
                composer,
                self.owners,
                all_deleted[composer.symbol],
                peer_overrides={
                    symbol: bases
                    for symbol, bases in all_overrides.items()
                    if symbol != composer.symbol
                },
                peer_deleted={
                    symbol: names
                    for symbol, names in all_deleted.items()
                    if symbol != composer.symbol
                },
            )
            for composer in self.composers
        )

    def require_field_order(self) -> None:
        for composer in self.composers:
            composer.require_order_kept_by(self)

    def require_dataclass_order(self, composer: OverlapClass) -> None:
        """Dataclass collection walks the bases last first, so the owners' fields
        come in that order, then the composer's remaining own fields."""

        moved_fields = tuple(name for owner in reversed(self.owners) for name in owner.own_field_names)
        before, after = composed_field_order(
            self.snapshot,
            moved_fields,
            composer,
        )
        if before != after or not composer.preserves_dataclass_kw_only_from(
            self.snapshot,
            self.owners,
            moved_fields,
        ):
            raise NeedsInput(
                f"Composing {', '.join(f'`{owner.qualname}`' for owner in self.owners)} "
                f"reorders the fields of `{composer.qualname}`: {before} becomes {after}", NeededInput.SOURCE_CHANGE
            )

    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        for restatements in self.restated:
            for restatement in restatements:
                rationale = KeptDocumentation.composing(restatement).rationale(rationale)
        for composed in self.composed:
            rationale = composed.rationale(rationale)
        edits: list[NominalSourceEdit] = []
        imported: set[tuple[str, str]] = set()
        for composer, restatements, composed in zip(
            self.composers, self.restated, self.composed, strict=True
        ):
            source = self.snapshot.sources_by_file_path[composer.file_path]
            header = ClassHeaderSpanSourceAuthority(composer.node, source)
            deletion = StatementDeletionSource(
                source=source, node=composer.node, file_path=composer.file_path
            )
            statements = tuple(
                statement
                for restatement in restatements
                for statement in restatement.written_statements
            )
            for owner in self.owners:
                if owner.file_path == composer.file_path or (
                    composer.file_path,
                    owner.symbol,
                ) in imported:
                    continue
                imported.add((composer.file_path, owner.symbol))
                edits.extend(owner_import(self.snapshot, owner, composer, rationale).edits())
            edits.extend(
                (
                    *header.source_edits(
                        header.with_base_items(composed.header_bases(header)),
                        file_path=composer.file_path,
                        rationale=rationale,
                    ),
                    *deletion.physical_edits(
                        file_path=composer.file_path,
                        replacements=deletion.replacements_for_statements(statements),
                        rationale=rationale,
                    ),
                    *obsolete_import_edits(
                        self.snapshot,
                        composer.file_path,
                        (*statements, *composed.redundant_bases),
                        rationale,
                    ),
                )
            )
        unique_drops: dict[str, DescendantBaseDrop] = {}
        for composed in self.composed:
            for drop in composed.descendant_drops:
                unique_drops.setdefault(drop.descendant.symbol, drop)
        edits.extend(
            emit_descendant_drop_edits(
                self.snapshot,
                tuple(unique_drops.values()),
                rationale,
                skip_obsolete_import_paths=frozenset(
                    composer.file_path for composer in self.composers
                ),
            )
        )
        return tuple(edits)


class OwnerImport(ABC):
    """Whether a composer's file needs an import to bind an owner's name."""

    @abstractmethod
    def edits(self) -> tuple[ModuleImportMutation, ...]:
        """The import edits to emit for this owner binding."""


@dataclass(frozen=True)
class OwnerAlreadyBound(OwnerImport):
    """The owner's name already resolves to the owner in the composer's file."""

    def edits(self) -> tuple[ModuleImportMutation, ...]:
        return ()


@dataclass(frozen=True)
class OwnerImportNeeded(OwnerImport):
    """The composer's file needs this import mutation to bind the owner's name."""

    mutation: ModuleImportMutation

    def edits(self) -> tuple[ModuleImportMutation, ...]:
        return (self.mutation,)


def owner_import(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
    composer: OverlapClass,
    rationale: str,
) -> OwnerImport:
    """The import that binds the owner's name where the composer is declared."""

    name = owner.name
    resolver = snapshot.class_reference_resolver_for_source_path(composer.file_path)
    if resolver.symbol_for_reference(ast.Name(id=name, ctx=ast.Load())) == owner.symbol:
        return OwnerAlreadyBound()
    introduced = snapshot.module_import_graph.introduced_external_roots(
        importing_file_path=composer.file_path,
        imported_file_path=owner.file_path,
    )
    if introduced:
        raise NeedsInput(
            f"importing `{name}` from `{owner.file_path}` into `{composer.file_path}` "
            f"would introduce third-party dependency {introduced!r}",
            NeededInput.SOURCE_CHANGE,
        )
    bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
        snapshot.parsed_module_for_source_path(composer.file_path).module.body
    )
    if name in bound:
        raise NeedsInput(f"`{name}` is bound to another declaration there", NeededInput.SOURCE_CHANGE)
    return OwnerImportNeeded(
        ModuleImportMutation.from_source(
            file_path=composer.file_path,
            import_source=snapshot.module_import_graph.required_import_source(
                importing_file_path=composer.file_path,
                imported_file_path=owner.file_path,
                imported_name=name,
            ),
            rationale=rationale,
        )
    )


@dataclass(frozen=True)
class BaseFold:
    """Every direct child of a base restates one block; the base declares it once.

    The base becomes a frozen-consistent dataclass whose fields are keyword
    only, so each child's positional parameters keep their order minus the
    moved fields. That is safe only when no caller binds a child's fields by
    position: every read of the base and its descendants must build by
    keyword, test, annotate or subclass, and no `cls(...)`, `type(self)(...)`
    or `self.__class__(...)` in their family passes positions.
    """

    snapshot: CodemodSourceSnapshot
    base: OverlapClass
    children: tuple[OverlapClass, ...]
    restated: tuple[RestatedDeclarations, ...]

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        base_reference: SourceRewriteTarget,
        member_names: tuple[str, ...],
    ) -> Self:
        base = OverlapClass.require(snapshot, base_reference)
        class_index = snapshot.class_overlap_verdicts.class_index
        child_symbols = tuple(sorted(class_index.children_by_symbol.get(base.symbol, ())))
        if len(child_symbols) < 2:
            raise ValueError(f"`{base.qualname}` has fewer than two direct children")
        candidate = require_verdict(snapshot, child_symbols, PromoteToSharedBase)
        if not frozenset(member_names) <= frozenset(candidate.shared_names):
            raise ValueError(
                f"{sorted(frozenset(member_names) - frozenset(candidate.shared_names))} "
                "are not restated by every child"
            )
        children = tuple(OverlapClass.for_symbol(snapshot, symbol) for symbol in child_symbols)
        restated = tuple(
            RestatedDeclarations.require(snapshot, children[0], child, member_names)
            for child in children
        )
        fold = cls(snapshot, base, children, restated)
        fold.require_dataclass_family()
        fold.require_lookup()
        fold.require_creation_unchanged()
        for restatement in restated:
            restatement.require_no_owner_bound_values(snapshot)
            fold.require_movable(restatement)
        family = fold.family_symbols
        ClassReferenceSites(
            snapshot, frozenset((base.symbol, *fold.descendant_symbols))
        ).require_keyword_construction()
        require_no_positional_self_construction(snapshot, family)
        return fold

    @property
    def names(self) -> tuple[str, ...]:
        return self.restated[0].names

    @cached_property
    def descendant_symbols(self) -> tuple[str, ...]:
        return self.snapshot.class_overlap_verdicts.class_index.descendant_symbols(
            self.base.symbol
        )

    @cached_property
    def family_symbols(self) -> tuple[str, ...]:
        class_index = self.snapshot.class_overlap_verdicts.class_index
        return (
            self.base.symbol,
            *class_index.ancestor_symbols(self.base.symbol),
            *self.descendant_symbols,
        )

    @property
    def frozen(self) -> str:
        return self.children[0].option("frozen")

    @cached_property
    def stays_plain(self) -> bool:
        """The block carries no field and the base has no dataclass decorator, so
        the base takes it as a plain class: a dataclass collects fields only from
        dataclass bases, and a decorator here would generate methods every child
        then inherits ahead of its other bases (#421's rule)."""

        return not self.base.facts.dataclass_declaration.generates_construction and (
            self.snapshot.class_overlap_verdicts.takes_no_field(
                None, self.names, *(child.facts for child in self.children)
            )
        )

    def require_dataclass_family(self) -> None:
        base = self.base
        if frozenset(self.names) & base.bound_names:
            raise NeedsInput(f"`{base.qualname}` already binds a moved name", NeededInput.SOURCE_CHANGE)
        if self.stays_plain:
            return
        base.require_accepts_moved_fields(self.frozen)
        class_index = self.snapshot.class_overlap_verdicts.class_index
        for symbol in class_index.ancestor_symbols(base.symbol):
            if (ancestor := class_index.class_for(symbol)) is not None:
                ancestor.dataclass_declaration.refuse_inherited_fields(base.qualname)
        for symbol in self.descendant_symbols:
            descendant = OverlapClass.for_symbol(self.snapshot, symbol)
            descendant.require_dataclass()
            if descendant.option("frozen") != self.frozen:
                raise NeedsInput(f"`{descendant.qualname}` differs in frozen-ness", NeededInput.SOURCE_CHANGE)
            if descendant.option("order") == "True":
                raise NeedsInput(f"`{descendant.qualname}` orders by field position", NeededInput.SOURCE_CHANGE)
            descendant.own_field_names
            if _CONSTRUCTION_SURFACE_NAMES & descendant.bound_names:
                raise NeedsInput(
                    f"`{descendant.qualname}` declares its own construction surface", NeededInput.PROOF
                )

    def require_creation_unchanged(self) -> None:
        """Each child's creation reads none of the names leaving its body: the
        order stays as it is, and only creation code reading them sees the move."""

        authority = self.snapshot.class_overlap_verdicts.class_index.mro_authority
        for child in self.children:
            mro_type = authority.resolve(child.symbol).mro_type
            if mro_type is None:
                raise NeedsInput(f"`{child.symbol}` has an open MRO", NeededInput.PROOF)
            ancestry = mro_type.declarations
            order = tuple(declaration.symbol for declaration in ancestry)
            ClassCreationProof(
                self.snapshot, child.facts, ancestry, self.base.qualname,
                frozenset(self.names), frozenset(),
                MroWalk(order, order, child.symbol, frozenset(self.names)),
            ).require_unchanged()

    def require_lookup(self) -> None:
        """Each moved name resolves to the base wherever it resolved to a child.

        In every descendant's C3 order a child comes before the base. Once the
        name leaves the children for the base, lookup still lands on the base
        unless a class between them declares it, so that is what is checked.
        Dunder names are refused: a native root may declare them.
        """

        dunders = sorted(name for name in self.names if name.startswith("__"))
        if dunders:
            raise NeedsInput(f"Moving {dunders} could expose a native declaration", NeededInput.PROOF)
        class_index = self.snapshot.class_overlap_verdicts.class_index
        authority = self.snapshot.class_overlap_verdicts.class_index.mro_authority
        children = frozenset(child.symbol for child in self.children)
        for symbol in self.descendant_symbols:
            mro_type = authority.resolve(symbol).mro_type
            if mro_type is None:
                raise NeedsInput(f"`{symbol}` has an open MRO", NeededInput.PROOF)
            order = tuple(declaration.symbol for declaration in mro_type.declarations)
            if self.base.symbol not in order:
                raise ValueError(f"`{self.base.qualname}` is outside the MRO of `{symbol}`")
            for name in self.names:
                declaring = tuple(
                    declaration.symbol
                    for declaration in mro_type.declarations
                    if name in declaration.direct_declared_member_names
                    or any(item.name == name for item in declaration.body_declarations)
                )
                if not declaring or declaring[0] not in children:
                    continue
                between = tuple(
                    owner
                    for owner in declaring
                    if owner not in children
                    and order.index(owner) < order.index(self.base.symbol)
                )
                if between:
                    raise NeedsInput(
                        f"`{between[0]}` would answer `{symbol}.{name}` instead of "
                        f"`{self.base.qualname}`", NeededInput.SOURCE_CHANGE
                    )

    def require_movable(self, restatement: RestatedDeclarations) -> None:
        child = restatement.restating
        movable_members(
            ClassMemberMoveProofContext.between(self.snapshot, child, self.base),
            child,
            restatement.statements,
        )

    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        base = self.base
        source = self.snapshot.sources_by_file_path[base.file_path]
        first = self.restated[0]
        body = ClassBodySourceAuthority(base.node, source)
        header_line = source.splitlines(keepends=True)[base.node.lineno - 1]
        indentation = header_line[: len(header_line) - len(header_line.lstrip())]
        documentation = KeptDocumentation(self.children, first.deleted_names)
        rationale = documentation.rationale(rationale)
        return (
            *(() if self.stays_plain else base.decorator_edits_for(self, indentation, rationale)),
            *body.geometry.physical_edits(
                file_path=base.file_path,
                replacements=(
                    body.declaration_block_replacement(
                        first.member_sources(self.snapshot, body.indentation, documentation)
                    ),
                ),
                rationale=rationale,
            ),
            *required_name_imports(
                self.snapshot, first.statements, first.restating, base, rationale
            ),
            *(
                edit
                for restatement in self.restated
                for edit in self._deletion_edits(restatement, rationale)
            ),
        )

    def _deletion_edits(
        self, restatement: RestatedDeclarations, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        child = restatement.restating
        deletion = StatementDeletionSource(
            source=self.snapshot.sources_by_file_path[child.file_path],
            node=child.node,
            file_path=child.file_path,
        )
        return (
            *deletion.physical_edits(
                file_path=child.file_path,
                replacements=deletion.replacements_for_statements(restatement.written_statements),
                rationale=rationale,
            ),
            *obsolete_import_edits(
                self.snapshot, child.file_path, restatement.statements, rationale
            ),
        )

    def dataclass_import_edits(self, rationale: str) -> tuple[ModuleImportMutation, ...]:
        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            self.snapshot.parsed_module_for_source_path(self.base.file_path),
            ast.Name(id="dataclass", ctx=ast.Load()),
            line=self.base.node.lineno,
        )
        if witness is not None:
            if witness.qualified_name != "dataclasses.dataclass":
                raise NeedsInput("`dataclass` is bound to something else in the base module", NeededInput.SOURCE_CHANGE)
            return ()
        return (
            ModuleImportMutation.from_source(
                file_path=self.base.file_path,
                import_source="from dataclasses import dataclass\n",
                rationale=rationale,
            ),
        )


_CONSTRUCTION_SURFACE_NAMES = frozenset({"__init__", "__match_args__"})


def require_no_positional_self_construction(
    snapshot: CodemodSourceSnapshot, symbols: Iterable[str]
) -> None:
    """No `cls(...)`, `type(self)(...)` or `self.__class__(...)` in these classes
    passes positional arguments: no read of the class names shows those calls."""

    for symbol in symbols:
        if snapshot.class_overlap_verdicts.class_index.class_for(symbol) is None:
            continue
        owner = OverlapClass.for_symbol(snapshot, symbol)
        for node in ast.walk(owner.node):
            if isinstance(node, ast.Call) and node.args and _is_own_class(node.func):
                raise NeedsInput(
                    f"{owner.file_path}:{node.lineno} builds its own class with "
                    f"{len(node.args)} positional argument(s)", NeededInput.SOURCE_CHANGE
                )


@dataclass(frozen=True)
class KeywordOnlyComposition:
    """A composer whose field order changes becomes keyword-only.

    Composing puts the owner's fields ahead of the composer's own, so the
    order dataclass collection gives changes. With `kw_only=True` on the owner
    and on the composer every field of both is keyword-only, and a call that
    binds by keyword binds the same values in either order. That holds when no
    read of the composer or a descendant binds a field by position or hands
    the class on as a value, no `cls(...)` in their bodies passes positions,
    none declares `order=True` (which compares field tuples in order), none
    declares its own `__init__` or `__match_args__`, and no method of theirs or
    of an indexed ancestor digests a whole-instance serialization (`repr`,
    `str`, `asdict` or `pickle.dumps` of `self`, in a method that calls
    `hashlib` or `json.dumps` without `sort_keys=True`): that digest would
    change with the field order. Nor does their class code read the field
    order itself (`FieldOrderReads`), as a table deriving its stored columns
    does. Cache identities are refused too until they are told apart from
    persisted ones. The repr text, and the order `fields()` and `astuple()`
    report to code outside the classes, still change.
    """

    snapshot: CodemodSourceSnapshot
    composer: OverlapClass

    @cached_property
    def family(self) -> tuple[str, ...]:
        return (
            self.composer.symbol,
            *self.snapshot.class_overlap_verdicts.class_index.descendant_symbols(
                self.composer.symbol
            ),
        )

    def require(self) -> None:
        self.require_field_order_safety()
        ClassReferenceSites(
            self.snapshot, frozenset(self.family)
        ).require_keyword_construction()
        require_no_positional_self_construction(self.snapshot, self.family)

    def require_field_order_safety(self) -> None:
        """Field ordering remains unobserved even when constructor binding stays intact."""

        for symbol in self.family:
            member = OverlapClass.for_symbol(self.snapshot, symbol)
            if member.option("order") == "True":
                raise NeedsInput(f"`{member.qualname}` orders by field position", NeededInput.SOURCE_CHANGE)
            if _CONSTRUCTION_SURFACE_NAMES & member.bound_names:
                raise NeedsInput(
                    f"`{member.qualname}` declares its own construction surface", NeededInput.PROOF
                )
        self.require_no_field_order_digest()
        self.snapshot.class_overlap_verdicts.field_order_reads.require_unread((self.composer.symbol,))

    def require_no_field_order_digest(self) -> None:
        class_index = self.snapshot.class_overlap_verdicts.class_index
        symbols = dict.fromkeys(
            symbol
            for member in self.family
            for symbol in (member, *class_index.ancestor_symbols(member))
            if class_index.class_for(symbol) is not None
        )
        for symbol in symbols:
            owner = OverlapClass.for_symbol(self.snapshot, symbol)
            module = self.snapshot.parsed_module_for_source_path(owner.file_path)
            for method in FunctionDefinition.within(owner.node.body):
                digest = in_method(self.snapshot, module, method)
                if digest is not None:
                    raise NeedsInput(
                        f"{owner.file_path}:{digest} digests `{owner.qualname}."
                        f"{method.name}`'s serialization of the instance, whose "
                        "field order the composition changes", NeededInput.SOURCE_CHANGE
                    )

    def decorator_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        """`kw_only=True` on the composer's dataclass decorator."""

        composer = self.composer
        if composer.option("kw_only") == "True":
            return ()
        source = self.snapshot.sources_by_file_path[composer.file_path]
        geometry = SourceTextGeometry(source)
        (decorator,) = composer.node.decorator_list
        start, end = geometry.required_node_offsets(decorator)
        replacement = keyword_only_decorator_source(source[start:end], decorator)
        return geometry.physical_edits(
            file_path=composer.file_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start, end_offset=end, replacement_source=replacement
                ),
            ),
            rationale=rationale,
        )


SERIALIZERS = frozenset(
    (
        "builtins.repr",
        "builtins.str",
        "dataclasses.asdict",
        "dataclasses.fields",
        "pickle.dumps",
    )
)

def in_method(
    snapshot: CodemodSourceSnapshot,
    module: ParsedModule,
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> int | None:
    """The line of the method's digest of `self`'s serialization, if any."""

    receiver = (
        method.args.args[0].arg
        if method.args.args
        else None
    )
    if receiver is None:
        return None
    proof = snapshot.module_binding_proof
    serializes = False
    sink: int | None = None
    for node in ast.walk(method):
        if not isinstance(node, ast.Call):
            continue
        witness = proof.reference_or_builtin_witness_at(
            module, node.func, line=node.lineno
        )
        if witness is None:
            continue
        name = witness.qualified_name
        if (
            name in SERIALIZERS
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == receiver
        ):
            serializes = True
        if name.startswith("hashlib.") or (
            name == "json.dumps"
            and not any(
                keyword.arg == "sort_keys"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in node.keywords
            )
        ):
            sink = node.lineno if sink is None else sink
    return sink if serializes else None


def _line_difference_edits(
    file_path: str, before: str, after: str, rationale: str
) -> tuple[NominalSourceEdit, ...]:
    """The line spans that differ between two versions of one source."""

    if before == after:
        return ()
    before_lines = before.splitlines(keepends=True)
    after_lines = after.splitlines(keepends=True)
    before_len = len(before_lines)
    after_len = len(after_lines)
    prefix = 0
    limit = min(before_len, after_len)
    while prefix < limit and before_lines[prefix] == after_lines[prefix]:
        prefix += 1
    suffix = 0
    max_suffix = limit - prefix
    while (
        suffix < max_suffix
        and before_lines[before_len - 1 - suffix]
        == after_lines[after_len - 1 - suffix]
    ):
        suffix += 1
    before_end = before_len - suffix
    after_end = after_len - suffix
    offsets = [0]
    for line in before_lines:
        offsets.append(offsets[-1] + len(line))
    geometry = SourceTextGeometry(before)
    return geometry.physical_edits(
        file_path=file_path,
        replacements=tuple(
            SourceTextSpanReplacement.from_offsets(
                start_offset=offsets[prefix + first],
                end_offset=offsets[prefix + last],
                replacement_source="".join(
                    after_lines[prefix + new_first : prefix + new_last]
                ),
            )
            for tag, first, last, new_first, new_last in difflib.SequenceMatcher(
                a=before_lines[prefix:before_end],
                b=after_lines[prefix:after_end],
                autojunk=False,
            ).get_opcodes()
            if tag != "equal"
        ),
        rationale=rationale,
    )


def keyword_only_decorator_source(decorator_source: str, decorator: ast.expr) -> str:
    """A dataclass decorator's source with `kw_only=True` added."""

    if not isinstance(decorator, ast.Call):
        return f"{decorator_source}(kw_only=True)"
    if not decorator_source.endswith(")"):
        raise NeedsInput(f"`{decorator_source}` is an unrewritable decorator", NeededInput.OPERATION)
    opened = decorator_source[:-1].rstrip()
    separator = "" if opened.endswith("(") else ", "
    return f"{opened}{separator}kw_only=True)"


def composed_field_order(
    snapshot: CodemodSourceSnapshot, owner_fields: Iterable[str], composer: OverlapClass
) -> tuple[list[str], list[str]]:
    """The composer's own new field names before and after composing an owner
    declaring `owner_fields`: inherited names keep their first position."""

    class_index = snapshot.class_overlap_verdicts.class_index
    inherited = frozenset(
        field_name
        for symbol in class_index.ancestor_symbols(composer.symbol)
        if class_index.class_for(symbol) is not None
        for field_name in OverlapClass.for_symbol(snapshot, symbol).own_field_names
    )
    owner_fields = tuple(owner_fields)
    moved = frozenset(owner_fields)
    before = [name for name in composer.own_field_names if name not in inherited]
    after = [
        name
        for name in dict.fromkeys(
            (
                *owner_fields,
                *(name for name in composer.own_field_names if name not in moved),
            )
        )
        if name not in inherited
    ]
    return before, after


def _is_own_class(function: ast.expr) -> bool:
    """`cls`, `type(self)` or `self.__class__`: the receiver's own class."""

    if isinstance(function, ast.Name):
        return function.id == "cls"
    if isinstance(function, ast.Attribute):
        return (
            function.attr == "__class__"
            and isinstance(function.value, ast.Name)
            and function.value.id == "self"
        )
    return (
        isinstance(function, ast.Call)
        and isinstance(function.func, ast.Name)
        and function.func.id == "type"
        and len(function.args) == 1
        and isinstance(function.args[0], ast.Name)
        and function.args[0].id == "self"
    )


@dataclass(frozen=True)
class PositionalConstruction:
    """One call that builds a dataclass, or its receiver's class, by position."""

    source: ReadSource
    call: ast.Call
    parameter_names: tuple[str, ...]

    @property
    def file_path(self) -> str:
        return self.source.file_path

    @property
    def location(self) -> str:
        return f"{self.file_path}:{self.source.line_of(self.call)}"

    def require_keywordable(self) -> None:
        call = self.call
        if any(isinstance(argument, ast.Starred) for argument in call.args):
            raise NeedsInput(f"{self.location} unpacks `*` arguments", NeededInput.PROOF)
        if len(call.args) > len(self.parameter_names):
            raise NeedsInput(
                f"{self.location} passes {len(call.args)} positional argument(s); "
                f"the generated `__init__` takes {len(self.parameter_names)}", NeededInput.PROOF
            )
        if any(isinstance(argument, ast.GeneratorExp) for argument in call.args):
            raise NeedsInput(f"{self.location} passes a bare generator expression", NeededInput.OPERATION)

    def replacements(self) -> tuple[SourceTextSpanReplacement, ...]:
        """`name=` before each positional argument's first token; a walrus the
        call left bare is parenthesized. Offsets are the holding file's."""

        call = self.call
        geometry = SourceTextGeometry(self.source.parsed_module.source)
        placed = self.source.file_offset
        func_end = geometry.required_node_offsets(call.func)[1]
        starts: list[int] = []
        depth = 0
        expecting = True
        for token in geometry.tokens:
            offset = geometry.line_offsets[token.start[0] - 1] + token.start[1]
            if offset < func_end or token.type in _LAYOUT_TOKENS:
                continue
            if depth == 1 and expecting and token.string != ")":
                starts.append(offset)
                expecting = False
            if token.type == tokenize.OP and token.string in "([{":
                depth += 1
            elif token.type == tokenize.OP and token.string in ")]}":
                depth -= 1
                if depth == 0:
                    break
            elif token.type == tokenize.OP and token.string == "," and depth == 1:
                expecting = True
        replacements: list[SourceTextSpanReplacement] = []
        for name, argument, start in zip(self.parameter_names, call.args, starts):
            argument_start, argument_end = geometry.required_node_offsets(argument)
            bare_walrus = isinstance(argument, ast.NamedExpr) and argument_start == start
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=placed(start),
                    end_offset=placed(start),
                    replacement_source=f"{name}=" + ("(" if bare_walrus else ""),
                )
            )
            if bare_walrus:
                replacements.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=placed(argument_end),
                        end_offset=placed(argument_end),
                        replacement_source=")",
                    )
                )
        if len(starts) < len(call.args):
            raise ValueError(f"{self.location}: the call's arguments do not tokenize")
        return tuple(replacements)


_LAYOUT_TOKENS = frozenset(
    (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
)


@dataclass(frozen=True)
class ConstructionKeywording:
    """Every positional construction of one dataclass, bound by keyword instead.

    A direct call `C(x, y)` binds the generated `__init__`'s positional
    parameters in order, so `C(a=x, b=y)` binds the same values. A receiver's
    own class (`cls(...)` in a classmethod, `type(self)(...)` or
    `self.__class__(...)` in a method) may be any descendant, so the rewrite
    also needs every descendant's positional parameters to start with the same
    names. The class and every such descendant need known construction
    parameters (`CompactClassFamilyIndex.construction_parameters`); any construction that unpacks
    arguments, passes more than the parameters, or passes a bare generator
    refuses the whole rewrite. A read that hands the class on as a value or a
    positional class pattern is left alone: it binds through `__match_args__`
    or an unknown caller, not this call.
    """

    snapshot: CodemodSourceSnapshot
    target: OverlapClass

    @classmethod
    def require(
        cls, snapshot: CodemodSourceSnapshot, reference: SourceRewriteTarget
    ) -> ConstructionKeywording:
        keywording = cls(snapshot, OverlapClass.require(snapshot, reference))
        if not keywording.constructions:
            raise ValueError(f"`{keywording.target.qualname}` is never built by position")
        for construction in keywording.constructions:
            construction.require_keywordable()
        return keywording

    @cached_property
    def constructions(self) -> tuple[PositionalConstruction, ...]:
        parameters = proved_construction_parameters(self.snapshot, self.target.symbol)
        direct = tuple(
            PositionalConstruction(site.source, site.parent, parameters)
            for site in ClassReferenceSites(self.snapshot, frozenset((self.target.symbol,))).sites
            if site.role is ClassReferenceRole.CONSTRUCTION
            and isinstance(site.parent, ast.Call)
            and site.parent.args
        )
        return (*direct, *self.receiver_constructions(parameters))

    def receiver_constructions(
        self, parameters: tuple[str, ...]
    ) -> tuple[PositionalConstruction, ...]:
        module_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            self.snapshot.parsed_module_for_source_path(self.target.file_path).module.body
        )
        calls = tuple(
            call
            for function in FunctionDefinition.within(self.target.node.body)
            for call in _receiver_class_calls(function, module_bound)
        )
        if not calls:
            return ()
        widest = max(len(call.args) for call in calls)
        for symbol in self.snapshot.class_overlap_verdicts.class_index.descendant_symbols(
            self.target.symbol
        ):
            if proved_construction_parameters(self.snapshot, symbol)[:widest] != parameters[:widest]:
                raise NeedsInput(
                    f"`{symbol}` takes other positional parameters than "
                    f"`{self.target.qualname}`, and its receiver may be one", NeededInput.PROOF
                )
        return tuple(
            PositionalConstruction(
                ModuleSource(self.snapshot.parsed_module_for_source_path(self.target.file_path)),
                call,
                parameters,
            )
            for call in calls
        )

    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        by_file: dict[str, list[PositionalConstruction]] = {}
        for construction in self.constructions:
            by_file.setdefault(construction.file_path, []).append(construction)
        return tuple(
            edit
            for file_path, constructions in by_file.items()
            for geometry in (SourceTextGeometry(self.snapshot.sources_by_file_path[file_path]),)
            for edit in geometry.physical_edits(
                file_path=file_path,
                replacements=tuple(
                    replacement
                    for construction in constructions
                    for replacement in construction.replacements()
                ),
                rationale=rationale,
            )
        )


def _receiver_class_calls(
    function: ast.FunctionDef | ast.AsyncFunctionDef, module_bound: frozenset[str]
) -> tuple[ast.Call, ...]:
    """Positional calls of the method's receiver's own class: `cls(...)` in a
    classmethod; `type(self)(...)` or `self.__class__(...)` in an undecorated
    method. Raises when the receiver or `type` is rebound inside the method."""

    positional = (*function.args.posonlyargs, *function.args.args)
    if not positional:
        return ()
    receiver = positional[0].arg
    decorators = function.decorator_list
    is_classmethod = (
        len(decorators) == 1
        and isinstance(decorators[0], ast.Name)
        and decorators[0].id == "classmethod"
        and "classmethod" not in module_bound
    )
    if decorators and not is_classmethod:
        return ()

    def builds_receiver_class(node: ast.expr) -> bool:
        if is_classmethod:
            return isinstance(node, ast.Name) and node.id == receiver
        if isinstance(node, ast.Attribute):
            return (
                node.attr == "__class__"
                and isinstance(node.value, ast.Name)
                and node.value.id == receiver
            )
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "type"
            and "type" not in module_bound
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == receiver
        )

    calls = tuple(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and node.args and builds_receiver_class(node.func)
    )
    if calls:
        rebound = {receiver, "type"} & frozenset(
            name
            for node in ast.walk(function)
            if node is not function
            for name in (
                (node.id,)
                if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
                else (node.arg,)
                if isinstance(node, ast.arg) and node is not positional[0]
                else (node.name,)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                else tuple(node.names)
                if isinstance(node, SCOPE_DECLARATION_NODES)
                else ()
            )
        )
        if rebound:
            raise NeedsInput(
                f"line {function.lineno}: `{function.name}` rebinds {sorted(rebound)}, "
                "so its own-class calls are unproved", NeededInput.PROOF
            )
    return calls


@dataclass(frozen=True, kw_only=True)
class ComposeExistingClassOperation(RepositorySourceReprovedOperation):
    """Make a class that restates an existing class's whole body compose that class."""

    owner: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )

    def composition(self, snapshot: CodemodSourceSnapshot) -> ClassComposition:
        return snapshot.retained_operation_derivation(
            (self, ComposeExistingClassOperation.composition),
            lambda: ClassComposition.require(snapshot, self.owner, self.target),
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        composition = self.composition(snapshot)
        return composition.source_edits(
            self.rationale_text(
                f"Compose `{composition.owner.qualname}` instead of restating its body."
            )
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        composition = self.composition(context.execution_snapshot())
        return (
            ast_target_authority_claim_from_target(
                composition.owner,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


class RelocationStep:
    """An operation one of whose steps relocates declarations: the files that
    relocation creates, a new module and any package of it, are created first,
    so every step sees them and the edits fill them as any existing module; the
    files outside the scan it rewrites are rewritten with them."""

    def relocation(
        self, snapshot: CodemodSourceSnapshot
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation | None:
        raise NotImplementedError

    def source_file_creations(self, context: CodemodSelectorContext) -> tuple[SourceFileCreation, ...]:
        """The files the relocation creates, read on the source it runs on: a
        declaration an earlier step creates is there to move."""

        snapshot = context.execution_snapshot()
        relocation = self.relocation(snapshot)
        return (
            ()
            if relocation is None
            else relocation.source_file_creations(self.relocation_state(snapshot))
        )

    def relocation_state(self, snapshot: CodemodSourceSnapshot) -> CodemodSourceSnapshot:
        """The source the relocation runs on: the operation's own, as it is the
        first step, unless a step of the operation comes before it."""

        return snapshot

    def text_file_changes(self, context: CodemodSelectorContext) -> tuple[TextFileChange, ...]:
        """What the relocation keeps true outside the scanned source, read on
        the source it runs on: a manifest naming a moved name, a dependent
        checkout importing one."""

        snapshot = context.execution_snapshot()
        return snapshot.retained_operation_derivation(
            (self, RelocationStep.text_file_changes),
            lambda: (
                ()
                if (relocation := self.relocation(snapshot)) is None
                else relocation.text_file_changes(self.relocation_state(snapshot))
            ),
        )


@dataclass(frozen=True, kw_only=True)
class ComposeMovedOwnerOperation(RelocationStep, RepositorySourceReprovedOperation):
    """Move an existing owner to `home_module`, then make the target and each other
    composer compose it there: composing it where it is closes an import cycle.

    The move is the module-move operation's, which redirects every importer of
    the owner and refuses what it cannot carry; each composition is then proved
    on the source the move left."""

    owner: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    home_module: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    """A module every composer already imports and that imports none of them, or
    a new module of their lowest common package."""
    composers: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget), default=()
    )

    def relocation(
        self, snapshot: CodemodSourceSnapshot
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation:
        return snapshot.retained_operation_derivation(
            (self, ComposeMovedOwnerOperation.relocation),
            lambda: relocation_to(
                snapshot,
                self.owner,
                self.home_module,
                MovedClosure.of(snapshot, self.owner).qualnames,
            ),
        )

    def _simulated_relocation(
        self,
        snapshot: CodemodSourceSnapshot,
        move: RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation,
    ) -> RefactorRecipeSimulation:
        def simulate_and_check() -> RefactorRecipeSimulation:
            result = RefactorRecipe(recipe_id="placement").with_operation(move).simulate(snapshot)
            result.preflight_report.require_clean()
            return result

        return snapshot.retained_operation_derivation(
            (ComposeMovedOwnerOperation.relocation, move),
            simulate_and_check,
        )

    def _reuse_cache_key(self) -> tuple[object, ...]:
        return (
            ComposeMovedOwnerOperation._reusable_parent_outcome,
            self.target,
            self.owner,
            self.home_module,
            self.composers,
        )

    def _reusable_parent_outcome(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[bool, tuple[NominalSourceEdit, ...] | NeedsInput] | None:
        """Carry forward a parent snapshot's proved edits or `NeedsInput` refusal
        when every file modified since that parent is provably disjoint from this
        move's owner, composers, home module, rewritten files, imports, and
        referenced names."""

        cache_key = self._reuse_cache_key()
        delta_paths: set[str] = set()
        cursor = snapshot
        parent_outcome: (
            tuple[bool, tuple[NominalSourceEdit, ...] | NeedsInput, frozenset[str], str | None]
            | None
        ) = None
        parent_snap: CodemodSourceSnapshot | None = None
        for _ in range(3):
            parent = cursor._parent_snapshot
            if parent is None:
                break
            delta_paths.update(cursor._changed_from_parent)
            cached = parent._operation_derivations.get(cache_key)
            if cached is not None:
                parent_snap = parent
                parent_outcome = cached  # type: ignore[assignment]
                break
            cursor = parent
        if parent_snap is None or parent_outcome is None or not delta_paths:
            return None
        ok, payload, touched_paths, cached_rationale = parent_outcome
        if not delta_paths.isdisjoint(touched_paths):
            return None
        if len(parent_snap.sources_by_file_path) != len(snapshot.sources_by_file_path):
            return None
        names_to_watch = {
            self.owner.qualname.rsplit(".", 1)[-1],
            self.home_module.rsplit(".", 1)[-1],
            *(c.qualname.rsplit(".", 1)[-1] for c in (self.target, *self.composers)),
        }
        parent_index = parent_snap.overlap_class_index
        cur_index = snapshot.overlap_class_index
        watched_symbols: set[str] = set()
        for target in (self.owner, self.target, *self.composers):
            mod = snapshot.parsed_module_for_source_path(target.file_path)
            sym = f"{mod.module_name}.{target.qualname}"
            watched_symbols.add(sym)
            watched_symbols.update(parent_index.ancestor_symbols(sym))
            watched_symbols.update(parent_index.descendant_symbols(sym))
            watched_symbols.update(cur_index.ancestor_symbols(sym))
            watched_symbols.update(cur_index.descendant_symbols(sym))
        owner_mod_name = snapshot.parsed_module_for_source_path(self.owner.file_path).module_name
        composer_mod_names = frozenset(
            snapshot.parsed_module_for_source_path(c.file_path).module_name
            for c in (self.target, *self.composers)
        )
        protected_mods = frozenset((owner_mod_name, self.home_module, *composer_mod_names))
        old_graph: ModuleImportGraph | None = None
        cur_graph: ModuleImportGraph | None = None
        for path in delta_paths:
            if path not in parent_snap.sources_by_file_path or path not in snapshot.sources_by_file_path:
                return None
            old_mod = parent_snap.parsed_module_for_source_path(path)
            new_mod = snapshot.parsed_module_for_source_path(path)
            changed_lines: set[str] | None = None
            for name in names_to_watch:
                if name in old_mod.source or name in new_mod.source:
                    if changed_lines is None:
                        changed_lines = set(old_mod.source.splitlines()) ^ set(
                            new_mod.source.splitlines()
                        )
                    if old_mod.source.count(name) != new_mod.source.count(name) or any(
                        name in line for line in changed_lines
                    ):
                        return None
            for sym_mod in (old_mod, new_mod):
                prefix = f"{sym_mod.module_name}."
                if any(s.startswith(prefix) for s in watched_symbols):
                    return None
            if module_import_aliases(old_mod) != module_import_aliases(new_mod):
                mod_name = new_mod.module_name
                if mod_name in protected_mods:
                    return None
                old_edges = parent_snap.module_import_graph.import_edges_by_module.get(
                    mod_name, ()
                )
                cur_edges = snapshot.module_import_graph.import_edges_by_module.get(
                    mod_name, ()
                )
                if old_edges != cur_edges:
                    if not protected_mods.isdisjoint(
                        frozenset(old_edges) ^ frozenset(cur_edges)
                    ):
                        return None
                    if old_graph is None or cur_graph is None:
                        old_graph = ModuleImportGraph(
                            parent_snap.module_import_graph.import_edges_by_module
                        )
                        cur_graph = ModuleImportGraph(
                            snapshot.module_import_graph.import_edges_by_module
                        )
                    if any(
                        mod_name in old_graph.reachable(pm)
                        or mod_name in cur_graph.reachable(pm)
                        for pm in protected_mods
                    ):
                        return None
        if ok and self.rationale != cached_rationale:
            default_rationale = (
                f"Move `{self.owner.qualname}` to `{self.home_module}` and compose it there "
                "instead of restating its body."
            )
            old_base = cached_rationale if cached_rationale is not None else default_rationale
            new_base = self.rationale if self.rationale is not None else default_rationale
            edits = tuple(
                replace(
                    edit,
                    rationale=(
                        new_base + edit.rationale[len(old_base) :]
                        if edit.rationale.startswith(old_base)
                        else edit.rationale
                    ),
                )
                for edit in payload  # type: ignore[union-attr]
            )
            updated_outcome = (True, edits, touched_paths, self.rationale)
            snapshot._operation_derivations[cache_key] = updated_outcome
            return (True, edits)
        snapshot._operation_derivations[cache_key] = parent_outcome
        return (ok, payload)

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        def derive() -> tuple[NominalSourceEdit, ...]:
            reused = self._reusable_parent_outcome(snapshot)
            if reused is not None:
                ok, payload = reused
                if ok:
                    return payload  # type: ignore[return-value]
                raise payload  # type: ignore[misc]
            cache_key = self._reuse_cache_key()
            home_file = snapshot.module_import_graph.unique_source_file_for_module_name(
                self.home_module
            )
            base_touched: set[str] = {
                self.owner.file_path,
                self.target.file_path,
                *(c.file_path for c in self.composers),
            }
            if home_file is not None:
                base_touched.add(home_file.file_path)
            try:
                owner = OverlapClass.require(snapshot, self.owner)
                body = (
                    owner.node.body[1:]
                    if is_docstring_statement(owner.node.body[0])
                    else owner.node.body
                )
                if not body or any(
                    not declared_names(statement) and not is_docstring_statement(statement)
                    for statement in body
                ):
                    raise NeedsInput(
                        f"`{owner.qualname}` runs statements beyond declarations",
                        NeededInput.SOURCE_CHANGE,
                    )
                owner_names = frozenset(
                    declaration.name for declaration in owner.facts.body_declarations
                )
                class_index = snapshot.overlap_class_index
                for composer_ref in (self.target, *self.composers):
                    composer_cls = OverlapClass.require(snapshot, composer_ref)
                    composer_cls.require_dataclass_base(owner, owner_names)
                    require_static_c3(snapshot, composer_cls.facts)
                    for desc_sym in class_index.descendant_symbols(composer_cls.symbol):
                        desc_facts = class_index.class_for(desc_sym)
                        if desc_facts is not None:
                            require_static_c3(snapshot, desc_facts)
                move = self.relocation(snapshot)
                try:
                    move_result = self._simulated_relocation(snapshot, move)
                except ValueError as error:
                    raise NeedsInput(
                        f"`{self.owner.qualname}` moves to `{self.home_module}` so composing it "
                        f"closes no import cycle, and that move refuses: {error}",
                        *NeedsInput.needs_of(error),
                    ) from error
                base_touched.update(move_result.simulation.rewritten_sources.keys())
                moved_snapshot = snapshot.with_virtual_sources(
                    move_result.simulation.rewritten_sources
                )
                moved = SourceRewriteTarget(
                    file_path=move.destination_path, qualname=self.owner.qualname
                )
                names = tuple(declaration.name for declaration in owner.facts.body_declarations)
                rationale = self.rationale_text(
                    f"Move `{self.owner.qualname}` to `{self.home_module}` and compose it there "
                    "instead of restating its body."
                )
                for composer in (self.target, *self.composers):
                    restated = RestatedDeclarations(
                        owner, OverlapClass.require(snapshot, composer), names
                    )
                    rationale = KeptDocumentation.composing(restated).rationale(rationale)
                states = in_order_states(
                    moved_snapshot,
                    tuple(
                        ComposeExistingClassOperation(target=composer, owner=moved)
                        for composer in (self.target, *self.composers)
                    ),
                    f"compose-moved-{self.owner.qualname}",
                )
                edits = changed_source_edits(snapshot, states[-1], rationale)
                base_touched.update(edit.file_path for edit in edits)
                snapshot._operation_derivations[cache_key] = (
                    True,
                    edits,
                    frozenset(base_touched),
                    self.rationale,
                )
                return edits
            except NeedsInput as missing:
                snapshot._operation_derivations[cache_key] = (
                    False,
                    missing,
                    frozenset(base_touched),
                    self.rationale,
                )
                raise

        return snapshot.retained_operation_derivation(
            (self, ComposeMovedOwnerOperation.source_edits_from_snapshot),
            derive,
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        owner = OverlapClass.require(context.execution_snapshot(), self.owner)
        return (
            ast_target_authority_claim_from_target(
                owner,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class ComposeExistingClassesOperation(RepositorySourceReprovedOperation):
    """Make every class restating a block compose the existing classes that own it."""

    owners: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    composers: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget), default=()
    )

    def composition(self, snapshot: CodemodSourceSnapshot) -> CoveringComposition:
        return snapshot.retained_operation_derivation(
            (self, ComposeExistingClassesOperation.composition),
            lambda: CoveringComposition.require(
                snapshot, self.owners, (self.target, *self.composers)
            ),
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        composition = self.composition(snapshot)
        return composition.source_edits(
            self.rationale_text(
                "Compose "
                + " + ".join(f"`{owner.qualname}`" for owner in composition.owners)
                + " instead of restating their declarations."
            )
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        composition = self.composition(context.execution_snapshot())
        return tuple(
            ast_target_authority_claim_from_target(
                owner,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            )
            for owner in composition.owners
        )


@dataclass(frozen=True, kw_only=True)
class FoldSharedDeclarationsIntoBaseOperation(RepositorySourceReprovedOperation):
    """Move a block every direct child of a base restates into that base."""

    member_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def __post_init__(self) -> None:
        if not self.member_names or len(set(self.member_names)) != len(self.member_names):
            raise ValueError("A fold needs unique member_names")
        if any(
            not name.isidentifier() or keyword_module.iskeyword(name)
            for name in self.member_names
        ):
            raise ValueError("A fold needs Python identifiers")

    def fold(self, snapshot: CodemodSourceSnapshot) -> BaseFold:
        return snapshot.retained_operation_derivation(
            (self, FoldSharedDeclarationsIntoBaseOperation.fold),
            lambda: BaseFold.require(snapshot, self.target, self.member_names),
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        fold = self.fold(snapshot)
        return fold.source_edits(
            self.rationale_text(
                f"Declare {', '.join(self.member_names)} once on `{fold.base.qualname}`."
            )
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        fold = self.fold(context.execution_snapshot())
        return (
            ast_target_authority_claim_from_target(
                fold.base,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


def require_owner_candidate(
    snapshot: CodemodSourceSnapshot,
    anchor_symbol: str,
    owner_kind: type[OwnerCandidate],
    subject: tuple[str, ...],
    member_names: Iterable[str],
    *,
    tolerate_inherited: bool = False,
) -> tuple[ClassOverlapCandidate, OwnerCandidate]:
    """An extract-mixin verdict over the anchor whose block holds these names and
    that offers an owner of this kind about this subject, with no guard fired on
    the verdict or the owner. A reported verdict answers first; otherwise the
    verdict requested on the anchor and a class declaring every name itself, as
    a step of a larger move asks below the reporting floor.

    The anchor can restate the block with several classes. Any one proved
    verdict answers: the owner is declared from the anchor's own declarations,
    and each composer's composition is proved by its own step. Only when every
    such verdict refuses does the first refusal stand.

    With ``tolerate_inherited``, INHERITED_DECLARATION receipts do not refuse:
    the caller filters the block to the declarations both classes own."""

    wanted = frozenset(member_names)
    verdicts = snapshot.class_overlap_verdicts
    refused: NeedsInput | None = None
    for verdict in chain(
        verdicts.candidates_touching(frozenset((anchor_symbol,))),
        verdicts.requested_extractions_restating(anchor_symbol, sorted(wanted)),
    ):
        if verdict.move is not ExtractMixin or not wanted <= frozenset(verdict.shared_names):
            continue
        for owner in verdict.owner_candidates:
            if (
                isinstance(owner, owner_kind)
                and owner.subject == subject
                and anchor_symbol in owner.composers
            ):
                blocking = tuple(
                    receipt
                    for receipt in verdict.refusals
                    if not (
                        tolerate_inherited
                        and receipt.kind is OverlapReceiptKind.INHERITED_DECLARATION
                    )
                )
                if blocking:
                    refused = refused or NeedsInput(
                        "The move needs: "
                        + "; ".join(receipt.detail for receipt in blocking),
                        *(receipt.kind.needs for receipt in blocking),
                    )
                elif not owner.permitted:
                    refused = refused or NeedsInput(
                        f"`{owner.candidate_id}` needs: "
                        + "; ".join(receipt.detail for receipt in owner.refusals),
                        *(receipt.kind.needs for receipt in owner.refusals),
                    )
                else:
                    return verdict, owner
    if refused is not None:
        raise refused
    if issubclass(HoistingMixinOwner, owner_kind):
        anchor_class = verdicts.class_index.class_for(anchor_symbol)
        if anchor_class is not None:
            family = frozenset((anchor_symbol, *verdicts.class_index.descendant_symbols(anchor_symbol)))
            for verdict in verdicts.candidates_touching(family):
                if verdict.move is not ExtractMixin:
                    continue
                for owner in verdict.owner_candidates:
                    if (
                        isinstance(owner, HoistingMixinOwner)
                        and owner.base == anchor_symbol
                        and subject == (owner.hoist_subject(anchor_class.module_name),)
                        and wanted <= frozenset(owner.hoisted)
                        and owner.permitted
                    ):
                        return verdict, replace(
                            owner,
                            composers=owner.hoist_composers,
                            block=owner.hoisted,
                        )
    raise NeedsInput(
        f"The current source offers no extract-mixin {owner_kind.__name__} "
        f"`{'+'.join(subject)}` for "
        f"`{anchor_symbol}` over {sorted(wanted)}",
        NeededInput.PROOF,
    )


def movable_members(
    context: ClassMemberMoveProofContext,
    source: OverlapClass,
    statements: tuple[ast.stmt, ...],
) -> None:
    """Each statement is a member that moves without reading its class's scope."""

    for statement in statements:
        member = ClassMemberPromotionStatement.for_statement(statement)
        if member is None:
            raise NeedsInput(
                f"`{source.qualname}` line {statement.lineno} is no movable member", NeededInput.OPERATION
            )
        try:
            member.require_safe_move(context)
        except ValueError as exc:
            raise NeedsInput(str(exc), NeededInput.PROOF) from exc


@dataclass(frozen=True)
class MixinCreation:
    """A new class declares selected members from an anchor; nothing uses it yet.

    The class is a root (`[mixin, object]`), or, when the block declares abstract
    methods for `ABC` composers, an `ABC` (`[mixin, ABC, object]`), inserted right
    before the anchor in the anchor's module, so
    every free name of the copied statements is bound there exactly as in the
    anchor. Each statement must move without reading the anchor's class scope
    or learning its owner. Creating it changes no behaviour; each restating
    class then composes it through its own compose-existing verdict.

    Its dataclass declaration is the one every composer can inherit: each method
    the composers' decorators agree on generating, none they disagree on, their
    common frozenness, and no instance layout of its own. A block in which no
    composer declares a field needs no dataclass: the mixin is a plain class,
    which a dataclass of either frozenness and a plain class all compose, since
    a dataclass collects fields only from dataclass bases. When a composer is
    slotted, the mixin declares `__slots__ = ()`, so each composer slots the
    mixin's fields itself and none gains a `__dict__` or a second layout.

    `ABCMeta` gives a class the abstract names of its own namespace and those of
    each base's `__abstractmethods__` it still resolves to an abstract function.
    A plain root has none, so an abstract method moved there would stop being
    enforced; an `ABC` mixin carries it into each composer, whose
    `__abstractmethods__` then stay as they were. Every composer must derive from
    `ABC` already, so composing the mixin adds no ancestor and keeps its metaclass.
    """

    snapshot: CodemodSourceSnapshot
    anchor: OverlapClass
    restated: RestatedDeclarations
    name: str
    docstring: str
    keyword_only: bool
    """Created keyword-only when the anchor is, when composing it reorders some
    composer's fields, or when some composer is keyword-only already; each other
    composer then becomes keyword-only as it composes the mixin."""
    options: tuple[str, ...]
    """The mixin's `dataclass` arguments besides `kw_only`, as `name=value`."""
    empty_slots: bool
    """Some composer is slotted, so the mixin declares `__slots__ = ()`."""
    holds_fields: bool
    """Some composer declares a field in the block, so the mixin is a dataclass
    carrying the anchor's decorator; otherwise it is a plain class."""
    documentation: KeptDocumentation
    """The docstrings the mixin's one copy keeps, judged across every composer."""
    inherits_abc: bool = False
    """True when abstract methods are extracted from `ABC` composers so the mixin
    derives from `ABC` and preserves `ABCMeta.__abstractmethods__` enforcement.
    When no composer derives from `ABC` (e.g. plain `@abstractmethod` contracts
    composed into Qt/Textual metaclasses), the mixin remains a plain class."""

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        anchor_reference: SourceRewriteTarget,
        member_names: tuple[str, ...],
        name: str,
        docstring: str,
        home: tuple[str, ...] | None = None,
    ) -> Self:
        """`home` is the subject of the new-mixin candidate that proves the
        creation, when the mixin is declared away from the anchor's module."""

        anchor = cls._validated_anchor(snapshot, anchor_reference, name, docstring)
        module_name = snapshot.parsed_module_for_source_path(anchor.file_path).module_name
        _, owner = require_owner_candidate(
            snapshot, anchor.symbol, NewMixinOwner, home or (module_name,), member_names,
            tolerate_inherited=True,
        )
        return cls._build_for_anchor(snapshot, anchor, member_names, name, docstring, owner.composers)

    @classmethod
    def require_for_composers(
        cls,
        snapshot: CodemodSourceSnapshot,
        anchor_reference: SourceRewriteTarget,
        member_names: tuple[str, ...],
        name: str,
        docstring: str,
        composer_symbols: Sequence[str],
    ) -> Self:
        """Prove creation from one anchor and any sources restating its members.

        The explicit selection needs no overlap-discovery candidate. The anchor
        still proves movable declarations and owner-independent values; every
        additional source proves declaration equivalence before contributing its
        dataclass/layout requirements. Relocation and composition remain separate
        proved steps on the source this creation leaves.
        """

        anchor = cls._validated_anchor(snapshot, anchor_reference, name, docstring)
        peers = tuple(
            OverlapClass.for_symbol(snapshot, symbol)
            for symbol in dict.fromkeys(composer_symbols)
            if symbol != anchor.symbol
        )
        NeedsInput.every(
            *(
                lambda peer=peer: RestatedDeclarations.require(
                    snapshot, anchor, peer, member_names
                )
                for peer in peers
            )
        )
        return cls._build_for_anchor(
            snapshot, anchor, member_names, name, docstring,
            tuple(peer.symbol for peer in peers),
        )

    @classmethod
    def _validated_anchor(
        cls,
        snapshot: CodemodSourceSnapshot,
        anchor_reference: SourceRewriteTarget,
        name: str,
        docstring: str,
    ) -> OverlapClass:
        anchor = OverlapClass.require(snapshot, anchor_reference)
        bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            snapshot.parsed_module_for_source_path(anchor.file_path).module.body
        )
        NeedsInput.every(
            lambda: cls.require_pickable(name, docstring, bound, anchor.file_path),
            lambda: anchor.dataclass_options_key,
        )
        return anchor

    @classmethod
    def _build_for_anchor(
        cls,
        snapshot: CodemodSourceSnapshot,
        anchor: OverlapClass,
        member_names: tuple[str, ...],
        name: str,
        docstring: str,
        composer_symbols: Sequence[str],
    ) -> Self:
        restated = RestatedDeclarations.require(snapshot, anchor, anchor, member_names)
        NeedsInput.every(
            lambda: movable_members(
                ClassMemberMoveProofContext.between(snapshot, anchor, anchor).into_new_abc(),
                anchor,
                restated.statements,
            ),
            lambda: restated.require_no_owner_bound_values(snapshot),
        )
        abstract_names = tuple(
            name for name in anchor.facts.abstract_method_names if name in restated.names
        )
        mixin_fields = tuple(
            name for name in anchor.own_field_names if name in restated.names
        )
        # A composer keeps its fields only if they stay in order and it matches the
        # mixin's keyword-only-ness: one already keyword-only, made so by an earlier
        # step, needs a keyword-only mixin just as a reordered one does.
        composers = tuple(OverlapClass.for_symbol(snapshot, symbol) for symbol in composer_symbols)
        all_composers = (anchor, *composers)
        inherits_abc = False
        if abstract_names and any(
            cls.derives_from_abc(snapshot, composer) for composer in all_composers
        ):
            inherits_abc = True
            NeedsInput.every(
                lambda: cls.abc_import(snapshot, anchor),
                *(
                    lambda composer=composer: cls.require_abstract_composer(
                        snapshot, composer, abstract_names
                    )
                    for composer in all_composers
                ),
            )
        holds_fields = any(
            frozenset(composer.own_field_names) & frozenset(restated.names)
            for composer in (anchor, *composers)
            if composer.dataclass_options_key
        )
        keyword_only = holds_fields and (
            anchor.option("kw_only") == "True"
            or anchor.facts.dataclass_declaration.moves_keyword_only_field(mixin_fields)
            or any(
                before != after
                or composer.option("kw_only") == "True"
                or composer.facts.dataclass_declaration.moves_keyword_only_field(mixin_fields)
                for composer in composers
                for before, after in (composed_field_order(snapshot, mixin_fields, composer),)
            )
        )
        declared = tuple(
            (name_, role.mixin_value(name_, frozenset(composer.option(name_) for composer in (anchor, *composers))))
            for name_, role in DATACLASS_OPTION_ROLES.items()
        ) if holds_fields else ()
        return cls(
            snapshot, anchor, restated, name, docstring, keyword_only,
            tuple(
                f"{name_}={value}" for name_, value in declared if value != DATACLASS_OPTION_DEFAULTS[name_]
            ),
            any(not composer.lays_out_instance_dict for composer in (anchor, *composers)),
            holds_fields,
            KeptDocumentation((anchor, *composers), restated.deleted_names),
            inherits_abc,
        )

    @staticmethod
    def derives_from_abc(snapshot: CodemodSourceSnapshot, composer: OverlapClass) -> bool:
        """Whether `composer` already derives from `abc.ABC` in its static C3 MRO."""

        return any(
            ".".join(reference.resolved_parts) == native_identity(ABC)
            for indexed in require_static_c3(snapshot, composer.facts)
            for reference in indexed.base_references
        )

    @classmethod
    def require_abstract_composer(
        cls,
        snapshot: CodemodSourceSnapshot,
        composer: OverlapClass,
        abstract_names: tuple[str, ...],
    ) -> None:
        """The composer derives from `ABC`, so `ABCMeta` or a subclass creates it and
        composing an `ABC` mixin adds no ancestor besides the mixin."""

        if not cls.derives_from_abc(snapshot, composer):
            raise NeedsInput(
                f"`{composer.qualname}` does not derive from `abc.ABC`: a mixin taking abstract "
                f"{list(abstract_names)} alongside an `ABC` composer must be an `ABC` to preserve "
                f"`ABCMeta` enforcement, which composing would add to `{composer.qualname}`'s "
                f"ancestors. NRA needs `{composer.qualname}` to derive from `ABC` first",
                NeededInput.SOURCE_CHANGE,
            )

    @staticmethod
    def abc_import(snapshot: CodemodSourceSnapshot, anchor: OverlapClass) -> tuple[str, ...]:
        """The import binding `ABC` where the mixin is declared: none when the
        anchor's module binds it to `abc.ABC` there already; refuses another binding."""

        witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
            snapshot.parsed_module_for_source_path(anchor.file_path),
            ast.Name(id=ABC.__name__, ctx=ast.Load()),
            line=anchor.node.lineno,
        )
        if witness is None:
            return (f"from {ABC.__module__} import {ABC.__name__}",)
        if witness.qualified_name != native_identity(ABC):
            raise NeedsInput(
                f"`{ABC.__name__}` is `{witness.qualified_name}` in {anchor.file_path}, so the mixin "
                f"cannot name `{native_identity(ABC)}` as its base: NRA needs that "
                "binding renamed",
                NeededInput.SOURCE_CHANGE,
            )
        return ()

    @staticmethod
    def require_pickable(name: str, docstring: str, bound: frozenset[str], file_path: str) -> None:
        """The pick's class name and docstring can be written where the mixin goes."""

        def one_line_docstring() -> None:
            if not docstring.strip() or '"""' in docstring or "\\" in docstring:
                raise NeedsInput("A mixin needs a one-line docstring without quotes", NeededInput.OWNER_PICK)

        def class_name() -> None:
            if not name.isidentifier() or keyword_module.iskeyword(name):
                raise NeedsInput(f"`{name}` is no class name", NeededInput.OWNER_PICK)

        def unbound_name() -> None:
            if name in bound:
                raise NeedsInput(f"`{name}` is already bound in {file_path}", NeededInput.OWNER_PICK)

        NeedsInput.every(one_line_docstring, class_name, unbound_name)

    def decorator_source(self, source: str, decorator: ast.expr) -> str:
        function = decorator.func if isinstance(decorator, ast.Call) else decorator
        options = (*self.options, *(("kw_only=True",) if self.keyword_only else ()))
        named = ast.get_source_segment(source, function) or ""
        return f"{named}({', '.join(options)})" if options else named

    @property
    def bases_source(self) -> str:
        return f"({ABC.__name__})" if self.inherits_abc else ""

    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        anchor = self.anchor
        source = self.snapshot.sources_by_file_path[anchor.file_path]
        first_line = anchor.header_line
        indentation = anchor.header_indentation(source)
        member_indentation = indentation + "    "
        decorators = tuple(
            f"{indentation}@{self.decorator_source(source, decorator)}\n"
            for decorator in anchor.node.decorator_list
        ) if self.holds_fields else ()
        members: list[str] = []
        for member, function in self.restated.member_sources(self.snapshot, member_indentation, self.documentation):
            if function and members:
                members.append("\n")
            members.append(member if member.endswith("\n") else member + "\n")
        return (
            SourceInsertion(
                file_path=anchor.file_path,
                insertion_line=first_line,
                inserted_lines=(
                    *decorators,
                    f"{indentation}class {self.name}{self.bases_source}:\n",
                    f'{member_indentation}"""{self.docstring}"""\n\n',
                    *((f"{member_indentation}__slots__ = ()\n\n",) if self.empty_slots else ()),
                    *members,
                    "\n\n",
                ),
                rationale=rationale,
            ),
            *(
                ModuleImportMutation.from_source(
                    file_path=anchor.file_path, import_source=import_source, rationale=rationale
                )
                for import_source in (self.abc_import(self.snapshot, anchor) if self.inherits_abc else ())
            ),
        )


def home_subject(snapshot: CodemodSourceSnapshot, home_module: str) -> tuple[str, ...]:
    """The subject of the new-mixin candidate placed in `home_module`: the module
    when it already exists with source, else the package a new module of that
    name is created in (including after `with_source_file_creations` seeds an
    empty placeholder file for the new module)."""

    source_file = snapshot.module_import_graph.unique_source_file_for_module_name(home_module)
    if source_file is not None and snapshot.sources_by_file_path.get(source_file.file_path, "").strip():
        return (home_module,)
    return (home_module.rpartition(".")[0],)


@dataclass(frozen=True)
class ClosureRead:
    """One name a moved declaration reads, and the scanned module declaring it."""

    declaration: str
    name: str
    module: str


@dataclass(frozen=True)
class MovedClosure:
    """Module-level declarations with every declaration of their module they
    read, which move with them, and each name those declarations read from
    another scanned module: the modules their new home must import without a
    cycle, and which declaration needs each. The roots are the declarations
    the move is for, which name a new home; the rest go with them."""

    roots: tuple[str, ...]
    qualnames: tuple[str, ...]
    read_names: tuple[ClosureRead, ...]

    @property
    def reads(self) -> frozenset[str]:
        return frozenset(read.module for read in self.read_names)

    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, declaration: SourceRewriteTarget) -> Self:
        return declaration.of(snapshot, cls)

    @classmethod
    def of_roots(cls, snapshot: CodemodSourceSnapshot, file_path: str, roots: tuple[str, ...]) -> Self:
        def derive() -> Self:
            module = snapshot.module_nodes_by_file_path[file_path]
            selection = SourceTopLevelSymbolMoveSelection.dependency_closure(file_path, module, roots)
            moved = frozenset(item.name for item in selection.declarations)
            module_name = snapshot.parsed_module_for_source_path(file_path).module_name
            bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(module.body)
            # A name the module does not bind is a builtin: no module provides it.
            return cls(
                roots,
                tuple(item.name for item in selection.declarations),
                tuple(
                    ClosureRead(item.name, name, owner)
                    for item in selection.declarations
                    for name in sorted(
                        (DeclarationDependencyProjection.from_declarations((item.node,)).names & bound) - moved
                    )
                    if (owner := ImportedNameOwner.declaring_module(snapshot, module_name, name)) is not None
                ),
            )

        return snapshot.retained_operation_derivation(
            (cls, file_path, roots),
            derive,
        )


def annotation_modes(snapshot: CodemodSourceSnapshot) -> dict[str, type[ModuleAnnotationEvaluationMode]]:
    """How each scanned module evaluates its annotations, by module name."""

    def derive() -> dict[str, type[ModuleAnnotationEvaluationMode]]:
        graph = snapshot.module_import_graph
        return {
            module_name: ModuleAnnotationEvaluationMode.from_module(module)
            for file_path, module in snapshot.module_nodes_by_file_path.items()
            if (module_name := graph.module_name_for_file_path(file_path)) is not None
        }

    return snapshot.retained_operation_derivation(annotation_modes, derive)


def relocation_to(
    snapshot: CodemodSourceSnapshot,
    declaration: SourceRewriteTarget,
    home_module: str,
    moved: tuple[str, ...],
) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation:
    """The module move that declares the module-level class `declaration` names,
    with the rest of `moved`, the declarations of its module that go with it, in
    `home_module` instead: into that module when it exists, else into a new module
    of that name beside its package's `__init__`."""

    qualname = declaration.qualname
    if declaration.file_path is None or qualname is None or "." in qualname:
        raise NeedsInput(
            f"`{qualname}` is no module-level class to move to `{home_module}`",
            NeededInput.OPERATION,
        )
    graph = snapshot.module_import_graph
    source = SourceRewriteTarget(file_path=declaration.file_path)
    existing = graph.unique_source_file_for_module_name(home_module)
    if existing is not None:
        return RelocateSymbolsToModuleOperation(
            target=source, symbol_qualnames=moved, destination_path=existing.file_path
        )
    package, _, stem = home_module.rpartition(".")
    package_file = graph.unique_source_file_for_module_name(package) if package else None
    if package_file is None or Path(package_file.file_path).name != "__init__.py":
        raise NeedsInput(
            f"`{home_module}` would be a new module, but `{package}` is no package "
            "with an `__init__.py` to create it beside", NeededInput.SOURCE_CHANGE,
        )
    return RelocateSymbolsToNewModuleOperation(
        target=source,
        symbol_qualnames=moved,
        destination_path=(Path(package_file.file_path).parent / f"{stem}.py").as_posix(),
    )


def in_order_edits(
    snapshot: CodemodSourceSnapshot,
    steps: Sequence[RepositorySourceReprovedOperation],
    recipe_id: str,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    """The edits of these steps run in order, each proved on the source the
    previous one left; any refusal refuses them all.

    Files touched solely by ``ModuleImportMutation`` across all steps retain a
    single sequentially composed ``ModuleImportMutation`` so batch composition
    can coalesce guarded-import removals across recipes without leaving empty
    ``if TYPE_CHECKING:`` blocks."""

    current = snapshot
    import_mutations_by_file: dict[str, list[ModuleImportMutation]] = {}
    non_import_files: set[str] = set()
    for step in steps:
        recipe = RefactorRecipe(recipe_id=recipe_id).with_operation(step)
        result = CodemodPlanDocument(
            recipes=(recipe,),
            guard_suite=recipe.active_guard_suite(None),
        ).simulate(current)
        result.preflight_report.require_clean()
        for edit in result.edit_batch.edits:
            edit.classify_edit(import_mutations_by_file, non_import_files)
        current = result.after_snapshot_projection.snapshot

    created = sorted(set(current.sources_by_file_path) - set(snapshot.sources_by_file_path))
    if created:
        raise NeedsInput(
            "a step creates " + ", ".join(f"`{path}`" for path in created)
            + " that the operation does not declare, so its source would be lost",
            NeededInput.OPERATION,
        )
    edits: list[NominalSourceEdit] = []
    for file_path, source in snapshot.sources_by_file_path.items():
        if current.sources_by_file_path.get(file_path, source) == source:
            continue
        if file_path not in non_import_files and file_path in import_mutations_by_file:
            composed = ModuleImportMutation.composed_sequence(
                import_mutations_by_file[file_path],
                rationale=rationale,
            )
            if composed is not None:
                if composed.additions or composed.removals:
                    edits.append(composed)
                continue
        edits.extend(
            _line_difference_edits(
                file_path, source, current.sources_by_file_path[file_path], rationale
            )
        )
    return tuple(edits)


def in_order_states(
    snapshot: CodemodSourceSnapshot,
    steps: Sequence[RepositorySourceReprovedOperation],
    recipe_id: str,
) -> tuple[CodemodSourceSnapshot, ...]:
    """The source before each step and after the last, each step proved on the
    source the previous one left; any refusal refuses them all."""

    states = [snapshot]
    for step in steps:
        result = RefactorRecipe(recipe_id=recipe_id).with_operation(step).simulate(states[-1])
        result.preflight_report.require_clean()
        states.append(states[-1].with_virtual_sources(result.simulation.rewritten_sources))
    return tuple(states)


def changed_source_edits(
    snapshot: CodemodSourceSnapshot, current: CodemodSourceSnapshot, rationale: str
) -> tuple[NominalSourceEdit, ...]:
    """The line edits that take each file of `snapshot` to its source in `current`.
    A file only `current` holds was created by a step without being declared,
    and its source would be lost: that refuses."""

    created = sorted(set(current.sources_by_file_path) - set(snapshot.sources_by_file_path))
    if created:
        raise NeedsInput(
            "a step creates " + ", ".join(f"`{path}`" for path in created)
            + " that the operation does not declare, so its source would be lost",
            NeededInput.OPERATION,
        )
    return tuple(
        edit
        for file_path, source in snapshot.sources_by_file_path.items()
        if current.sources_by_file_path.get(file_path, source) != source
        for edit in _line_difference_edits(
            file_path, source, current.sources_by_file_path[file_path], rationale
        )
    )


@dataclass(frozen=True)
class OwnerExtension:
    """An existing class gains the block declarations it lacks.

    The owner already declares the rest of the block identically and is
    composed by other classes. The missing declarations are copied from the
    anchor, which restates the whole block. That changes the owner's
    descendants, so it is proved, not scored: the owner and the anchor are
    created the same way; for a dataclass owner, no added field is required
    while anything constructs the owner or a descendant, every read of them
    builds by keyword, tests, annotates or subclasses, and no `cls(...)` in
    their family passes positions; and for every descendant, the first class
    in its MRO that declares an added name is unchanged.
    """

    snapshot: CodemodSourceSnapshot
    owner: OverlapClass
    anchor: OverlapClass
    restated: RestatedDeclarations

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        owner_reference: SourceRewriteTarget,
        anchor_reference: SourceRewriteTarget,
        member_names: tuple[str, ...],
    ) -> Self:
        owner = OverlapClass.require(snapshot, owner_reference)
        anchor = OverlapClass.require(snapshot, anchor_reference)
        require_owner_candidate(
            snapshot, anchor.symbol, ExistingClassOwner, (owner.symbol,), member_names
        )
        if frozenset(member_names) & owner.bound_names:
            raise NeedsInput(f"`{owner.qualname}` already binds an added name", NeededInput.SOURCE_CHANGE)
        dunders = sorted(name for name in member_names if name.startswith("__"))
        if dunders:
            raise NeedsInput(f"Adding {dunders} could shadow a native declaration", NeededInput.PROOF)
        if owner.dataclass_options_key != anchor.dataclass_options_key:
            raise NeedsInput(
                f"`{owner.qualname}` and `{anchor.qualname}` differ as dataclasses",
                NeededInput.SOURCE_CHANGE,
            )
        restated = RestatedDeclarations.require(snapshot, anchor, anchor, member_names)
        movable_members(
            ClassMemberMoveProofContext.between(snapshot, anchor, owner),
            anchor,
            restated.statements,
        )
        restated.require_no_owner_bound_values(snapshot)
        extension = cls(snapshot, owner, anchor, restated)
        extension.require_construction()
        extension.require_lookup()
        return extension

    @cached_property
    def family(self) -> tuple[str, ...]:
        return (
            self.owner.symbol,
            *self.snapshot.class_overlap_verdicts.class_index.descendant_symbols(
                self.owner.symbol
            ),
        )

    def require_construction(self) -> None:
        self.owner.require_construction_extended_by(self)

    def require_dataclass_construction(self) -> None:
        sites = ClassReferenceSites(self.snapshot, frozenset(self.family))
        added_required = tuple(
            ast.unparse(statement.target)
            for statement in self.restated.statements
            if isinstance(statement, ast.AnnAssign) and not optional_values(statement)
        )
        if added_required:
            built = tuple(site for site in sites.sites if site.role.binds_fields)
            if built:
                raise NeedsInput(
                    f"{built[0].location} builds `{ast.unparse(built[0].node)}`, which "
                    f"would need the new required field(s) {list(added_required)}", NeededInput.SOURCE_CHANGE
                )
        sites.require_keyword_construction()
        require_no_positional_self_construction(self.snapshot, self.family)

    def require_lookup(self) -> None:
        class_index = self.snapshot.class_overlap_verdicts.class_index
        authority = self.snapshot.class_overlap_verdicts.class_index.mro_authority
        for symbol in self.family:
            mro_type = authority.resolve(symbol).mro_type
            if mro_type is None:
                raise NeedsInput(f"`{symbol}` has an open MRO", NeededInput.PROOF)
            order = tuple(declaration.symbol for declaration in mro_type.declarations)
            for name in self.restated.names:
                declaring = tuple(
                    declaration.symbol
                    for declaration in mro_type.declarations
                    if name in declaration.direct_declared_member_names
                    or any(item.name == name for item in declaration.body_declarations)
                )
                if declaring and order.index(declaring[0]) > order.index(
                    self.owner.symbol
                ):
                    raise NeedsInput(
                        f"`{self.owner.qualname}.{name}` would replace `{declaring[0]}`'s "
                        f"answer for `{symbol}`", NeededInput.SOURCE_CHANGE
                    )

    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        owner = self.owner
        source = self.snapshot.sources_by_file_path[owner.file_path]
        body = ClassBodySourceAuthority(owner.node, source)
        # The anchor's is the only copy, so it keeps every docstring it carries.
        documentation = KeptDocumentation((self.anchor,), self.restated.deleted_names)
        return (
            *body.geometry.physical_edits(
                file_path=owner.file_path,
                replacements=(
                    body.declaration_block_replacement(
                        self.restated.member_sources(self.snapshot, body.indentation, documentation)
                    ),
                ),
                rationale=rationale,
            ),
            *required_name_imports(
                self.snapshot, self.restated.statements, self.anchor, owner, rationale
            ),
        )


@dataclass(frozen=True, kw_only=True)
class CreateMixinOperation(RelocationStep, RepositorySourceReprovedOperation):
    """Declare a block several classes restate once, in a new class before the
    anchor, and make each composer compose it, as one proved step.

    The mixin is created on the current source, then each composer composes it
    on the source the previous step left, each through the compose-existing
    proof. Any refusal refuses the whole operation, so a mixin is never created
    without every composer that restates its block.

    Creation requires a permitted scan-picked ``NewMixinOwner``. Setting
    ``composers`` does not select that owner. For explicitly selected source
    classes, including a singleton, use ``ExtractMixinOperation.from_sources``
    from ``nominal_refactor_advisor.refactors.extract_mixin``. That operation
    retains the member-movement, relocation and composition proofs; explicit
    selection does not supply missing import evidence.
    """

    member_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    mixin_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    composers: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget), default=()
    )
    home_module: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    kwargify_callers: bool = codemod_payload_field(
        BooleanPayloadValueCodec(), default=False
    )
    partial: bool = codemod_payload_field(
        BooleanPayloadValueCodec(), default=False
    )
    """The module the mixin is declared in when declaring it beside the anchor
    closes an import cycle: an existing module, or a new one in its package. The
    mixin is created beside the anchor, moved there, then composed."""

    def creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation:
        return snapshot.retained_operation_derivation(
            (self, CreateMixinOperation.creation),
            lambda: MixinCreation.require(
                snapshot,
                self.target,
                self.member_names,
                self.mixin_name,
                self.docstring,
                None if self.home_module is None else home_subject(snapshot, self.home_module),
            ),
        )

    def declared(self, creation: MixinCreation) -> SourceRewriteTarget:
        """The mixin where the first step declares it, beside the anchor."""

        qualname = ".".join((*creation.anchor.qualname.split(".")[:-1], self.mixin_name))
        return SourceRewriteTarget(file_path=self.target.file_path, qualname=qualname)

    def relocation(
        self, snapshot: CodemodSourceSnapshot
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation | None:
        """A new mixin moves alone: whether the names it reads can be bound there
        was settled when the candidate was placed. The first step alone, which
        has no composers, declares it beside the anchor and moves nothing."""

        if self.home_module is None or not self.composers:
            return None
        mixin = self.declared(self.creation(snapshot))
        return relocation_to(snapshot, mixin, self.home_module, self.moved_with(snapshot, mixin))

    def moved_with(
        self, snapshot: CodemodSourceSnapshot, mixin: SourceRewriteTarget
    ) -> tuple[str, ...]:
        """The declarations the relocation moves: the mixin alone."""

        del snapshot, mixin
        return (self.mixin_name,)

    def relocation_state(self, snapshot: CodemodSourceSnapshot) -> CodemodSourceSnapshot:
        """The source the first step leaves, which declares the mixin the
        relocation moves."""

        return in_order_states(snapshot, (self.first_step,), f"create-{self.mixin_name}")[-1]

    @property
    def first_step(self) -> CreateMixinOperation:
        """The mixin declared beside its anchor, composed by nobody yet."""

        return replace(self, composers=(), kwargify_callers=False)

    def _partial_candidates(self) -> tuple[SourceRewriteTarget, ...]:
        return self.composers

    def _with_partial_subset(
        self, subset: tuple[SourceRewriteTarget, ...]
    ) -> CreateMixinOperation:
        return CreateMixinOperation(
            target=self.target,
            member_names=self.member_names,
            mixin_name=self.mixin_name,
            docstring=self.docstring,
            composers=subset,
            home_module=self.home_module,
            kwargify_callers=self.kwargify_callers,
            partial=False,
        )

    def _execute_full(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        skipped_note: str = "",
    ) -> tuple[NominalSourceEdit, ...]:
        rationale = self.rationale_text(
            f"Declare {', '.join(self.member_names)} once on `{self.mixin_name}`."
            + skipped_note
        )
        creation = self.creation(snapshot)
        rationale = creation.documentation.rationale(rationale)
        if not self.composers:
            # The first step alone: declared beside the anchor, proved by the
            # candidate for wherever it is going.
            return creation.source_edits(rationale)
        mixin = self.declared(creation)
        move = self.relocation(snapshot)
        moves: tuple[RepositorySourceReprovedOperation, ...] = ()
        if move is not None:
            moves = (move,)
            mixin = SourceRewriteTarget(file_path=move.destination_path, qualname=mixin.qualname)
        keywordings: tuple[RepositorySourceReprovedOperation, ...] = ()
        if self.kwargify_callers:
            verdicts = snapshot.class_overlap_verdicts
            cured = self.keyword_cure(snapshot, only_when_keyword_only=False)
            keywordings = tuple(
                KeywordizeConstructionOperation(target=source_rewrite_target(indexed))
                for symbol in cured
                if (indexed := verdicts.class_index.class_for(symbol)) is not None
            )
        return in_order_edits(
            snapshot,
            (
                *keywordings,
                self.first_step,
                *moves,
                *(
                    ComposeExistingClassOperation(target=composer, owner=mixin)
                    for composer in self.composers
                ),
            ),
            f"create-{self.mixin_name}",
            rationale,
        )

    def _execute_partial(
        self,
        snapshot: CodemodSourceSnapshot,
        original_error: NeedsInput,
    ) -> tuple[NominalSourceEdit, ...]:
        candidates = self._partial_candidates()
        anchor: SourceRewriteTarget | None = None
        for idx, candidate in enumerate(candidates):
            for partner in candidates[idx + 1 :]:
                try:
                    self._with_partial_subset((candidate, partner))._execute_full(snapshot)
                except NeedsInput:
                    continue
                anchor = candidate
                break
            if anchor is not None:
                break
        if anchor is None:
            raise original_error
        clean: list[SourceRewriteTarget] = []
        skipped: list[tuple[str, str]] = []
        for candidate in candidates:
            if candidate == anchor:
                clean.append(candidate)
                continue
            try:
                self._with_partial_subset((anchor, candidate))._execute_full(snapshot)
            except NeedsInput as exc:
                skipped.append((candidate.qualname or str(candidate), str(exc)))
            else:
                clean.append(candidate)
        if len(clean) < 2:
            raise original_error
        skipped_note = ""
        if skipped:
            details = "; ".join(f"`{name}` ({reason})" for name, reason in skipped)
            skipped_note = f" Skipped {len(skipped)} blocked class(es): {details}."
        return self._with_partial_subset(tuple(clean))._execute_full(
            snapshot,
            skipped_note=skipped_note,
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        try:
            return self._execute_full(snapshot)
        except NeedsInput as exc:
            if not self.partial or len(self._partial_candidates()) < 3:
                raise
            return self._execute_partial(snapshot, exc)

    def keyword_cure(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        only_when_keyword_only: bool = True,
    ) -> tuple[str, ...]:
        """The composers and descendants a call builds by position, among those
        composing the keyword-only mixin makes keyword-only (or all composers
        when `only_when_keyword_only=False`): each is bound by keyword at an
        earlier stage. A family that hands its class on as a value refuses here,
        before any rewrite."""

        if only_when_keyword_only and not self.creation(snapshot).keyword_only:
            return ()
        verdicts = snapshot.class_overlap_verdicts
        family = tuple(
            dict.fromkeys(
                symbol
                for target in self.composers
                if (composer := OverlapClass.require(snapshot, target)).option("kw_only") != "True"
                for symbol in (composer.symbol, *verdicts.class_index.descendant_symbols(composer.symbol))
            )
        )
        cured = tuple(
            symbol
            for symbol in family
            if (indexed_class := verdicts.class_index.class_for(symbol)) is not None
            and verdicts.uses.constructions_of(indexed_class, positional=True)
        )
        if cured:
            ClassReferenceSites(snapshot, frozenset(family)).require_no_value_hand_on()
        return cured

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        creation = self.creation(context.execution_snapshot())
        return (
            ast_target_authority_claim_from_target(
                creation.anchor,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class CreateMixinsInOrderOperation(RepositorySourceReprovedOperation):
    """Create several mixins as one step, each on the source the one before it
    left: a block one class inherits is hoisted out of its base before the rest
    of the block is extracted."""

    steps: tuple[CreateMixinOperation, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(CreateMixinOperation)
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        states = in_order_states(
            snapshot, self.steps, "create-" + "-".join(step.mixin_name for step in self.steps)
        )
        rationale = self.rationale_text(
            "Declare "
            + "; ".join(
                f"{', '.join(step.member_names)} once on `{step.mixin_name}`"
                for step in self.steps
            )
            + "."
        )
        for step, state in zip(self.steps, states):
            rationale = step.creation(state).documentation.rationale(rationale)
        return changed_source_edits(snapshot, states[-1], rationale)

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return self.steps[0].current_source_authority_claims(context)


@dataclass(frozen=True, kw_only=True)
class ExtendOwnerOperation(RepositorySourceReprovedOperation):
    """Give an existing owner the block declarations it lacks, copied from the anchor."""

    anchor: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    member_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())

    def extension(self, snapshot: CodemodSourceSnapshot) -> OwnerExtension:
        return snapshot.retained_operation_derivation(
            (self, ExtendOwnerOperation.extension),
            lambda: OwnerExtension.require(
                snapshot, self.target, self.anchor, self.member_names
            ),
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        extension = self.extension(snapshot)
        return extension.source_edits(
            self.rationale_text(
                f"Declare {', '.join(self.member_names)} on `{extension.owner.qualname}`, "
                "the owner of the rest of the block."
            )
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        extension = self.extension(context.execution_snapshot())
        return (
            ast_target_authority_claim_from_target(
                extension.owner,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class KeywordizeConstructionOperation(RepositorySourceReprovedOperation):
    """Bind every positional construction of a dataclass by keyword (#86)."""

    def keywording(self, snapshot: CodemodSourceSnapshot) -> ConstructionKeywording:
        return snapshot.retained_operation_derivation(
            (self, KeywordizeConstructionOperation.keywording),
            lambda: ConstructionKeywording.require(snapshot, self.target),
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        keywording = self.keywording(snapshot)
        return keywording.source_edits(
            self.rationale_text(
                f"Build `{keywording.target.qualname}` by keyword, so its field "
                "order no longer decides what each call binds."
            )
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        keywording = self.keywording(context.execution_snapshot())
        return (
            ast_target_authority_claim_from_target(
                keywording.target,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


class PrewarmSynthesizerMixin:
    """Shared parallel-synthesis prewarm for synthesizers backed by class-overlap verdicts."""

    prefers_parallel_synthesis = True

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        del findings
        _ = snapshot.class_overlap_verdicts
        _ = snapshot.module_import_graph


def _auto_pick_existing_owner(
    candidates: Sequence[OwnerCandidate],
) -> PickedOwner | None:
    """Select the unique top-ranked permitted existing-class owner when no explicit pick is given."""
    ranked: list[tuple[int, PickedOwner]] = []
    for candidate in candidates:
        if candidate.permitted or candidate.keyword_cure:
            candidate.register_auto_pick(ranked)
    if not ranked:
        return None
    top_rank = max(rank for rank, _ in ranked)
    best = [picked for rank, picked in ranked if rank == top_rank]
    return best[0] if len(best) == 1 else None


class ClassOverlapFindingRecipeSynthesizer(
    PrewarmSynthesizerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassBodyCompositionConcept,
):
    """The verdict's move as a recipe, when the move keeps every class identity.

    Compose-existing becomes one composition per restating class; promote to
    a shared base becomes one fold. Extracting a block mints or widens an
    owner, so it runs only on a picker's choice (#67): see
    `picked_operations`. Deleting a class changes identities and stays a
    finding.
    """

    @staticmethod
    def preferred_operations(
        metrics: ClassOverlapMetrics, context: CodemodSelectorContext
    ) -> Iterator[RepositorySourceReprovedOperation]:
        """A stronger move that replaces the verdict's own, offered only once it
        proves on current source: none here; a detector whose verdicts admit
        one declares it."""

        del metrics, context
        yield from ()

    def action_keys_for_evaluation(
        self,
        finding: RefactorFinding,
        evaluation: FindingRecipeEvaluation,
    ) -> tuple[FindingRecipeActionKey, ...]:
        """Mark the untouched provider read-only when composing into an existing
        class without moving or mutating it, so disjoint restaters fold in one pass."""

        keys = self.action_keys_for_finding(finding)
        metrics = finding.metrics
        recipe = evaluation.recipe
        if (
            not isinstance(metrics, ClassOverlapMetrics)
            or metrics.move is not ComposeExisting
            or recipe is None
            or not recipe.operations
            or not all(
                isinstance(operation, ComposeExistingClassOperation)
                for operation in recipe.operations
            )
        ):
            return keys
        owner_targets = {
            (operation.owner.file_path, operation.owner.qualname)
            for operation in recipe.operations
            if isinstance(operation, ComposeExistingClassOperation)
        }
        return tuple(
            ReadOnlyFindingRecipeActionKey(
                detector_id=key.detector_id,
                file_path=key.file_path,
                subject_name=key.subject_name,
            )
            if any(
                key.file_path == owner_file_path
                and (
                    key.subject_name == owner_name
                    or key.subject_name.startswith(f"{owner_name}.")
                )
                for owner_file_path, owner_name in owner_targets
            )
            else key
            for key in keys
        )

    @classmethod
    def parallel_synthesis_priority(
        cls,
        finding: RefactorFinding,
        snapshot: CodemodSourceSnapshot | None = None,
    ) -> int:
        metrics = finding.metrics
        if isinstance(metrics, ClassOverlapMetrics) and metrics.permitted:
            if metrics.move is ComposeExisting:
                if snapshot is not None:
                    class_index = snapshot.class_overlap_verdicts.class_index
                    owner = class_index.class_for(metrics.owner_symbol)
                    if owner is not None:
                        graph = snapshot.module_import_graph
                        if any(
                            (composer := class_index.class_for(symbol)) is not None
                            and graph.import_would_create_cycle(
                                importing_file_path=composer.file_path,
                                imported_file_path=owner.file_path,
                            )
                            for symbol in metrics.restating_symbols
                        ):
                            return 3
                return 2
            return 1
        return 0

    @staticmethod
    def picked_operations(
        finding: RefactorFinding,
        metrics: ClassOverlapMetrics,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        """The operations the picker's owner calls for; `NeedsInput` names what a
        pick still needs when there are none.

        A new mixin is declared before a composing class in its module; an
        existing class first gains the block declarations it lacks; a shared
        base takes the block as a fold. Each restating class then composes the
        owner through its own compose-existing verdict at the next stage. A
        verdict covered by a pick on another finding adds nothing itself.
        """

        pick = metrics.owner_pick
        if pick is None:
            auto_pick = _auto_pick_existing_owner(metrics.owner_candidates)
            if auto_pick is not None:
                pick = auto_pick
            else:
                if not any(
                    owner.permitted or owner.keyword_cure for owner in metrics.owner_candidates
                ):
                    blocking = tuple(
                        receipt for owner in metrics.owner_candidates for receipt in owner.refusals
                    )
                    needs = tuple(
                        dict.fromkeys(
                            receipt.kind.needs
                            for receipt in blocking
                            if receipt.kind.needs is not NeededInput.OWNER_PICK
                        )
                    ) or (NeededInput.PROOF,)
                    raise NeedsInput(
                        "every owner candidate needs: "
                        + "; ".join(dict.fromkeys(receipt.detail for receipt in blocking)),
                        *needs,
                    )
                raise NeedsInput(
                    "an extract-mixin move needs an owner pick (--codemod-owner-picks)",
                    NeededInput.OWNER_PICK,
                )
        owner = pick.candidate
        verdicts = snapshot.class_overlap_verdicts
        # Refused before any stage: keywording constructions for a move that
        # cannot land would only churn the source.
        snapshot.class_overlap_verdicts.field_order_reads.require_unread(owner.reordered)
        if owner.keyword_cure:
            return ClassOverlapFindingRecipeSynthesizer.keywordings(owner.keyword_cure, verdicts)
        composers = tuple(
            indexed_class
            for symbol in owner.composers
            if (indexed_class := verdicts.class_index.class_for(symbol)) is not None
        )
        match owner:
            case HoistingMixinOwner():
                base = verdicts.class_index.class_for(owner.base)
                restater = verdicts.class_index.class_for(owner.restater)
                if base is None or restater is None:
                    raise NeedsInput("the hoisting base left the source", NeededInput.OWNER_PICK)
                if pick.hoisted_name is None or pick.hoisted_judgement is None:
                    raise NeedsInput("a hoist needs the pick's hoisted_name and hoisted_judgement", NeededInput.OWNER_PICK)
                hoist = CreateMixinOperation(
                    target=source_rewrite_target(base),
                    member_names=owner.hoisted,
                    mixin_name=pick.hoisted_name,
                    docstring=pick.hoisted_judgement[:1].upper() + pick.hoisted_judgement[1:].rstrip(".") + ".",
                    composers=tuple(
                        source_rewrite_target(composer)
                        for symbol in owner.hoist_composers
                        if (composer := verdicts.class_index.class_for(symbol)) is not None
                    ),
                    home_module=owner.hoist_module_name,
                )
                rest = ClassOverlapFindingRecipeSynthesizer.new_mixin(owner, pick, composers, verdicts)
                return (
                    CreateMixinsInOrderOperation(
                        target=hoist.target, steps=(hoist, *rest)
                    ),
                )
            case NewMixinOwner():
                creations = ClassOverlapFindingRecipeSynthesizer.new_mixin(owner, pick, composers, verdicts)
                cure = tuple(
                    dict.fromkeys(symbol for creation in creations for symbol in creation.keyword_cure(snapshot))
                )
                if cure:
                    return ClassOverlapFindingRecipeSynthesizer.keywordings(cure, verdicts)
                return creations
            case ExistingClassOwner():
                existing = verdicts.class_index.class_for(owner.symbol)
                missing = tuple(name for name in owner.block if name not in owner.held)
                if existing is None or not composers:
                    raise NeedsInput("the picked owner left the source", NeededInput.OWNER_PICK)
                if not missing:
                    return (
                        ComposeExistingClassesOperation(
                            target=source_rewrite_target(composers[0]),
                            owners=(source_rewrite_target(existing),),
                            composers=tuple(
                                source_rewrite_target(item) for item in composers[1:]
                            ),
                        ),
                    )
                return (
                    ExtendOwnerOperation(
                        target=source_rewrite_target(existing),
                        anchor=source_rewrite_target(composers[0]),
                        member_names=missing,
                    ),
                )
            case ComposeExistingOwner():
                owners = tuple(
                    indexed_class
                    for symbol in owner.symbols
                    if (indexed_class := verdicts.class_index.class_for(symbol)) is not None
                )
                if len(owners) != len(owner.symbols) or not composers:
                    raise NeedsInput("the picked owners left the source", NeededInput.OWNER_PICK)
                return (
                    ComposeExistingClassesOperation(
                        target=source_rewrite_target(composers[0]),
                        owners=tuple(source_rewrite_target(item) for item in owners),
                        composers=tuple(
                            source_rewrite_target(item) for item in composers[1:]
                        ),
                    ),
                )
            case SharedBaseOwner():
                base = verdicts.class_index.class_for(owner.symbol)
                if base is None:
                    raise NeedsInput("the picked base left the source", NeededInput.OWNER_PICK)
                return (
                    FoldSharedDeclarationsIntoBaseOperation(
                        target=source_rewrite_target(base),
                        member_names=owner.block,
                    ),
                )
            case HoldSourceOwner():
                source = verdicts.class_index.class_for(owner.symbol)
                if source is None or not composers:
                    raise NeedsInput("the picked source left the source", NeededInput.OWNER_PICK)
                if not (pick.name or "").isidentifier():
                    raise NeedsInput("a hold-source pick needs the held field's `name`", NeededInput.OWNER_PICK)
                for copier in composers:
                    if source.file_path != copier.file_path:
                        shadowing = next(
                            (
                                cls.symbol
                                for cls in verdicts.class_index.classes_by_symbol.values()
                                if cls.file_path == copier.file_path
                                and cls.qualname == source.qualname
                                and cls.symbol != source.symbol
                            ),
                            None,
                        )
                        if shadowing is not None:
                            raise NeedsInput(
                                f"carrier `{source.symbol}` shares local name `{source.qualname}` "
                                f"with `{shadowing}` in `{copier.file_path}`",
                                NeededInput.SOURCE_CHANGE,
                            )
                return tuple(
                    ReplaceFieldsWithCarrierOperation(
                        target=source_rewrite_target(copier),
                        field_projections=tuple(
                            CarrierFieldProjection(source_field=name, carrier_attribute=name)
                            for name in owner.block
                        ),
                        carrier_field_declaration=f"{pick.name}: {source.qualname}",
                    )
                    for copier in composers
                )
        raise NeedsInput(f"`{owner.kind}` owners have no move", NeededInput.OPERATION)

    @staticmethod
    def new_mixin(
        owner: NewMixinOwner,
        pick: PickedOwner,
        composers: tuple[CompactIndexedClass, ...],
        verdicts: ClassOverlapVerdicts,
    ) -> tuple[CreateMixinOperation, ...]:
        """The new mixin of the names both composers declare themselves, declared
        before the anchor in its module, then moved to the owner's module when
        that is another one, a new module included."""

        anchor = next(
            (indexed_class for indexed_class in composers if indexed_class.symbol == owner.anchor),
            None,
        )
        if anchor is None or pick.name is None:
            raise NeedsInput(f"the anchor `{owner.anchor}` left the source", NeededInput.OWNER_PICK)
        home_module = (
            f"{owner.module_name}.{snake_case(pick.name)}"
            if isinstance(owner, NewModuleMixinOwner)
            else None
            if owner.module_name == anchor.module_name
            else owner.module_name
        )
        if isinstance(owner, NewModuleMixinOwner) and home_module in verdicts.module_imports.imports:
            raise NeedsInput(
                f"`{home_module}` already exists and does not avoid the cycle: the new "
                "module needs another mixin name", NeededInput.OWNER_PICK,
            )
        if pick.judgement is None:
            raise NeedsInput("a new mixin needs the pick's judgement for its docstring", NeededInput.OWNER_PICK)
        pair = frozenset(owner.composers[:2])
        verdict_match = next(
            (
                v for v in verdicts.candidates_touching(pair)
                if v.move is ExtractMixin
                and frozenset((v.owner.symbol, *v.restating_symbols)) == pair
                and frozenset(owner.block) <= frozenset(v.shared_names)
            ),
            None,
        )
        inherited = verdict_match.inherited_names if verdict_match else frozenset()
        block = tuple(
            name for name in owner.block if name not in inherited
        )
        if not block:
            raise NeedsInput("every shared declaration is inherited; nothing to extract", NeededInput.OWNER_PICK)
        return (
            CreateMixinOperation(
                target=source_rewrite_target(anchor),
                member_names=block,
                mixin_name=pick.name,
                docstring=pick.judgement[:1].upper() + pick.judgement[1:].rstrip(".") + ".",
                composers=tuple(
                    source_rewrite_target(indexed_class)
                    for indexed_class in composers
                ),
                home_module=home_module,
                partial=len(composers) >= 3,
            ),
        )

    @staticmethod
    def owner_home(
        snapshot: CodemodSourceSnapshot,
        owner: CompactIndexedClass,
        composers: tuple[CompactIndexedClass, ...],
    ) -> str | None:
        """Where an existing owner moves before its composers compose it: None
        when none of them importing it where it is closes a cycle. Otherwise a
        module the owner's and every composer's module already import and that
        imports none of them; failing that, a new module of their lowest common
        package named for the owner. Refuses, naming why, when there is neither."""

        graph = snapshot.module_import_graph
        closing = tuple(
            composer.module_name
            for composer in composers
            if graph.import_would_create_cycle(
                importing_file_path=composer.file_path, imported_file_path=owner.file_path
            )
        )
        if not closing:
            return None
        users = tuple(dict.fromkeys((owner.module_name, *(c.module_name for c in composers))))
        imports = ModuleImportGraph(graph.import_edges_by_module)
        closure = MovedClosure.of(snapshot, source_rewrite_target(owner))
        lower = imports.shared_lower_module(
            users,
            closure.reads,
            homes_among_users=users[1:],
            modes=annotation_modes(snapshot),
            source=owner.module_name,
        )
        if lower is not None:
            return lower.module
        pinned = imports.pinning_reads(users, closure.reads)
        if pinned:
            raise NeedsInput(
                f"`{owner.module_name}` already imports, directly or not, "
                + ", ".join(f"`{module}`" for module in closing)
                + f", so `{owner.qualname}` moves first; but "
                + " and ".join(f"`{name}`" for name in closure.qualnames)
                + " read names from "
                + ", ".join(f"`{module}`" for module in pinned)
                + ", which no module below "
                + ", ".join(f"`{module}`" for module in users)
                + " can import without a cycle",
                NeededInput.SOURCE_CHANGE,
            )
        package = common_package(users)
        if not package:
            raise NeedsInput(
                f"`{owner.module_name}` already imports, directly or not, "
                + ", ".join(f"`{module}`" for module in closing)
                + f", so `{owner.qualname}` moves first; but no module that "
                + ", ".join(f"`{module}`" for module in users)
                + " all import avoids the cycle, and they share no package to hold "
                "a new one",
                NeededInput.SOURCE_CHANGE,
            )
        home_module = f"{package}.{snake_case(owner.qualname)}"
        if graph.unique_source_file_for_module_name(home_module) is not None:
            raise NeedsInput(
                f"`{owner.qualname}` moves first to avoid a cycle, but `{home_module}` "
                "already exists and does not avoid it", NeededInput.SOURCE_CHANGE,
            )
        return home_module

    @staticmethod
    def keywordings(
        symbols: tuple[str, ...], verdicts: ClassOverlapVerdicts
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        """The stage that clears a positional-construction guard: every construction
        of these classes bound by keyword. The move itself is proved at the next
        stage, on the source this one leaves, where the guard no longer fires."""

        classes = tuple(verdicts.class_index.class_for(symbol) for symbol in symbols)
        if None in classes:
            raise NeedsInput("a class built by position left the source", NeededInput.SOURCE_CHANGE)
        return tuple(
            KeywordizeConstructionOperation(target=source_rewrite_target(indexed_class))
            for indexed_class in classes
            if indexed_class is not None
        )

    def keywording_evaluation(
        self,
        finding: RefactorFinding,
        symbols: tuple[str, ...],
        verdicts: ClassOverlapVerdicts,
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        try:
            operations = self.keywordings(symbols, verdicts)
        except NeedsInput as missing:
            return self.stopped_evaluation(missing)
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-keywordize",
            reason="Build the classes this move reorders by keyword, so the move can prove.",
        )
        for operation in operations:
            try:
                recipe = recipe.with_proved_operation(operation, context)
            except CodemodOperationPreflightError as error:
                return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        metrics = finding.metrics
        if context is None or not isinstance(metrics, ClassOverlapMetrics):
            return self.rejected_evaluation(
                "a class overlap needs its verdict and source",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        verdicts = snapshot.class_overlap_verdicts
        preferred = tuple(self.preferred_operations(metrics, context))
        if preferred:
            return self.proved_evaluation(finding, preferred, context)
        if not metrics.permitted:
            if not metrics.keyword_cure:
                return self.rejected_evaluation(
                    "the move needs: "
                    + "; ".join(receipt.detail for receipt in metrics.refusals),
                    tuple(receipt.kind.needs for receipt in metrics.refusals),
                )
            return self.keywording_evaluation(finding, metrics.keyword_cure, verdicts, context)
        if metrics.move is ComposeExisting:
            owner = verdicts.class_index.class_for(metrics.owner_symbol)
            restating = tuple(
                verdicts.class_index.class_for(symbol) for symbol in metrics.restating_symbols
            )
            if owner is None or None in restating:
                return self.rejected_evaluation(
                    "the overlap's classes left the source",
                    (NeededInput.PROOF,),
                )
            composers = tuple(
                indexed_class for indexed_class in restating if indexed_class is not None
            )
            try:
                home_module = self.owner_home(snapshot, owner, composers)
            except NeedsInput as missing:
                return self.stopped_evaluation(missing)
            operations: tuple[RepositorySourceReprovedOperation, ...] = (
                tuple(
                    ComposeExistingClassOperation(
                        target=source_rewrite_target(indexed_class),
                        owner=source_rewrite_target(owner),
                    )
                    for indexed_class in composers
                )
                if home_module is None
                else (
                    ComposeMovedOwnerOperation(
                        target=source_rewrite_target(composers[0]),
                        owner=source_rewrite_target(owner),
                        home_module=home_module,
                        composers=tuple(source_rewrite_target(item) for item in composers[1:]),
                    ),
                )
            )
        elif metrics.move is PromoteToSharedBase:
            first, second = (
                verdicts.class_index.class_for(symbol)
                for symbol in (metrics.owner_symbol, *metrics.restating_symbols)
            )
            base = (
                None
                if first is None or second is None
                else verdicts.sole_shared_base(first, second, metrics.shared_declaration_names)
            )
            if base is None:
                return self.rejected_evaluation(
                    "the two classes share no sole base",
                    (NeededInput.SOURCE_CHANGE,),
                )
            operations = (
                FoldSharedDeclarationsIntoBaseOperation(
                    target=source_rewrite_target(base),
                    member_names=metrics.shared_declaration_names,
                ),
            )
        elif metrics.move is ExtractMixin:
            pick = metrics.owner_pick
            if pick is not None and pick.finding != finding.stable_id:
                return self.covered_evaluation(
                    f"the owner pick on {pick.finding}",
                    covering_finding_id=pick.finding,
                )
            try:
                operations = self.picked_operations(finding, metrics, snapshot)
            except NeedsInput as missing:
                return self.stopped_evaluation(missing)
        else:
            return self.rejected_evaluation(
                f"`{metrics.move.value}` changes a class identity; it stays a finding",
                (NeededInput.SOURCE_CHANGE,),
            )
        return self.proved_evaluation(finding, operations, context)

    def proved_evaluation(
        self,
        finding: RefactorFinding,
        operations: Sequence[RepositorySourceReprovedOperation],
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        """The overlap's recipe: each operation proved on the source the ones before it leave."""

        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-class-overlap", reason=finding.summary
        )
        for operation in operations:
            try:
                recipe = recipe.with_proved_operation(operation, context)
            except CodemodOperationPreflightError as error:
                return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
