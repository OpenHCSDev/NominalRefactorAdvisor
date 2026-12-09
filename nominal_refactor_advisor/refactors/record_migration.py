"""Migrate boundary records NRA generated before #945 onto the project's record base.

Before #945 the boundary-record codemod emitted, per record, a module-level missing-key
sentinel (`_MISSING_KEY = object()`), a classmethod decoding a raw mapping into `cls` with
the sentinel for every absent key, and one `require_<field>()` per lazily required field.
A record migrates by inheriting the base (one the scan declares, or the one named), being
decoded by the base's classmethod at every proved call, reading `rec.x` wherever it called
`rec.require_x()`, and losing the sentinel default, the classmethod and every accessor; the
sentinel goes too once nothing else reads it.

The proof. A generated record fails lazily, when `require_x()` runs; a base decoding by
declared fields fails eagerly, at decode, for every field with no default. A field may lose
its default only where that moves no failure past an observable effect: at every decode of
a class carrying the field, the decoded value is bound to one local name (or read in the
same expression) and `rec.require_x()` runs on it unconditionally (not under if/try/loop/
with/match, a short-circuited operand, a conditional expression, a comprehension body or a
nested scope, not after a statement that may return, raise, break, continue or yield), with
no call, await, yield or attribute/subscript store between the decode and it. A field the
proof cannot place keeps its laziness through a base that has it (`MappingRecord.required`),
becomes optional with `--optional-unproved` (`None` when absent: the change is reported), or
refuses its record family, naming the field and the read.

The generated shapes are recognised by the text NRA emitted for them (the unparsed body of
an accessor or decoder), so a hand-written look-alike that decodes differently is not one.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar, cast

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import AstParentIndex, is_docstring_statement
from nominal_refactor_advisor.class_index import module_import_aliases
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    EmptyDefaultStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.codemod_statement_source import AttachedCommentDeletionSource
from nominal_refactor_advisor.foreign_family import (
    AnnotatedAssignment,
    AssignmentStatement,
    AttributeAccess,
    CallExpression,
    ClassDefinition,
    FunctionDefinition,
    NameExpression,
    NameRead,
    NestedScope,
    ObservableStep,
    ReturnStatement,
    StarredArgument,
    Statement,
    StatementBlock,
    StoredLocation,
    WriteContext,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.query_ast import _dataclass_decorator_flags
from nominal_refactor_advisor.refactor_concepts import GeneratedRecordMigrationConcept
from nominal_refactor_advisor.refactors.answered_method import AnsweredUse, FamilySuperReads
from nominal_refactor_advisor.refactors.class_overlap import ClassReferenceSites
from nominal_refactor_advisor.refactors.finding_recipes import (
    SingleEvidenceSiteFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.import_pruning import prune_imports_for_removed_statements
from nominal_refactor_advisor.refactors.mapping_read_decode import (
    DeclaredRecordBase,
    _MappingRecordBase,
    _child_statement_lists,
    _coalesce_replacements,
    _import_edit_for_class,
    _is_mapping_decode_classmethod,
    _name_conflicts_in_module,
    _object_sentinel_name,
    _stmt_can_exit_or_yield,
    _unconditional_node_ids_for_stmt,
)

_KEYWORD_FIELD = re.compile(r"^[A-Za-z_]\w*_$")
_ACCESSOR_BODY = re.compile(
    r"if (?P<owner>\w+)\.(?P<field>\w+) is (?P<sentinel>\w+):\n    raise KeyError\(.*\)\nreturn (?P=owner)\.(?P=field)"
)
_STRING_KEY = r"(?P<key>'[^'\\]*'|\"[^\"\\]*\")"
_ERASED_UNION = re.compile(r"(?P<left>.+) \| object|object \| (?P<right>.+)")


def _functions(nodes: Iterable[object]) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    return (cast(ast.FunctionDef | ast.AsyncFunctionDef, node) for node in FunctionDefinition.within(nodes))


def _calls(nodes: Iterable[object]) -> Iterator[ast.Call]:
    return (cast(ast.Call, node) for node in CallExpression.within(nodes))


def _attributes(nodes: Iterable[object]) -> Iterator[ast.Attribute]:
    return (cast(ast.Attribute, node) for node in AttributeAccess.within(nodes))


def _names(root: ast.AST, identifier: str) -> Iterator[ast.Name]:
    return (
        cast(ast.Name, node) for node in NameExpression.within(ast.walk(root)) if node.id == identifier
    )


def _is_read(name: ast.Name) -> bool:
    return any(NameRead.within((name.ctx,)))


def _position(node: object) -> tuple[int, int]:
    located = cast(ast.expr | ast.stmt, node)
    return (located.lineno, located.col_offset)


def _unparsed_body(method: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """The method's statements after its docstring, as one canonical text."""

    return "\n".join(ast.unparse(statement) for statement in method.body if not is_docstring_statement(statement))


def _decodes_mapping(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(map(_is_mapping_decode_classmethod, FunctionDefinition.within((method,))))


def _string_key(source: str) -> str:
    return str(ast.literal_eval(source))


@dataclass(frozen=True)
class RequireAccessor:
    """`def require_x(self)`: `if self.x is SENTINEL: raise KeyError(...)`, then `return self.x`."""

    method: ast.FunctionDef | ast.AsyncFunctionDef
    field_name: str
    sentinel_name: str

    @classmethod
    def declared_in(cls, body: Sequence[ast.stmt]) -> Iterator[RequireAccessor]:
        for method in _functions(body):
            owner = ast.unparse(method.args)
            if method.decorator_list or not owner.isidentifier():
                continue
            shape = _ACCESSOR_BODY.fullmatch(_unparsed_body(method))
            if shape is not None and shape["owner"] == owner:
                yield cls(method, shape["field"], shape["sentinel"])


@dataclass(frozen=True)
class RecordField:
    """One dataclass field a record declares in its own body."""

    statement: ast.AnnAssign
    name: str
    defaults: tuple[ast.expr, ...]
    sentinel: bool
    """Whether the field defaults to the record's missing-key sentinel: a lazily required key."""

    @property
    def default_source(self) -> str:
        return "".join(ast.unparse(default) for default in self.defaults)

    @property
    def default_name(self) -> str:
        return "".join(ExpressionReference.decoded(default).identifier or "" for default in self.defaults)

    @classmethod
    def declared_in(cls, node: ast.ClassDef, sentinel_name: str) -> tuple[RecordField, ...]:
        found: list[RecordField] = []
        for declared in AnnotatedAssignment.within(node.body):
            statement = cast(ast.AnnAssign, declared)
            name = ExpressionReference.decoded(statement.target).identifier
            if name and "ClassVar" not in ast.unparse(statement.annotation):
                defaults = optional_values(statement)
                sentinel = "".join(ExpressionReference.decoded(default).identifier or "" for default in defaults)
                found.append(cls(statement, name, defaults, bool(sentinel_name) and sentinel == sentinel_name))
        return tuple(found)


class GeneratedDecoder(ABC):
    """The record's own decode classmethod, by how it fills a field whose key is absent."""

    @property
    @abstractmethod
    def methods(self) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
        """The classmethod the migration deletes; none when the record declares no decoder."""

    @property
    def name(self) -> str:
        return "".join(method.name for method in self.methods)

    @abstractmethod
    def mismatch(self, fields: Sequence[RecordField]) -> str:
        """Why decoding these fields through the base would change what an absent key gives; empty when it would not."""

    def eager_fields(self) -> frozenset[str]:
        """The fields whose absent key raises at decode already."""

        return frozenset()

    @staticmethod
    def declared_in(body: Sequence[ast.stmt], sentinel_name: str) -> tuple[GeneratedDecoder, ...]:
        """Each classmethod of the body that decodes a mapping in a shape NRA generated."""

        found: list[GeneratedDecoder] = []
        for method in _functions(body):
            if not _decodes_mapping(method):
                continue
            owner, raw = (argument.arg for argument in method.args.args)
            text = _unparsed_body(method)
            sentinel_fill = re.fullmatch(
                rf"return {owner}\(\*\*\{{(?P<item>\w+)\.name: {raw}\.get\((?P=item)\.name, {re.escape(sentinel_name)}\) "
                rf"for (?P=item) in fields\({owner}\)\}}\)",
                text,
            )
            present_keys = re.fullmatch(
                rf"return {owner}\(\*\*\{{(?P<item>\w+)\.name: {raw}\[(?P=item)\.name\] "
                rf"for (?P=item) in fields\({owner}\) if (?P=item)\.name in {raw}\}}\)",
                text,
            )
            keywords = KeywordDecoder.over(method, owner, raw, sentinel_name)
            found.extend(
                (
                    *(SentinelFillDecoder(method) for _match in filter(None, (sentinel_fill,))),
                    *(PresentKeysDecoder(method) for _match in filter(None, (present_keys,))),
                    *keywords,
                )
            )
        return tuple(found)


class AbsentDecoder(GeneratedDecoder):
    """A record that declares no decoder of its own."""

    @property
    def methods(self) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
        return ()

    def mismatch(self, fields: Sequence[RecordField]) -> str:
        return ""


@dataclass(frozen=True)
class _DeclaredDecoder(GeneratedDecoder):
    method: ast.FunctionDef | ast.AsyncFunctionDef

    @property
    def methods(self) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
        return (self.method,)


class SentinelFillDecoder(_DeclaredDecoder):
    """`cls(**{f.name: raw.get(f.name, SENTINEL) for f in fields(cls)})`."""

    def mismatch(self, fields: Sequence[RecordField]) -> str:
        stated = [record_field.name for record_field in fields if not record_field.sentinel]
        return f"`{self.name}` gives absent {', '.join(stated)} the sentinel, not the declared default" if stated else ""


class PresentKeysDecoder(_DeclaredDecoder):
    """`cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})`."""

    def mismatch(self, fields: Sequence[RecordField]) -> str:
        bare = [record_field.name for record_field in fields if not record_field.defaults]
        return f"`{self.name}` raises TypeError for absent {', '.join(bare)}, where the base raises KeyError" if bare else ""


@dataclass(frozen=True)
class KeywordRead:
    """How one keyword of a keyword decoder reads its key, and what an absent key gives."""

    field_name: str
    key: str

    def mismatch(self, decoder: str, record_field: RecordField) -> str:
        if self.key != self.field_name:
            return f"`{decoder}` reads key {self.key!r} into field `{self.field_name}`"
        return ""

    def eager(self) -> frozenset[str]:
        return frozenset()


class RaisingRead(KeywordRead):
    """`raw['k']`: an absent key raises at decode."""

    def mismatch(self, decoder: str, record_field: RecordField) -> str:
        keeps_default = bool(record_field.defaults) and not record_field.sentinel
        if keeps_default:
            return f"`{decoder}` raises for absent `{self.field_name}`, where the base gives its default"
        return super().mismatch(decoder, record_field)

    def eager(self) -> frozenset[str]:
        return frozenset({self.field_name})


class SentinelRead(KeywordRead):
    """`raw.get('k', SENTINEL)`: an absent key holds the sentinel."""

    def mismatch(self, decoder: str, record_field: RecordField) -> str:
        if not record_field.sentinel:
            return f"`{decoder}` gives absent `{self.field_name}` the sentinel, not its default"
        return super().mismatch(decoder, record_field)


@dataclass(frozen=True)
class DefaultingRead(KeywordRead):
    """`raw.get('k', default)`: an absent key holds the default it names."""

    default: str

    def mismatch(self, decoder: str, record_field: RecordField) -> str:
        if self.default != record_field.default_source:
            return f"`{decoder}` gives absent `{self.field_name}` {self.default}, not its default"
        return super().mismatch(decoder, record_field)


@dataclass(frozen=True)
class KeywordDecoder(_DeclaredDecoder):
    """`cls(a=raw['a'], b=raw.get('b', SENTINEL), c=raw.get('c', 0))`: one keyword per field."""

    reads: tuple[KeywordRead, ...]

    @classmethod
    def over(
        cls, method: ast.FunctionDef | ast.AsyncFunctionDef, owner: str, raw: str, sentinel_name: str
    ) -> tuple[KeywordDecoder, ...]:
        returned = [statement.value for statement in ReturnStatement.within(method.body)]
        calls = [call for value in returned for call in _calls((value,)) if ast.unparse(call.func) == owner]
        if len(calls) != 1 or len(method.body) - sum(map(is_docstring_statement, method.body)) != 1:
            return ()
        call = calls[0]
        keywords = CallKeywords.of(call.keywords)
        if call.args or keywords.splats:
            return ()
        reads: list[KeywordRead] = []
        for field_name, value in keywords.by_name.items():
            text = ast.unparse(value)
            raising = re.fullmatch(rf"{raw}\[{_STRING_KEY}\]", text)
            sentinel = re.fullmatch(rf"{raw}\.get\({_STRING_KEY}, {re.escape(sentinel_name)}\)", text)
            defaulting = re.fullmatch(rf"{raw}\.get\({_STRING_KEY}(?:, (?P<default>.+))?\)", text)
            candidates: tuple[KeywordRead, ...] = (
                *(RaisingRead(field_name, _string_key(found["key"])) for found in filter(None, (raising,))),
                *(SentinelRead(field_name, _string_key(found["key"])) for found in filter(None, (sentinel,))),
                *(
                    DefaultingRead(field_name, _string_key(found["key"]), found["default"] or "None")
                    for found in filter(None, (defaulting,))
                ),
            )
            if not candidates:
                return ()
            reads.append(candidates[0])
        return (cls(method, tuple(reads)),)

    def mismatch(self, fields: Sequence[RecordField]) -> str:
        by_field = {record_field.name: record_field for record_field in fields}
        if sorted(by_field) != sorted(read.field_name for read in self.reads):
            return f"`{self.name}` does not pass exactly the record's fields"
        return next(
            (reason for read in self.reads if (reason := read.mismatch(self.name, by_field[read.field_name]))), ""
        )

    def eager_fields(self) -> frozenset[str]:
        return frozenset(name for read in self.reads for name in read.eager())


@dataclass(frozen=True)
class GeneratedRecordShape:
    """What one class body says of a generated boundary record, read from its own module."""

    node: ast.ClassDef
    sentinel_name: str
    accessors: tuple[RequireAccessor, ...]
    decoder: GeneratedDecoder
    fields: tuple[RecordField, ...]

    @classmethod
    def declared_by(cls, node: ast.ClassDef) -> tuple[GeneratedRecordShape, ...]:
        """The record, when its accessors (or decoder) read the one sentinel some fields default to."""

        accessors = tuple(RequireAccessor.declared_in(node.body))
        candidates = sorted(
            {accessor.sentinel_name for accessor in accessors}
            or {name for declared in RecordField.declared_in(node, "") if (name := declared.default_name)}
        )
        for sentinel_name in candidates:
            if any(accessor.sentinel_name != sentinel_name for accessor in accessors):
                return ()
            decoders = GeneratedDecoder.declared_in(node.body, sentinel_name)
            fields = RecordField.declared_in(node, sentinel_name)
            generated = len(decoders) <= 1 and bool(accessors or decoders)
            if generated and any(record_field.sentinel for record_field in fields):
                return (cls(node, sentinel_name, accessors, next(iter(decoders), AbsentDecoder()), fields),)
        return ()

    @classmethod
    def declared_in(cls, module: ast.Module) -> Iterator[GeneratedRecordShape]:
        """Each top-level generated record whose sentinel the module declares as `object()`
        or imports (an imported one only when its accessors read it)."""

        local = {name for statement in module.body if (name := _object_sentinel_name(statement)) is not None}
        for declared in ClassDefinition.within(module.body):
            for shape in cls.declared_by(cast(ast.ClassDef, declared)):
                if shape.sentinel_name in local or shape.accessors:
                    yield shape

    @property
    def dataclass_flags(self) -> tuple[tuple[bool, bool, bool], ...]:
        return tuple(_dataclass_decorator_flags(decorator) for decorator in self.node.decorator_list)

    @property
    def is_dataclass(self) -> bool:
        return any(is_dataclass for is_dataclass, _frozen, _kw_only in self.dataclass_flags)

    @property
    def kw_only(self) -> bool:
        return any(kw_only for _is_dataclass, _frozen, kw_only in self.dataclass_flags)

    @property
    def deleted_members(self) -> tuple[ast.stmt, ...]:
        return (*(accessor.method for accessor in self.accessors), *self.decoder.methods)


@dataclass(frozen=True, order=True)
class Refusal:
    """One reason a record family stays as it is, at the site that gives it."""

    where: str
    reason: str

    def __str__(self) -> str:
        return f"{self.where}: {self.reason}"


class RecordRefused(NeedsInput):
    """A record family the migration leaves as it is, with every reason."""

    def __init__(self, refusals: Sequence[Refusal]) -> None:
        super().__init__("\n".join(f"  {refusal}" for refusal in sorted(set(refusals))), NeededInput.SOURCE_CHANGE)
        self.refusals = tuple(sorted(set(refusals)))


@dataclass(frozen=True)
class MissingKeySentinel:
    """The module-level `NAME = object()` a generated record's fields default to."""

    file_path: str
    name: str
    statement: ast.stmt


@dataclass(frozen=True)
class GeneratedRecordClass:
    """A generated record the scan declares, with the sentinel its module binds."""

    symbol: str
    file_path: str
    shape: GeneratedRecordShape
    sentinel: MissingKeySentinel

    @property
    def name(self) -> str:
        return self.shape.node.name

    @property
    def where(self) -> str:
        return f"{self.file_path}:{self.shape.node.lineno}"


class FieldMigration(ABC):
    """What one lazily required field the proof cannot place becomes, by what the base offers."""

    @abstractmethod
    def declaration(self, annotation: str, erased: str) -> str:
        """The field's declaration after its name: annotation and default."""

    def read(self, field_name: str) -> str:
        """What replaces `require_<field>()` after the receiver's dot."""

        return field_name

    def base_name_files(self, record: GeneratedRecordClass) -> tuple[str, ...]:
        """The modules whose new source names the base for this field."""

        return ()

    def check_reads(self, family: RecordFamilyMigration, name: str) -> None:
        """Refuse the family where a read of the field would read differently."""

    def behaviour_changes(self, record: GeneratedRecordClass, name: str, reason: str) -> tuple[str, ...]:
        """What the field reads differently from before, for the report."""

        return ()


class OptionalField(FieldMigration):
    """Made optional on request: `None` when absent, where a read raised `KeyError`."""

    def declaration(self, annotation: str, erased: str) -> str:
        return f": {erased} = None" if erased == "object" else f": {erased} | None = None"

    def check_reads(self, family: RecordFamilyMigration, name: str) -> None:
        """A direct read could tell the sentinel from a value: None would read differently there."""

        record = family.sentinel_fields[name]
        declaration = next(record_field.statement for record_field in record.shape.fields if record_field.name == name)
        answering = family.answering(record, declaration)
        try:
            reached = answering.reaching(
                [receiver for receiver in answering.references() if id(receiver.anchor) not in family.vanishing_ids]
            )
        except ValueError as error:
            family.refuse(record.where, f"`{record.name}.{name}` would read None where it read the sentinel: {error}")
            return
        for receiver, _binding in reached:
            family.refuse(
                receiver.where,
                f"`{ast.unparse(receiver.anchor)}` reads `{record.name}.{name}` itself: absent, it would be None, not the sentinel",
            )

    def behaviour_changes(self, record: GeneratedRecordClass, name: str, reason: str) -> tuple[str, ...]:
        return (
            f"`{record.name}.{name}` is None when its key is absent, where reading it raised KeyError({name!r}) ({reason})",
        )


@dataclass(frozen=True)
class LazyField(FieldMigration):
    """Kept lazy through the base's own sentinel and accessor: unchanged behaviour."""

    base: _MappingRecordBase

    def declaration(self, annotation: str, erased: str) -> str:
        return f": {annotation} = {self.base.sentinel_expr(self.base.class_name)}"

    def read(self, field_name: str) -> str:
        return f"{self.base.require_method}({field_name!r})"

    def base_name_files(self, record: GeneratedRecordClass) -> tuple[str, ...]:
        return (record.file_path,)


@dataclass(frozen=True)
class RecordBaseTarget:
    """A base decoding a mapping by the record's declared fields: a field with no default is
    required at decode, a field with one is optional."""

    declared: DeclaredRecordBase

    def unproved(self, optional: bool) -> tuple[FieldMigration, ...]:
        """What an unproved field becomes: optional on request, else nothing (the family is refused)."""

        return (OptionalField(),) if optional else ()

    @classmethod
    def named(cls, snapshot: CodemodSourceSnapshot, spec: str) -> RecordBaseTarget:
        """The base `module:Class` names, decoding through the one mapping classmethod the
        nearest class of its MRO that declares one declares."""

        module_name, _, class_name = spec.partition(":")
        if not (module_name and class_name):
            raise NeedsInput(f"--base needs `module:Class`, not {spec!r}", NeededInput.SOURCE_CHANGE)
        provider = snapshot.module_import_graph.unique_source_file_for_module_name(module_name)
        if provider is None:
            raise NeedsInput(f"--base module `{module_name}` is not in the scan", NeededInput.SOURCE_CHANGE)
        index = snapshot.required_class_family_index
        symbol = index.symbol_for(file_path=provider.file_path, qualname=class_name)
        if symbol is None:
            raise NeedsInput(f"`{module_name}` declares no class `{class_name}`", NeededInput.SOURCE_CHANGE)
        lazy = _MappingRecordBase.declared_by(index.classes_by_symbol[symbol])
        if lazy is not None:
            return LazyRecordBaseTarget(lazy, lazy)
        lineage = tuple(
            index.classes_by_symbol[ancestor]
            for ancestor in (symbol, *index.ancestor_symbols(symbol))
            if ancestor in index.classes_by_symbol
        )
        members = frozenset(name for declaring in lineage for name in declaring.member_binding_names)
        for declaring in lineage:
            decoders = [method.name for method in _functions(declaring.node.body) if _decodes_mapping(method)]
            if len(decoders) == 1:
                return cls(DeclaredRecordBase(provider.file_path, class_name, decoders[0], members))
        raise NeedsInput(f"`{spec}` declares no classmethod decoding one mapping into `cls` in its MRO", NeededInput.SOURCE_CHANGE)


@dataclass(frozen=True)
class LazyRecordBaseTarget(RecordBaseTarget):
    """NRA's own `MappingRecord` shape: it keeps an unproved field lazy, exactly as before."""

    lazy: _MappingRecordBase

    def unproved(self, optional: bool) -> tuple[FieldMigration, ...]:
        return (LazyField(self.lazy),)


@dataclass(frozen=True)
class DecodeSite:
    """One proved call of a family decode classmethod, and the class it decodes."""

    use: AnsweredUse
    decoded: str

    @property
    def file_path(self) -> str:
        return self.use.file_path

    @property
    def call(self) -> ast.Call:
        return next(_calls((self.use.node,)))

    @property
    def where(self) -> str:
        return f"{self.use.file_path}:{self.use.node.lineno}"


@dataclass(frozen=True)
class SiteProof:
    """What one decode proves: the fields required before any effect, and why each other is not."""

    proved: frozenset[str]
    read_through: tuple[ast.AST, ...]
    """The accessor attributes this proof places on the decoded record."""
    unproved: Mapping[str, str]


@dataclass(frozen=True)
class MigratedFamily:
    """The edits one record family's migration makes, and what it says it did."""

    replacements: tuple[tuple[str, SourceTextSpanReplacement], ...]
    imports: tuple[NominalSourceEdit, ...]
    removed: tuple[tuple[str, ast.AST], ...]
    sentinels: tuple[MissingKeySentinel, ...]
    report: str


class RecordFamilyOutcome(ABC):
    """A root generated record and the generated records below it, migrated together or refused."""

    classes: tuple[GeneratedRecordClass, ...]

    @property
    def label(self) -> str:
        return f"{', '.join(record.name for record in self.classes)} ({self.classes[0].where})"

    @abstractmethod
    def migrated(self, rationale: str) -> MigratedFamily:
        """The family's edits; raises `RecordRefused` with every reason it stays."""


@dataclass(frozen=True)
class RefusedFamily(RecordFamilyOutcome):
    classes: tuple[GeneratedRecordClass, ...]
    refused: RecordRefused

    def migrated(self, rationale: str) -> MigratedFamily:
        raise self.refused


@dataclass
class RecordFamilyMigration(RecordFamilyOutcome):
    """The proof and the edits for one record family onto one base."""

    snapshot: CodemodSourceSnapshot
    classes: tuple[GeneratedRecordClass, ...]
    base: RecordBaseTarget
    optional_unproved: bool
    refusals: list[Refusal] = field(default_factory=list)

    @property
    def root(self) -> GeneratedRecordClass:
        return self.classes[0]

    @cached_property
    def by_symbol(self) -> dict[str, GeneratedRecordClass]:
        return {record.symbol: record for record in self.classes}

    def lineage(self, symbol: str) -> tuple[GeneratedRecordClass, ...]:
        """The family classes from the root down to `symbol`."""

        above = {*self.snapshot.required_class_family_index.ancestor_symbols(symbol), symbol}
        return tuple(record for record in self.classes if record.symbol in above)

    def effective_fields(self, symbol: str) -> tuple[RecordField, ...]:
        declared: dict[str, RecordField] = {}
        for record in self.lineage(symbol):
            for record_field in record.shape.fields:
                declared.setdefault(record_field.name, record_field)
        return tuple(declared.values())

    def decoder_of(self, symbol: str) -> GeneratedDecoder:
        return next(
            (record.shape.decoder for record in reversed(self.lineage(symbol)) if record.shape.decoder.methods),
            AbsentDecoder(),
        )

    @cached_property
    def accessors(self) -> dict[str, tuple[GeneratedRecordClass, RequireAccessor]]:
        return {accessor.method.name: (record, accessor) for record in self.classes for accessor in record.shape.accessors}

    @cached_property
    def accessor_names(self) -> dict[str, str]:
        """Each lazily required field's accessor, by field."""

        return {accessor.field_name: name for name, (_record, accessor) in self.accessors.items()}

    def refuse(self, where: str, reason: str) -> None:
        self.refusals.append(Refusal(where, reason))

    def answering(
        self, record: GeneratedRecordClass, member: ast.FunctionDef | ast.AsyncFunctionDef | ast.AnnAssign
    ) -> FamilySuperReads:
        target = ResolvedClassTarget.from_rewrite_target(
            self.snapshot, SourceRewriteTarget.for_symbol(record.file_path, record.shape.node.name)
        )
        return FamilySuperReads(self.snapshot, target, member)

    def parents(self, file_path: str) -> AstParentIndex:
        return self.snapshot.parsed_module_for_source_path(file_path).fact(ModuleNodeIndex).parents

    # The proof ----------------------------------------------------------------------------

    @cached_property
    def decode_sites(self) -> tuple[DecodeSite, ...]:
        """Every call of a family decode classmethod, its receiver proved a family class."""

        sites: list[DecodeSite] = []
        for record in self.classes:
            for method in record.shape.decoder.methods:
                answering = self.answering(record, method)
                try:
                    uses = answering.answering_calls()
                except ValueError as error:
                    self.refuse(record.where, f"a use of `{method.name}` is unproved: {error}")
                    continue
                for use in uses:
                    decoded = answering.class_symbol(use.file_path, use.attribute.value, self.parents(use.file_path).parent_by_node)
                    site = DecodeSite(use, decoded or "")
                    self._admit(site, sites)
        return tuple(sites)

    def _admit(self, site: DecodeSite, sites: list[DecodeSite]) -> None:
        call = site.call
        one_positional = len(call.args) == 1 and not call.keywords
        if not one_positional or any(StarredArgument.within(call.args)):
            self.refuse(site.where, f"`{ast.unparse(call)}` does not pass one mapping positionally")
        elif site.decoded not in self.by_symbol:
            self.refuse(site.where, f"`{ast.unparse(call.func)}` decodes a class the proof cannot name")
        else:
            sites.append(site)

    def required_field(self, call: ast.Call, bound: str) -> str:
        """The field a bare call `bound.require_f()` of a family accessor requires; empty otherwise."""

        reference = ExpressionReference.decoded(call)
        if reference.arguments or call.keywords:
            return ""
        chain = reference.callee.attribute_chain or ()
        method = chain[-1] if chain else ""
        if chain != (bound, method) or method not in self.accessors:
            return ""
        return self.accessors[method][1].field_name

    def prove(self, site: DecodeSite, needed: frozenset[str]) -> SiteProof:
        """Which `needed` fields this decode requires before any observable effect."""

        parents = self.parents(site.file_path)
        parent = parents[site.call]
        for attribute in _attributes((parent,)):
            for read in _calls((parents.get(attribute),)):
                if read.func is attribute and attribute.attr in self.accessors:
                    field_name = self.accessors[attribute.attr][1].field_name
                    return SiteProof(
                        frozenset({field_name}) & needed,
                        (attribute,),
                        {name: f"{site.where} reads only `{field_name}` of the decoded record" for name in needed - {field_name}},
                    )
        assignment = AssignmentStatement.decoded(parent)
        bound = "" if assignment is None or assignment.value is not site.call else assignment.single_name or ""
        if bound:
            return self._prove_bound(site, cast(ast.stmt, parent), bound, parents, needed)
        return SiteProof(
            frozenset(), (), {name: f"{site.where} hands the decoded record on before reading it" for name in needed}
        )

    def _prove_bound(
        self,
        site: DecodeSite,
        statement: ast.stmt,
        bound: str,
        parents: AstParentIndex,
        needed: frozenset[str],
    ) -> SiteProof:
        scope = _enclosing_scope(statement, parents)
        names = tuple(_names(scope, bound))
        rebound = [name for name in names if not _is_read(name)]
        if len(rebound) != 1 or bound in _parameter_names(scope):
            return SiteProof(
                frozenset(), (), {name: f"{site.where} binds `{bound}`, which its scope binds again" for name in needed}
            )
        read_through = tuple(
            attribute for name in names if _is_read(name) for attribute in _attributes((parents.get(name),))
        )
        block = _enclosing_block(statement, parents)
        proved: set[str] = set()
        for following in block[next(index for index, stmt in enumerate(block) if stmt is statement) + 1 :]:
            proved.update(self._required_before_effects(following, bound))
            if self._ends_straight_line(following, bound):
                break
        unproved = {name: self._unproved_reason(site, scope, bound, name) for name in needed - proved}
        return SiteProof(frozenset(proved) & needed, read_through, unproved)

    def _required_before_effects(self, statement: ast.stmt, bound: str) -> Iterator[str]:
        """The fields `statement` requires on `bound` unconditionally, before any effect in it."""

        unconditional: set[int] = set()
        _unconditional_node_ids_for_stmt(statement, unconditional)
        nodes = tuple(ast.walk(statement))
        effects = [node for node in nodes if self._is_effect(node, bound)]
        targets = _assignment_targets(statement)
        for call in _calls(nodes):
            field_name = self.required_field(call, bound)
            placed = bool(field_name) and id(call) in unconditional
            if placed and not any(_precedes(effect, call, targets) for effect in effects):
                yield field_name

    def _ends_straight_line(self, statement: ast.stmt, bound: str) -> bool:
        """Whether a read after `statement` may follow an effect, an exit or a branch."""

        straight = _unconditional_node_ids_for_stmt(statement, set())
        observed = any(self._is_effect(node, bound) for node in ast.walk(statement))
        branches = bool(_child_statement_lists(statement)) or _stmt_can_exit_or_yield(statement)
        return observed or branches or not straight

    def _unproved_reason(self, site: DecodeSite, scope: ast.AST, bound: str, name: str) -> str:
        accessor = self.accessor_names.get(name, f"require_{name}")
        reads = sorted(
            (call.lineno for call in _calls(ast.walk(scope)) if self.required_field(call, bound) == name)
        )
        for line in reads[:1]:
            return (
                f"`{bound}.{accessor}()` at {site.file_path}:{line} runs under a condition "
                "or after a call, store or exit that follows the decode"
            )
        return f"{site.where} never calls `{bound}.{accessor}()`"

    def _is_effect(self, node: ast.AST, bound: str) -> bool:
        """A call other than the decoded record's own accessors, an await or yield, or a store
        into an attribute or subscript: what an observer could see before a later read."""

        for location in StoredLocation.within((node,)):
            return any(WriteContext.within((location.ctx,)))
        own_accessor = any(self.required_field(call, bound) for call in _calls((node,)))
        return any(ObservableStep.within((node,))) and not own_accessor

    @cached_property
    def sentinel_fields(self) -> dict[str, GeneratedRecordClass]:
        """Each sentinel-defaulted field, by its declaring class."""

        found: dict[str, GeneratedRecordClass] = {}
        for record in self.classes:
            for record_field in record.shape.fields:
                if record_field.sentinel:
                    found.setdefault(record_field.name, record)
        return found

    def lazy_fields(self, symbol: str) -> frozenset[str]:
        """The sentinel-defaulted fields of `symbol` its decoder leaves to an accessor: the
        ones a decode of it must prove; a `raw[key]` read requires its field at decode already."""

        eager = self.decoder_of(symbol).eager_fields()
        return frozenset(
            record_field.name
            for record_field in self.effective_fields(symbol)
            if record_field.sentinel and record_field.name not in eager
        )

    @cached_property
    def site_proofs(self) -> tuple[tuple[DecodeSite, SiteProof], ...]:
        return tuple((site, self.prove(site, self.lazy_fields(site.decoded))) for site in self.decode_sites)

    @cached_property
    def unproved(self) -> dict[str, tuple[str, ...]]:
        """Each lazily required field some decode does not prove, with every decode's reason."""

        reasons: dict[str, list[str]] = {}
        for _site, proof in self.site_proofs:
            for name, reason in proof.unproved.items():
                reasons.setdefault(name, []).append(reason)
        return {name: tuple(found) for name, found in reasons.items()}

    @cached_property
    def required(self) -> frozenset[str]:
        """The sentinel fields every decode requires before any effect: required at decode."""

        return frozenset(self.sentinel_fields) - frozenset(self.unproved)

    @cached_property
    def placed(self) -> dict[str, FieldMigration]:
        """Each unproved sentinel field the base (or `--optional-unproved`) gives a place."""

        return {
            name: outcome
            for name in sorted(self.unproved)
            if name in self.sentinel_fields
            for outcome in self.base.unproved(self.optional_unproved)
        }

    # The checks beyond the proof ----------------------------------------------------------

    def check(self) -> None:
        """Gather every reason the family stays as it is into `refusals`."""

        for name in sorted(set(self.unproved) - set(self.placed)):
            record = self.sentinel_fields[name]
            for reason in self.unproved[name]:
                self.refuse(record.where, f"`{record.name}.{name}` is not required at every decode: {reason}")
        for record in self.classes:
            self._check_record(record)
        self._check_field_order()
        self._check_references()
        for name, outcome in self.placed.items():
            outcome.check_reads(self, name)

    def _check_record(self, record: GeneratedRecordClass) -> None:
        mismatch = self.decoder_of(record.symbol).mismatch(self.effective_fields(record.symbol))
        if mismatch:
            self.refuse(record.where, f"`{record.name}`: {mismatch}")
        if not record.shape.is_dataclass:
            self.refuse(record.where, f"`{record.name}` is not a dataclass")
        keyword_named = [record_field.name for record_field in record.shape.fields if _KEYWORD_FIELD.match(record_field.name)]
        if keyword_named:
            self.refuse(record.where, f"`{record.name}` fields {keyword_named} end in `_`: which key they read is ambiguous")
        kept = [method for method in _functions(record.shape.node.body) if method not in record.shape.deleted_members]
        for method in kept:
            where = f"{record.file_path}:{method.lineno}"
            if _decodes_mapping(method):
                self.refuse(where, f"`{record.name}.{method.name}` decodes a mapping in a shape the proof does not know")
            elif any(_names(method, record.shape.sentinel_name)):
                self.refuse(where, f"`{record.name}.{method.name}` reads the sentinel `{record.shape.sentinel_name}` itself")
        members = {record_field.name for record_field in record.shape.fields} | {method.name for method in kept}
        shadowed = sorted(name for name in members & self.base.declared.member_names if not name.startswith("__"))
        if shadowed:
            self.refuse(record.where, f"`{record.name}` members {shadowed} would shadow `{self.base.declared.class_name}`'s")

    def _check_field_order(self) -> None:
        for record in self.classes:
            if record.shape.kw_only:
                continue
            defaulted = ""
            for record_field in self.effective_fields(record.symbol):
                keeps_default = record_field.name not in self.required if record_field.sentinel else bool(record_field.defaults)
                if keeps_default:
                    defaulted = defaulted or record_field.name
                elif defaulted:
                    self.refuse(
                        record.where,
                        f"`{record.name}` is not kw_only: required `{record_field.name}` would follow defaulted `{defaulted}`",
                    )
                    break

    def _check_references(self) -> None:
        """The family is named only as a type, a base or an `isinstance` subject."""

        for site in ClassReferenceSites(self.snapshot, frozenset(self.by_symbol)).sites:
            declared = site.is_annotation or site.is_base
            if declared or site.role.distinguishes_identity:
                continue
            self.refuse(
                site.location,
                f"`{ast.unparse(site.node)}` is used other than as a type or through its decoder; "
                "the base would decode a construction differently",
            )

    # The edits ----------------------------------------------------------------------------

    @cached_property
    def removed(self) -> tuple[tuple[str, ast.AST], ...]:
        """Every subtree the migration removes: the classmethods, the accessors and the
        sentinel defaults it replaces."""

        rewritten = self.required | frozenset(self.placed)
        roots: list[tuple[str, ast.AST]] = []
        for record in self.classes:
            roots.extend((record.file_path, member) for member in record.shape.deleted_members)
            roots.extend(
                (record.file_path, default)
                for record_field in record.shape.fields
                if record_field.sentinel and record_field.name in rewritten
                for default in record_field.defaults
            )
        return tuple(roots)

    @cached_property
    def vanishing_ids(self) -> frozenset[int]:
        return frozenset(id(node) for _file_path, root in self.removed for node in ast.walk(root))

    def accessor_calls(self) -> list[tuple[str, ast.Call, str]]:
        """Every call of a family accessor, (file, call, field), each receiver proved the family."""

        placed = {id(attribute) for _site, proof in self.site_proofs for attribute in proof.read_through}
        found: list[tuple[str, ast.Call, str]] = []
        for method_name, (record, accessor) in sorted(self.accessors.items()):
            answering = self.answering(record, accessor.method)
            try:
                references = [receiver for receiver in answering.references() if id(receiver.anchor) not in self.vanishing_ids]
                unplaced = [receiver for receiver in references if id(receiver.anchor) not in placed]
                reached = {id(receiver.anchor) for receiver, _binding in answering.reaching(unplaced)}
            except ValueError as error:
                self.refuse(record.where, f"a call of `{method_name}` is unproved: {error}")
                continue
            for receiver in references:
                if id(receiver.anchor) not in placed | reached:
                    continue
                parents = self.parents(receiver.parsed.file_path)
                calls = [call for call in _calls((parents.get(receiver.anchor),)) if call.func is receiver.anchor]
                bare = [call for call in calls if not (call.args or call.keywords)]
                if not bare:
                    self.refuse(receiver.where, f"`{ast.unparse(receiver.anchor)}` uses `{method_name}` other than by a bare call")
                found.extend((receiver.parsed.file_path, call, accessor.field_name) for call in bare)
        return found

    def migrated(self, rationale: str) -> MigratedFamily:
        self.check()
        calls = self.accessor_calls()
        if self.refusals:
            raise RecordRefused(self.refusals)
        importing = {self.root.file_path} | {
            path
            for record in self.classes
            for record_field in record.shape.fields
            for outcome in filter(None, (self.placed.get(record_field.name),))
            for path in outcome.base_name_files(record)
        }
        imports = tuple(edit for file_path in sorted(importing) for edit in self._base_import(file_path, rationale))
        replacements = [
            (self.root.file_path, _base_insertion(self.snapshot, self.root, self.base.declared.class_name)),
            *(replacement for record in self.classes for replacement in self._record_replacements(record)),
        ]
        replacements.extend(
            (site.file_path, _renamed_attribute(self.snapshot, site.file_path, site.use.attribute, self.base.declared.decode_method))
            for site in self.decode_sites
            if site.use.attribute.attr != self.base.declared.decode_method
        )
        replacements.extend(self._read_replacement(file_path, call, field_name) for file_path, call, field_name in calls)
        changes = [
            f"\n  behaviour change: {change}"
            for name, outcome in self.placed.items()
            for change in outcome.behaviour_changes(self.sentinel_fields[name], name, self.unproved[name][0])
        ]
        return MigratedFamily(
            tuple(replacements),
            imports,
            self.removed,
            tuple({record.sentinel for record in self.classes}),
            f"MIGRATED {self.label} onto `{self.base.declared.class_name}`: required at decode {sorted(self.required) or 'none'}"
            + (f"; lazy or optional {sorted(self.placed)}" if self.placed else "")
            + "".join(changes),
        )

    def _record_replacements(self, record: GeneratedRecordClass) -> Iterator[tuple[str, SourceTextSpanReplacement]]:
        source = self.snapshot.sources_by_file_path[record.file_path]
        deletion = AttachedCommentDeletionSource(source, record.shape.node, record.file_path)
        for replacement in deletion.replacements_for_statements(record.shape.deleted_members):
            yield record.file_path, replacement
        geometry = SourceTextGeometry(source)
        for record_field in record.shape.fields:
            if not record_field.sentinel:
                continue
            statement = record_field.statement
            annotation = ast.unparse(statement.annotation)
            erased = _erased(annotation)
            declarations = [
                *(f": {erased}" for _required in filter(lambda name: name in self.required, (record_field.name,))),
                *(outcome.declaration(annotation, erased) for outcome in filter(None, (self.placed.get(record_field.name),))),
            ]
            for declaration in declarations:
                yield record.file_path, SourceTextSpanReplacement.from_offsets(
                    start_offset=geometry.required_node_offsets(statement.target)[1],
                    end_offset=geometry.required_node_offsets(statement)[1],
                    replacement_source=declaration,
                )

    def _read_replacement(self, file_path: str, call: ast.Call, field_name: str) -> tuple[str, SourceTextSpanReplacement]:
        """`rec.require_x()` read as `rec.x`, or through the base's accessor when the field stays lazy."""

        attribute = next(_attributes((call.func,)))
        read = next((outcome.read(field_name) for outcome in filter(None, (self.placed.get(field_name),))), field_name)
        geometry = SourceTextGeometry(self.snapshot.sources_by_file_path[file_path])
        return file_path, SourceTextSpanReplacement.from_offsets(
            start_offset=geometry.required_node_offsets(attribute)[1] - len(attribute.attr),
            end_offset=geometry.required_node_offsets(call)[1],
            replacement_source=read,
        )

    def _base_import(self, file_path: str, rationale: str) -> tuple[NominalSourceEdit, ...]:
        declared = self.base.declared
        where = f"{file_path}:1"
        if _name_conflicts_in_module(self.snapshot, file_path, declared.file_path, declared.class_name):
            raise RecordRefused([Refusal(where, f"`{declared.class_name}` already names something else there")])
        try:
            edit = _import_edit_for_class(self.snapshot, file_path, declared.file_path, declared.class_name, rationale)
        except NeedsInput as error:
            raise RecordRefused([Refusal(where, str(error))]) from error
        return tuple(filter(None, (edit,)))


def _erased(annotation: str) -> str:
    """`T | object` read as `T`: the sentinel no longer needs room in the type."""

    union = _ERASED_UNION.fullmatch(annotation)
    return annotation if union is None else union["left"] or union["right"]


def _renamed_attribute(
    snapshot: CodemodSourceSnapshot, file_path: str, attribute: ast.Attribute, new_name: str
) -> SourceTextSpanReplacement:
    end = SourceTextGeometry(snapshot.sources_by_file_path[file_path]).required_node_offsets(attribute)[1]
    return SourceTextSpanReplacement.from_offsets(
        start_offset=end - len(attribute.attr), end_offset=end, replacement_source=new_name
    )


def _base_insertion(snapshot: CodemodSourceSnapshot, record: GeneratedRecordClass, base_name: str) -> SourceTextSpanReplacement:
    """`class R:` -> `class R(Base):`; `class R(A):` -> `class R(A, Base):`."""

    source = snapshot.sources_by_file_path[record.file_path]
    geometry = SourceTextGeometry(source)
    node = record.shape.node
    if node.bases:
        end = geometry.required_node_offsets(node.bases[-1])[1]
        return SourceTextSpanReplacement.from_offsets(start_offset=end, end_offset=end, replacement_source=f", {base_name}")
    if node.keywords:
        start = geometry.required_node_offsets(node.keywords[0])[0]
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=start, replacement_source=f"{base_name}, ")
    header = re.compile(rf"class\s+{re.escape(node.name)}\s*(\(\s*\))?").match(
        source, geometry.line_offsets[node.lineno - 1] + node.col_offset
    )
    if header is None:
        raise RecordRefused([Refusal(record.where, f"the header of `{node.name}` is not `class {node.name}:`")])
    return SourceTextSpanReplacement.from_offsets(
        start_offset=header.start(), end_offset=header.end(), replacement_source=f"class {node.name}({base_name})"
    )


def _enclosing_scope(node: ast.AST, parents: AstParentIndex) -> ast.AST:
    """The nearest function, lambda, class or module around `node`."""

    for ancestor in parents.ancestors(node):
        if any(NestedScope.within((ancestor,))) or any(StatementBlock.within((ancestor,))):
            return ancestor
    raise NeedsInput("a decode outside any module", NeededInput.PROOF)


def _parameter_names(scope: ast.AST) -> frozenset[str]:
    return frozenset(
        argument.arg
        for function in _functions((scope,))
        for argument in (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
            *filter(None, (function.args.vararg, function.args.kwarg)),
        )
    )


def _enclosing_block(statement: ast.stmt, parents: AstParentIndex) -> Sequence[ast.stmt]:
    """The statement list `statement` stands in: its module, class or function body, or a
    branch, loop, handler or case body of the statement above."""

    parent = parents[statement]
    candidates = (
        *(block.body for block in StatementBlock.within((parent,))),
        *(
            statements
            for holder in Statement.within((parent, parents.get(parent)))
            for _header, statements in _child_statement_lists(cast(ast.stmt, holder))
        ),
    )
    return next((statements for statements in candidates if any(member is statement for member in statements)), [statement])


def _assignment_targets(statement: ast.stmt) -> frozenset[int]:
    assignment = AssignmentStatement.decoded(statement)
    targets = () if assignment is None else assignment.targets
    return frozenset(id(node) for target in targets for node in ast.walk(target))


def _precedes(effect: ast.AST, call: ast.Call, targets: frozenset[int]) -> bool:
    """Whether `effect` may run before `call` in one statement: it does not enclose `call`,
    and it is written before it or in the targets assigned after it."""

    if any(node is call for node in ast.walk(effect)):
        return False
    return id(effect) in targets or _position(effect) < _position(call)


def _resolved_sentinel(snapshot: CodemodSourceSnapshot, file_path: str, name: str) -> tuple[MissingKeySentinel, ...]:
    """The module-level `name = object()` the module binds `name` to, itself or by one import."""

    def declared(path: str, declared_name: str) -> tuple[MissingKeySentinel, ...]:
        module = snapshot.module_nodes_by_file_path.get(path, ast.Module(body=[], type_ignores=[]))
        return tuple(
            MissingKeySentinel(path, declared_name, statement)
            for statement in module.body
            if _object_sentinel_name(statement) == declared_name
        )[:1]

    qualified = module_import_aliases(snapshot.parsed_module_for_source_path(file_path)).get(name, "")
    module_name, _, imported = qualified.rpartition(".")
    providers = (
        snapshot.module_import_graph.unique_source_file_for_module_name(module_name) if module_name else None,
    )
    return (
        declared(file_path, name)
        or next((declared(provider.file_path, imported) for provider in filter(None, providers)), ())
    )


@dataclass(frozen=True)
class RecordMigrationPlan:
    """Every generated record family under one path, each migrating or refused."""

    snapshot: CodemodSourceSnapshot
    scope: str
    base_spec: str
    optional_unproved: bool

    @cached_property
    def records(self) -> tuple[GeneratedRecordClass, ...]:
        found: list[GeneratedRecordClass] = []
        index = self.snapshot.required_class_family_index
        scope = Path(self.scope).resolve()
        for parsed in self.snapshot.parsed_modules:
            path = Path(parsed.file_path).resolve()
            if path != scope and scope not in path.parents:
                continue
            for shape in GeneratedRecordShape.declared_in(parsed.module):
                symbol = index.symbol_for(file_path=parsed.file_path, qualname=shape.node.name) or ""
                found.extend(
                    GeneratedRecordClass(symbol, parsed.file_path, shape, sentinel)
                    for sentinel in _resolved_sentinel(self.snapshot, parsed.file_path, shape.sentinel_name)
                    if symbol
                )
        return tuple(found)

    @cached_property
    def families(self) -> tuple[RecordFamilyOutcome, ...]:
        """Each root record with the generated records below it."""

        index = self.snapshot.required_class_family_index
        by_symbol = {record.symbol: record for record in self.records}
        outcomes: list[RecordFamilyOutcome] = []
        for root in self.records:
            if any(ancestor in by_symbol for ancestor in index.ancestor_symbols(root.symbol)):
                continue
            below = index.descendant_symbols(root.symbol)
            family = (root, *(by_symbol[symbol] for symbol in below if symbol in by_symbol))
            strays = sorted(
                index.classes_by_symbol[symbol].qualname
                for symbol in below
                if symbol not in by_symbol and symbol in index.classes_by_symbol
            )
            try:
                if strays:
                    raise RecordRefused([Refusal(root.where, f"`{root.name}` has subclasses that are not generated records: {strays}")])
                outcomes.append(RecordFamilyMigration(self.snapshot, family, self._base_for(root), self.optional_unproved))
            except RecordRefused as refused:
                outcomes.append(RefusedFamily(family, refused))
            except NeedsInput as missing:
                outcomes.append(RefusedFamily(family, RecordRefused([Refusal(root.where, str(missing))])))
        return tuple(outcomes)

    def _base_for(self, record: GeneratedRecordClass) -> RecordBaseTarget:
        if self.base_spec:
            return RecordBaseTarget.named(self.snapshot, self.base_spec)
        for base, _import in filter(None, (_MappingRecordBase.importable_into(self.snapshot, record.file_path, ""),)):
            return LazyRecordBaseTarget(base, base)
        raise RecordRefused(
            [Refusal(record.where, "the scan declares no record base this module can import; name one with --base module:Class")]
        )

    def edits(self, rationale: str) -> tuple[tuple[NominalSourceEdit, ...], tuple[str, ...]]:
        """Every edit of the families that migrate, and a line for every family."""

        migrated: list[MigratedFamily] = []
        report: list[str] = []
        for family in self.families:
            try:
                done = family.migrated(rationale)
            except ValueError as refused:
                report.append(f"REFUSED {family.label}:\n{refused}")
                continue
            migrated.append(done)
            report.append(done.report)
        if not migrated:
            raise NeedsInput(
                "\n".join(report)
                or f"no generated boundary record (sentinel-checking `require_*` accessors) under {self.scope}",
                NeededInput.SOURCE_CHANGE,
            )
        replacements: dict[str, list[SourceTextSpanReplacement]] = {}
        for done in migrated:
            for file_path, replacement in done.replacements:
                replacements.setdefault(file_path, []).append(replacement)
        removed = [root for done in migrated for root in done.removed]
        vanishing = frozenset(id(node) for _file_path, root in removed for node in ast.walk(root))
        for sentinel in sorted({sentinel for done in migrated for sentinel in done.sentinels}, key=lambda item: (item.file_path, item.name)):
            if self._still_read(sentinel, vanishing):
                report.append(f"KEPT sentinel {sentinel.file_path}:{sentinel.statement.lineno} `{sentinel.name}`: other code reads it")
                continue
            replacements.setdefault(sentinel.file_path, []).extend(self._sentinel_deletion(sentinel))
            removed.append((sentinel.file_path, sentinel.statement))
            report.append(f"DELETED sentinel {sentinel.file_path}:{sentinel.statement.lineno} `{sentinel.name}`")
        edits: list[NominalSourceEdit] = [
            SourceTextGeometry(self.snapshot.sources_by_file_path[file_path]).nominal_edit(
                file_path=file_path, replacements=_coalesce_replacements(found), rationale=rationale
            )
            for file_path, found in sorted(replacements.items())
        ]
        edits.extend(edit for done in migrated for edit in done.imports)
        edits.extend(
            prune_imports_for_removed_statements(
                self.snapshot, removed, rationale_for_name=lambda name: f"{rationale} (`{name}` is no longer read)"
            )
        )
        return tuple(edits), tuple(report)

    def _sentinel_deletion(self, sentinel: MissingKeySentinel) -> tuple[SourceTextSpanReplacement, ...]:
        """The sentinel's line with the blank lines before it, so the separator after it,
        which spaces what follows from what precedes, stays; with a comment around it or
        nothing before it, the statement deletion's own rule."""

        source = self.snapshot.sources_by_file_path[sentinel.file_path]
        module = self.snapshot.module_nodes_by_file_path[sentinel.file_path]
        geometry = SourceTextGeometry(source)
        position = next(index for index, statement in enumerate(module.body) if statement is sentinel.statement)
        start, end = geometry.required_node_offsets(sentinel.statement)
        for previous in module.body[max(position - 1, 0) : position]:
            after_previous = source.find("\n", geometry.required_node_offsets(previous)[1]) + 1
            next_line = source.find("\n", end) + 1
            blank_before = 0 < after_previous <= start and not source[after_previous:start].strip()
            if blank_before and next_line and not source[end:next_line].strip():
                return (SourceTextSpanReplacement.from_offsets(start_offset=after_previous, end_offset=next_line, replacement_source=""),)
        return AttachedCommentDeletionSource(source, module, sentinel.file_path).replacements_for_statements((sentinel.statement,))

    def _still_read(self, sentinel: MissingKeySentinel, vanishing: frozenset[int]) -> bool:
        """Whether a module reads the sentinel outside what the migration removes, by its
        own name or an import of it, or spells it as a string (`__all__`)."""

        module_name = self.snapshot.module_import_graph.module_name_for_file_path(sentinel.file_path)
        for parsed in self.snapshot.parsed_modules:
            if sentinel.name not in parsed.source:
                continue
            aliases = (
                {sentinel.name}
                if parsed.file_path == sentinel.file_path
                else {alias for alias, qualified in module_import_aliases(parsed).items() if qualified == f"{module_name}.{sentinel.name}"}
            )
            index = parsed.fact(ModuleNodeIndex)
            for alias in aliases:
                read = any(id(name) not in vanishing and _is_read(name) for name in index.names_by_id.get(alias, ()))
                if read or any(constant.value == alias for constant in index.string_constants):
                    return True
        return False


@dataclass(frozen=True, kw_only=True)
class MigrateGeneratedRecordsOperation(RepositorySourceReprovedOperation):
    """Move every generated boundary record under the target's file or directory onto the
    record base (the one the scan declares, or `base` as `module:Class`): inherit it, decode
    with its classmethod at every proved call, read `rec.x` for `rec.require_x()`, delete each
    record's sentinel defaults, classmethod and accessors, and the module sentinel once
    nothing reads it. A family whose lazily required fields are not proved required at every
    decode is refused, unless the base keeps them lazy or `optional_unproved` makes them
    optional."""

    operation_key_value: ClassVar[str] = "migrate_generated_records"
    base: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")
    optional_unproved: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=False)

    def planned(self, snapshot: CodemodSourceSnapshot) -> tuple[tuple[NominalSourceEdit, ...], tuple[str, ...]]:
        """The edits and the per-family report, proved once per snapshot."""

        rationale = self.rationale or "Migrate generated boundary records onto the record base."
        scope = self.target.file_path or ""
        if not scope:
            raise NeedsInput("migrating generated records needs the file or directory as file_path", NeededInput.SOURCE_CHANGE)
        return snapshot.derived(
            (type(self), scope, self.base, self.optional_unproved, rationale),
            lambda: RecordMigrationPlan(snapshot, scope, self.base, self.optional_unproved).edits(rationale),
        )

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        """The edits; an `nra codemod` run also prints what became of every record family."""

        edits, report = self.planned(snapshot)
        for line in report:
            CodemodProgress.phase(line)
        return edits


class GeneratedRecordMigrationRecipeSynthesizer(
    SingleEvidenceSiteFindingRecipeSynthesizer,
    GeneratedRecordMigrationConcept,
):
    """Offer `migrate_generated_records` over the record's module, onto the declared base."""

    missing_context_reason: ClassVar[str] = "migrating a generated record needs source context and its location"

    def _recipe_for_evidence_site(
        self,
        finding: RefactorFinding,
        site: SourceLocation,
        snapshot: CodemodSourceSnapshot,
    ) -> RefactorRecipe:
        operation = MigrateGeneratedRecordsOperation(target=SourceRewriteTarget(file_path=site.file_path))
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=f"Migrate the generated boundary records of {site.file_path} onto the declared record base.",
        ).with_proved_operation(operation, snapshot)


__all__ = (
    "GeneratedRecordMigrationRecipeSynthesizer",
    "GeneratedRecordShape",
    "MigrateGeneratedRecordsOperation",
    "RecordMigrationPlan",
)
