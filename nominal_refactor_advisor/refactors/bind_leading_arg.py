"""Bind a parameter every family method takes first into a copy of the receiver."""

from __future__ import annotations

import ast
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import ClassVar, Self, cast

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.call_binding import CompactFunctionSignature
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.foreign_family import (
    AssignStatement,
    DeleteStatement,
    Expression,
    ForeignFamily,
    FunctionDefinition,
    ImportFromStatement,
    NameExpression,
    StarredArgument,
)
from nominal_refactor_advisor.lexical_bindings import ScopeBindingCollector
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.product_flow import CompactFunctionBindingKind
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod,
    AnsweredUse,
    FamilySuperReads,
    TypedReceiver,
)
from nominal_refactor_advisor.refactors.zero_one_tuple import (
    _SIGNATURE_PRESERVING_DECORATORS,
)
from nominal_refactor_advisor.source_execution import SourceDefinitionResultABC

BINDER = "at"
"""The method the base gains: `h.at(root)` is a copy of `h` carrying the root."""


class _Parameters(ForeignFamily):
    """The parameter list of a function or lambda nested in a method."""

    members = (ast.arguments,)

    posonlyargs: list[ast.arg]
    args: list[ast.arg]
    kwonlyargs: list[ast.arg]
    vararg: ast.arg | None
    kwarg: ast.arg | None

    @staticmethod
    def parameter_names(parameters: _Parameters) -> frozenset[str]:
        return frozenset(
            argument.arg
            for argument in (
                *parameters.posonlyargs, *parameters.args, *parameters.kwonlyargs, parameters.vararg, parameters.kwarg
            )
            if argument is not None
        )


Method = ast.FunctionDef | ast.AsyncFunctionDef


def _names(nodes: Iterable[ast.AST]) -> Iterator[ast.Name]:
    return cast(Iterator[ast.Name], NameExpression.within(nodes))


def _methods(body: Iterable[ast.AST]) -> Iterator[Method]:
    return cast(Iterator[Method], FunctionDefinition.within(body))


@dataclass(frozen=True)
class _BinderSlot(ABC):
    """Where the base's new `at` method and its field go, and the blank line that
    separates them from what is already there."""

    offset: int
    indent: str

    @abstractmethod
    def placed(self, block: str) -> str: ...

    @staticmethod
    def of(source: str, class_node: ast.ClassDef) -> _BinderSlot:
        """After the class docstring, or above the first body statement and its decorators,
        with the body's indent."""

        geometry = SourceTextGeometry(source)
        first = class_node.body[0]
        indent = " " * first.col_offset
        if ast.get_docstring(class_node) is not None:
            _, end = geometry.required_node_offsets(first)
            line_end = source.find("\n", end)
            return _AfterDocstring((len(source) if line_end == -1 else line_end + 1), indent)
        return _AboveFirstStatement(geometry.line_offsets[Include.start_line(first) - 1], indent)


class _AfterDocstring(_BinderSlot):
    def placed(self, block: str) -> str:
        return "\n" + block


class _AboveFirstStatement(_BinderSlot):
    def placed(self, block: str) -> str:
        return block + "\n"


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    text: str


@dataclass
class _FileEdits:
    """The replacements one file receives: renames of the bound name, and the argument
    removals and `.at(...)` insertions of rewritten calls. A removed argument takes the
    renames inside it with it (its value moved into `.at(...)` already rewritten)."""

    source: str
    renames: dict[int, _Span] = field(default_factory=dict)
    spans: list[_Span] = field(default_factory=list)

    def add(self, start: int, end: int, text: str) -> None:
        self.spans.append(_Span(start, end, text))

    def rename(self, start: int, end: int, text: str) -> None:
        if end <= start:
            raise ValueError("A name rewrite needs a nonempty source range")
        rename = _Span(start, end, text)
        if self.renames.setdefault(start, rename) != rename:
            raise NeedsInput(f"two name rewrites disagree at offset {start}", NeededInput.SOURCE_CHANGE)

    def renamed(self, start: int, end: int) -> str:
        """Render this source range without rescanning every other method's renames."""

        parts: list[str] = []
        position = start
        while position < end:
            rename = self.renames.get(position)
            if rename is not None and rename.end <= end:
                parts.append(rename.text)
                position = rename.end
            else:
                parts.append(self.source[position])
                position += 1
        return "".join(parts)

    def resolved(self) -> tuple[_Span, ...]:
        removed = sorted((span for span in self.spans if span.start < span.end), key=lambda span: span.start)
        kept = list(self.spans)
        removal_index = 0
        covered_end = -1
        for rename in sorted(self.renames.values(), key=lambda span: span.start):
            while removal_index < len(removed) and removed[removal_index].start <= rename.start:
                covered_end = max(covered_end, removed[removal_index].end)
                removal_index += 1
            if rename.end > covered_end:
                kept.append(rename)
        ordered = sorted(set(kept), key=lambda span: (span.start, span.end))
        for before, after in pairwise(ordered):
            if after.start < before.end:
                raise NeedsInput(
                    f"two rewrites overlap at offset {after.start}: "
                    f"{self.source[before.start:before.end]!r} and {self.source[after.start:after.end]!r}",
                    NeededInput.SOURCE_CHANGE,
                )
        return tuple(ordered)


@dataclass(frozen=True)
class _BoundMethod:
    """One family declaration of a method whose first parameter after the receiver is
    the bound one: the parameter goes, and its reads become `self.<param>`."""

    file_path: str
    method: Method
    parameter: ast.arg
    normalized: ast.expr | None
    """The value of a first statement `param = f(param)`: only it reads the bound value,
    and every later read keeps the local it binds."""
    discards: tuple[ast.Delete, ...] = ()
    """Top-level `del param, ...` statements marking it unused: the name leaves them."""
    localized: bool = False
    """The method rebinds the name past its first statement: it starts from a local copy,
    `param = self.param`, and keeps every read as written."""

    @property
    def keeps_local(self) -> bool:
        """Whether the method's reads are of a local, not of the bound value: a call it makes
        passing the name passes that local, so the call is bound to it explicitly."""

        return self.localized or self.normalized is not None

    @property
    def where(self) -> str:
        return f"{self.file_path}:{self.method.lineno}"

    @property
    def original_receiver_name(self) -> str:
        positional = (*self.method.args.posonlyargs, *self.method.args.args)
        return positional[0].arg

    @property
    def receiver_name(self) -> str:
        return self.original_receiver_name

    def owns_receiver(self, expression: ast.expr) -> bool:
        return ast.unparse(expression) in {self.original_receiver_name, "super()"}

    def edit_receiver_uses(
        self,
        edits: _FileEdits,
        geometry: SourceTextGeometry,
        instance_nodes: frozenset[ast.Name],
    ) -> None:
        """Instance methods already retain their original receiver binding."""

    @property
    def bound_value(self) -> str:
        return f"{self.receiver_name}.{self.parameter.arg}"

    @classmethod
    def of(cls, file_path: str, method: Method, name: str) -> _BoundMethod | None:
        """The declaration if it takes `name` right after its receiver; None if it does not
        (a method taking it elsewhere keeps it, and its bound callers pass `self.name`);
        refusal if a nested scope shadows it."""

        positional = [*method.args.posonlyargs, *method.args.args]
        names = [argument.arg for argument in (*positional, *method.args.kwonlyargs)]
        if name not in names:
            return None
        if len(positional) < 2 or positional[1].arg != name:
            return None
        if any(
            ExpressionReference.decoded(decorator).attribute_chain in {("staticmethod",), ("classmethod",)}
            for decorator in method.decorator_list
        ):
            return None
        return cls.from_parameter(file_path, method, positional[1])

    @classmethod
    def from_parameter(cls, file_path: str, method: Method, parameter: ast.arg) -> Self:
        """Retain body bindings independently of the descriptor's parameter position."""

        name = parameter.arg
        where = f"{file_path}:{method.lineno} `{method.name}`"
        positional = (*method.args.posonlyargs, *method.args.args)
        position = positional.index(parameter)
        if position >= len(positional) - len(method.args.defaults):
            raise NeedsInput(f"{where} gives `{name}` a default", NeededInput.SOURCE_CHANGE)
        body = method.body[1:] if ast.get_docstring(method) is not None else method.body
        first = AssignStatement.decoded(body[0]) if body else None
        normalizing = first if first is not None and first.single_name == name else None
        discards = tuple(
            cast(ast.Delete, statement)
            for statement in DeleteStatement.within(body)
            if any(ExpressionReference.decoded(target).attribute_chain == (name,) for target in statement.targets)
        )
        discarded = {target for statement in discards for target in statement.targets}
        scope = ScopeBindingCollector()
        for statement in method.body:
            scope.visit(statement)
        stores = [node for node in scope.binding_nodes.get(name, ()) if node not in discarded]
        localized = any(normalizing is None or node is not normalizing.targets[0] for node in stores)
        for parameters in _Parameters.within(node for statement in method.body for node in ast.walk(statement)):
            if name in _Parameters.parameter_names(parameters):
                raise NeedsInput(f"{where} has a nested scope taking its own `{name}`", NeededInput.SOURCE_CHANGE)
        if localized:
            return cls(file_path, method, parameter, None, discards, localized=True)
        return cls(file_path, method, parameter, None if normalizing is None else normalizing.value, discards)

    def edit(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        """Edit the signature and its body using the same retained parameter binding."""

        self.edit_signature(edits, geometry)
        self.edit_body(edits, geometry)

    def edit_signature(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        positional = [*self.method.args.posonlyargs, *self.method.args.args]
        position = positional.index(self.parameter)
        start, end = geometry.required_node_offsets(self.parameter)
        following = positional[position + 1] if position + 1 < len(positional) else None
        rest = (
            (following,)
            if following is not None
            else tuple(
                node
                for node in (self.method.args.vararg, *self.method.args.kwonlyargs, self.method.args.kwarg)
                if node is not None
            )
        )
        if rest:
            next_start, _ = geometry.required_node_offsets(rest[0])
            star = edits.source.rfind("*", end, next_start)
            end = star if star != -1 else next_start
        elif position:
            start = geometry.required_node_offsets(positional[position - 1])[1]
        edits.add(start, end, "")

    def edit_body(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        for statement in self.discards:
            kept = [
                ast.get_source_segment(edits.source, target) or ast.unparse(target)
                for target in statement.targets
                if ExpressionReference.decoded(target).attribute_chain != (self.parameter.arg,)
            ]
            statement_start, statement_end = geometry.required_node_offsets(statement)
            if kept:
                edits.add(statement_start, statement_end, "del " + ", ".join(kept))
            else:
                line_start = edits.source.rfind("\n", 0, statement_start) + 1
                line_end = edits.source.find("\n", statement_end)
                edits.add(line_start, len(edits.source) if line_end == -1 else line_end + 1, "")
        if self.localized:
            body = [statement for statement in self.method.body if statement not in self.discards]
            first = body[1] if ast.get_docstring(self.method) is not None and len(body) > 1 else body[0]
            first_start, _ = geometry.required_node_offsets(first)
            line_start = edits.source.rfind("\n", 0, first_start) + 1
            indent = " " * first.col_offset
            edits.add(line_start, line_start, f"{indent}{self.parameter.arg} = {self.bound_value}\n")
            return
        reads = ast.walk(self.method) if self.normalized is None else ast.walk(self.normalized)
        for node in _names(reads):
            if node.id == self.parameter.arg:
                node_start, node_end = geometry.required_node_offsets(node)
                edits.rename(node_start, node_end, self.bound_value)


class _ConstructorBoundMethod(_BoundMethod, metaclass=AutoRegisterMeta):
    """A namespace method gaining an instance bound by the new constructor."""

    __registry__: ClassVar[dict[NativeDeclaration, type[_ConstructorBoundMethod]]] = {}
    __registry_key__ = "native_constructor"
    __skip_if_no_key__ = True
    native_constructor: ClassVar[NativeDeclaration]
    binding_kind: ClassVar[CompactFunctionBindingKind]

    @classmethod
    def of_native(
        cls,
        file_path: str,
        method: Method,
        name: str,
        descriptor: SourceDefinitionResultABC,
    ) -> _ConstructorBoundMethod | None:
        """Select a body editor from the original raw-function descriptor proof.

        This does not admit callers, remove decorators or prove a constructor.
        """
        application = descriptor.native_method_descriptor()
        if application.creation.node is not method:
            raise NeedsInput("Descriptor belongs to another original method", NeededInput.SOURCE_CHANGE)
        constructor = application.native_descriptor_constructor()
        variant = cls.__registry__.get(constructor)
        if variant is None:
            raise NeedsInput("Native descriptor method binding remains unproved", NeededInput.SOURCE_CHANGE)
        positional = (*method.args.posonlyargs, *method.args.args)
        parameter_index = variant.binding_kind.implicit_parameter_count
        if len(positional) <= parameter_index:
            return None
        parameter = positional[parameter_index]
        if parameter.arg != name:
            return None
        return variant.from_parameter(file_path, method, parameter)

    def edit_signature(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        self.require_free_receiver()
        self._edit_bound_signature(edits, geometry)

    def _edit_bound_signature(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        super().edit_signature(edits, geometry)

    def edit_constructor(
        self,
        edits: _FileEdits,
        geometry: SourceTextGeometry,
        class_node: ast.ClassDef,
    ) -> None:
        """Render the new initializer from this original parameter declaration.

        This source edit does not admit allocation, lifetime, other declarations'
        annotation contracts, or callers. Those belong to namespace admission.
        """
        if self.method not in class_node.body:
            raise NeedsInput("Constructor parameter belongs to another class", NeededInput.SOURCE_CHANGE)
        self.require_free_receiver()
        start, end = geometry.required_node_offsets(self.parameter)
        parameter = edits.source[start:end]
        slot = _BinderSlot.of(edits.source, class_node)
        block = (
            f"{slot.indent}def __init__({self.receiver_name}, {parameter}):\n"
            f"{slot.indent}    {self.bound_value} = {self.parameter.arg}\n\n"
        )
        edits.add(slot.offset, slot.offset, slot.placed(block))

    def edit_native(
        self,
        edits: _FileEdits,
        geometry: SourceTextGeometry,
        descriptor: SourceDefinitionResultABC,
        instance_nodes: frozenset[ast.Name],
    ) -> None:
        """Remove the proved wrapper and edit its original function, not a name match."""
        application = descriptor.native_method_descriptor()
        if (
            application.creation.node is not self.method
            or application.native_descriptor_constructor() != self.native_constructor
        ):
            raise NeedsInput("Descriptor differs from the selected method binding", NeededInput.SOURCE_CHANGE)
        decorator = application.creation.decorator_nodes[-1 - application.index]
        start, end = geometry.required_node_offsets(decorator)
        line_start = edits.source.rfind("\n", 0, start) + 1
        line_end = edits.source.find("\n", end)
        edits.add(line_start, len(edits.source) if line_end == -1 else line_end + 1, "")
        self.edit(edits, geometry)
        self.edit_receiver_uses(edits, geometry, instance_nodes)

    @property
    def receiver_name(self) -> str:
        return "self"

    def require_free_receiver(self) -> None:
        for parameters in _Parameters.within(ast.walk(self.method)):
            if self.receiver_name in _Parameters.parameter_names(parameters):
                raise NeedsInput(f"{self.where} already declares `{self.receiver_name}`", NeededInput.SOURCE_CHANGE)
        if any(node.id == self.receiver_name for node in _names(ast.walk(self.method))):
            raise NeedsInput(f"{self.where} already uses `{self.receiver_name}`", NeededInput.SOURCE_CHANGE)


class _StaticBoundMethod(_ConstructorBoundMethod):
    native_constructor = NativeDeclaration(staticmethod)
    binding_kind = CompactFunctionBindingKind.STATIC_METHOD

    def owns_receiver(self, expression: ast.expr) -> bool:
        return False

    def _edit_bound_signature(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        start, end = geometry.required_node_offsets(self.parameter)
        edits.add(start, end, self.receiver_name)


class _ClassBoundMethod(_ConstructorBoundMethod):
    native_constructor = NativeDeclaration(classmethod)
    binding_kind = CompactFunctionBindingKind.CLASS_METHOD

    def _edit_bound_signature(self, edits: _FileEdits, geometry: SourceTextGeometry) -> None:
        super()._edit_bound_signature(edits, geometry)
        receiver = (*self.method.args.posonlyargs, *self.method.args.args)[0]
        start, end = geometry.required_node_offsets(receiver)
        edits.add(start, end, self.receiver_name)

    def edit_receiver_uses(
        self,
        edits: _FileEdits,
        geometry: SourceTextGeometry,
        instance_nodes: frozenset[ast.Name],
    ) -> None:
        scope = ScopeBindingCollector()
        for statement in self.method.body:
            scope.visit(statement)
        if scope.binding_nodes.get(self.original_receiver_name):
            raise NeedsInput(f"{self.where} rebinds its class receiver", NeededInput.SOURCE_CHANGE)
        for parameters in _Parameters.within(node for statement in self.method.body for node in ast.walk(statement)):
            if self.original_receiver_name in _Parameters.parameter_names(parameters):
                raise NeedsInput(f"{self.where} shadows its class receiver in a nested scope", NeededInput.SOURCE_CHANGE)
        for node in _names(node for statement in self.method.body for node in ast.walk(statement)):
            if node.id != self.original_receiver_name:
                continue
            replacement = self.receiver_name if node in instance_nodes else f"type({self.receiver_name})"
            start, end = geometry.required_node_offsets(node)
            edits.rename(start, end, replacement)


@dataclass(frozen=True)
class _AboveTheBase:
    """What a family method may override above the family base: a scanned ancestor that
    declares it (its receivers keep passing the parameter), or a base outside the
    scanned roots that the proof cannot read."""

    snapshot: CodemodSourceSnapshot
    member: _Member
    method: ast.FunctionDef | ast.AsyncFunctionDef
    parameter: str

    SOURCE_LAYOUTS: ClassVar[tuple[str, ...]] = (
        "external/*/src/{package}",
        "*/src/{package}",
        "src/{package}",
        "{package}",
    )

    def require_none(self) -> None:
        index = self.snapshot.required_class_family_index
        symbol = self.member.target.required_symbol(self.snapshot)
        where = f"{self.member.file_path}:{self.method.lineno} `{self.method.name}`"
        declared = index.declaring_ancestors(symbol, self.method.name)
        if declared:
            raise NeedsInput(
                f"{where} overrides {declared!r}, above the family base; its receivers there keep "
                f"passing `{self.parameter}`",
                NeededInput.SOURCE_CHANGE,
            )
        unread = self.snapshot.compact_class_index.unscanned_bases_that_may_declare(
            symbol, self.method.name
        )
        if unread:
            bases = ", ".join(f"`{spelled}` (a base of `{owner}`)" for owner, spelled in unread)
            raise NeedsInput(
                f"{where}: {bases} lies outside the scanned roots, so whether it declares "
                f"`{self.method.name}` is unread{self._root_hint(unread)}",
                NeededInput.SOURCE_CHANGE,
            )

    def _root_hint(self, unread: tuple[tuple[str, str], ...]) -> str:
        """`; add --root DIR` for each unread base whose package has a source checkout
        in this repository; never an installed copy or the standard library."""

        roots = tuple(dict.fromkeys(root for owner, spelled in unread for root in self._import_root(owner, spelled)))
        return "".join(f"; add `--root {root}` to read it" for root in roots)

    def _import_root(self, owner: str, spelled: str) -> tuple[str, ...]:
        classes = self.snapshot.required_class_family_index.classes_by_symbol
        parsed = self.snapshot.parsed_module_for_source_path(classes[owner].file_path)
        head = spelled.split("[", 1)[0].split(".", 1)[0]
        modules = [
            statement.module
            for statement in ImportFromStatement.within(parsed.module.body)
            if statement.module and statement.level == 0
            for alias in statement.names
            if (alias.asname or alias.name) == head
        ] or [spelled.split("[", 1)[0].rpartition(".")[0]]
        top = modules[0].split(".", 1)[0]
        if not top or top in sys.stdlib_module_names:
            return ()
        checkout = Path.cwd()
        return tuple(
            str(package.parent.relative_to(checkout))
            for pattern in self.SOURCE_LAYOUTS
            for package in sorted(checkout.glob(pattern.format(package=top)))
            if (package / "__init__.py").is_file()
        )[:1]


@dataclass(frozen=True)
class _BindingShapeReads(FamilySuperReads):
    """Only skip a homonym when every old and new declaration rejects its call.

    Unknown decorators or unpacking keep the receiver proof: neither supplies an
    exact signature. Check both bound and unbound lookup forms conservatively.
    """

    signatures: tuple[CompactFunctionSignature, ...] = ()

    def references(self) -> list[TypedReceiver]:
        return [
            receiver for receiver in super().references()
            if receiver.may_bind_signatures(self.signatures)
        ]


@dataclass(frozen=True, kw_only=True)
class BindLeadingArgOperation(RepositorySourceReprovedOperation):
    """A family whose methods take one value right after their receiver (`dataset_root`)
    re-derives each fact from a value every caller threads in. Bind it into the receiver:
    the base gains `param: T` and `at(param)`, a copy carrying it; every family method
    taking it drops the parameter and reads `self.param`; every call `h.m(v, ...)` on a
    family receiver becomes `h.at(v).m(...)`, and a family method calling one on `self`
    with its own parameter calls it plainly.

    A method taking it anywhere else, or a static or class method (no instance to bind
    into), keeps it. A first statement `param = f(param)` keeps
    its local: only `f(param)` reads `self.param`; a method rebinding it anywhere else
    starts from `param = self.param`; a `del param` marking it unused loses the name.
    Refuses: a bound parameter given a default or shadowed by a nested scope; a call passing it
    by `*`/`**`; a method overriding one above the base; a base that is a dataclass."""

    parameter: str

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        class_name = self.target.qualname
        if class_name is None:
            raise NeedsInput("bind_leading_arg needs the family base's class", NeededInput.OPERATION)
        source_path = self.required_source_path(snapshot, self.operation_key())
        base = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name))
        if any(ast.unparse(decorator).rpartition(".")[2].startswith("dataclass") for decorator in base.node.decorator_list):
            raise NeedsInput(
                f"{source_path}:{base.node.lineno} `{class_name}` is a dataclass; `{self.parameter}` would become a field",
                NeededInput.SOURCE_CHANGE,
            )
        members = self._members(snapshot, base)
        bound = {
            method: declaration
            for member in members
            for method in _methods(member.node.body)
            if (declaration := _BoundMethod.of(member.file_path, method, self.parameter)) is not None
        }
        if not bound:
            raise NeedsInput(
                f"no method of `{class_name}` or its descendants takes `{self.parameter}` after its receiver",
                NeededInput.SOURCE_CHANGE,
            )
        files: dict[str, _FileEdits] = {}

        def edits_for(file_path: str) -> _FileEdits:
            return files.setdefault(file_path, _FileEdits(snapshot.sources_by_file_path[file_path]))

        for declaration in bound.values():
            declaration.edit(
                edits_for(declaration.file_path), SourceTextGeometry(snapshot.sources_by_file_path[declaration.file_path])
            )
        topmost = tuple(self._topmost(snapshot, members, bound))
        uses: list[AnsweredUse] = []
        NeedsInput.every(
            *(lambda above=above: above.require_none() for above, _ in topmost),
            *(lambda answered=answered: uses.extend(answered.answering_calls()) for _, answered in topmost),
        )
        NeedsInput.every(
            *(
                lambda use=use: self._rewrite_call(
                    snapshot, use.file_path, use.node, use.attribute, bound, edits_for(use.file_path)
                )
                for use in uses
            )
        )
        annotation = cast(
            ast.expr | None,
            next(
                Expression.within(
                    declaration.parameter.annotation
                    for declaration in bound.values()
                    if declaration.file_path == source_path
                ),
                None,
            ),
        )
        base_edits = edits_for(source_path)
        base_source = snapshot.sources_by_file_path[source_path]
        type_text = "object" if annotation is None else ast.get_source_segment(base_source, annotation) or ast.unparse(annotation)
        slot = _BinderSlot.of(base_source, base.node)
        base_edits.add(slot.offset, slot.offset, slot.placed(self._binder(slot.indent, type_text, class_name)))
        rationale = self.rationale or f"Bind `{self.parameter}` into `{class_name}` instead of threading it through every call."
        edits: list[NominalSourceEdit] = [
            SourceTextGeometry(file_edits.source).nominal_edit(
                file_path=file_path,
                replacements=tuple(
                    SourceTextSpanReplacement.from_offsets(start_offset=span.start, end_offset=span.end, replacement_source=span.text)
                    for span in file_edits.resolved()
                ),
                rationale=rationale,
            )
            for file_path, file_edits in files.items()
        ]
        edits.extend(
            self.required_import_mutations(
                source_path, import_source="import copy", default_rationale="`at` copies the receiver."
            )
        )
        edits.extend(
            self.required_import_mutations(
                source_path, import_source="from typing import Self", default_rationale="`at` returns the receiver's type."
            )
        )
        return tuple(edits)

    def _members(self, snapshot: CodemodSourceSnapshot, base: ResolvedClassTarget) -> tuple[_Member, ...]:
        classes = snapshot.required_class_family_index.classes_by_symbol
        symbol = base.required_symbol(snapshot)
        descendants = sorted(snapshot.required_class_family_index.descendant_symbols(symbol))
        return (_Member(base, base.node, classes[symbol].file_path),) + tuple(
            _Member(target, target.node, classes[descendant].file_path)
            for descendant in descendants
            for target in (
                ResolvedClassTarget.from_rewrite_target(
                    snapshot, SourceRewriteTarget.for_symbol(classes[descendant].file_path, classes[descendant].qualname)
                ),
            )
        )

    def _topmost(
        self,
        snapshot: CodemodSourceSnapshot,
        members: tuple[_Member, ...],
        bound: Mapping[Method, _BoundMethod],
    ) -> Iterator[tuple[_AboveTheBase, AnsweredMethod]]:
        """For each bound name, the declarations no family ancestor also declares: their
        families' calls are every call that reaches the name. Each comes with what it may
        override above the base, for the caller to check beside every other declaration."""

        names = {method.name for method in bound}
        signatures: dict[str, list[CompactFunctionSignature]] = {name: [] for name in names}
        uncertain: set[str] = set()
        for member in members:
            for method in _methods(member.node.body):
                if method.name not in names:
                    continue
                if any(
                    ExpressionReference.decoded(decorator).terminal_name not in _SIGNATURE_PRESERVING_DECORATORS
                    for decorator in method.decorator_list
                ):
                    uncertain.add(method.name)
                before = CompactFunctionSignature.from_arguments(method.args)
                signatures[method.name].append(before)
                if method in bound:
                    signatures[method.name].append(
                        CompactFunctionSignature(tuple(
                            parameter for parameter in before.parameters if parameter.name != self.parameter
                        ))
                    )
        for member in members:
            ancestors = set(snapshot.required_class_family_index.ancestor_symbols(member.target.required_symbol(snapshot)))
            for method in _methods(member.node.body):
                if method.name not in names:
                    continue
                if any(
                    method.name in other.node_names
                    for other in members
                    if other.target.required_symbol(snapshot) in ancestors
                ):
                    continue
                yield (
                    _AboveTheBase(snapshot, member, method, self.parameter),
                    _BindingShapeReads(
                        snapshot, member.target, method,
                        () if method.name in uncertain else tuple(signatures[method.name]),
                    ),
                )

    def _rewrite_call(
        self,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        call_node: ast.expr,
        attribute: ast.Attribute,
        bound_methods: Mapping[Method, _BoundMethod],
        edits: _FileEdits,
    ) -> None:
        where = f"{file_path}:{call_node.lineno}"
        call = ExpressionReference.decoded(call_node)
        if next(StarredArgument.within(call.arguments), None) is not None or call.keywords.splats:
            raise NeedsInput(f"{where} passes `{self.parameter}` to `{attribute.attr}` by unpacking", NeededInput.SOURCE_CHANGE)
        geometry = SourceTextGeometry(edits.source)
        keyword = next((entry.node for entry in call.keywords.named if entry.name == self.parameter), None)
        passed: tuple[ast.AST, ast.expr] | None = (
            (call.arguments[0], call.arguments[0])
            if call.arguments
            else None if keyword is None else (keyword, keyword.value)
        )
        if passed is None:
            raise NeedsInput(f"{where} calls `{attribute.attr}` without `{self.parameter}`", NeededInput.SOURCE_CHANGE)
        removed, argument = passed
        start, end = geometry.required_node_offsets(removed)
        siblings = [*call.arguments, *(entry.node for entry in call.keywords.entries)]
        later = [node for node in siblings if geometry.required_node_offsets(node)[0] > start]
        if later:
            end = geometry.required_node_offsets(later[0])[0]
        else:
            earlier = [node for node in siblings if geometry.required_node_offsets(node)[1] < start]
            if earlier:
                start = geometry.required_node_offsets(earlier[-1])[1]
            closing = edits.source.find(")", end)
            if edits.source[end:closing].strip(", \n\t") == "":
                end = closing
        edits.add(start, end, "")
        if self._passes_own_parameter(snapshot, file_path, call_node, attribute, argument, bound_methods):
            return
        argument_start, argument_end = geometry.required_node_offsets(argument)
        argument_text = edits.renamed(argument_start, argument_end)
        receiver_end = geometry.required_node_offsets(attribute.value)[1]
        edits.add(receiver_end, receiver_end, f".{BINDER}({argument_text})")

    def _enclosing_bound(
        self,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        node: ast.AST,
        bound_methods: Mapping[Method, _BoundMethod],
    ) -> Method | None:
        parents: Mapping[ast.AST, ast.AST] = snapshot.parsed_module_for_source_path(file_path).fact(ModuleNodeIndex).parents
        current: ast.AST | None = parents.get(node)
        while current is not None:
            enclosing = next(_methods((current,)), None)
            if enclosing is not None:
                return enclosing if enclosing in bound_methods else None
            current = parents.get(current)
        return None

    def _passes_own_parameter(
        self,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        call: ast.expr,
        attribute: ast.Attribute,
        argument: ast.expr,
        bound_methods: Mapping[Method, _BoundMethod],
    ) -> bool:
        """A bound method calling another on `self` (or `super()`) with its own parameter:
        both are bound to the same value, so the call just drops it."""

        passed = next(_names((argument,)), None)
        enclosing = self._enclosing_bound(snapshot, file_path, call, bound_methods)
        return (
            enclosing is not None
            and bound_methods[enclosing].owns_receiver(attribute.value)
            and passed is not None
            and passed.id == self.parameter
            and not bound_methods[enclosing].keeps_local
        )

    def _binder(self, indent: str, type_text: str, class_name: str) -> str:
        name = self.parameter
        body = indent + "    "
        return (
            f"{indent}{name}: {type_text}\n\n"
            f"{indent}def {BINDER}(self, {name}: {type_text}) -> Self:\n"
            f'{body}"""A copy of this {class_name} bound to one `{name}`."""\n\n'
            f"{body}bound = copy.copy(self)\n"
            f"{body}bound.{name} = {name}\n"
            f"{body}return bound\n"
        )


@dataclass(frozen=True)
class _Member:
    target: ResolvedClassTarget
    node: ast.ClassDef
    file_path: str

    @property
    def node_names(self) -> frozenset[str]:
        return frozenset(method.name for method in _methods(self.node.body))
