"""Delete a member of a class family: its declaration in every family class that declares
it, the comment block and attribute docstring attached to each, and, for a dataclass field,
the keyword every proved construction passes for it.

The family is the rename's (`RenamedMember`): it starts at the topmost class that declares
the member, the named class or the one ancestor above it that declares it first (an
annotation alone declares it), and holds every class below that one.

A deletion leaves nothing that reads the member, so it refuses, listing every site, while
any read remains: an attribute reference whose receiver may be the family, a `getattr`,
`hasattr` or `setattr` naming it on such a receiver, a string spelling it in a class body
of the lineage or as a namespace key, a read of it in a class scope that declares it, a
lookup by a name that is not a constant reaching the family, and, for a dataclass field, a
construction whose positional arguments reach the field and would shift.
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import cast, Self

from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.ast_tools import ParsedModule, is_docstring_statement
from nominal_refactor_advisor.codemod_statement_source import AttachedCommentDeletionSource
from nominal_refactor_advisor.foreign_family import (
    AssignmentStatement,
    AttributeAccess,
    FunctionDefinition,
    NameExpression,
    StarredArgument,
)
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import TypedReceiver, name_arguments
from nominal_refactor_advisor.refactors.member_rename import (
    FamilyMember,
    FieldPassingCall,
    class_scope_nodes,
    declares,
    namespace_object,
)


@dataclass(frozen=True, order=True)
class RemainingRead:
    """One site that still reads the member, and how."""

    file_path: str
    line: int
    what: str
    proven: bool = True

    def __str__(self) -> str:
        return f"{self.file_path}:{self.line} {self.what}"


@dataclass(frozen=True)
class DeletedMember(FamilyMember):
    """A member of a class family, deleted from every family class that declares it."""


    @staticmethod
    def _writes_self_member(
        assignment: AssignmentStatement,
        self_name: str,
        member_name: str,
    ) -> bool:
        if len(assignment.targets) != 1:
            return False
        target = assignment.targets[0]
        for attr in AttributeAccess.within((target,)):
            if attr.attr != member_name:
                return False
            return any(name.id == self_name for name in NameExpression.within((attr.value,)))
        return False

    @classmethod
    def _init_instance_writes(
        cls,
        body: ast.ClassDef,
        member_name: str,
    ) -> tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, tuple[ast.Assign | ast.AnnAssign, ...]], ...]:
        """Return ``(__init__ FunctionDef, (self.<member> write stmts...))`` pairs declared directly on ``body``."""
        found: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, tuple[ast.Assign | ast.AnnAssign, ...]]] = []
        for stmt in FunctionDefinition.within(body.body):
            if stmt.name != "__init__":
                continue
            if not stmt.args.args:
                continue
            self_name = stmt.args.args[0].arg
            writes = tuple(
                cast(ast.Assign | ast.AnnAssign, assignment.node)
                for assignment in AssignmentStatement.within(stmt.body)
                if cls._writes_self_member(assignment, self_name, member_name)
            )
            if writes:
                found.append((cast(ast.FunctionDef | ast.AsyncFunctionDef, stmt), writes))
        return tuple(found)

    @classmethod
    def _class_declares_member(cls, body: ast.ClassDef, member_name: str) -> bool:
        return any(declares(statement, member_name) for statement in body.body) or bool(
            cls._init_instance_writes(body, member_name)
        )

    @classmethod
    def from_target(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, member_name: str) -> Self:
        """The member as the topmost class above (or at) the target that declares it declares it."""

        cls.note_receiver_typing()
        named = ResolvedClassTarget.from_rewrite_target(snapshot, target)
        if member_name.startswith("__"):
            raise NeedsInput(
                f"deleting needs a name the runtime does not read by spelling; {member_name!r} is a "
                "dunder or a private name Python mangles per class",
                NeededInput.PROOF,
            )
        source_class = cls.topmost_declaring(snapshot, named, member_name)
        declaration = next((statement for statement in source_class.node.body if declares(statement, member_name)), None)
        if declaration is None:
            init_writes = cls._init_instance_writes(source_class.node, member_name)
            if init_writes:
                declaration = init_writes[0][1][0]
        if declaration is None:
            raise NeedsInput(
                f"deleting needs {member_name!r} declared in the body of {named.qualname!r} or a class "
                "above it, as a method, property, field, class attribute, or `__init__` instance attribute",
                NeededInput.SOURCE_CHANGE,
            )
        return cls(snapshot, source_class, declaration, member_name)

    def require_deletable(self) -> None:
        """Every proof the deletion needs: dispatch stays in the family, every construction is
        seen, and nothing reads the member once it is gone."""

        CodemodProgress.phase(f"proving every lookup of {self.member_name!r} stays inside its family")
        self.require_dispatch_inside_family()
        self.require_field_constructions()
        CodemodProgress.phase(f"proving nothing reads {self.member_name!r} once it is gone")
        NeedsInput.every(self.require_no_remaining_reads, self.require_no_lookup_by_name)

    @staticmethod
    def topmost_declaring(
        snapshot: CodemodSourceSnapshot, named: ResolvedClassTarget, member_name: str,
    ) -> ResolvedClassTarget:
        """The class the family starts at: the one ancestor of `named` that declares the member
        with no declaring class above it, or `named` when no ancestor declares it."""

        index = snapshot.compact_class_index
        classes = index.classes_by_symbol
        declaring = {
            symbol: ancestor
            for symbol in index.ancestor_symbols(named.required_symbol(snapshot))
            if symbol in classes
            for ancestor in (
                ResolvedClassTarget.from_rewrite_target(
                    snapshot, SourceRewriteTarget.for_symbol(classes[symbol].file_path, classes[symbol].qualname),
                ),
            )
            if DeletedMember._class_declares_member(ancestor.node, member_name)
        }
        topmost = sorted(
            symbol for symbol in declaring if declaring.keys().isdisjoint(index.ancestor_symbols(symbol))
        )
        if len(topmost) > 1:
            raise NeedsInput(
                f"deleting `{named.qualname}.{member_name}` needs one class to start from: "
                f"{', '.join(topmost)} each declare it above {named.qualname!r} and none inherits another",
                NeededInput.SOURCE_CHANGE,
            )
        return declaring[topmost[0]] if topmost else named

    @property
    def where(self) -> str:
        return f"deleting `{self.symbol}.{self.member_name}`"

    @cached_property
    def declaring_bodies(self) -> tuple[tuple[str, ast.ClassDef], ...]:
        base = super().declaring_bodies
        seen = {id(body) for _fp, body in base}
        extra = tuple(
            (file_path, body)
            for file_path, body in self.family_bodies
            if id(body) not in seen and self._init_instance_writes(body, self.member_name)
        )
        return (*base, *extra)

    @cached_property
    def deleted_statements(self) -> dict[ast.ClassDef, tuple[ast.stmt, ...]]:
        """Each declaring body's statements that go: each declaration of the member, and the
        attribute docstring right after a field or class attribute."""

        found: dict[ast.ClassDef, tuple[ast.stmt, ...]] = {}
        for _file_path, body in self.declaring_bodies:
            declarations = [statement for statement in body.body if declares(statement, self.member_name)]
            documented = [statement for statement in declarations if not any(FunctionDefinition.within((statement,)))]
            docstrings = [
                following for statement, following in zip(body.body, body.body[1:])
                if statement in documented and is_docstring_statement(following)
            ]
            found[body] = (*declarations, *docstrings)
        return found

    @cached_property
    def dropped_keywords(self) -> tuple[tuple[ast.keyword, ...], ...]:
        """For each proved call of a family class, the `member=` keywords it loses."""

        return tuple(tuple(self.passed(passing.call, passing.where)) for passing in self.field_calls)

    @cached_property
    def deleted_init_statements(self) -> dict[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef], tuple[ast.stmt, ...]]:
        """Each declaring class's `__init__` instance-field writes to `self.<member_name>`."""

        found: dict[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef], tuple[ast.stmt, ...]] = {}
        for file_path, body in self.declaring_bodies:
            for init_fn, writes in self._init_instance_writes(body, self.member_name):
                found[(file_path, init_fn)] = writes
        return found

    @cached_property
    def vanishing(self) -> frozenset[object]:
        """Every node the deletion removes: no read inside one outlives it."""

        roots: list[ast.AST] = [
            *(statement for statements in self.deleted_statements.values() for statement in statements),
            *(statement for statements in self.deleted_init_statements.values() for statement in statements),
            *(keyword for keywords in self.dropped_keywords for keyword in keywords),
        ]
        return frozenset(node for root in roots for node in ast.walk(root))

    def require_no_remaining_reads(self) -> None:
        by_site: dict[tuple[str, int], RemainingRead] = {}
        for read in self.remaining_reads():
            key = (read.file_path, read.line)
            existing = by_site.get(key)
            if existing is None or (read.proven and not existing.proven):
                by_site[key] = read
        remaining = sorted(by_site.values())
        if not remaining:
            return
        proven = [site for site in remaining if site.proven]
        unresolved = [site for site in remaining if not site.proven]
        if proven and unresolved:
            lines = [
                f"{self.where} needs every read of it gone first; {len(remaining)} remain "
                f"({len(proven)} proven on the family, {len(unresolved)} unresolved same-name receiver(s)):",
                f"  proven family reads ({len(proven)}):",
                *(f"    {site}" for site in proven),
                f"  unresolved same-name receivers ({len(unresolved)}):",
                *(f"    {site}" for site in unresolved),
            ]
        elif proven:
            lines = [
                f"{self.where} needs every read of it gone first; {len(proven)} proven family read(s) remain:",
                *(f"  {site}" for site in proven),
            ]
        else:
            lines = [
                f"{self.where} needs every read of it gone first; 0 proven family reads remain, "
                f"{len(unresolved)} unresolved same-name receiver(s) remain:",
                *(f"  {site}" for site in unresolved),
            ]
        raise NeedsInput("\n".join(lines), NeededInput.SOURCE_CHANGE)

    def remaining_reads(self) -> Iterator[RemainingRead]:
        """Every site that still reads the member once its declarations are gone."""

        yield from self.attribute_reads()
        yield from self.string_reads()
        yield from self.embedded_code_reads()
        yield from self.class_scope_reads()
        yield from self.positional_shifts()

    def require_no_lookup_by_name(self) -> None:
        """No attribute lookup by a name that is not a constant runs on the family: any string
        could spell the member there."""

        lookups = self.lookups_reaching_family()
        if lookups:
            raise NeedsInput(
                f"{self.where} needs each lookup shown not to look the member up by name: {'; '.join(lookups)}",
                NeededInput.PROOF,
            )

    def attribute_reads(self) -> Iterator[RemainingRead]:
        """References `x.member`, lookups naming it (`getattr(x, "member")`) and namespace keys
        spelling it (`x.__dict__["member"]`) on a receiver that may be the family."""

        receivers: list[TypedReceiver] = []
        reachable = self._family_reachable_file_paths
        for parsed in self.snapshot.parsed_modules:
            if (reachable is not None and parsed.file_path not in reachable) or self.member_name not in parsed.source:
                continue
            index = parsed.fact(ModuleNodeIndex)
            for node in index.attributes_by_attr.get(self.member_name, ()):
                if node not in self.vanishing:
                    receivers.append(TypedReceiver(parsed, node.value, node, f"{parsed.file_path}:{node.lineno}", None))
            spellings = frozenset(self.spellings(parsed))
            for constant in spellings:
                namespace = namespace_object(constant, index.parents)
                if namespace is not None:
                    receivers.append(TypedReceiver(
                        parsed, namespace, index.parents[constant], f"{parsed.file_path}:{constant.lineno}", None,
                    ))
            for call in index.calls:
                names = name_arguments(call)
                if spellings.isdisjoint(names) or call in self.vanishing:
                    continue
                if call.args[0] in names:
                    yield RemainingRead(
                        parsed.file_path,
                        call.lineno,
                        f"`{ast.unparse(call)}` looks it up on any receiver",
                        proven=False,
                    )
                else:
                    receivers.append(TypedReceiver(parsed, call.args[0], call, f"{parsed.file_path}:{call.lineno}", None))
        for receiver, reason, proven in self.reaching_each(receivers):
            yield RemainingRead(
                receiver.parsed.file_path,
                receiver.expression.lineno,
                f"`{ast.unparse(receiver.anchor)}` {reason}",
                proven=proven,
            )

    def reaching_each(self, receivers: Sequence[TypedReceiver]) -> Iterator[tuple[TypedReceiver, str, bool]]:
        """Each receiver the family answers or may answer, with why and whether it is proven on
        the family: typed together when every one is placed, one by one when some is not."""

        try:
            reached = self.reaching(receivers)
        except ValueError:
            for receiver in receivers:
                try:
                    if self.reaching([receiver]):
                        yield receiver, "reads it on the family", True
                except ValueError as error:
                    yield receiver, f"may read it on the family ({error})", False
            return
        for receiver, _binding in reached:
            yield receiver, "reads it on the family", True

    def spellings(self, parsed: ParsedModule) -> Iterator[ast.Constant]:
        """Each string literal in the module that is exactly the member's name."""

        if repr(self.member_name)[1:-1] not in parsed.source:
            return
        for constant in parsed.fact(ModuleNodeIndex).string_constants:
            if constant.value == self.member_name and constant not in self.vanishing:
                yield constant

    def string_reads(self) -> Iterator[RemainingRead]:
        """A string spelling the member in a lineage class body (`cls.__dict__.get("m")`,
        `__slots__`), or anywhere when the member is an enum's."""

        classes = self.index.classes_by_symbol
        for symbol in sorted(self.lineage):
            if symbol not in classes:
                continue
            declaration = classes[symbol]
            body = ResolvedClassTarget.from_rewrite_target(
                self.snapshot, SourceRewriteTarget.for_symbol(declaration.file_path, declaration.qualname),
            ).node
            for constant in self.spellings(self.snapshot.parsed_module_for_source_path(declaration.file_path)):
                if body.lineno <= constant.lineno <= (body.end_lineno or body.lineno):
                    yield RemainingRead(declaration.file_path, constant.lineno, f"names it as a string in {declaration.qualname!r}")
        if not self.is_enum:
            return
        for parsed in self.snapshot.parsed_modules:
            for constant in self.spellings(parsed):
                yield RemainingRead(parsed.file_path, constant.lineno, f"reads the enum member by its name {self.member_name!r}")


    def embedded_code_reads(self) -> Iterator[RemainingRead]:
        """Embedded Python code strings (such as subprocess ``-c`` scripts) that reference
        the removed member by attribute access or dynamic attribute lookup."""

        reachable = self._family_reachable_file_paths
        for parsed in self.snapshot.parsed_modules:
            if reachable is not None and parsed.file_path not in reachable:
                continue
            if self.member_name not in parsed.source:
                continue
            for constant in parsed.fact(ModuleNodeIndex).string_constants:
                raw = str(constant.value)
                if constant in self.vanishing or self.member_name not in raw:
                    continue
                if _embedded_code_references_member(raw, self.member_name):
                    yield RemainingRead(
                        parsed.file_path,
                        constant.lineno,
                        f"embedded Python string references {self.member_name!r}",
                        proven=False,
                    )
    def class_scope_reads(self) -> Iterator[RemainingRead]:
        """A declaring class body that reads the member in its own scope, or binds it other
        than by a declaration the deletion removes."""

        for file_path, body in self.declaring_bodies:
            for name in NameExpression.within(class_scope_nodes(body)):
                if name.id == self.member_name and name not in self.vanishing:
                    yield RemainingRead(file_path, name.lineno, f"reads or binds it in the body of {body.name!r}")

    def positional_shifts(self) -> Iterator[RemainingRead]:
        """For a dataclass field: each proved construction passing as many positional
        arguments as reach the field, which would bind the next field once it is gone."""

        if self._annotated_dataclass_field is None:
            return
        compact = self.snapshot.compact_class_index
        positions = [
            names.index(self.member_name) if names is not None and self.member_name in names else 0
            for symbol in sorted(self.dataclass_classes)
            for names in (compact.standard_dataclass_field_names(symbol),)
        ]
        position = min(positions, default=0)
        for passing in self.field_calls:
            arguments = passing.positional_fields
            if len(arguments) > position or any(StarredArgument.within(arguments)):
                yield RemainingRead(
                    passing.source.file_path, passing.source.line_of(passing.call),
                    f"passes {len(arguments)} positional argument(s); the field is at position {position}, "
                    "so the later ones would shift",
                )

    def replacements(self) -> dict[str, list[SourceTextSpanReplacement]]:
        """Every span the deletion removes, by file."""

        spans: dict[str, list[SourceTextSpanReplacement]] = {}
        refused: list[ValueError] = []
        for file_path, body in self.declaring_bodies:
            statements = self.deleted_statements[body]
            if not statements:
                continue
            deletion = AttachedCommentDeletionSource(self.snapshot.sources_by_file_path[file_path], body, file_path)
            try:
                spans.setdefault(file_path, []).extend(deletion.replacements_for_statements(statements))
            except ValueError as error:
                refusal = NeedsInput(
                    f"{self.where} needs {file_path}:{body.lineno} edited by hand: {error}",
                    NeededInput.SOURCE_CHANGE,
                )
                refusal.__cause__ = error
                refused.append(refusal)
        for (file_path, init_fn), statements in self.deleted_init_statements.items():
            deletion = AttachedCommentDeletionSource(self.snapshot.sources_by_file_path[file_path], init_fn, file_path)
            try:
                spans.setdefault(file_path, []).extend(deletion.replacements_for_statements(statements))
            except ValueError as error:
                refusal = NeedsInput(
                    f"{self.where} needs {file_path}:{init_fn.lineno} edited by hand: {error}",
                    NeededInput.SOURCE_CHANGE,
                )
                refusal.__cause__ = error
                refused.append(refusal)
        for passing, keywords in zip(self.field_calls, self.dropped_keywords, strict=True):
            if keywords:
                try:
                    spans.setdefault(passing.source.file_path, []).extend(self.dropping(passing, keywords))
                except ValueError as error:
                    refused.append(error)
        NeedsInput.refuse_all(refused)
        return spans

    def dropping(self, passing: FieldPassingCall, keywords: tuple[ast.keyword, ...]) -> Iterator[SourceTextSpanReplacement]:
        """The spans that drop `keywords` from the call, with their separators, at the call's file offsets."""

        try:
            removed = passing.geometry.remove_separated_elements(
                (*passing.call.args, *passing.call.keywords), keywords, passing.geometry.call_argument_span(passing.call),
            )
        except ValueError as error:
            raise NeedsInput(f"{self.where} needs {passing.where} edited by hand: {error}", NeededInput.SOURCE_CHANGE) from error
        for replacement in removed:
            yield SourceTextSpanReplacement.from_offsets(
                start_offset=passing.source.file_offset(replacement.start_offset),
                end_offset=passing.source.file_offset(replacement.end_offset),
                replacement_source="",
            )


@dataclass(frozen=True, kw_only=True)
class DeleteClassMemberOperation(RepositorySourceReprovedOperation):
    """Delete `member_name` from the target class's family: its declaration in every family
    class that declares it, with the comment block above and the attribute docstring below
    each, and, for a dataclass field, its keyword at every proved construction. Refuses,
    naming every site, while anything still reads it."""

    member_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        if self.target.qualname is None:
            raise NeedsInput(f"{self.operation_key()} needs the class as target_qualname", NeededInput.SOURCE_CHANGE)
        deleted = DeletedMember.from_target(
            snapshot, SourceRewriteTarget.for_symbol(source_path, self.target.qualname), self.member_name,
        )
        deleted.require_deletable()
        rationale = self.rationale or f"Delete {deleted.symbol}.{self.member_name} across its family."
        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in sorted(deleted.replacements().items()):
            ordered = sorted(file_replacements, key=lambda item: (item.start_offset, item.end_offset))
            edits.extend(SourceTextGeometry(snapshot.sources_by_file_path[file_path]).physical_edits(
                file_path=file_path,
                replacements=ordered,
                rationale=rationale,
            ))
        return tuple(edits)


class _EmbeddedMemberReferenceVisitor(ast.NodeVisitor):
    """AST visitor detecting attribute or dynamic-lookup references inside embedded Python strings."""

    def __init__(self, member_name: str) -> None:
        self.member_name = member_name
        self.found = False
        self._lookup_name_nodes: set[ast.AST] = set()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self.member_name:
            self.found = True
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self._lookup_name_nodes.update(name_arguments(node))
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if node in self._lookup_name_nodes and node.value == self.member_name:
            self.found = True


def _embedded_code_references_member(raw: str, member_name: str) -> bool:
    if "." not in raw and "(" not in raw:
        return False
    snippet = textwrap.dedent(raw).strip()
    if not snippet:
        return False
    try:
        tree = ast.parse(snippet)
    except SyntaxError:
        return False
    visitor = _EmbeddedMemberReferenceVisitor(member_name)
    visitor.visit(tree)
    return visitor.found
