"""Catch what `member_named` raises instead of the `KeyError` it never does.

A `try` whose only `KeyError` source is `Family.member_named(...)` guards nothing
with `except KeyError`: the lookup raises its own error, read here from the `raise`
in the `member_named` the family's MRO reaches, scanned or installed. The handler
catches that error instead, imported from the module declaring it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import (
    exception_types,
    import_modules,
    raised_exceptions,
)
from nominal_refactor_advisor.ast_projection import ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.class_index import (
    CompactCallableMemberDeclaration,
    CompactIndexedClass,
    DefinedOrAbsent,
)
from nominal_refactor_advisor.codemod_payload import (
    RequiredIntegerPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.source_insertion import DeclaredNameImport

LOOKUP_NAME = "member_named"
DEAD_CATCH_NAME = "KeyError"


class DefiningDef(DefinedOrAbsent[tuple[CompactIndexedClass, int]]):
    """The class and line of the `def` a member lookup reaches; none otherwise."""

    def defined(
        self, owner: CompactIndexedClass, declaration: CompactCallableMemberDeclaration
    ) -> tuple[tuple[CompactIndexedClass, int], ...]:
        return ((owner, declaration.line),)


class _LookupDefinition(ast.NodeVisitor):
    """The `def member_named` at one line of a module."""

    def __init__(self, line: int) -> None:
        self.line = line
        self.found: list[ast.FunctionDef] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == LOOKUP_NAME and node.lineno == self.line:
            self.found.append(node)
        self.generic_visit(node)


class _RaisedClass(ShallowAstNodeProbe):
    """The class name a raised expression names: the callee of a call, else itself."""

    def __init__(self) -> None:
        self.name: str | None = None

    def visit_Call(self, node: ast.Call) -> None:
        self.name = ExpressionReference.decoded(node.func).terminal_name

    def generic_visit(self, node: ast.AST) -> None:
        self.name = ExpressionReference.decoded(node).terminal_name


class _RaisedClassNames(ast.NodeVisitor):
    """Every class name a definition raises; `None` for one no name resolves."""

    def __init__(self) -> None:
        self.names: set[str | None] = set()

    def visit_Raise(self, node: ast.Raise) -> None:
        for exception in raised_exceptions(node):
            probe = _RaisedClass()
            probe.visit(exception)
            self.names.add(probe.name)
        self.generic_visit(node)

    def sole_live_name(self) -> str | None:
        """The one error class raised, when it is one resolved class other than KeyError."""

        (name,) = self.names if len(self.names) == 1 else (None,)
        return None if name == DEAD_CATCH_NAME else name


class _TopLevelBinding(ShallowAstNodeProbe):
    """Where a module's top level binds a name: declared here, or imported by name."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.declared = False
        self.imported_from: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.declared = self.declared or node.name == self.name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            return
        self.imported_from.extend(
            module
            for module in import_modules(node)
            for alias in node.names
            if alias.name == self.name and alias.asname in (None, self.name)
        )


class _GuardedLookups(ast.NodeVisitor):
    """The `member_named` receivers in a `try` body, and whether anything else there
    calls or subscripts."""

    def __init__(self) -> None:
        self.receivers: list[ast.expr] = []
        self.other_sources = False

    def visit_Call(self, node: ast.Call) -> None:
        probe = _LookupReceiver()
        probe.visit(node.func)
        self.receivers.extend(probe.receiver)
        self.other_sources = self.other_sources or not probe.receiver
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.other_sources = True
        self.generic_visit(node)


class _LookupReceiver(ShallowAstNodeProbe):
    """The receiver of a `.member_named` attribute; none for any other callee."""

    def __init__(self) -> None:
        self.receiver: tuple[ast.expr, ...] = ()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == LOOKUP_NAME:
            self.receiver = (node.value,)


class _HandlerAtLine(ast.NodeVisitor):
    """Every `except` clause at one line, with its `try`."""

    def __init__(self, line: int) -> None:
        self.line = line
        self.found: list[tuple[ast.Try, ast.ExceptHandler]] = []

    def visit_Try(self, node: ast.Try) -> None:
        self.found.extend(
            (node, handler) for handler in node.handlers if handler.lineno == self.line
        )
        self.generic_visit(node)


class _CaughtClasses(ShallowAstNodeProbe):
    """The class expressions an `except` names, one per element of a tuple."""

    def __init__(self) -> None:
        self.classes: list[ast.expr] = []

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.classes.extend(node.elts)

    def generic_visit(self, node: ast.AST) -> None:
        self.classes.append(node)


@dataclass(frozen=True)
class RaisedLookupError:
    """The one error class a `member_named` definition raises, and where it is declared."""

    name: str
    module_name: str
    declaring_file_path: str | None

    @classmethod
    def of_family(
        cls, snapshot: CodemodSourceSnapshot, family_symbol: str
    ) -> RaisedLookupError:
        reached = snapshot.compact_class_index.declared_member(
            family_symbol, LOOKUP_NAME
        ).answer(DefiningDef())
        if len(reached) != 1:
            raise NeedsInput(
                f"`{family_symbol}.{LOOKUP_NAME}` does not reach one readable `def`",
                NeededInput.SOURCE_CHANGE,
            )
        ((owner, line),) = reached
        module = cls.module_source(snapshot, owner)
        definitions = _LookupDefinition(line)
        definitions.visit(module)
        if len(definitions.found) != 1:
            raise NeedsInput(
                f"`{owner.qualname}.{LOOKUP_NAME}` is not at line {line} of {owner.module_name}",
                NeededInput.PROOF,
            )
        raised = _RaisedClassNames()
        raised.visit(definitions.found[0])
        name = raised.sole_live_name()
        if name is None:
            raise NeedsInput(
                f"`{owner.qualname}.{LOOKUP_NAME}` does not raise exactly one error class "
                f"other than {DEAD_CATCH_NAME}: {sorted(map(str, raised.names))}",
                NeededInput.SOURCE_CHANGE,
            )
        return cls.declared_in(snapshot, module, owner, name)

    @staticmethod
    def module_source(snapshot: CodemodSourceSnapshot, owner: CompactIndexedClass) -> ast.Module:
        scanned = snapshot.module_nodes_by_file_path.get(owner.file_path)
        if scanned is not None:
            return scanned
        installed = InstalledModule.source_path(owner.module_name)
        if installed is None:
            raise NeedsInput(
                f"no source for `{owner.module_name}`, which declares `{owner.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        return ast.parse(installed.read_text(encoding="utf-8"))

    @classmethod
    def declared_in(
        cls,
        snapshot: CodemodSourceSnapshot,
        module: ast.Module,
        owner: CompactIndexedClass,
        name: str,
    ) -> RaisedLookupError:
        binding = _TopLevelBinding(name)
        for statement in module.body:
            binding.visit(statement)
        if binding.declared:
            scanned = owner.file_path in snapshot.module_nodes_by_file_path
            return cls(name, owner.module_name, owner.file_path if scanned else None)
        if len(binding.imported_from) == 1:
            return cls(name, binding.imported_from[0], None)
        raise NeedsInput(
            f"`{name}`, raised by `{owner.qualname}.{LOOKUP_NAME}`, is neither declared "
            f"nor imported by name once at the top of {owner.module_name}",
            NeededInput.SOURCE_CHANGE,
        )

    def import_source(self, snapshot: CodemodSourceSnapshot, source_path: str) -> str:
        if self.declaring_file_path is not None:
            return DeclaredNameImport.scanned_import_source(
                snapshot, source_path, self.declaring_file_path, self.name
            )
        return f"from {self.module_name} import {self.name}"


@dataclass(frozen=True, kw_only=True)
class CatchRaisedFamilyErrorOperation(SourceReprovedOperation, DeclaredNameImport):
    """Replace the dead `KeyError` an `except` clause names around `member_named` with
    the error the lookup raises. `KeyError` stays beside it while anything else in the
    `try` body could still raise one."""

    handler_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        _identifier, digest, function = self.target_node_from_context(snapshot)
        source_path = digest.file_path
        try_node, handler = self.guarded_handler(function)
        lookups = _GuardedLookups()
        for statement in try_node.body:
            lookups.visit(statement)
        resolver = snapshot.class_reference_resolver_for_source_path(source_path)
        family_symbols = {resolver.symbol_for_reference(receiver) for receiver in lookups.receivers}
        if not family_symbols or None in family_symbols:
            raise NeedsInput(
                f"a `{LOOKUP_NAME}` receiver in the `try` at line {try_node.lineno} "
                "does not resolve to a scanned family class",
                NeededInput.PROOF,
            )
        raised = {RaisedLookupError.of_family(snapshot, symbol) for symbol in family_symbols}
        if len(raised) != 1:
            raise NeedsInput(
                f"the lookups in the `try` at line {try_node.lineno} raise different errors: "
                f"{sorted(error.name for error in raised)}",
                NeededInput.SOURCE_CHANGE,
            )
        (error,) = raised
        dead, sole = self.dead_catch(handler)
        replacement = (
            f"({DEAD_CATCH_NAME}, {error.name})"
            if lookups.other_sources and sole
            else f"{DEAD_CATCH_NAME}, {error.name}"
            if lookups.other_sources
            else error.name
        )
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[source_path])
        start, end = geometry.required_node_offsets(dead)
        header_edit = geometry.nominal_edit(
            file_path=source_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start, end_offset=end, replacement_source=replacement
                ),
            ),
            rationale=self.rationale_text(
                f"Catch `{error.name}`, which `{LOOKUP_NAME}` raises, instead of "
                f"`{DEAD_CATCH_NAME}`, which it never does."
            ),
        )
        import_edits = self.declared_name_import_edits(
            snapshot,
            source_path,
            error.name,
            error.import_source(snapshot, source_path),
            self.rationale_text(f"Import `{error.name}`."),
        )
        return (*import_edits, header_edit)

    def guarded_handler(self, function: ast.AST) -> tuple[ast.Try, ast.ExceptHandler]:
        handlers = _HandlerAtLine(self.handler_line)
        handlers.visit(function)
        if len(handlers.found) != 1:
            raise NeedsInput(
                f"no single `except` clause at line {self.handler_line}",
                NeededInput.PROOF,
            )
        return handlers.found[0]

    def dead_catch(self, handler: ast.ExceptHandler) -> tuple[ast.expr, bool]:
        """The `KeyError` the handler names, and whether it is the handler's only class."""

        caught = _CaughtClasses()
        for exception_type in exception_types(handler):
            caught.visit(exception_type)
        named = tuple(
            node
            for node in caught.classes
            if ExpressionReference.decoded(node).terminal_name == DEAD_CATCH_NAME
        )
        if len(named) != 1:
            raise NeedsInput(
                f"the `except` at line {self.handler_line} does not name `{DEAD_CATCH_NAME}` once",
                NeededInput.PROOF,
            )
        return named[0], len(caught.classes) == 1
