"""Catch what `member_named` raises instead of the `KeyError` it never does.

A `try` whose only `KeyError` source is `Family.member_named(...)` guards nothing
with `except KeyError`: the lookup raises its own error, read here from the `raise`
in the `member_named` the family's MRO reaches, scanned or installed. The handler
catches that error instead, imported from the module declaring it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_index import (
    CompactCallableMemberDeclaration,
    CompactIndexedClass,
    DefinedMemberAnswers,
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


class DefiningDef(DefinedMemberAnswers[tuple[tuple[CompactIndexedClass, int], ...]]):
    """The class and line of the `def` a member lookup reaches; none otherwise."""

    def defined(
        self, owner: CompactIndexedClass, declaration: CompactCallableMemberDeclaration
    ) -> tuple[tuple[CompactIndexedClass, int], ...]:
        return ((owner, declaration.line),)

    def undefined(self) -> tuple[tuple[CompactIndexedClass, int], ...]:
        return ()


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
        definition = next(
            (
                node
                for node in ast.walk(module)
                if isinstance(node, ast.FunctionDef)
                and node.name == LOOKUP_NAME
                and node.lineno == line
            ),
            None,
        )
        if definition is None:
            raise NeedsInput(
                f"`{owner.qualname}.{LOOKUP_NAME}` is not at line {line} of {owner.module_name}",
                NeededInput.PROOF,
            )
        raised = {
            ExpressionReference.decoded(
                node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            ).terminal_name
            for node in ast.walk(definition)
            if isinstance(node, ast.Raise) and node.exc is not None
        }
        if len(raised) != 1 or None in raised or DEAD_CATCH_NAME in raised:
            raise NeedsInput(
                f"`{owner.qualname}.{LOOKUP_NAME}` does not raise exactly one error class "
                f"other than {DEAD_CATCH_NAME}: {sorted(map(str, raised))}",
                NeededInput.SOURCE_CHANGE,
            )
        (name,) = raised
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
        declaring_file_path = (
            owner.file_path if owner.file_path in snapshot.module_nodes_by_file_path else None
        )
        for statement in module.body:
            if isinstance(statement, ast.ClassDef) and statement.name == name:
                return cls(name, owner.module_name, declaring_file_path)
            if isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
                for alias in statement.names:
                    if (alias.asname or alias.name) == name and alias.name == name:
                        return cls(name, statement.module, None)
        raise NeedsInput(
            f"`{name}`, raised by `{owner.qualname}.{LOOKUP_NAME}`, is neither declared "
            f"nor imported by name at the top of {owner.module_name}",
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
        lookups = tuple(
            node
            for statement in try_node.body
            for node in ast.walk(statement)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == LOOKUP_NAME
        )
        resolver = snapshot.class_reference_resolver_for_source_path(source_path)
        family_symbols = {resolver.symbol_for_reference(call.func.value) for call in lookups}
        if not lookups or None in family_symbols:
            raise NeedsInput(
                f"a `{LOOKUP_NAME}` receiver in the `try` at line {try_node.lineno} "
                "does not resolve to a scanned family class",
                NeededInput.PROOF,
            )
        raised = {
            RaisedLookupError.of_family(snapshot, symbol) for symbol in family_symbols
        }
        if len(raised) != 1:
            raise NeedsInput(
                f"the lookups in the `try` at line {try_node.lineno} raise different errors: "
                f"{sorted(error.name for error in raised)}",
                NeededInput.SOURCE_CHANGE,
            )
        (error,) = raised
        only_lookups = all(
            node in lookups or not isinstance(node, ast.Call | ast.Subscript)
            for statement in try_node.body
            for node in ast.walk(statement)
        )
        caught = handler.type
        dead = self.dead_catch(caught)
        replacement = error.name if only_lookups else f"{DEAD_CATCH_NAME}, {error.name}"
        source_text = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source_text)
        start, end = geometry.required_node_offsets(dead)
        if caught is dead and not only_lookups:
            replacement = f"({replacement})"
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
        matches = tuple(
            (node, handler)
            for node in ast.walk(function)
            if isinstance(node, ast.Try)
            for handler in node.handlers
            if handler.lineno == self.handler_line
        )
        if len(matches) != 1:
            raise NeedsInput(
                f"no single `except` clause at line {self.handler_line}",
                NeededInput.PROOF,
            )
        return matches[0]

    def dead_catch(self, caught: ast.expr | None) -> ast.expr:
        named = tuple(
            node
            for node in (caught.elts if isinstance(caught, ast.Tuple) else (caught,))
            if node is not None
            and ExpressionReference.decoded(node).terminal_name == DEAD_CATCH_NAME
        )
        if len(named) != 1:
            raise NeedsInput(
                f"the `except` at line {self.handler_line} does not name `{DEAD_CATCH_NAME}` once",
                NeededInput.PROOF,
            )
        return named[0]
