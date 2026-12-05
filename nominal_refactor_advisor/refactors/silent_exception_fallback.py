"""Narrow pure-import broad `except` handlers and unwrap provably-present EAFP attribute guards.

When `SilentExceptionFallbackDetector` flags a silent exception handler:
1. If the handler catches broad `Exception` / `BaseException` / bare `except:` around
   a `try:` body containing only `import` / `from ... import` statements, narrow the
   handler to `except ImportError:` so real runtime errors fail loud instead of being
   swallowed into optional-dependency flags.
2. If the handler is a single-handler `except AttributeError:` (no `else`/`finally`)
   guarding a single direct attribute-read statement (`x = obj.attr` or `return obj.attr`
   along an `ast.Name`-rooted attribute chain) and static type checking + the scanned
   class graph prove every concrete reachable class unconditionally binds every attribute
   along the chain (with no `__getattr__` / `__getattribute__` hook), unwrap the
   `try`/`except` directly into that statement.
3. Otherwise (foreign/unannotated EAFP receivers, multi-exception handlers, or non-import
   broad `except` blocks), report a typed `NeedsInput` (`SOURCE_CHANGE`, or `PROOF` for
   a provably absent ghost attribute on a closed scanned receiver) naming the boundary
   or fail-loud change required.
"""

from __future__ import annotations

import ast
import keyword
import textwrap
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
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
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ReceiverSpan
from nominal_refactor_advisor.refactor_concepts import SilentExceptionFallbackConcept
from nominal_refactor_advisor.refactors.direct_attribute_access import (
    name_is_shadowed_in_scope,
    verify_guaranteed_receiver_attribute,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.restated_fact_observations import is_dunder

_BROAD_EXCEPTION_NAMES = frozenset({"Exception", "BaseException"})
_IMPORT_EXCEPTION_NAMES = frozenset({"ImportError", "ModuleNotFoundError"})


def caught_exception_names(handler: ast.ExceptHandler) -> tuple[str, ...]:
    if handler.type is None:
        return ("bare except",)
    nodes = (
        handler.type.elts if isinstance(handler.type, ast.Tuple) else (handler.type,)
    )
    names: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
    return tuple(names)


def _locate_try_and_handler(
    scope_nodes: Iterable[ast.AST],
    handler_line: int,
) -> tuple[ast.Try, ast.ExceptHandler]:
    matches: list[tuple[ast.Try, ast.ExceptHandler]] = []
    seen_ids: set[int] = set()
    for node in scope_nodes:
        if not isinstance(node, ast.Try) or id(node) in seen_ids:
            continue
        seen_ids.add(id(node))
        for handler in node.handlers:
            if handler.lineno == handler_line:
                matches.append((node, handler))
    if len(matches) != 1:
        raise NeedsInput(
            f"expected one `except` handler at line {handler_line}, found {len(matches)}",
            NeededInput.PROOF,
        )
    return matches[0]


def _scope_for_target(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
) -> tuple[str, ast.Module, str, ast.FunctionDef | ast.AsyncFunctionDef | None, Iterable[ast.AST]]:
    _target_id, digest, target_node = snapshot.target_node_for_rewrite_target(target)
    file_path = digest.file_path
    module_node = snapshot.module_nodes_by_file_path.get(file_path)
    source_text = snapshot.sources_by_file_path.get(file_path)
    if module_node is None or source_text is None:
        raise NeedsInput(
            f"source for {file_path} is unavailable",
            NeededInput.PROOF,
        )
    enclosing_func = (
        target_node
        if isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef))
        else None
    )
    scope_nodes: Iterable[ast.AST] = (
        walk_function_body_nodes(enclosing_func.body)
        if enclosing_func is not None
        else ast.walk(module_node)
    )
    return file_path, module_node, source_text, enclosing_func, scope_nodes


def _is_pure_import_try_body(try_node: ast.Try) -> bool:
    return bool(try_node.body) and all(
        isinstance(stmt, (ast.Import, ast.ImportFrom)) for stmt in try_node.body
    )


def _single_attribute_read_hops(
    stmt: ast.stmt,
) -> tuple[tuple[ast.expr, str], ...] | None:
    """If `stmt` is a single `Name`-rooted attribute read (`return a.b` / `x = a.b`), return `(receiver, attr)` hops."""

    attr_expr: ast.Attribute | None = None
    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Attribute):
        attr_expr = stmt.value
    elif (
        isinstance(stmt, ast.Assign)
        and stmt.targets
        and all(isinstance(target, ast.Name) for target in stmt.targets)
        and isinstance(stmt.value, ast.Attribute)
    ):
        attr_expr = stmt.value
    elif (
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.value, ast.Attribute)
    ):
        attr_expr = stmt.value
    if attr_expr is None:
        return None

    hops_reversed: list[tuple[ast.expr, str]] = []
    current: ast.expr = attr_expr
    while isinstance(current, ast.Attribute):
        hops_reversed.append((current.value, current.attr))
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    hops_reversed.reverse()
    return tuple(hops_reversed)


@dataclass(frozen=True)
class _SingleSpanTryProof:
    """Shared single-span source edit carrier for `try`/`except` rewrites."""

    file_path: str
    replacement: SourceTextSpanReplacement

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.file_path])
        return (
            geometry.nominal_edit(
                file_path=self.file_path,
                replacements=(self.replacement,),
                rationale=rationale,
            ),
        )


@dataclass(frozen=True)
class NarrowImportExceptionProof(_SingleSpanTryProof):
    """Source-reproved narrowing of a broad `except` on a pure-import `try:` block to `ImportError`."""

    handler_line: int

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        handler_line: int,
    ) -> NarrowImportExceptionProof:
        file_path, module_node, source_text, enclosing_func, scope_nodes = (
            _scope_for_target(snapshot, target)
        )
        try_node, handler = _locate_try_and_handler(scope_nodes, handler_line)
        names = caught_exception_names(handler)
        if not ("bare except" in names or bool(set(names) & _BROAD_EXCEPTION_NAMES)):
            raise NeedsInput(
                f"handler at {file_path}:{handler_line} is no longer a broad exception handler",
                NeededInput.PROOF,
            )
        if not _is_pure_import_try_body(try_node):
            raise NeedsInput(
                f"`try` block at {file_path}:{try_node.lineno} executes non-import runtime logic; "
                "narrow to the exact failure mode or let the error fail loud",
                NeededInput.SOURCE_CHANGE,
            )
        for other in try_node.handlers:
            if other is handler:
                continue
            if set(caught_exception_names(other)) & _IMPORT_EXCEPTION_NAMES:
                raise NeedsInput(
                    f"`try` block at {file_path}:{try_node.lineno} already handles ImportError separately",
                    NeededInput.SOURCE_CHANGE,
                )
        if name_is_shadowed_in_scope(module_node, enclosing_func, "ImportError"):
            raise NeedsInput(
                f"`ImportError` is shadowed in scope at {file_path}:{handler_line}",
                NeededInput.SOURCE_CHANGE,
            )
        geometry = SourceTextGeometry(source_text)
        if handler.type is not None:
            start, end = geometry.required_node_offsets(handler.type)
            replacement = SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source="ImportError",
            )
        else:
            start, _ = geometry.required_node_offsets(handler)
            line_end = source_text.find("\n", start)
            if line_end == -1:
                line_end = len(source_text)
            header_slice = source_text[start:line_end]
            colon_rel = header_slice.find(":")
            if colon_rel == -1 or header_slice[:colon_rel].strip() != "except":
                raise NeedsInput(
                    f"could not locate bare `except:` header at {file_path}:{handler_line}",
                    NeededInput.PROOF,
                )
            replacement = SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=start + colon_rel + 1,
                replacement_source="except ImportError:",
            )
        return cls(
            file_path=file_path,
            handler_line=handler_line,
            replacement=replacement,
        )

    def rationale(self) -> str:
        return (
            f"Narrow broad `except` on pure-import `try` block at line "
            f"{self.handler_line} to `except ImportError:` so runtime bugs fail loud."
        )


@dataclass(frozen=True)
class UnwrapProvedAttributeTryProof(_SingleSpanTryProof):
    """Source-reproved unwrapping of an EAFP `except AttributeError:` on a provably bound attribute chain."""

    try_line: int
    attr_chain_source: str

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        handler_line: int,
    ) -> UnwrapProvedAttributeTryProof:
        file_path, _module_node, source_text, _enclosing_func, scope_nodes = (
            _scope_for_target(snapshot, target)
        )
        try_node, handler = _locate_try_and_handler(scope_nodes, handler_line)
        names = caught_exception_names(handler)
        if names != ("AttributeError",):
            raise NeedsInput(
                f"EAFP handler at {file_path}:{handler_line} catches {names}; "
                "declare the boundary capability or remove the silent fallback",
                NeededInput.SOURCE_CHANGE,
            )
        if len(try_node.handlers) != 1 or try_node.orelse or try_node.finalbody:
            raise NeedsInput(
                f"`try` statement at {file_path}:{try_node.lineno} has extra handlers or else/finally; "
                "refactor its failure contract explicitly",
                NeededInput.SOURCE_CHANGE,
            )
        if len(try_node.body) != 1:
            raise NeedsInput(
                f"`try` statement at {file_path}:{try_node.lineno} has {len(try_node.body)} statements; "
                "declare the capability on the receiver or let missing attributes fail loud",
                NeededInput.SOURCE_CHANGE,
            )
        stmt = try_node.body[0]
        hops = _single_attribute_read_hops(stmt)
        if hops is None:
            raise NeedsInput(
                f"`try` body at {file_path}:{try_node.lineno} is not a simple direct attribute read; "
                "wrap foreign objects in a ForeignAdapter or declare the capability",
                NeededInput.SOURCE_CHANGE,
            )
        for _recv, attr_name in hops:
            if (
                not attr_name.isidentifier()
                or keyword.iskeyword(attr_name)
                or is_dunder(attr_name)
            ):
                raise NeedsInput(
                    f"attribute `{attr_name}` at {file_path}:{stmt.lineno} is not a plain identifier",
                    NeededInput.SOURCE_CHANGE,
                )

        spans = tuple(ReceiverSpan.of(file_path, recv) for recv, _ in hops)
        inferred_map = snapshot.type_checker.receiver_types(spans)
        class_index = snapshot.overlap_class_index
        for (recv, attr_name), span in zip(hops, spans, strict=True):
            verify_guaranteed_receiver_attribute(
                snapshot,
                class_index,
                ast.unparse(recv),
                attr_name,
                recv.lineno,
                inferred_map.get(span),
            )

        geometry = SourceTextGeometry(source_text)
        try_start, try_end = geometry.required_node_offsets(try_node)
        stmt_start, stmt_end = geometry.required_node_offsets(stmt)
        try_line_start = source_text.rfind("\n", 0, try_start) + 1
        try_indent = source_text[try_line_start:try_start]
        if try_indent.strip():
            raise NeedsInput(
                f"`try` at {file_path}:{try_node.lineno} does not start its own line",
                NeededInput.SOURCE_CHANGE,
            )
        stmt_line_start = source_text.rfind("\n", 0, stmt_start) + 1
        dedented_stmt = textwrap.dedent(source_text[stmt_line_start:stmt_end])
        try:
            ast.parse(dedented_stmt)
        except SyntaxError as error:
            raise NeedsInput(
                f"unwrapped statement at {file_path}:{stmt.lineno} is not standalone syntax",
                NeededInput.PROOF,
            ) from error
        stmt_lines = dedented_stmt.splitlines()
        if len(stmt_lines) == 1:
            replacement_source = stmt_lines[0]
        else:
            replacement_source = "\n".join(
                (
                    stmt_lines[0],
                    *(f"{try_indent}{line}" if line else "" for line in stmt_lines[1:]),
                )
            )
        replace_end = try_end
        next_newline = source_text.find("\n", try_end)
        end_of_last_line = len(source_text) if next_newline == -1 else next_newline
        trailing = source_text[try_end:end_of_last_line]
        if not trailing.strip() or trailing.lstrip().startswith("#"):
            replace_end = end_of_last_line

        replacement = SourceTextSpanReplacement.from_offsets(
            start_offset=try_start,
            end_offset=replace_end,
            replacement_source=replacement_source,
        )
        root_expr = ast.unparse(hops[0][0])
        attr_chain_source = ".".join((root_expr, *(attr for _, attr in hops)))
        return cls(
            file_path=file_path,
            try_line=try_node.lineno,
            attr_chain_source=attr_chain_source,
            replacement=replacement,
        )

    def rationale(self) -> str:
        return (
            f"Unwrap provably-present `try`/`except AttributeError` around "
            f"`{self.attr_chain_source}` at line {self.try_line}."
        )


@dataclass(frozen=True, kw_only=True)
class NarrowImportExceptionOperation(RepositorySourceReprovedOperation):
    """Narrow a broad `except` on a pure-import `try:` block to `except ImportError:`."""

    operation_key_value: ClassVar[str] = "narrow_import_exception"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    handler_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = NarrowImportExceptionProof.proved(
            snapshot,
            self.target,
            self.handler_line,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


@dataclass(frozen=True, kw_only=True)
class UnwrapProvedAttributeTryOperation(RepositorySourceReprovedOperation):
    """Unwrap an EAFP `except AttributeError:` whose attribute chain is provably bound."""

    operation_key_value: ClassVar[str] = "unwrap_proved_attribute_try"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    handler_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = UnwrapProvedAttributeTryProof.proved(
            snapshot,
            self.target,
            self.handler_line,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class SilentExceptionFallbackFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    SilentExceptionFallbackConcept,
):
    """Synthesize pure-import narrowing or proved-attribute unwrapping for `silent_exception_fallback`."""

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        del findings
        _ = snapshot.type_checker

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "silent exception fallback synthesis needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        primary = finding.evidence[0]
        file_path = primary.file_path
        handler_line = primary.line
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            handler_line,
            handler_line,
        )
        if enclosing is not None:
            target = SourceRewriteTarget(target_id=enclosing.target_id)
        else:
            target = SourceRewriteTarget(file_path=file_path)

        try:
            _fp, _mod, _src, _func, scope_nodes = _scope_for_target(snapshot, target)
            _try_node, handler = _locate_try_and_handler(scope_nodes, handler_line)
        except ValueError as error:
            return self.stopped_evaluation(error)

        names = caught_exception_names(handler)
        is_broad = "bare except" in names or bool(set(names) & _BROAD_EXCEPTION_NAMES)

        try:
            if is_broad:
                narrow_proof = NarrowImportExceptionProof.proved(
                    snapshot, target, handler_line
                )
                narrow_op = NarrowImportExceptionOperation(
                    target=target,
                    handler_line=handler_line,
                )
                recipe = RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{narrow_op.operation_key()}",
                    reason=narrow_proof.rationale(),
                ).with_proved_operation(narrow_op, snapshot)
                return self.executable_evaluation(recipe)

            unwrap_proof = UnwrapProvedAttributeTryProof.proved(
                snapshot, target, handler_line
            )
            unwrap_op = UnwrapProvedAttributeTryOperation(
                target=target,
                handler_line=handler_line,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{unwrap_op.operation_key()}",
                reason=unwrap_proof.rationale(),
            ).with_proved_operation(unwrap_op, snapshot)
            return self.executable_evaluation(recipe)
        except ValueError as error:
            return self.stopped_evaluation(error)


__all__ = (
    "NarrowImportExceptionOperation",
    "NarrowImportExceptionProof",
    "SilentExceptionFallbackFindingRecipeSynthesizer",
    "UnwrapProvedAttributeTryOperation",
    "UnwrapProvedAttributeTryProof",
    "caught_exception_names",
)
