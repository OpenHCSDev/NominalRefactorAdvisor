"""Exact extraction, replacement and removal of statements within Python scopes."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import tokenize
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from typing import cast

from nominal_refactor_advisor.assignment_projection import (
    NamedAssignmentSelection,
    AssignmentStatementNameProjection,
)
from nominal_refactor_advisor.ast_tools import is_docstring_statement
from nominal_refactor_advisor.codemod_source_edits import (
    SourceNodeSpan,
    Include,
    SourceTextGeometry,
    SourceTextSpan,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.source_geometry import SourceByteSpan


@dataclass(frozen=True)
class PythonBlockSource(SourceTextGeometry):
    """An authored Python suite whose structural indentation can be relocated."""

    @cached_property
    def leading_indentation(self) -> str:
        for token in self.iter_tokens():
            if token.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE):
                continue
            return token.string if token.type == tokenize.INDENT else ""
        return ""

    @property
    def parse_prefix(self) -> str:
        return "if True:\n" if self.leading_indentation else ""

    @cached_property
    def parsed_module(self) -> ast.Module:
        return ast.parse(self.parse_prefix + self.source)

    @cached_property
    def statements(self) -> tuple[ast.stmt, ...]:
        statements = self.parsed_module.body
        if self.leading_indentation:
            if len(statements) != 1:
                raise ValueError("Python block escapes its initial indentation")
            statements = cast(ast.If, statements[0]).body
        return tuple(statements)

    def indented_source(self, indentation: str) -> str:
        """Relocate code and comments while preserving complete literal spans."""
        if not self.statements:
            raise ValueError("Replacement source block must contain a statement")
        continuation_lines = self.literal_continuation_lines(self.parsed_module)
        return "".join(
            (
                indentation + line.removeprefix(self.leading_indentation)
                if number not in continuation_lines and line.strip()
                else line
            )
            for number, line in enumerate(
                self.lines,
                start=1 + self.parse_prefix.count("\n"),
            )
        )


StatementScopeSource = declare_record('StatementScopeSource', [('node', 'ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef'), ('file_path', 'str')], _bases=(SourceTextGeometry,))


@dataclass(frozen=True)
class StatementDeletionSource(StatementScopeSource):
    """Remove selected statements and their separators, not neighbouring code."""

    def replacements_for_statements(
        self, statements: tuple[ast.stmt, ...]
    ) -> tuple[SourceTextSpanReplacement, ...]:
        selected = frozenset(statements)
        body = self.node.body
        if len(selected) != len(statements) or not selected.issubset(body):
            raise ValueError("Statement deletion requires unique direct scope members")
        replacements = []
        for is_selected, group in groupby(
            enumerate(body), key=lambda item: item[1] in selected
        ):
            if not is_selected:
                continue
            run = tuple(group)
            first_index, first = run[0]
            last_index, last = run[-1]
            first_span = SourceNodeSpan(first, Include)
            first_line = self.deleted_run_start_line(body, first_index)
            start = self.line_offsets[first_line - 1] + SourceByteSpan.character_column(
                self.lines[first_line - 1], first.col_offset
            )
            end = self.required_node_offsets(last)[1]
            replacement = ""
            if (
                len(selected) == len(body) and not isinstance(self.node, ast.Module)
            ) or (
                first_index == 0
                and last_index + 1 < len(body)
                and is_docstring_statement(body[last_index + 1])
            ):
                replacement = "pass"
            elif (
                last_index + 1 < len(body)
                and body[last_index + 1].lineno == last.end_lineno
            ):
                end = self.required_node_offsets(body[last_index + 1])[0]
            elif first_index > 0 and body[first_index - 1].end_lineno == first.lineno:
                start = self.required_node_offsets(body[first_index - 1])[1]
            else:
                line_start, _ = self.line_span_offsets(first_line, first_span.end_line)
                _, line_end = self.node_span_offsets(SourceNodeSpan(last))
                if self.source[line_start:start].strip():
                    raise ValueError(
                        "Statement deletion cannot own the preceding source on this line"
                    )
                start, end = self.separator_owned_span(
                    body, first_index, last_index, line_start, line_end
                )
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=replacement,
                )
            )
        return tuple(replacements)

    def deleted_run_start_line(self, body: list[ast.stmt], first_index: int) -> int:
        """The line a deleted run starts on: its first statement's, decorators included."""

        return self.node_start_line(SourceNodeSpan(body[first_index], Include))

    def separator_owned_span(
        self,
        body: list[ast.stmt],
        first_index: int,
        last_index: int,
        start: int,
        end: int,
    ) -> tuple[int, int]:
        """Let a deleted run take one blank separator so two never meet.

        With blank lines on both sides, or none before because the run opens
        the body, the run takes the ones after it; when it closes the body it
        takes the ones before it. Comments are never blank, so a separator
        holding one stays.
        """

        preceding_start = start
        if first_index > 0:
            previous = body[first_index - 1]
            previous_line_end = self.line_offsets[previous.end_lineno or previous.lineno]
            if previous_line_end < start and not self.source[previous_line_end:start].strip():
                preceding_start = previous_line_end
        if last_index + 1 < len(body):
            following = self.node_start_line(SourceNodeSpan(body[last_index + 1], Include))
            following_start = self.line_offsets[following - 1]
            if (first_index == 0 or preceding_start < start) and (
                following_start > end and not self.source[end:following_start].strip()
            ):
                return start, following_start
            return start, end
        return preceding_start, end


@dataclass(frozen=True)
class AttachedCommentDeletionSource(StatementDeletionSource):
    """Remove selected statements with the comment block written right above each run:
    the contiguous `#` lines (`#:` included) at the statement's own indentation between
    it and the code before it."""

    def deleted_run_start_line(self, body: list[ast.stmt], first_index: int) -> int:
        line = super().deleted_run_start_line(body, first_index)
        floor = (body[first_index - 1].end_lineno or 0) if first_index else 0
        indentation = self.lines[line - 1][: body[first_index].col_offset]
        while line - 1 > floor and self.lines[line - 2].startswith(indentation + "#"):
            line -= 1
        return line


@dataclass(frozen=True)
class AssignmentDeletionSource(StatementDeletionSource):
    """Select complete named assignments before applying shared deletion geometry."""

    def replacements(
        self, names: tuple[str, ...]
    ) -> tuple[SourceTextSpanReplacement, ...]:
        return self.replacements_for_statements(
            NamedAssignmentSelection(names).statements(self.node.body)
        )


@dataclass(frozen=True)
class AssignmentSource(SourceTextGeometry):
    """One authored direct-name assignment, including an annotation-only field."""

    @cached_property
    def statement(self) -> ast.Assign | ast.AnnAssign:
        try:
            module = ast.parse(self.source)
        except SyntaxError as error:
            raise ValueError(
                f"Assignment source is not valid Python: {error}"
            ) from error
        if len(module.body) != 1:
            raise ValueError("Assignment source must contain exactly one statement")
        statement = module.body[0]
        if (
            not isinstance(statement, ast.Assign | ast.AnnAssign)
            or AssignmentStatementNameProjection(statement).direct_name is None
        ):
            raise ValueError("Statement is not a single direct-name assignment")
        start, end = self.required_node_offsets(statement)
        if self.source[:start].strip() or self.source[end:].strip():
            raise ValueError("Assignment source contains text outside its statement")
        return statement

    @property
    def name(self) -> str:
        return AssignmentStatementNameProjection(self.statement).names[0]

    def replacement_source(self, indentation: str) -> str:
        start, end = self.required_node_offsets(self.statement)
        return (
            PythonBlockSource(self.source[start:end])
            .indented_source(indentation)
            .removeprefix(indentation)
        )


@dataclass(frozen=True)
class AssignmentReplacementSource(StatementScopeSource):
    """Replace one complete assignment without owning its neighbours or suffix."""

    def replacement(
        self, name: str, replacement: AssignmentSource
    ) -> SourceTextSpanReplacement:
        (statement,) = NamedAssignmentSelection((name,)).statements(self.node.body)
        span = SourceTextSpan(*self.required_node_offsets(statement))
        if self.span_contains_comment(span):
            raise ValueError("Assignment replacement would discard comments")
        line = self.lines[statement.lineno - 1]
        indentation = line[: len(line) - len(line.lstrip())]
        return SourceTextSpanReplacement.from_offsets(
            start_offset=span.start_offset,
            end_offset=span.end_offset,
            replacement_source=replacement.replacement_source(indentation),
        )


@dataclass(frozen=True)
class StatementSource(SourceTextGeometry):
    """Project one statement into a destination indentation without its neighbours."""

    node: ast.stmt

    def member_source(self, indentation: str) -> str:
        span = SourceNodeSpan(self.node, Include)
        first_line = self.node_start_line(span)
        original_line = self.lines[first_line - 1]
        original_indentation = original_line[
            : len(original_line) - len(original_line.lstrip())
        ]
        start = self.line_offsets[first_line - 1] + SourceByteSpan.character_column(
            original_line, self.node.col_offset
        )
        end = self.required_node_offsets(self.node)[1]
        _, line_end = self.node_span_offsets(SourceNodeSpan(self.node))
        suffix = self.source[end:line_end]
        if not suffix.strip() or suffix.lstrip(" \t;").startswith("#"):
            end = line_end
        member = self.source[start:end]
        continuation_lines = self.literal_continuation_lines(self.node)
        rendered = "".join(
            (
                line
                if number in continuation_lines or not line.strip()
                else indentation
                + (
                    line
                    if number == first_line
                    else line.removeprefix(original_indentation)
                )
            )
            for number, line in enumerate(
                member.splitlines(keepends=True), start=first_line
            )
        )
        newline = "\r\n" if self.lines[span.end_line - 1].endswith("\r\n") else "\n"
        return rendered if rendered.endswith(("\r", "\n")) else rendered + newline
