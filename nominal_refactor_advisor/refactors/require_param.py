"""Make an optional parameter required: drop its `None` default and the guards on it."""

from __future__ import annotations

import ast
from abc import abstractmethod
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    LoadContextProbe,
)
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceNodeSpan,
    SourceSpanEdit,
    SourceTextGeometry,
)
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.foreign_family import (
    FunctionDefinition,
    IfStatement,
    StarredArgument,
    Statement,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod
from nominal_refactor_advisor.refactors.parameter_rename import parameter_body_names
from nominal_refactor_advisor.relocation_observations import spells_none


_NO_DEFAULT: ast.expr = ast.Constant(value=Ellipsis)
"""Stands in for the default a parameter does not declare."""


class _IdentityOperator(ForeignAdapter):
    """A comparison operator read as a test of `None` identity."""

    __registry_key__ = "adapts"

    @property
    def absent_when_true(self) -> bool | None:
        """True for `is`, False for `is not`, None for any other operator."""

        return None


class _IsOperator(_IdentityOperator):
    adapts = ast.Is

    @property
    def absent_when_true(self) -> bool | None:
        return True


class _IsNotOperator(_IdentityOperator):
    adapts = ast.IsNot

    @property
    def absent_when_true(self) -> bool | None:
        return False


class _OtherOperator(_IdentityOperator):
    adapts = object


class _NoneTest(ForeignAdapter):
    """An expression read as `param is None` / `param is not None`."""

    __registry_key__ = "adapts"

    def absent_when_true(self, name: str) -> bool | None:
        """Whether the test is true exactly when `name` is None; None when it is no such test."""

        return None

    @property
    def line(self) -> int:
        return cast(ast.expr, self.node).lineno


class _ComparisonTest(_NoneTest):
    adapts = ast.Compare

    def absent_when_true(self, name: str) -> bool | None:
        compare = cast(ast.Compare, self.node)
        if len(compare.ops) != 1 or ExpressionReference.decoded(compare.left).identifier != name:
            return None
        if not spells_none(compare.comparators[0]):
            return None
        operator = _IdentityOperator.decoded(compare.ops[0])
        return None if operator is None else operator.absent_when_true


class _OtherTest(_NoneTest):
    adapts = object


def _none_test(node: object) -> _NoneTest:
    return cast(_NoneTest, _NoneTest.decoded(node))


class _Guard(ForeignAdapter):
    """A node read as a conditional whose test may check the parameter."""

    __registry_key__ = "adapts"

    def absent_when_true(self, name: str) -> bool | None:
        """How the conditional's test reads the parameter; None when it is no guard."""

        return None

    def edit(
        self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: _StatementBlocks,
        absent_when_true: bool, rationale: str,
    ) -> NominalSourceEdit:
        """The edit keeping only the branch where the parameter is present."""

        raise NeedsInput(f"{file_path}: only conditionals are guards", NeededInput.OPERATION)

    def test_node(self) -> ast.expr | None:
        return None


class _ConditionalGuard(_Guard):
    """Both conditionals carry `test`, `body` and `orelse`."""

    def absent_when_true(self, name: str) -> bool | None:
        return _none_test(cast(ast.If, self.node).test).absent_when_true(name)

    def test_node(self) -> ast.expr | None:
        return cast(ast.If, self.node).test

    @abstractmethod
    def edit(
        self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: _StatementBlocks,
        absent_when_true: bool, rationale: str,
    ) -> NominalSourceEdit: ...


class _IfStatementGuard(_ConditionalGuard):
    adapts = ast.If

    def edit(
        self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: _StatementBlocks,
        absent_when_true: bool, rationale: str,
    ) -> NominalSourceEdit:
        guard = cast(ast.If, self.node)
        lines = source.splitlines(keepends=True)
        if any(lines[nested.lineno - 1].lstrip().startswith("elif") for nested in IfStatement.within(guard.orelse[:1])):
            raise NeedsInput(f"{file_path}:{guard.lineno} needs its `elif` chain split first", NeededInput.SOURCE_CHANGE)
        kept = guard.orelse if absent_when_true else guard.body
        span = geometry.node_line_span(SourceNodeSpan(guard, Include))
        replacement: tuple[str, ...] = blocks.emptied(guard)
        if kept:
            first = geometry.node_line_span(SourceNodeSpan(kept[0], Include))
            last = geometry.node_line_span(SourceNodeSpan(kept[-1], Include))
            shift = kept[0].col_offset - guard.col_offset
            replacement = tuple(
                line[shift:] if line.strip() else line for line in lines[first.start_line - 1 : last.end_line]
            )
        return SourceSpanEdit.from_replacement_lines(
            file_path=file_path, start_line=span.start_line, end_line=span.end_line,
            replacement_lines=replacement, rationale=rationale,
        )


class _ConditionalExpressionGuard(_ConditionalGuard):
    adapts = ast.IfExp

    def edit(
        self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: _StatementBlocks,
        absent_when_true: bool, rationale: str,
    ) -> NominalSourceEdit:
        guard = cast(ast.IfExp, self.node)
        if guard.lineno != guard.end_lineno:
            raise NeedsInput(f"{file_path}:{guard.lineno} needs the conditional on one line", NeededInput.SOURCE_CHANGE)
        kept = guard.orelse if absent_when_true else guard.body
        text = ast.get_source_segment(source, kept) or ast.unparse(kept)
        line = source.splitlines(keepends=True)[guard.lineno - 1]
        return SourceSpanEdit.from_replacement_lines(
            file_path=file_path, start_line=guard.lineno, end_line=guard.lineno,
            replacement_lines=(line[: guard.col_offset] + text + line[guard.end_col_offset :],),
            rationale=rationale,
        )


class _NotAGuard(_Guard):
    adapts = object


class _StatementList(ForeignAdapter):
    """A node field read as the statement list it may be."""

    __registry_key__ = "adapts"

    @property
    def statements(self) -> tuple[ast.stmt, ...]:
        return ()


class _ListField(_StatementList):
    adapts = list

    @property
    def statements(self) -> tuple[ast.stmt, ...]:
        return tuple(cast(ast.stmt, statement) for statement in Statement.within(cast(list[object], self.node)))


class _OtherField(_StatementList):
    adapts = object


@dataclass(frozen=True)
class _StatementBlocks:
    """The statement list each statement of a function sits in."""

    block_of: dict[int, tuple[ast.stmt, ...]]

    @classmethod
    def of(cls, function: ast.AST) -> _StatementBlocks:
        block_of: dict[int, tuple[ast.stmt, ...]] = {}
        for node in ast.walk(function):
            for _field, value in ast.iter_fields(node):
                statements = cast(_StatementList, _StatementList.decoded(value)).statements
                block_of.update((id(statement), statements) for statement in statements)
        return cls(block_of)

    def emptied(self, statement: ast.stmt) -> tuple[str, ...]:
        """What replaces a deleted statement: `pass` when its block would be empty."""

        sole = len(self.block_of.get(id(statement), ())) == 1
        return (f"{' ' * statement.col_offset}pass\n",) if sole else ()


class _Slot:
    """Where a call passes the parameter."""

    @abstractmethod
    def passed(self, call: ast.Call, keywords: CallKeywords, name: str) -> ast.expr | None:
        """The argument a call gives the parameter, absent when it gives none."""

    @abstractmethod
    def bound(self) -> _Slot:
        """The slot a bound method call sees, `self` being bound already."""


@dataclass(frozen=True)
class _PositionalSlot(_Slot):
    index: int

    def passed(self, call: ast.Call, keywords: CallKeywords, name: str) -> ast.expr | None:
        named = keywords.by_name.get(name)
        positional = call.args[self.index : self.index + 1]
        return named if named is not None or not positional else positional[0]

    def bound(self) -> _Slot:
        return _PositionalSlot(self.index - 1)


class _KeywordOnlySlot(_Slot):
    def passed(self, call: ast.Call, keywords: CallKeywords, name: str) -> ast.expr | None:
        return keywords.by_name.get(name)

    def bound(self) -> _Slot:
        return self


class _OptionalAnnotation(ForeignAdapter):
    """An annotation read for the type it holds besides `None`."""

    __registry_key__ = "adapts"

    def present(self, source: str) -> str:
        return f": {ast.get_source_segment(source, self.node) or ast.unparse(cast(ast.expr, self.node))}"


class _UnionAnnotation(_OptionalAnnotation):
    adapts = ast.BinOp

    def present(self, source: str) -> str:
        union = cast(ast.BinOp, self.node)
        kept = [side for side in (union.left, union.right) if not spells_none(side)]
        return f": {ast.unparse(kept[0])}" if len(kept) == 1 else super().present(source)


class _SubscriptAnnotation(_OptionalAnnotation):
    adapts = ast.Subscript

    def present(self, source: str) -> str:
        subscript = cast(ast.Subscript, self.node)
        if ExpressionReference.decoded(subscript.value).terminal_name == "Optional":
            return f": {ast.unparse(subscript.slice)}"
        return super().present(source)


class _NoAnnotation(_OptionalAnnotation):
    adapts = type(None)

    def present(self, source: str) -> str:
        return ""


class _OtherAnnotation(_OptionalAnnotation):
    adapts = object


@dataclass(frozen=True, kw_only=True)
class RequireParameterOperation(RepositorySourceReprovedOperation):
    """Make `parameter_name` required: remove its `= None` default and `| None` from its
    annotation, keep only the present branch of each `if p is None` / `if p is not None`
    and of each `x if p is not None else y`, and prove every call passes a value.

    Refused when a caller omits the parameter, passes the literal `None`, or splats
    arguments over it; when the function reads the parameter's absence any other way;
    when a positional parameter after it keeps a default; or, for a method, when an
    override declares it too."""

    parameter_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        _target_id, target, node = self.target_node_from_context(snapshot)
        function = next(FunctionDefinition.within((node,)), None)
        if function is None:
            raise NeedsInput(f"{target.qualname!r} is not a function", NeededInput.SOURCE_CHANGE)
        where = f"{target.file_path}:{function.lineno} `{target.qualname}`"
        slot, argument, default = self._located(function, where)
        source = snapshot.sources_by_file_path[target.file_path]
        geometry = SourceTextGeometry(source)
        blocks = _StatementBlocks.of(cast(ast.AST, function))
        rationale = self.rationale_text(f"`{self.parameter_name}` is never None: keep its present branch.")
        edits: list[NominalSourceEdit] = [self._signature_edit(target.file_path, source, argument, default)]
        for guard, absent_when_true in self._guards(function, where):
            edits.append(guard.edit(target.file_path, source, geometry, blocks, absent_when_true, rationale))
        self._require_every_call_passes(snapshot, target.file_path, target.qualname, function, slot)
        return tuple(edits)

    def _located(self, function: FunctionDefinition, where: str) -> tuple[_Slot, ast.arg, ast.expr]:
        """Where calls pass the parameter, its node, and its default."""

        arguments = function.args
        positional = (*arguments.posonlyargs, *arguments.args)
        defaults = (_NO_DEFAULT,) * (len(positional) - len(arguments.defaults)) + tuple(arguments.defaults)
        for index, (argument, default) in enumerate(zip(positional, defaults)):
            if argument.arg == self.parameter_name:
                if any(value is not _NO_DEFAULT for value in defaults[index + 1 :]):
                    raise NeedsInput(
                        f"{where} needs {self.parameter_name!r} keyword-only or moved after "
                        "the positional parameters that keep defaults",
                        NeededInput.SOURCE_CHANGE,
                    )
                return _PositionalSlot(index), argument, self._none_default(default, where)
        for argument, keyword_default in zip(arguments.kwonlyargs, arguments.kw_defaults):
            if argument.arg == self.parameter_name:
                return _KeywordOnlySlot(), argument, self._none_default(keyword_default or _NO_DEFAULT, where)
        raise NeedsInput(f"{where} declares no parameter {self.parameter_name!r}", NeededInput.SOURCE_CHANGE)

    def _none_default(self, default: ast.expr, where: str) -> ast.expr:
        if not spells_none(default):
            raise NeedsInput(
                f"{where}: {self.parameter_name!r} has no `= None` default to remove",
                NeededInput.SOURCE_CHANGE,
            )
        return default

    def _signature_edit(self, file_path: str, source: str, argument: ast.arg, default: ast.expr) -> NominalSourceEdit:
        """`p: X | None = None` becomes `p: X`."""

        if argument.lineno != default.end_lineno:
            raise NeedsInput(
                f"{file_path}:{argument.lineno} needs `{self.parameter_name}` and its default on one line",
                NeededInput.SOURCE_CHANGE,
            )
        line = source.splitlines(keepends=True)[argument.lineno - 1]
        kept = cast(_OptionalAnnotation, _OptionalAnnotation.decoded(argument.annotation)).present(source)
        return SourceSpanEdit.from_replacement_lines(
            file_path=file_path,
            start_line=argument.lineno,
            end_line=argument.lineno,
            replacement_lines=(line[: argument.col_offset] + self.parameter_name + kept + line[default.end_col_offset :],),
            rationale=self.rationale_text(f"`{self.parameter_name}` is required."),
        )

    def _guards(self, function: FunctionDefinition, where: str) -> tuple[tuple[_Guard, bool], ...]:
        """Every conditional testing the parameter against None; any other read of its
        absence, or a rebinding of it, refuses."""

        guards: list[tuple[_Guard, bool]] = []
        tests: set[int] = set()
        nodes = tuple(ast.walk(cast(ast.AST, function)))
        for node in nodes:
            guard = cast(_Guard, _Guard.decoded(node))
            absent = guard.absent_when_true(self.parameter_name)
            if absent is not None:
                guards.append((guard, absent))
                tests.add(id(guard.test_node()))
        for node in nodes:
            test = _none_test(node)
            if test.absent_when_true(self.parameter_name) is not None and id(node) not in tests:
                raise NeedsInput(
                    f"{where} line {test.line} reads whether {self.parameter_name!r} is None "
                    "outside an `if`; rewrite it first",
                    NeededInput.SOURCE_CHANGE,
                )
        for name in parameter_body_names(cast(ast.FunctionDef, function), self.parameter_name):
            if not LoadContextProbe.is_load_context(name.ctx):
                raise NeedsInput(f"{where} line {name.lineno} rebinds {self.parameter_name!r}", NeededInput.SOURCE_CHANGE)
        return tuple(guards)

    def _require_every_call_passes(
        self,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        qualname: str,
        function: FunctionDefinition,
        slot: _Slot,
    ) -> None:
        if "." in qualname:
            class_qualname, _method = qualname.rsplit(".", 1)
            source_class = ResolvedClassTarget.from_rewrite_target(
                snapshot, SourceRewriteTarget(file_path=file_path, qualname=class_qualname)
            )
            answered = AnsweredMethod(snapshot, source_class, cast(ast.FunctionDef, function))
            answered.require_sole_dispatch(f"making {self.parameter_name!r} required")
            calls = tuple((cast(ast.Call, call.node), call.where) for call in answered.answering_calls())
            slot = slot.bound()
        else:
            module = snapshot.module_import_graph.required_module_name_for_file_path(file_path)
            symbol = f"{module}.{qualname}"
            calls = tuple(
                (call, f"{parsed.file_path}:{call.lineno}")
                for parsed in snapshot.parsed_modules
                for _index, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call)
                if ModuleNominalBindingAuthority(parsed).qualified_name_at(call.func, line=call.lineno) == symbol
            )
        for call, where in calls:
            keywords = CallKeywords.of(call.keywords)
            passed = slot.passed(call, keywords, self.parameter_name)
            if any(StarredArgument.within(call.args)) or (passed is None and keywords.splats):
                raise NeedsInput(f"{where} splats arguments over {self.parameter_name!r}", NeededInput.PROOF)
            if passed is None:
                raise NeedsInput(f"{where} omits {self.parameter_name!r}", NeededInput.SOURCE_CHANGE)
            if spells_none(passed):
                raise NeedsInput(f"{where} passes None for {self.parameter_name!r}", NeededInput.SOURCE_CHANGE)
