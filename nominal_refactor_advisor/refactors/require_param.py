from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
import ast
from abc import abstractmethod
from dataclasses import dataclass
from typing import cast
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, LoadContextProbe
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import Include, NominalSourceEdit, SourceNodeSpan, SourceSpanEdit, SourceTextGeometry
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.foreign_family import FunctionDefinition, IfStatement, StarredArgument, Statement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod
from nominal_refactor_advisor.refactors.parameter_rename import parameter_body_names
from nominal_refactor_advisor.relocation_observations import spells_none
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty
_NO_DEFAULT: ast.expr = ast.Constant(value=Ellipsis)
'Stands in for the default a parameter does not declare.'

class _IdentityOperator(ForeignAdapter):
    __registry_key__ = 'adapts'
    absent_when_true = ConstantProperty[bool | None](None)
_IsOperator = declare_member('_IsOperator', (_IdentityOperator,), adapts=ast.Is, absent_when_true=ConstantProperty[bool | None](True))
_IsNotOperator = declare_member('_IsNotOperator', (_IdentityOperator,), adapts=ast.IsNot, absent_when_true=ConstantProperty[bool | None](False))
_OtherOperator = declare_member('_OtherOperator', (_IdentityOperator,), adapts=object)

class _NoneTest(ForeignAdapter):
    __registry_key__ = 'adapts'
    def absent_when_true(self, name: str) -> bool | None: return None
    @property
    def line(self) -> int: return cast(ast.expr, self.node).lineno

_ComparisonTest = declare_member('_ComparisonTest', (_NoneTest,), adapts=ast.Compare, absent_when_true=lambda self, name: None if len((compare := cast(ast.Compare, self.node)).ops) != 1 or ExpressionReference.decoded(compare.left).identifier != name or (not spells_none(compare.comparators[0])) else None if (operator := _IdentityOperator.decoded(compare.ops[0])) is None else operator.absent_when_true)
_OtherTest = declare_member('_OtherTest', (_NoneTest,), adapts=object)

def _none_test(node: object) -> _NoneTest: return cast(_NoneTest, _NoneTest.decoded(node))

class _Guard(ForeignAdapter):
    __registry_key__ = 'adapts'
    def absent_when_true(self, name: str) -> bool | None: return None
    def edit(self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: StatementBlocks, absent_when_true: bool, rationale: str) -> NominalSourceEdit: raise NeedsInput(f'{file_path}: only conditionals are guards', NeededInput.OPERATION)
    def test_node(self) -> ast.expr | None: return None

_ConditionalGuard = declare_member('_ConditionalGuard', (_Guard,), absent_when_true=lambda self, name: _none_test(cast(ast.If, self.node).test).absent_when_true(name), test_node=lambda self: cast(ast.If, self.node).test, edit=abstractmethod(lambda self, file_path, source, geometry, blocks, absent_when_true, rationale: None))

class _IfStatementGuard(_ConditionalGuard):
    adapts = ast.If
    def edit(self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: StatementBlocks, absent_when_true: bool, rationale: str) -> NominalSourceEdit:
        guard = cast(ast.If, self.node)
        lines = source.splitlines(keepends=True)
        if any((lines[nested.lineno - 1].lstrip().startswith('elif') for nested in IfStatement.within(guard.orelse[:1]))):
            raise NeedsInput(f'{file_path}:{guard.lineno} needs its `elif` chain split first', NeededInput.SOURCE_CHANGE)
        kept = guard.orelse if absent_when_true else guard.body
        span = geometry.node_line_span(SourceNodeSpan(guard, Include))
        replacement: tuple[str, ...] = blocks.emptied(guard)
        if kept:
            first = geometry.node_line_span(SourceNodeSpan(kept[0], Include))
            last = geometry.node_line_span(SourceNodeSpan(kept[-1], Include))
            shift = kept[0].col_offset - guard.col_offset
            replacement = tuple((line[shift:] if line.strip() else line for line in lines[first.start_line - 1:last.end_line]))
        return SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=span.start_line, end_line=span.end_line, replacement_lines=replacement, rationale=rationale)

class _ConditionalExpressionGuard(_ConditionalGuard):
    adapts = ast.IfExp
    def edit(self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: StatementBlocks, absent_when_true: bool, rationale: str) -> NominalSourceEdit:
        if (guard := cast(ast.IfExp, self.node)).lineno != guard.end_lineno: raise NeedsInput(f'{file_path}:{guard.lineno} needs the conditional on one line', NeededInput.SOURCE_CHANGE)
        kept = guard.orelse if absent_when_true else guard.body
        text = ast.get_source_segment(source, kept) or ast.unparse(kept)
        line = source.splitlines(keepends=True)[guard.lineno - 1]
        return SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=guard.lineno, end_line=guard.lineno, replacement_lines=(line[:guard.col_offset] + text + line[guard.end_col_offset:],), rationale=rationale)
_NotAGuard = declare_member('_NotAGuard', (_Guard,), adapts=object)

class _StatementList(ForeignAdapter):
    __registry_key__ = 'adapts'
    statements = ConstantProperty(())
_ListField = declare_member('_ListField', (_StatementList,), adapts=list, statements=property(lambda self: tuple((cast(ast.stmt, statement) for statement in Statement.within(cast(list[object], self.node))))))
_OtherField = declare_member('_OtherField', (_StatementList,), adapts=object)

@dataclass(frozen=True)
class StatementBlocks:
    block_of: dict[int, tuple[ast.stmt, ...]]
    @classmethod
    def of(cls, function: ast.AST) -> StatementBlocks:
        block_of: dict[int, tuple[ast.stmt, ...]] = {}
        for node in ast.walk(function):
            for _field, value in ast.iter_fields(node):
                statements = cast(_StatementList, _StatementList.decoded(value)).statements
                block_of.update(((id(statement), statements) for statement in statements))
        return cls(block_of)
    def emptied(self, statement: ast.stmt) -> tuple[str, ...]: return (f"{' ' * statement.col_offset}pass\n",) if len(self.block_of.get(id(statement), ())) == 1 else ()

_Slot = declare_member('_Slot', passed=abstractmethod(lambda self, call, keywords, name: None), bound=abstractmethod(lambda self: None))

@dataclass(frozen=True)
class _PositionalSlot(_Slot):
    index: int
    def passed(self, call: ast.Call, keywords: CallKeywords, name: str) -> ast.expr | None:
        named = keywords.by_name.get(name)
        positional = call.args[self.index:self.index + 1]
        return named if named is not None or not positional else positional[0]
    def bound(self) -> _Slot: return _PositionalSlot(self.index - 1)
_KeywordOnlySlot = declare_member('_KeywordOnlySlot', (_Slot,), passed=lambda self, call, keywords, name: keywords.by_name.get(name), bound=lambda self: self)

class _OptionalAnnotation(ForeignAdapter):
    __registry_key__ = 'adapts'
    def present(self, source: str) -> str: return f': {ast.get_source_segment(source, self.node) or ast.unparse(cast(ast.expr, self.node))}'

class _UnionAnnotation(_OptionalAnnotation):
    adapts = ast.BinOp
    def present(self, source: str) -> str:
        union = cast(ast.BinOp, self.node)
        return f': {ast.unparse(kept[0])}' if len((kept := [side for side in (union.left, union.right) if not spells_none(side)])) == 1 else super().present(source)

class _SubscriptAnnotation(_OptionalAnnotation):
    adapts = ast.Subscript
    def present(self, source: str) -> str: return f': {ast.unparse(subscript.slice)}' if ExpressionReference.decoded((subscript := cast(ast.Subscript, self.node)).value).terminal_name == 'Optional' else super().present(source)
_NoAnnotation = declare_member('_NoAnnotation', (_OptionalAnnotation,), adapts=type(None), present=lambda self, source: '')
_OtherAnnotation = declare_member('_OtherAnnotation', (_OptionalAnnotation,), adapts=object)

@dataclass(frozen=True, kw_only=True)
class RequireParameterOperation(RepositorySourceReprovedOperation):
    parameter_name: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _target_id, target, node = self.target_node_from_context(snapshot)
        if (function := next(FunctionDefinition.within((node,)), None)) is None: raise NeedsInput(f'{target.qualname!r} is not a function', NeededInput.SOURCE_CHANGE)
        where = f'{target.file_path}:{function.lineno} `{target.qualname}`'
        slot, argument, default = self._located(function, where)
        source = snapshot.sources_by_file_path[target.file_path]
        geometry = SourceTextGeometry(source)
        blocks = StatementBlocks.of(cast(ast.AST, function))
        rationale = self.rationale_text(f'`{self.parameter_name}` is never None: keep its present branch.')
        edits: list[NominalSourceEdit] = [self._signature_edit(target.file_path, source, argument, default)]
        edits.extend((guard.edit(target.file_path, source, geometry, blocks, absent_when_true, rationale) for guard, absent_when_true in self._guards(function, where)))
        file_path, qualname, _slot = (target.file_path, target.qualname, slot)
        if '.' in qualname:
            class_qualname, _method = qualname.rsplit('.', 1)
            answered = AnsweredMethod(snapshot, ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=file_path, qualname=class_qualname)), cast(ast.FunctionDef, function))
            answered.require_sole_dispatch(f'making {self.parameter_name!r} required')
            calls = tuple(((cast(ast.Call, call.node), call.where) for call in answered.answering_calls()))
            _slot = _slot.bound()
        else:
            symbol = f'{snapshot.module_import_graph.required_module_name_for_file_path(file_path)}.{qualname}'
            calls = tuple(((call, f'{parsed.file_path}:{call.lineno}') for parsed in snapshot.parsed_modules for _index, call in parsed.syntax_index.indexed_nodes_of_type(ast.Call) if ModuleNominalBindingAuthority(parsed).qualified_name_at(call.func, line=call.lineno) == symbol))
        for call, _where in calls:
            keywords = CallKeywords.of(call.keywords)
            passed = _slot.passed(call, keywords, self.parameter_name)
            NeedsInput.fail_if(any(StarredArgument.within(call.args)) or (passed is None and keywords.splats), f'{_where} splats arguments over {self.parameter_name!r}', NeededInput.PROOF)
            NeedsInput.fail_if(passed is None, f'{_where} omits {self.parameter_name!r}', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(spells_none(passed), f'{_where} passes None for {self.parameter_name!r}', NeededInput.SOURCE_CHANGE)
        return tuple(edits)
    def _located(self, function: FunctionDefinition, where: str) -> tuple[_Slot, ast.arg, ast.expr]:
        arguments = function.args
        positional = (*arguments.posonlyargs, *arguments.args)
        defaults = (_NO_DEFAULT,) * (len(positional) - len(arguments.defaults)) + tuple(arguments.defaults)
        for index, (argument, default) in enumerate(zip(positional, defaults)):
            if argument.arg == self.parameter_name:
                NeedsInput.fail_if(any((value is not _NO_DEFAULT for value in defaults[index + 1:])), f'{where} needs {self.parameter_name!r} keyword-only or moved after the positional parameters that keep defaults', NeededInput.SOURCE_CHANGE)
                return (_PositionalSlot(index), argument, self._none_default(default, where))
        for argument, keyword_default in zip(arguments.kwonlyargs, arguments.kw_defaults):
            if argument.arg == self.parameter_name: return (_KeywordOnlySlot(), argument, self._none_default(keyword_default or _NO_DEFAULT, where))
        raise NeedsInput(f'{where} declares no parameter {self.parameter_name!r}', NeededInput.SOURCE_CHANGE)
    def _none_default(self, default: ast.expr, where: str) -> ast.expr:
        NeedsInput.fail_if(not spells_none(default), f'{where}: {self.parameter_name!r} has no `= None` default to remove', NeededInput.SOURCE_CHANGE)
        return default
    def _signature_edit(self, file_path: str, source: str, argument: ast.arg, default: ast.expr) -> NominalSourceEdit:
        if argument.lineno != default.end_lineno: raise NeedsInput(f'{file_path}:{argument.lineno} needs `{self.parameter_name}` and its default on one line', NeededInput.SOURCE_CHANGE)
        line = source.splitlines(keepends=True)[argument.lineno - 1]
        return SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=argument.lineno, end_line=argument.lineno, replacement_lines=(line[:argument.col_offset] + self.parameter_name + cast(_OptionalAnnotation, _OptionalAnnotation.decoded(argument.annotation)).present(source) + line[default.end_col_offset:],), rationale=self.rationale_text(f'`{self.parameter_name}` is required.'))
    def _guards(self, function: FunctionDefinition, where: str) -> tuple[tuple[_Guard, bool], ...]:
        guards: list[tuple[_Guard, bool]] = []
        tests: set[int] = set()
        nodes = tuple(ast.walk(cast(ast.AST, function)))
        for node in nodes:
            if (absent := (guard := cast(_Guard, _Guard.decoded(node))).absent_when_true(self.parameter_name)) is not None:
                guards.append((guard, absent))
                tests.add(id(guard.test_node()))
        for node in nodes:
            if (test := _none_test(node)).absent_when_true(self.parameter_name) is not None and id(node) not in tests:
                raise NeedsInput(f'{where} line {test.line} reads whether {self.parameter_name!r} is None outside an `if`; rewrite it first', NeededInput.SOURCE_CHANGE)
        for name in parameter_body_names(cast(ast.FunctionDef, function), self.parameter_name):
            if not LoadContextProbe.is_load_context(name.ctx): raise NeedsInput(f'{where} line {name.lineno} rebinds {self.parameter_name!r}', NeededInput.SOURCE_CHANGE)
        return tuple(guards)
