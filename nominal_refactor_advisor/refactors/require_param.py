from __future__ import annotations
import ast
from abc import abstractmethod
from dataclasses import dataclass
from typing import cast
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit, SourceTextGeometry
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod
from nominal_refactor_advisor.refactors.parameter_rename import parameter_body_names
from nominal_refactor_advisor.relocation_observations import spells_none
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty
from functools import partial
_NO_DEFAULT: ast.expr = ast.Constant(value=Ellipsis)
'Stands in for the default a parameter does not declare.'

class _IdentityOperator(ForeignAdapter):
    __registry_key__ = 'adapts'
    absent_when_true = ConstantProperty[bool | None](None)
class _IsOperator(_IdentityOperator):
    adapts = ast.Is
    absent_when_true = ConstantProperty[bool | None](True)
class _IsNotOperator(_IdentityOperator):
    adapts = ast.IsNot
    absent_when_true = ConstantProperty[bool | None](False)
class _OtherOperator(_IdentityOperator):
    adapts = object

class _NoneTest(ForeignAdapter):
    __registry_key__ = 'adapts'
    def absent_when_true(self, name: str) -> bool | None: return None
    @property
    def line(self) -> int: return cast(ast.expr, self.node).lineno
class _ComparisonTest(_NoneTest):
    adapts = ast.Compare
    def absent_when_true(self, name: str) -> bool | None:
        return None if len((compare := cast(ast.Compare, self.node)).ops) != 1 or ExpressionReference.decoded(compare.left).identifier != name or (not spells_none(compare.comparators[0])) else None if (operator := _IdentityOperator.decoded(compare.ops[0])) is None else operator.absent_when_true
class _OtherTest(_NoneTest):
    adapts = object

def _none_test(node: object) -> _NoneTest: return cast(_NoneTest, _NoneTest.decoded(node))

class _Guard(ForeignAdapter):
    __registry_key__ = 'adapts'
    def absent_when_true(self, name: str) -> bool | None: return None
    def edit(self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: StatementBlocks, absent_when_true: bool, rationale: str) -> NominalSourceEdit: raise NeedsInput(f'{file_path}: only conditionals are guards', NeededInput.OPERATION)
    def test_node(self) -> ast.expr | None: return None
class _ConditionalGuard(_Guard):
    def absent_when_true(self, name: str) -> bool | None: return _none_test(cast(ast.If, self.node).test).absent_when_true(name)
    def test_node(self) -> ast.expr | None: return cast(ast.If, self.node).test
    @abstractmethod
    def edit(self, file_path: str, source: str, geometry: SourceTextGeometry, blocks: StatementBlocks, absent_when_true: bool, rationale: str) -> NominalSourceEdit: raise NotImplementedError
class _NotAGuard(_Guard):
    adapts = object

class _StatementList(ForeignAdapter):
    __registry_key__ = 'adapts'
    statements = ConstantProperty(())
class _ListField(_StatementList):
    adapts = list
    @property
    def statements(self) -> tuple[ast.stmt, ...]: return tuple((statement for statement in cast(list[object], self.node) if isinstance(statement, ast.stmt)))
class _OtherField(_StatementList):
    adapts = object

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
@dataclass(frozen=True, kw_only=True)
class _Slot:
    def passed(self, call, keywords, name): return self._fn_passed(self, call, keywords, name)
    _state: tuple[object, ...] = ()
    _fn_bound: object = None
    _fn_passed: object = None
    def bound(self): return self._fn_bound(self)

def __positionalslot_bound(self) -> _Slot: return _PositionalSlot(self._state[0] - 1)
def __positionalslot_passed(self, call: ast.Call, keywords: CallKeywords, name: str) -> ast.expr | None:
    named = keywords.by_name.get(name)
    positional = call.args[self._state[0]:self._state[0] + 1]
    return named if named is not None or not positional else positional[0]
def _PositionalSlot(index: int) -> _Slot: return _Slot(_state=(index,), _fn_bound=__positionalslot_bound, _fn_passed=__positionalslot_passed)
_KeywordOnlySlot = partial(_Slot, _fn_bound=lambda self: self, _fn_passed=lambda self, call, keywords, name: keywords.by_name.get(name))

class _OptionalAnnotation(ForeignAdapter):
    __registry_key__ = 'adapts'
    def present(self, source: str) -> str: return f': {ast.get_source_segment(source, self.node) or ast.unparse(cast(ast.expr, self.node))}'
class _NoAnnotation(_OptionalAnnotation):
    adapts = type(None)
    def present(self, source: str) -> str: return ''
class _OtherAnnotation(_OptionalAnnotation):
    adapts = object

@dataclass(frozen=True, kw_only=True)
class RequireParameterOperation(RepositorySourceReprovedOperation):
    parameter_name: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _target_id, target, node = self.target_node_from_context(snapshot)
        NeedsInput.fail_if((function := next(ast_within((node,), FunctionDefinition), None)) is None, f'{target.qualname!r} is not a function', NeededInput.SOURCE_CHANGE)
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
            NeedsInput.fail_if(any(ast_within(call.args, ast.Starred)) or (passed is None and keywords.splats), f'{_where} splats arguments over {self.parameter_name!r}', NeededInput.PROOF)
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
        NeedsInput.fail_if(argument.lineno != default.end_lineno, f'{file_path}:{argument.lineno} needs `{self.parameter_name}` and its default on one line', NeededInput.SOURCE_CHANGE)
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
            NeedsInput.fail_if(not isinstance(name.ctx, ast.Load), f'{where} line {name.lineno} rebinds {self.parameter_name!r}', NeededInput.SOURCE_CHANGE)
        return tuple(guards)
