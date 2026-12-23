from __future__ import annotations
import ast
import importlib.util
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from pathlib import Path
from typing import Generic, TypeVar, cast
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.cache_paths import default_parse_cache_dir
from nominal_refactor_advisor.source_identity import STUB_SUFFIX
PACKAGE_STUB = '__init__'
STUB_PROVIDER = 'mypy'
STDLIB_STUBS = Path('typeshed') / 'stdlib'
AnswerT = TypeVar('AnswerT')

@dataclass(frozen=True, kw_only=True)
class StubAnswers(ABC, Generic[AnswerT]):
    def declared_in(self, stub: ParsedModule, qualified: str) -> AnswerT:
        if self._fn_declared_in is not None: return self._fn_declared_in(stub, qualified)
        raise NotImplementedError
    _fn_declared_in: object = None
    _fn_undeclared: object = None
    _fn_unstubbed: object = None
    def undeclared(self, qualified: str) -> AnswerT:
        if self._fn_undeclared is not None: return self._fn_undeclared(qualified)
        raise NotImplementedError
    def unstubbed(self, qualified: str, reason: str) -> AnswerT:
        if self._fn_unstubbed is not None: return self._fn_unstubbed(qualified, reason)
        raise NotImplementedError
    def __call__(self): return self

class StubRoot(ABC):
    @abstractmethod
    def answer(self, qualified: str, answers: StubAnswers[AnswerT]) -> AnswerT: """The answer for the stub module a qualified name lives in, or for its absence."""

@dataclass(frozen=True)
class DecodedStubModule(ParsedModule):
    def __getattr__(self, name: str) -> object:
        if name == 'module':
            tree = cast(ast.Module, _resolve_interpreter_branches(ast.parse(self.source, str(self.path))))
            self.__dict__['module'] = tree
            return tree
        return super().__getattr__(name)

@dataclass(frozen=True)
class InstalledStubRoot(StubRoot):
    directory: Path
    def answer(self, qualified: str, answers: StubAnswers[AnswerT]) -> AnswerT:
        parts = qualified.split('.')
        for end in range(len(parts), 0, -1):
            if (module_name := '.'.join(parts[:end])) in self.stub_paths: return answers.declared_in(self.decoded(module_name), qualified)
        return answers.undeclared(qualified)
    @cached_property
    def stub_paths(self) -> Mapping[str, Path]:
        paths: dict[str, Path] = {}
        for path in self.directory.rglob(f'*{STUB_SUFFIX}'):
            if (parts := path.relative_to(self.directory).with_suffix('').parts)[-1] == PACKAGE_STUB: parts = parts[:-1]
            paths['.'.join(parts)] = path
        return paths
    @sheddable_lru_cache(maxsize=512)
    def decoded(self, module_name: str) -> ParsedModule:
        path = self.stub_paths[module_name]
        source = path.read_text(encoding='utf-8')
        stub = DecodedStubModule(path=path, module_name=module_name, module=cast(ast.Module, None), source=source, family_cache_dir=default_parse_cache_dir() / 'collected-family-v2')
        stub.__dict__.pop('module', None)
        return stub

@dataclass(frozen=True)
class AbsentStubRoot(StubRoot):
    def answer(self, qualified, answers): return answers.unstubbed(qualified, f'no typeshed stubs installed for `{root}`') if (root := qualified.partition('.')[0]) in sys.stdlib_module_names else answers.undeclared(qualified)

@cache
def installed_stub_root() -> StubRoot: return AbsentStubRoot() if (spec := importlib.util.find_spec(STUB_PROVIDER)) is None or not spec.submodule_search_locations else AbsentStubRoot() if not (directory := (Path(next(iter(spec.submodule_search_locations))) / STDLIB_STUBS)).is_dir() else InstalledStubRoot(directory.resolve())

# --- branch resolution -------------------------------------------------------------
VersionTest = Callable[[tuple[int, ...], tuple[int, ...]], bool]
VERSION_TESTS: dict[type[ast.cmpop], VersionTest] = {ast.Lt: lambda running, bound: running < bound, ast.LtE: lambda running, bound: running <= bound, ast.Gt: lambda running, bound: running > bound, ast.GtE: lambda running, bound: running >= bound, ast.Eq: lambda running, bound: running == bound, ast.NotEq: lambda running, bound: running != bound}
PlatformTest = Callable[[str, str], bool]
PLATFORM_TESTS: dict[type[ast.cmpop], PlatformTest] = {ast.Eq: lambda running, named: running == named, ast.NotEq: lambda running, named: running != named}
RUNNING_VERSION: tuple[int, ...] = (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
EITHER = frozenset((True, False))
"""The outcomes of a test on anything but the running interpreter: both."""

def _interpreter_branch_outcomes(test: ast.expr) -> frozenset[bool]:
    match test:
        case ast.BoolOp(op=ast.And(), values=values):
            combined = frozenset((True,))
            for value in values: combined = frozenset((left and right for left in combined for right in _interpreter_branch_outcomes(value)))
            return combined
        case ast.BoolOp(op=ast.Or(), values=values):
            combined = frozenset((False,))
            for value in values: combined = frozenset((left or right for left in combined for right in _interpreter_branch_outcomes(value)))
            return combined
        case ast.UnaryOp(op=ast.Not(), operand=operand): return frozenset((not outcome for outcome in _interpreter_branch_outcomes(operand)))
        case ast.Compare(left=ast.Attribute(value=ast.Name(id='sys'), attr='version_info'), ops=[operator], comparators=[ast.Tuple(elts=items)]) if type(operator) in VERSION_TESTS:
            if len((bound := tuple((item.value for item in items if isinstance(item, ast.Constant) and isinstance(item.value, int))))) == len(items):
                return frozenset((VERSION_TESTS[type(operator)](RUNNING_VERSION[:len(bound)], bound),))
        case ast.Compare(left=ast.Attribute(value=ast.Name(id='sys'), attr='platform'), ops=[operator], comparators=[ast.Constant(value=str() as named)]) if type(operator) in PLATFORM_TESTS:
            return frozenset((PLATFORM_TESTS[type(operator)](sys.platform, named),))
        case ast.Call(func=ast.Attribute(value=ast.Attribute(value=ast.Name(id='sys'), attr='platform'), attr='startswith'), args=[ast.Constant(value=str() as prefix)]):
            return frozenset((sys.platform.startswith(prefix),))
    return EITHER

def _resolve_interpreter_branches(node: ast.AST) -> ast.AST | list[ast.stmt]:
    if isinstance(node, ast.If) and (outcomes := _interpreter_branch_outcomes(node.test)) != EITHER:
        chosen: list[ast.stmt] = []
        for statement in node.body if True in outcomes else node.orelse:
            visited = _resolve_interpreter_branches(statement)
            chosen.extend(visited if isinstance(visited, list) else [cast(ast.stmt, visited)])
        return chosen or [ast.copy_location(ast.Pass(), node)]
    for field, old in ast.iter_fields(node):
        if isinstance(old, list):
            new_list: list[object] = []
            for item in old:
                if isinstance(item, ast.AST):
                    if isinstance((replaced := _resolve_interpreter_branches(item)), list): new_list.extend(replaced)
                    else: new_list.append(replaced)
                else: new_list.append(item)
            old[:] = new_list
        elif isinstance(old, ast.AST): setattr(node, field, _resolve_interpreter_branches(old))
    return node
