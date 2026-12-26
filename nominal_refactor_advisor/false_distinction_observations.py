from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family, restating_site
from nominal_refactor_advisor.ast_tools import collected_family
from nominal_refactor_advisor.ast_tools import _site_items_have_sites
import ast
import builtins
import io
import re
import tokenize
import unicodedata
import weakref
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from types import EllipsisType
from typing import Any, ClassVar, cast
from nominal_refactor_advisor.builtin_calls import BuiltinCall, BuiltinCallName
from nominal_refactor_advisor.runtime_subclasses import runtime_subclasses
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule, ParsedModuleSet, ParsedModuleSetFact, PythonModuleParseContext, PythonSourcePathDiscovery, PythonSourcePathPolicy, walk_function_body_nodes
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.cache_checkout import lexical_absolute_path
from nominal_refactor_advisor.class_index import BoundNominalReference, CompactClassFamilyIndex, CompactNominalBinding, CompactNominalBindingKind
from nominal_refactor_advisor.codemod_foreign_family_source import RewrittenLineFit
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteModule
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection
from dataclasses import KW_ONLY
from functools import partial
StatementList = Sequence[ast.stmt]
ScopeNode = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef

def same_code(left: Sequence[ast.AST], right: Sequence[ast.AST]) -> bool: return len(left) == len(right) and all((ast.dump(one) == ast.dump(other) for one, other in zip(left, right)))

def node_source(geometry: SourceTextGeometry, node: ast.AST) -> str:
    start, end = geometry.required_node_offsets(node)
    return geometry.source[start:end]

def evaluates_without_effect(node: ast.AST) -> bool:
    match node:
        case ast.Name() | ast.Constant(): return True
        case ast.Attribute(value=value): return evaluates_without_effect(value)
        case ast.Compare(left=left, ops=ops, comparators=comparators): return all((isinstance(op, (ast.Is, ast.IsNot)) for op in ops)) and all(map(evaluates_without_effect, (left, *comparators)))
        case ast.BoolOp(values=values) | ast.Tuple(elts=values): return all(map(evaluates_without_effect, values))
        case ast.UnaryOp(op=ast.Not(), operand=operand): return evaluates_without_effect(operand)
        case ast.Call(func=callee, args=arguments, keywords=[]) if any((name.is_callee(callee) for name in BuiltinCallName.type_test_names())): return all(map(evaluates_without_effect, arguments))
    return False

def matches_without_effect(pattern: ast.pattern) -> bool:
    match pattern:
        case ast.MatchAs(pattern=None) | ast.MatchSingleton(): return True
        case ast.MatchAs(pattern=ast.pattern() as inner): return matches_without_effect(inner)
        case ast.MatchOr(patterns=patterns): return all(map(matches_without_effect, patterns))
        case ast.MatchClass(cls=cls, patterns=patterns, kwd_patterns=keywords): return evaluates_without_effect(cls) and all(map(matches_without_effect, (*patterns, *keywords)))
    return False

def captures_names(pattern: ast.pattern) -> bool:
    for node in ast.walk(pattern):
        match node:
            case ast.MatchAs(name=str()) | ast.MatchStar(name=str()) | ast.MatchMapping(rest=str()): return True
    return False

@dataclass(frozen=True)
class Scope:
    body: list[ast.stmt]
    @cached_property
    def nodes(self) -> tuple[ast.AST, ...]: return walk_function_body_nodes(self.body)
    def ladder_heads(self) -> Iterator[ast.If]:
        continuations = {id(node.orelse[0]) for node in self.nodes if isinstance(node, ast.If) and IfLadderArms.continues(node)}
        for node in self.nodes:
            if isinstance(node, ast.If) and (id(node) not in continuations): yield node
    def blocks(self) -> Iterator[StatementList]:
        yield self.body
        for node in self.nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
            for _name, value in ast.iter_fields(node):
                if isinstance(value, list) and value and isinstance(value[0], ast.stmt): yield value
    @classmethod
    def of_module(cls, module: ast.Module) -> Iterator[Scope]:
        yield cls(module.body)
        pending: list[list[ast.stmt]] = [module.body]
        while pending:
            for stmt in pending.pop():
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    yield cls(stmt.body)
                    pending.append(stmt.body)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    if stmt.orelse: pending.append(stmt.orelse)
                    pending.append(stmt.body)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)): pending.append(stmt.body)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    if stmt.finalbody: pending.append(stmt.finalbody)
                    if stmt.orelse: pending.append(stmt.orelse)
                    pending.extend((handler.body for handler in reversed(stmt.handlers)))
                    pending.append(stmt.body)
                elif isinstance(stmt, ast.Match): pending.extend((case.body for case in reversed(stmt.cases)))

@dataclass(frozen=True)
class IdenticalArms(ABC):
    node: ast.stmt | ast.expr
    @property
    @abstractmethod
    def tests(self) -> tuple[ast.expr, ...]: raise NotImplementedError
    @abstractmethod
    def collapsed(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement: raise NotImplementedError
    def refusals(self) -> Iterator[str]:
        for test in self.tests:
            if not evaluates_without_effect(test): yield f'evaluating `{ast.unparse(test)}` can have an effect'
    def collapse(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement:
        if (refusals := tuple(self.refusals())): raise ValueError(f"Branch at line {self.node.lineno}: {'; '.join(refusals)}")
        return self.collapsed(geometry)
    @classmethod
    def in_scope(cls, scope: Scope) -> Iterator[IdenticalArms]:
        for head in scope.ladder_heads(): yield from IfLadderArms.found(head)
        for node in scope.nodes:
            match node:
                case ast.IfExp(body=arm, orelse=other) if same_code([arm], [other]): yield ConditionalExpressionArms(node)
                case ast.Match(): yield from MatchArms.found(node)
        for statements in scope.blocks(): yield from FallThroughArms.found(statements)

@dataclass(frozen=True)
class StatementArms(IdenticalArms, ABC):
    node: ast.If | ast.Match
    @property
    @abstractmethod
    def kept(self) -> StatementList: raise NotImplementedError
    def collapsed(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement:
        node, kept = (self.node, self.kept)
        start, end = geometry.line_span_offsets(node.lineno, node.end_lineno or node.lineno)
        if (indentation := geometry.lines[node.lineno - 1][:node.col_offset]).strip(): raise ValueError(f'Branch at line {node.lineno} does not begin its own line')
        kept_start = geometry.required_node_offsets(kept[0])[0]
        kept_end = geometry.required_node_offsets(kept[-1])[1]
        if geometry.span_contains_comment(SourceTextSpan(start, kept_start)) or geometry.span_contains_comment(SourceTextSpan(kept_end, end)):
            raise ValueError(f'Collapsing the branch at line {node.lineno} would drop a comment')
        literal_lines = geometry.literal_continuation_lines(node)
        if any((line in literal_lines for line in range(kept[0].lineno + 1, (kept[-1].end_lineno or 0) + 1))):
            raise ValueError(f'The arm at line {kept[0].lineno} holds a multi-line literal whose text dedenting would change')
        step = kept[0].col_offset - node.col_offset
        first, *rest = geometry.source[kept_start:kept_end].split('\n')
        if any((line[:step].strip() for line in rest)): raise ValueError(f'The arm at line {kept[0].lineno} is not indented as a block')
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source='\n'.join((indentation + first, *(line[step:] if line.strip() else '' for line in rest))) + ('\n' if geometry.source[start:end].endswith('\n') else ''))

@dataclass(frozen=True)
class IfLadderArms(StatementArms):
    node: ast.If
    @staticmethod
    def continues(node: ast.If) -> bool: return len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
    @property
    def ladder(self) -> tuple[ast.If, ...]:
        rungs = [self.node]
        while True:
            match rungs[-1].orelse:
                case [ast.If() as rung]: rungs.append(rung)
                case _: return tuple(rungs)
    tests = CollectionAttributeProjection('ladder', 'test')
    kept = AliasProperty[StatementList]('node.body')
    @classmethod
    def found(cls, node: ast.If) -> Iterator[IfLadderArms]:
        if (final := (arms := cls(node)).ladder[-1].orelse) and all((same_code(rung.body, final) for rung in arms.ladder)): yield arms

@dataclass(frozen=True)
class MatchArms(StatementArms):
    node: ast.Match
    @property
    def tests(self) -> tuple[ast.expr, ...]: return (self.node.subject, *self.guards())
    @property
    def kept(self) -> StatementList: return self.node.cases[0].body
    def guards(self) -> Iterator[ast.expr]:
        for case in self.node.cases:
            match case:
                case ast.match_case(guard=ast.expr() as guard): yield guard
    def refusals(self) -> Iterator[str]:
        for case in self.node.cases:
            if not matches_without_effect(case.pattern): yield f'matching `{ast.unparse(case.pattern)}` can have an effect'
        yield from super().refusals()
    @classmethod
    def found(cls, node: ast.Match) -> Iterator[MatchArms]:
        match node.cases[-1]:
            case ast.match_case(pattern=ast.MatchAs(pattern=None, name=None), guard=None) if all((same_code(case.body, node.cases[0].body) and (not captures_names(case.pattern)) for case in node.cases)): yield cls(node)

@dataclass(frozen=True)
class ConditionalExpressionArms(IdenticalArms):
    node: ast.IfExp
    @property
    def tests(self) -> tuple[ast.expr, ...]: return (self.node.test,)
    def collapsed(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement:
        start, end = geometry.required_node_offsets(self.node)
        kept_start, kept_end = geometry.required_node_offsets(self.node.body)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise ValueError(f'Collapsing the conditional at line {self.node.lineno} would drop a comment')
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=geometry.source[kept_start:kept_end])

@dataclass(frozen=True)
class FallThroughArms(IdenticalArms):
    node: ast.If
    @property
    def tests(self) -> tuple[ast.expr, ...]: return (self.node.test,)
    def collapsed(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement:
        node = self.node
        start, end = geometry.line_span_offsets(node.lineno, node.end_lineno or node.lineno)
        if geometry.lines[node.lineno - 1][:node.col_offset].strip(): raise ValueError(f'Branch at line {node.lineno} does not begin its own line')
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise ValueError(f'Deleting the branch at line {node.lineno} would drop a comment')
        if geometry.source[geometry.required_node_offsets(node)[1]:end].strip(): raise ValueError(f'Branch at line {node.lineno} shares its last line')
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source='')
    @classmethod
    def found(cls, statements: StatementList) -> Iterator[FallThroughArms]:
        for statement, following in zip(statements, statements[1:]):
            match statement:
                case ast.If(body=[ast.Return() | ast.Raise() | ast.Continue() | ast.Break()], orelse=[]) if same_code(statement.body, [following]): yield cls(statement)

def _identical_arms_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    index = parsed_module.syntax_index
    node_indices = {id(node): node_index for node_type in (ast.If, ast.IfExp, ast.Match) for node_index, node in index.indexed_nodes_of_type(node_type)}
    for arms in (arms for scope in Scope.of_module(parsed_module.module) for arms in IdenticalArms.in_scope(scope)):
        yield restating_site(parsed_module, arms.node, index.lexical_symbol(node_indices[id(arms.node)]), f'line {arms.node.lineno}', tuple((ast.unparse(test) for test in arms.tests)))
IdenticalArmsSiteFamily = site_family('IdenticalArmsSiteFamily', _identical_arms_site_family_sites)

@dataclass(frozen=True)
class TypeTestRung:
    branch: ast.If
    subject: ast.expr
    classes: tuple[ast.expr, ...]
    @classmethod
    def decoded(cls, branch: ast.If) -> Iterator[TypeTestRung]:
        match branch.test:
            case ast.Call(func=callee, args=[subject, ast.Tuple(elts=classes)], keywords=[]) if BuiltinCallName.ISINSTANCE.is_callee(callee): yield cls(branch, subject, tuple(classes))
            case ast.Call(func=callee, args=[subject, single], keywords=[]) if BuiltinCallName.ISINSTANCE.is_callee(callee): yield cls(branch, subject, (single,))
    body = AliasProperty[StatementList]('branch.body')

@dataclass(frozen=True)
class UndistinguishedTypeArms(ABC):
    rungs: tuple[TypeTestRung, ...]
    _state: tuple[object, ...] = ()
    _fn_merged: object = None
    _fn_collapsed: object = None
    @property
    def merged(self) -> tuple[TypeTestRung, ...]: return self._fn_merged(self)
    def collapsed(self, geometry: SourceTextGeometry, fit: RewrittenLineFit) -> tuple[SourceTextSpanReplacement, ...]: return self._fn_collapsed(self, geometry, fit)
    @property
    def subject(self) -> ast.expr: return self.rungs[0].subject
    @property
    def line(self) -> int: return self.merged[0].branch.lineno
    def refusals(self) -> Iterator[str]:
        for expression in (self.subject, *(tested for rung in self.merged for tested in rung.classes)):
            if not evaluates_without_effect(expression): yield f'evaluating `{ast.unparse(expression)}` can have an effect'
    def collapse(self, geometry: SourceTextGeometry, fit: RewrittenLineFit) -> tuple[SourceTextSpanReplacement, ...]:
        if (refusals := tuple(self.refusals())): raise ValueError(f"Type tests at line {self.line}: {'; '.join(refusals)}")
        return self.collapsed(geometry, fit)
    @staticmethod
    def deleted(geometry: SourceTextGeometry, rung: TypeTestRung) -> SourceTextSpanReplacement:
        if not geometry.lines[(line := rung.branch.lineno) - 1].lstrip().startswith('elif '): raise ValueError(f'The rung at line {line} is not written as `elif`')
        start, end = geometry.line_span_offsets(line, rung.body[-1].end_lineno or line)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise ValueError(f'Deleting the rung at line {line} would drop a comment')
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source='')
    @staticmethod
    def distinct_prefix(rungs: tuple[TypeTestRung, ...], final: StatementList) -> int:
        distinct = len(rungs)
        for rung in reversed(rungs):
            if not (final and same_code(rung.body, final)): break
            distinct -= 1
        return distinct
    @staticmethod
    def body_of(item: tuple[int, TypeTestRung]) -> tuple[str, ...]: return tuple((ast.dump(statement) for statement in item[1].body))
    @classmethod
    def in_ladder(cls, node: ast.If) -> Iterator[UndistinguishedTypeArms]:
        ladder = IfLadderArms(node).ladder
        if len((rungs := tuple((rung for branch in ladder for rung in TypeTestRung.decoded(branch))))) < 2 or len(rungs) != len(ladder) or (not all((same_code([rung.subject], [rungs[0].subject]) for rung in rungs))) or (not (distinct := cls.distinct_prefix(rungs, ladder[-1].orelse))):
            return
        if distinct < len(rungs): yield TypeArmsLikeElse(rungs, distinct)
        for _body, group in groupby(enumerate(rungs[:distinct]), key=cls.body_of):
            if len((indices := [index for index, _rung in group])) > 1: yield AdjacentTypeArms(rungs, indices[0], indices[-1])
    @classmethod
    def in_scope(cls, scope: Scope) -> Iterator[UndistinguishedTypeArms]:
        for head in scope.ladder_heads(): yield from cls.in_ladder(head)

def _adjacenttypearms_merged(self) -> tuple[TypeTestRung, ...]: return self.rungs[self._state[0]:self._state[1] + 1]
def _adjacenttypearms_collapsed(self, geometry: SourceTextGeometry, fit: RewrittenLineFit) -> tuple[SourceTextSpanReplacement, ...]:
    start, end = geometry.required_node_offsets(self.merged[0].branch.test)
    return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=fit.fitted(f"isinstance({node_source(geometry, self.subject)}, ({', '.join((node_source(geometry, tested) for rung in self.merged for tested in rung.classes))}))", start, end)), *(self.deleted(geometry, rung) for rung in self.merged[1:]))
def AdjacentTypeArms(rungs, first: int, last: int) -> UndistinguishedTypeArms: return UndistinguishedTypeArms(rungs=rungs, _state=(first, last), _fn_merged=_adjacenttypearms_merged, _fn_collapsed=_adjacenttypearms_collapsed)
def _typearmslikeelse_merged(self): return self.rungs[self._state[0]:]
def _typearmslikeelse_collapsed(self, geometry, fit): return tuple((self.deleted(geometry, rung) for rung in self.merged))
def TypeArmsLikeElse(rungs, first: int) -> UndistinguishedTypeArms: return UndistinguishedTypeArms(rungs=rungs, _state=(first,), _fn_merged=_typearmslikeelse_merged, _fn_collapsed=_typearmslikeelse_collapsed)

def _undistinguished_type_arms_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    index = parsed_module.syntax_index
    node_indices = {id(node): node_index for node_index, node in index.indexed_nodes_of_type(ast.If)}
    for arms in (arms for scope in Scope.of_module(parsed_module.module) for arms in UndistinguishedTypeArms.in_scope(scope)):
        branch = arms.merged[0].branch
        yield restating_site(parsed_module, branch, index.lexical_symbol(node_indices[id(branch)]), f'line {branch.lineno}', tuple((ast.unparse(tested) for rung in arms.merged for tested in rung.classes)))
UndistinguishedTypeArmsSiteFamily = site_family('UndistinguishedTypeArmsSiteFamily', _undistinguished_type_arms_site_family_sites)

class ExceptionMatcherCall(StrEnum):
    RAISES = 'raises'
    ASSERT_RAISES = 'assertRaises'
    ASSERT_RAISES_REGEX = 'assertRaisesRegex'
    @classmethod
    def catches_with(cls, call: ast.AST, argument: ast.AST) -> bool:
        match call:
            case ast.Call(func=callee, args=[first, *_]) if first is argument: return ExpressionReference.decoded(callee).terminal_name in set(cls)
        return False

class NameUseKind(StrEnum):
    CONSTRUCT = 'construct'
    RAISE = 'raise'
    CATCH = 'catch'
    READ_IDENTITY = 'read_identity'
    OTHER = 'other'
    @classmethod
    def of(cls, node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> NameUseKind:
        match (parent := parents.get(node)):
            case ast.Call(func=callee) if callee is node: return cls.CONSTRUCT
            case ast.Raise(exc=raised) if raised is node: return cls.RAISE
            case ast.Tuple() if cls.caught(parent, parents): return cls.CATCH
            case _ if cls.caught(node, parents): return cls.CATCH
        return cls.OTHER
    @staticmethod
    def caught(node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> bool:
        match parents.get(node):
            case ast.ExceptHandler(type=classes) if classes is node: return True
            case ast.Call() as call: return ExceptionMatcherCall.catches_with(call, node)
        return False
    @classmethod
    def only_builds(cls) -> frozenset[NameUseKind]: return frozenset((cls.CONSTRUCT, cls.RAISE))

def identity_read_of(node: ast.AST, bound: str) -> bool:
    match (BuiltinCall.type_query_subject(node), node):
        case [ast.Name(id=read), _]: return read == bound
        case [None, ast.Attribute(value=ast.Name(id=read), attr='__class__')]: return read == bound
    return False

def caught_names(caught: ast.expr) -> Iterator[str]:
    match caught:
        case ast.Tuple(elts=elements):
            for element in elements: yield from caught_names(element)
        case ast.Name(id=name) | ast.Attribute(attr=name): yield name

@dataclass(frozen=True)
class NameUse:
    name: str
    kind: NameUseKind
    _IN_MODULE_CACHE: ClassVar[weakref.WeakKeyDictionary[ast.Module, frozenset[NameUse]]] = weakref.WeakKeyDictionary()
    @classmethod
    def in_module(cls, parsed_module: ParsedModule) -> frozenset[NameUse]:
        if (cached := cls._IN_MODULE_CACHE.get(parsed_module.module)) is not None: return cached
        uses = frozenset((cls(name, kind) for name, kind, _line in cls.spellings(parsed_module)))
        cls._IN_MODULE_CACHE[parsed_module.module] = uses
        return uses
    @staticmethod
    def spellings(parsed_module: ParsedModule) -> Iterator[tuple[str, NameUseKind, int]]:
        index = parsed_module.syntax_index
        parents = index.parent_by_node
        for _node_index, node in index.indexed_nodes_of_type(ast.Name): yield (node.id, NameUseKind.of(node, parents), node.lineno)
        for _node_index, node in index.indexed_nodes_of_type(ast.Attribute): yield (node.attr, NameUseKind.of(node, parents), node.lineno)
        for _node_index, node in index.indexed_nodes_of_type(ast.Constant):
            if isinstance(node.value, str):
                for word in SPELLED_WORD.findall(node.value): yield (word, NameUseKind.OTHER, node.lineno)
        for _node_index, node in index.indexed_nodes_of_type(ast.alias):
            if node.asname == node.name: yield (node.name, NameUseKind.OTHER, node.lineno)
        for _node_index, node in index.indexed_nodes_of_type(ast.ExceptHandler):
            if isinstance(node.type, ast.expr) and isinstance(node.name, str) and any((identity_read_of(inner, node.name) for inner in ast.walk(node))):
                for name in caught_names(node.type): yield (name, NameUseKind.READ_IDENTITY, node.lineno)
        if '#' in (source := parsed_module.source) and any((SPELLED_WORD.search(line[line.find('#'):]) is not None for line in source.splitlines() if '#' in line)):
            for token in tokenize.generate_tokens(io.StringIO(source).readline):
                if token.type == tokenize.COMMENT:
                    for word in SPELLED_WORD.findall(token.string): yield (word, NameUseKind.OTHER, token.start[0])

@dataclass(frozen=True, kw_only=True)
class SiblingTestFilter(ABC):
    is_empty: bool = False
    _fn_matches: object = None
    def matches(self, path: Path) -> bool:
        if self._fn_matches is not None: return self._fn_matches(path)
        raise NotImplementedError
    def __call__(self): return self
AllSiblingTests = SiblingTestFilter(_fn_matches=lambda path: True)
ALL_SIBLING_TESTS = AllSiblingTests()
EmptySiblingTests = SiblingTestFilter(is_empty=True, _fn_matches=lambda path: False)
EMPTY_SIBLING_TESTS = EmptySiblingTests()

@dataclass(frozen=True)
class MentioningSiblingTests(SiblingTestFilter):
    str_pattern: re.Pattern[str]
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_matches_bytes: object = None
    @classmethod
    def for_names(cls, names: frozenset[str]) -> SiblingTestFilter:
        if not names: return EMPTY_SIBLING_TESTS
        ordered = sorted(names)
        str_pattern = re.compile('|'.join((re.escape(name) for name in ordered)))
        return AsciiMentioningSiblingTests(str_pattern=str_pattern, bytes_pattern=re.compile(b'|'.join((re.escape(name.encode('ascii')) for name in ordered)))) if all((name.isascii() for name in ordered)) else cls(str_pattern=str_pattern)
    def matches_bytes(self, raw: bytes) -> bool: return self._fn_matches_bytes(self, raw) if self._fn_matches_bytes is not None else self._base_matches_bytes(raw)
    def matches(self, path: Path) -> bool:
        if ScanCache.active() is not None: return True if (raw := _cached_sibling_test_bytes(path)) is None else self.matches_bytes(raw)
        try: raw = path.read_bytes()
        except OSError: return True
        return self.matches_bytes(raw)
    def _base_matches_bytes(self, raw: bytes) -> bool:
        try: text = raw.decode('utf-8')
        except UnicodeDecodeError: return True
        return True if self.str_pattern.search(text) is not None else self.str_pattern.search(unicodedata.normalize('NFKC', text)) is not None

@ScanCache.cached
def _cached_sibling_test_bytes(path: Path) -> bytes | None:
    try: return path.read_bytes()
    except OSError: return None

def AsciiMentioningSiblingTests(str_pattern, bytes_pattern: re.Pattern[bytes], *, is_empty=False) -> MentioningSiblingTests: return MentioningSiblingTests(is_empty=is_empty, str_pattern=str_pattern, _state=(bytes_pattern,), _fn_matches_bytes=lambda self, raw: self._state[0].search(raw) is not None if raw.isascii() else self._base_matches_bytes(raw))
@ScanCache.cached
def _repository_test_paths(root: Path, pyproject: Path | None) -> tuple[Path, ...]: return tuple((path for path in PythonSourcePathDiscovery(root, PythonSourcePathPolicy(include_tests=True)).paths() if PythonSourcePathPolicy.is_test_path(path.relative_to(root)) and DeclaredRoot.nearest_pyproject(path) == pyproject))

@ScanCache.cached
def _cached_sibling_test_name_uses(root: Path, path: Path) -> frozenset[NameUse]: return frozenset() if not (parsed := PythonModuleParseContext.for_root(root, source_policy=PythonSourcePathPolicy(include_tests=True)).parsed_source_paths((path,))) else NameUse.in_module(parsed[0])

@dataclass(frozen=True)
class SiblingTestModules(ParsedModuleSetFact):
    modules: tuple[ParsedModule, ...]
    @classmethod
    def under(cls, sources: Iterable[tuple[str, str]], held: frozenset[Path]=frozenset(), *, test_filter: SiblingTestFilter=ALL_SIBLING_TESTS) -> SiblingTestModules:
        if test_filter.is_empty: return cls(())
        policy = PythonSourcePathPolicy(include_tests=True)
        modules: list[ParsedModule] = []
        repositories = cls.repositories(sources)
        active_cache = ScanCache.active() is not None
        for root, pyproject in sorted(repositories):
            if (paths := tuple((path for path in (_repository_test_paths(root, pyproject) if active_cache else tuple((path for path in PythonSourcePathDiscovery(root, policy).paths() if PythonSourcePathPolicy.is_test_path(path.relative_to(root)) and DeclaredRoot.nearest_pyproject(path) == pyproject))) if path.resolve() not in held and test_filter.matches(path)))):
                modules.extend(PythonModuleParseContext.for_root(root, source_policy=policy).parsed_source_paths(paths))
        return cls(tuple(modules))
    @classmethod
    def repositories(cls, sources: Iterable[tuple[str, str]]) -> frozenset[tuple[Path, Path | None]]:
        seen: set[tuple[str, str]] = set()
        found: set[tuple[Path, Path | None]] = set()
        for import_root, file_path in sources:
            if (parent_key := (import_root, str(Path(file_path).parent))) not in seen:
                seen.add(parent_key)
                found.add(cls.repository(Path(import_root), Path(file_path)))
        return frozenset(found)
    @staticmethod
    def repository(import_root: Path, file_path: Path) -> tuple[Path, Path | None]: return (import_root.resolve(), None) if (pyproject := DeclaredRoot.nearest_pyproject(file_path)) is None else (pyproject.parent, pyproject)
    @staticmethod
    def _relative_under_root(lexical_path: Path, resolved_path: Path, root: Path) -> Path:
        if resolved_path.is_relative_to((resolved_root := root.resolve())): return resolved_path.relative_to(resolved_root)
        lexical_root = lexical_absolute_path(root)
        return lexical_abs.relative_to(lexical_root) if (lexical_abs := lexical_absolute_path(lexical_path)).is_relative_to(lexical_root) else parent_resolved.relative_to(resolved_root) if (parent_resolved := (lexical_abs.parent.resolve() / lexical_abs.name)).is_relative_to(resolved_root) else lexical_abs
    @classmethod
    def holds(cls, parsed_module: ParsedModule) -> bool: return PythonSourcePathPolicy.is_test_path(cls._relative_under_root(parsed_module.path, Path(parsed_module.resolved_file_path), parsed_module.module_path_identity.declared_import_root))
    @classmethod
    def repository_test(cls, parsed_module: ParsedModule) -> bool:
        resolved = Path(parsed_module.resolved_file_path)
        root, _pyproject = cls.repository(Path(parsed_module.module_path_identity.declared_import_root), parsed_module.path)
        return PythonSourcePathPolicy.is_test_path(cls._relative_under_root(parsed_module.path, resolved, root))
    @classmethod
    def beside(cls, modules: ParsedModuleSet, *, test_filter: SiblingTestFilter=ALL_SIBLING_TESTS) -> SiblingTestModules:
        return cls((*tuple((module for module in modules if cls.holds(module))), *cls.under(((str(module.module_path_identity.declared_import_root), module.file_path) for module in modules), frozenset((Path(module.resolved_file_path) for module in modules)), test_filter=test_filter).modules))
    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> SiblingTestModules: return cls.beside(modules)
SPELLED_WORD = re.compile('(?<![\\w])[A-Z]\\w*')
BUILTIN_EXCEPTION_NAMES = frozenset((exception.__name__ for exception in (BaseException, *runtime_subclasses(BaseException)) if vars(builtins).get(exception.__name__) is exception))
'Every exception class the interpreter defines, by the name code spells it with.'

@dataclass(frozen=True)
class EmptySubclass:
    node: ast.ClassDef
    base: ast.Name
    @classmethod
    def decoded(cls, node: ast.AST) -> Iterator[EmptySubclass]:
        match node:
            case ast.ClassDef(bases=[ast.Name() as base], keywords=[], decorator_list=[], body=body) if all((cls.is_filler(statement) for statement in body)): yield cls(node, base)
    @staticmethod
    def is_filler(statement: ast.stmt) -> bool:
        match statement:
            case ast.Pass() | ast.Expr(value=ast.Constant(value=str() | EllipsisType())): return True
        return False
    name = AliasProperty[str]('node.name')
@dataclass(frozen=True)
class EmptySubclassSiteModule(RestatingSiteModule):
    import_root: str
    file_path: str
    uses: tuple[NameUse, ...] = ()
def _empty_subclass_site_family_collect(parsed_module):
    return [EmptySubclassSiteModule(module_name=parsed_module.module_name, sites=tuple((RestatingSite(parsed_module.file_path, subclass.node.lineno, subclass.name, subclass.name, (f'{parsed_module.module_name}.{subclass.name}', subclass.base.id)) for statement in parsed_module.module.body if not SiblingTestModules.holds(parsed_module) for subclass in EmptySubclass.decoded(statement))), uses=tuple(sorted(NameUse.in_module(parsed_module), key=attrgetter('name', 'kind'))), import_root=str(parsed_module.module_path_identity.declared_import_root), file_path=parsed_module.file_path)]
EmptySubclassSiteFamily = collected_family('EmptySubclassSiteFamily', _empty_subclass_site_family_collect, item_type=EmptySubclassSiteModule, report_presence_predicate=_site_items_have_sites)
@dataclass(frozen=True)
class _EmptySubclassBaseline:
    by_path: dict[str, EmptySubclassSiteModule]
    pair_counts: dict[tuple[str, NameUseKind], int]
    kinds_by_name: dict[str, frozenset[NameUseKind]]
    held: frozenset[Path]
    repositories: tuple[tuple[Path, Path | None], ...]
    test_paths_by_repo: tuple[tuple[Path, tuple[Path, ...]], ...]

@ScanCache.cached
def _base_empty_subclass_slot() -> list[_EmptySubclassBaseline | None]: return [None]

def _build_empty_subclass_baseline(modules: Sequence[EmptySubclassSiteModule]) -> _EmptySubclassBaseline:
    pair_counts: dict[tuple[str, NameUseKind], int] = defaultdict(int)
    kinds: dict[str, set[NameUseKind]] = defaultdict(set)
    held_set: set[Path] = set()
    repositories_set = SiblingTestModules.repositories(((module.import_root, module.file_path) for module in modules))
    for module in modules:
        held_set.add(Path(module.file_path).resolve())
        seen_pairs: set[tuple[str, NameUseKind]] = set()
        for use in module.uses:
            if (pair := (use.name, use.kind)) not in seen_pairs:
                seen_pairs.add(pair)
                pair_counts[pair] += 1
                kinds[use.name].add(use.kind)
    held = frozenset(held_set)
    repositories = tuple(sorted(repositories_set))
    return _EmptySubclassBaseline(by_path={m.file_path: m for m in modules}, pair_counts=dict(pair_counts), kinds_by_name={name: frozenset(found) for name, found in kinds.items()}, held=held, repositories=repositories, test_paths_by_repo=tuple(((root, tuple((path for path in _repository_test_paths(root, pyproject) if path.resolve() not in held))) for root, pyproject in repositories)))

@dataclass(frozen=True)
class EmptySubclassIndex:
    class_index: CompactClassFamilyIndex
    kinds_by_name: Mapping[str, frozenset[NameUseKind]]
    bases_by_symbol: Mapping[str, str]
    @classmethod
    def from_projection_groups(cls, projections_by_family: dict[type[CollectedFamily[Any]], Sequence[object]], *, class_index: CompactClassFamilyIndex | None=None) -> EmptySubclassIndex:
        class_index = CompactClassFamilyIndex.from_projection_groups(projections_by_family) if class_index is None else class_index
        modules = EmptySubclassSiteFamily.modules_in(projections_by_family)
        if ScanCache.active() is not None:
            if (base := (slot := _base_empty_subclass_slot())[0]) is None and len(modules) >= 20:
                base = _build_empty_subclass_baseline(modules)
                slot[0] = base
            if base is not None:
                base_by_path = base.by_path
                changed_mods: list[EmptySubclassSiteModule] = []
                added_paths = False
                cur_paths: set[str] = set()
                for mod in modules:
                    cur_paths.add(mod.file_path)
                    if (old_mod := base_by_path.get(mod.file_path)) is mod: continue
                    if old_mod is None:
                        added_paths = True
                        changed_mods.append(mod)
                    elif old_mod.uses != mod.uses: changed_mods.append(mod)
                removed_paths = frozenset() if len(cur_paths) == len(base_by_path) and (not added_paths) else frozenset((p for p in base_by_path if p not in cur_paths))
                if len(changed_mods) + len(removed_paths) <= 64:
                    if not changed_mods and (not removed_paths):
                        prod_kinds: dict[str, frozenset[NameUseKind]] = base.kinds_by_name
                    else:
                        delta_counts: dict[tuple[str, NameUseKind], int] = defaultdict(int)
                        affected_names: set[str] = set()
                        for path in removed_paths:
                            for pair in {(u.name, u.kind) for u in base_by_path[path].uses}:
                                delta_counts[pair] -= 1
                                affected_names.add(pair[0])
                        for mod in changed_mods:
                            old_mod = base_by_path.get(mod.file_path)
                            old_pairs = {(u.name, u.kind) for u in old_mod.uses} if old_mod is not None else set()
                            new_pairs = {(u.name, u.kind) for u in mod.uses}
                            for pair in old_pairs - new_pairs:
                                delta_counts[pair] -= 1
                                affected_names.add(pair[0])
                            for pair in new_pairs - old_pairs:
                                delta_counts[pair] += 1
                                affected_names.add(pair[0])
                        if affected_names:
                            prod_kinds = dict(base.kinds_by_name)
                            base_counts = base.pair_counts
                            for name in affected_names:
                                if (live := frozenset((kind for kind in NameUseKind if base_counts.get((name, kind), 0) + delta_counts.get((name, kind), 0) > 0))): prod_kinds[name] = live
                                else: prod_kinds.pop(name, None)
                        else: prod_kinds = base.kinds_by_name
                    production_index = cls(class_index, prod_kinds, {})
                    if not (candidates := [site for module in modules for site in module.sites if any(production_index.undistinguished_base(site.detail[0], site.group))]): return production_index
                    watched = frozenset((name for site in candidates for name in (site.group, *cls.ancestor_names((site.detail[0], *class_index.ancestor_symbols(site.detail[0]))))))
                    test_filter = MentioningSiblingTests.for_names(watched)
                    if not added_paths and (not removed_paths): test_paths_by_repo = base.test_paths_by_repo
                    else:
                        held = frozenset((Path(module.file_path).resolve() for module in modules))
                        test_paths_by_repo = tuple(((root, tuple((path for path in _repository_test_paths(root, pyproject) if path.resolve() not in held))) for root, pyproject in sorted(SiblingTestModules.repositories(((module.import_root, module.file_path) for module in modules)))))
                    extra_kinds: dict[str, set[NameUseKind]] = defaultdict(set)
                    for root, test_paths in test_paths_by_repo:
                        for path in test_paths:
                            if test_filter.matches(path):
                                for use in _cached_sibling_test_name_uses(root, path):
                                    if use.name in watched: extra_kinds[use.name].add(use.kind)
                    if extra_kinds:
                        merged_kinds = dict(prod_kinds)
                        for name, added in extra_kinds.items(): merged_kinds[name] = merged_kinds.get(name, frozenset()) | added
                    else: merged_kinds = prod_kinds
                    return replace((index := cls(class_index, merged_kinds, {})), bases_by_symbol={site.detail[0]: base_sym for site in candidates for base_sym in index.undistinguished_base(site.detail[0], site.group)})
        kinds: dict[str, set[NameUseKind]] = defaultdict(set)
        for module in modules:
            for use in module.uses: kinds[use.name].add(use.kind)
        production_index = cls(class_index, {name: frozenset(found) for name, found in kinds.items()}, {})
        if not (candidates := [site for module in modules for site in module.sites if any(production_index.undistinguished_base(site.detail[0], site.group))]): return production_index
        watched = frozenset((name for site in candidates for name in (site.group, *cls.ancestor_names((site.detail[0], *class_index.ancestor_symbols(site.detail[0]))))))
        if ScanCache.active() is not None:
            test_filter = MentioningSiblingTests.for_names(watched)
            held = frozenset((Path(module.file_path).resolve() for module in modules))
            for root, pyproject in sorted(SiblingTestModules.repositories(((module.import_root, module.file_path) for module in modules))):
                for path in _repository_test_paths(root, pyproject):
                    if path.resolve() not in held and test_filter.matches(path):
                        for use in _cached_sibling_test_name_uses(root, path):
                            if use.name in watched: kinds[use.name].add(use.kind)
        else:
            for test_module in SiblingTestModules.under(((module.import_root, module.file_path) for module in modules), frozenset((Path(module.file_path).resolve() for module in modules)), test_filter=MentioningSiblingTests.for_names(watched)).modules:
                for use in NameUse.in_module(test_module):
                    if use.name in watched: kinds[use.name].add(use.kind)
        return replace((index := cls(class_index, {name: frozenset(found) for name, found in kinds.items()}, {})), bases_by_symbol={site.detail[0]: base for site in candidates for base in index.undistinguished_base(site.detail[0], site.group)})
    def undistinguished_base(self, symbol: str, name: str) -> Iterator[str]:
        if (indexed := self.class_index.classes_by_symbol.get(symbol)) is None or not self.only_built(symbol, name): return
        match indexed.resolved_base_symbols:
            case []: yield indexed.declared_base_names[0]
            case [base] if not self.abstract(base) and (not self.is_unconstructed_polymorphic_base(self.class_index, base, symbol, self.kinds_by_name)): yield base
    @staticmethod
    def is_unconstructed_polymorphic_base(class_index: CompactClassFamilyIndex, base: str, symbol: str, kinds_by_name: Mapping[str, frozenset[NameUseKind]]) -> bool:
        if base not in class_index.classes_by_symbol or kinds_by_name.get(base.rpartition('.')[2], frozenset()) & NameUseKind.only_builds(): return False
        excluded = frozenset((symbol, *class_index.descendant_symbols(symbol)))
        for descendant in class_index.descendant_symbols(base):
            if descendant not in excluded and (other := class_index.classes_by_symbol.get(descendant)) is not None and (bool(other.body_declarations) or other.direct_base_count > 1 or bool(other.class_keyword_names)):
                return True
        return False
    def only_built(self, symbol: str, name: str) -> bool:
        lineage = (symbol, *self.class_index.ancestor_symbols(symbol))
        return self.class_index.symbols_by_simple_name.get(name) == (symbol,) and self.kinds_by_name.get(name, frozenset()) <= NameUseKind.only_builds() and all(map(self.closed_and_unregistered, lineage)) and (not self.is_exception(lineage)) and (not any((NameUseKind.READ_IDENTITY in self.kinds_by_name.get(ancestor, frozenset()) for ancestor in self.ancestor_names(lineage))))
    @staticmethod
    def ancestor_names(lineage: tuple[str, ...]) -> Iterator[str]:
        for symbol in lineage[1:]: yield symbol.rpartition('.')[2]
    def closed_and_unregistered(self, symbol: str) -> bool:
        return False if (indexed := self.class_index.classes_by_symbol.get(symbol)) is None else sum((1 for reference in indexed.base_references if self.builtin(reference))) + len(indexed.resolved_base_symbols) == len(indexed.base_references) and (not indexed.declares_autoregister_meta) and (not indexed.is_registration_authority) and (not indexed.registry_facts.stores_subclass) and (not indexed.metaclass_names) and (not indexed.class_keyword_names)
    @staticmethod
    def builtin(reference: object) -> bool:
        match reference:
            case BoundNominalReference(root_binding=CompactNominalBinding(kind=CompactNominalBindingKind.BUILTIN)): return True
        return False
    def is_exception(self, lineage: tuple[str, ...]) -> bool: return any((reference.simple_name in BUILTIN_EXCEPTION_NAMES and reference.names_builtin((builtins.__name__, reference.simple_name)) for symbol in lineage if (indexed := self.class_index.classes_by_symbol.get(symbol)) is not None for reference in indexed.base_references))
    def abstract(self, symbol: str) -> bool: return (indexed := self.class_index.classes_by_symbol[symbol]).is_abstract or bool(indexed.abstract_method_names)
    def siblings(self, symbol: str) -> tuple[str, ...]:
        base = self.bases_by_symbol[symbol]
        return tuple(sorted((other.rpartition('.')[2] for other, other_base in self.bases_by_symbol.items() if other_base == base and other != symbol)))

@dataclass(frozen=True)
class EnumMemberUse(ABC):
    owner: str
    member: str
    together: tuple[str, ...]
    line: int
    _: KW_ONLY
    _fn_record: object = None
    _fn_refusals: object = None
    def record(self, groups_by_member: dict[str, set[tuple[str, ...]]], alone: set[str]) -> None: self._fn_record(self, groups_by_member, alone)
    def refusals(self, file_path: str, folded: tuple[str, ...]) -> Iterator[str]: return self._fn_refusals(self, file_path, folded)

def _groupedmemberuse_refusals(self, file_path: str, folded: tuple[str, ...]) -> Iterator[str]:
    missing = [other for other in folded if other not in self.together]
    if self.member in folded and missing: yield f"{file_path}:{self.line} names `{self.owner}.{self.member}` without {', '.join((f'`{other}`' for other in missing))}"
def _groupedmemberuse_record(self, groups_by_member, alone): groups_by_member[self.member].add(self.together)
GroupedMemberUse = partial(EnumMemberUse, _fn_record=_groupedmemberuse_record, _fn_refusals=_groupedmemberuse_refusals)
def _lonememberuse_refusals(self, file_path: str, folded: tuple[str, ...]) -> Iterator[str]:
    if self.member in folded: yield f'{file_path}:{self.line} names `{self.owner}.{self.member}` outside a grouped test'
def _lonememberuse_record(self, groups_by_member, alone): alone.add(self.member)
LoneMemberUse = partial(EnumMemberUse, _fn_record=_lonememberuse_record, _fn_refusals=_lonememberuse_refusals)
def spelled_through(member: ast.Attribute, owner: str) -> bool:
    match member.value:
        case ast.Name(id=spelled) | ast.Attribute(attr=spelled): return spelled == owner
    return False

@dataclass(frozen=True)
class MemberGroup(ABC):
    members: tuple[ast.Attribute, ...]
    _: KW_ONLY
    _fn_use: object = None
    _fn_folded: object = None
    def use(self, owner: str, member: ast.Attribute) -> EnumMemberUse: return self._fn_use(owner, member)
    def folded(self, geometry: SourceTextGeometry, owner: str, folded: frozenset[str], file_path: str) -> Iterator[SourceTextSpanReplacement]: return self._fn_folded(self, geometry, owner, folded, file_path)
    def names(self, owner: str) -> tuple[str, ...]: return tuple(sorted({member.attr for member in self.members if spelled_through(member, owner)}))
    @classmethod
    def of(cls, member: ast.Attribute, parents: Mapping[ast.AST, ast.AST]) -> MemberGroup:
        parent = parents.get(member)
        grandparent = None if parent is None else parents.get(parent)
        match (parent, grandparent):
            case [ast.Tuple(elts=elements) | ast.List(elts=elements) | ast.Set(elts=elements), ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[literal])] if literal is parent:
                return GroupedMembers(tuple(cls.members_in(elements)), parent)
            case [ast.MatchValue(), ast.MatchOr(patterns=patterns)]:
                return GroupedMembers(tuple((value for pattern in patterns for value in cls.members_in([pattern.value] if isinstance(pattern, ast.MatchValue) else []))), grandparent)
            case [ast.Compare(ops=[ast.Is()], comparators=[compared]), ast.BoolOp(op=ast.Or(), values=values)] if compared is member and cls.is_identity_chain(values):
                return GroupedMembers(tuple((comparator for value in values for comparator in cls.members_in(cast(ast.Compare, value).comparators))), grandparent)
        return LoneMember((member,))
    @staticmethod
    def members_in(nodes: Sequence[ast.AST]) -> Iterator[ast.Attribute]:
        for node in nodes:
            match node:
                case ast.Attribute(value=ast.Name() | ast.Attribute()): yield node
    @staticmethod
    def is_identity_chain(values: Sequence[ast.expr]) -> bool: return len((subjects := [ast.dump(left) for value in values for left in ([value.left] if isinstance(value, ast.Compare) and isinstance(value.ops[0], ast.Is) and (len(value.ops) == 1) else [])])) == len(values) and len(set(subjects)) == 1

@dataclass(frozen=True)
class GroupedMembers(MemberGroup):
    node: ast.expr | ast.pattern
    def use(self, owner: str, member: ast.Attribute) -> EnumMemberUse: return GroupedMemberUse(owner, member.attr, self.names(owner), member.lineno)
    def folded(self, geometry: SourceTextGeometry, owner: str, folded: frozenset[str], file_path: str) -> Iterator[SourceTextSpanReplacement]:
        if folded.isdisjoint(self.names(owner)): return
        start, end = geometry.required_node_offsets(self.node)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise ValueError(f'{file_path}:{self.node.lineno} folding would drop a comment')
        yield SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=self.source_without(geometry, owner, folded))
    def source_without(self, geometry: SourceTextGeometry, owner: str, folded: frozenset[str]) -> str:
        match self.node:
            case ast.Tuple(elts=elements): return f'({remaining[0]},)' if len((remaining := self.kept(geometry, elements, owner, folded))) == 1 else f"({', '.join(remaining)})"
            case ast.List(elts=elements): return f"[{', '.join(self.kept(geometry, elements, owner, folded))}]"
            case ast.Set(elts=elements): return f"{{{', '.join(self.kept(geometry, elements, owner, folded))}}}"
            case ast.MatchOr(patterns=patterns): return ' | '.join(self.kept(geometry, patterns, owner, folded))
            case ast.BoolOp(values=values): return ' or '.join(self.kept(geometry, values, owner, folded))
        raise ValueError('Folding met a node that is not a grouped test')
    @classmethod
    def kept(cls, geometry: SourceTextGeometry, parts: Sequence[ast.AST], owner: str, folded: frozenset[str]) -> list[str]: return [node_source(geometry, part) for part in parts if not cls.names_folded(part, owner, folded)]
    @staticmethod
    def names_folded(part: ast.AST, owner: str, folded: frozenset[str]) -> bool:
        match part:
            case ast.MatchValue(value=ast.Attribute() as member) | ast.Compare(comparators=[ast.Attribute() as member]) | (ast.Attribute() as member): return member.attr in folded and spelled_through(member, owner)
        return False

def _lonemember_folded(self, geometry: SourceTextGeometry, owner: str, folded: frozenset[str], file_path: str) -> Iterator[SourceTextSpanReplacement]: yield from ()
LoneMember = partial(MemberGroup, _fn_use=lambda owner, member: LoneMemberUse(owner, member.attr, (member.attr,), member.lineno), _fn_folded=_lonemember_folded)
class EnumUseKind(StrEnum):
    MEMBER = 'member'
    TYPE = 'type'
    OTHER = 'other'
    @classmethod
    def of(cls, node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> EnumUseKind:
        match parents.get(node):
            case ast.Attribute(value=owner) if owner is node: return cls.MEMBER
            case ast.arg(annotation=annotation) | ast.AnnAssign(annotation=annotation) if annotation is node: return cls.TYPE
            case ast.FunctionDef(returns=returned) | ast.AsyncFunctionDef(returns=returned) if returned is node: return cls.TYPE
            case ast.Call(func=callee, args=[_, tested]) if tested is node and any((name.is_callee(callee) for name in BuiltinCallName.type_test_names())): return cls.TYPE
        return cls.OTHER
@dataclass(frozen=True)
class EnumClassUse:
    owner: str
    kind: EnumUseKind
    line: int

@dataclass(frozen=True)
class EnumMembers:
    node: ast.ClassDef
    @classmethod
    def decoded(cls, node: ast.AST) -> Iterator[EnumMembers]:
        match node:
            case ast.ClassDef(body=body, decorator_list=[]) if body and all((cls.binds_member(statement) or EmptySubclass.is_filler(statement) for statement in body)): yield cls(node)
    @staticmethod
    def binds_member(statement: ast.stmt) -> bool:
        match statement:
            case ast.Assign(targets=[ast.Name()], value=ast.Constant()): return True
        return False
    @property
    def statements_by_member(self) -> dict[str, ast.stmt]: return {target.id: statement for statement in self.node.body if self.binds_member(statement) for target in cast(ast.Assign, statement).targets if isinstance(target, ast.Name)}
@dataclass(frozen=True)
class EnumUseModule(RestatingSiteModule):
    import_root: str
    file_path: str
    member_uses: tuple[EnumMemberUse, ...] = ()
    class_uses: tuple[EnumClassUse, ...] = ()

def enum_uses(parsed: ParsedModule, owners: Callable[[str], bool]) -> tuple[list[EnumMemberUse], list[EnumClassUse], list[MemberGroup]]:
    syntax_index = parsed.syntax_index
    parents = syntax_index.parent_by_node
    depth_nodes = syntax_index.depth_first_nodes
    by_type = syntax_index.node_indices_by_type
    member_uses: list[EnumMemberUse] = []
    class_uses: list[EnumClassUse] = []
    groups: list[MemberGroup] = []
    for node_index in by_type.get(ast.Attribute, ()):
        if (owner := (val.id if isinstance((val := (node := cast(ast.Attribute, depth_nodes[node_index])).value), ast.Name) else val.attr if isinstance(val, ast.Attribute) else '')) and owners(owner):
            group = MemberGroup.of(node, parents)
            groups.append(group)
            member_uses.append(group.use(owner, node))
        if owners(node.attr): class_uses.append(EnumClassUse(node.attr, EnumUseKind.of(node, parents), node.lineno))
    class_uses.extend((EnumClassUse(node_name.id, EnumUseKind.of(node_name, parents), node_name.lineno) for node_index in by_type.get(ast.Name, ()) if owners((node_name := cast(ast.Name, depth_nodes[node_index])).id)))
    return (member_uses, class_uses, groups)

def _enum_use_site_family_collect(parsed_module: ParsedModule) -> list[EnumUseModule]:
    member_uses, class_uses, _groups = enum_uses(parsed_module, _enum_use_site_family_spelled_like_a_class)
    return [EnumUseModule(module_name=parsed_module.module_name, sites=tuple((RestatingSite(parsed_module.file_path, members.node.lineno, members.node.name, members.node.name, (f'{parsed_module.module_name}.{members.node.name}',)) for statement in parsed_module.module.body if not SiblingTestModules.holds(parsed_module) for members in EnumMembers.decoded(statement))), member_uses=tuple(dict.fromkeys(member_uses)), class_uses=tuple(dict.fromkeys(class_uses)), import_root=str(parsed_module.module_path_identity.declared_import_root), file_path=parsed_module.file_path)]
def _enum_use_site_family_spelled_like_a_class(name: str) -> bool:
    return name[:1].isupper()
EnumUseSiteFamily = collected_family('EnumUseSiteFamily', _enum_use_site_family_collect, item_type=EnumUseModule, report_presence_predicate=_site_items_have_sites)

@dataclass(frozen=True)
class EnumMemberIndex:
    class_index: CompactClassFamilyIndex
    folds: Mapping[str, tuple[tuple[str, ...], ...]]
    @classmethod
    def from_projection_groups(cls, projections_by_family: dict[type[CollectedFamily[Any]], Sequence[object]], *, class_index: CompactClassFamilyIndex | None=None) -> EnumMemberIndex:
        class_index = CompactClassFamilyIndex.from_projection_groups(projections_by_family) if class_index is None else class_index
        modules = EnumUseSiteFamily.modules_in(projections_by_family)
        member_uses: dict[str, list[EnumMemberUse]] = defaultdict(list)
        class_kinds: dict[str, set[EnumUseKind]] = defaultdict(set)
        for module in modules:
            for use in module.member_uses: member_uses[use.owner].append(use)
            for class_use in module.class_uses: class_kinds[class_use.owner].add(class_use.kind)
        if not (candidates := [site for module in modules for site in module.sites if cls.plain_enum(class_index, site.detail[0], site.group) and class_kinds.get(site.group, set()) <= {EnumUseKind.MEMBER, EnumUseKind.TYPE}]):
            return cls(class_index, {})
        watched = frozenset((site.group for site in candidates))
        for test in SiblingTestModules.under(((module.import_root, module.file_path) for module in modules), frozenset((Path(module.file_path).resolve() for module in modules)), test_filter=MentioningSiblingTests.for_names(watched)).modules:
            test_member_uses, test_class_uses, _groups = enum_uses(test, watched.__contains__)
            for use in test_member_uses: member_uses[use.owner].append(use)
            for class_use in test_class_uses: class_kinds[class_use.owner].add(class_use.kind)
        return cls(class_index, {site.detail[0]: found for site in candidates if class_kinds.get(site.group, set()) <= {EnumUseKind.MEMBER, EnumUseKind.TYPE} for found in [cls.undistinguished(member_uses.get(site.group, []))] if found})
    @staticmethod
    def plain_enum(class_index: CompactClassFamilyIndex, symbol: str, name: str) -> bool: return False if (indexed := class_index.classes_by_symbol.get(symbol)) is None or class_index.symbols_by_simple_name.get(name) != (symbol,) else indexed.enum_declaration.plain_enum_declaration(indexed)
    @staticmethod
    def undistinguished(uses: Sequence[EnumMemberUse]) -> tuple[tuple[str, ...], ...]:
        groups_by_member: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        alone: set[str] = set()
        for use in uses: use.record(groups_by_member, alone)
        by_groups: dict[frozenset[tuple[str, ...]], list[str]] = defaultdict(list)
        for member, groups in groups_by_member.items():
            if member not in alone: by_groups[frozenset(groups)].append(member)
        return tuple(sorted((tuple(sorted(members)) for members in by_groups.values() if len(members) > 1)))
