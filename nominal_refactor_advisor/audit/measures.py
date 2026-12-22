from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
from nominal_refactor_advisor.foreign_family import CallExpression
import collections
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from typing import ClassVar
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.audit.lexical import ModuleScope

MechanismOwners = declare_member('MechanismOwners', (ABC,), owns_mechanism=abstractmethod(lambda self, path: None))

MeasuredRevisions = declare_member('MeasuredRevisions', (ABC,), measure=abstractmethod(lambda self, rev, path: None))

Measure = declare_member('Measure', (Family, ABC), _kwds={'root': True})

class NodeCount(Measure, ABC):
    node_types: ClassVar[tuple[type[ast.AST], ...]]
    weight: ClassVar[int] = 0          # contribution to a file's ranking score
    @classmethod
    @abstractmethod
    def occurrences(cls, node: ast.AST) -> int: """This node's contribution, excluding its descendants."""
    @classmethod
    def admits(cls, repo: MechanismOwners, path: str) -> bool: return True

Headline = declare_member('Headline', (NodeCount, ABC))

class WholeModule(NodeCount, ABC):
    node_types = (ast.Module,)
    @classmethod
    def occurrences(cls, node: ast.AST) -> int:
        match node:
            case ast.Module(): return cls.module_occurrences(node)
        return 0
    @classmethod
    @abstractmethod
    def module_occurrences(cls, module: ast.Module) -> int: """The whole module's count."""

@lru_cache(maxsize=4)
def parsed(source: bytes, filename: str) -> ast.Module: return ast.parse(source, filename)

@lru_cache(maxsize=4)
def scoped(source: bytes, filename: str) -> ModuleScope: return ModuleScope(parsed(source, filename), filename)

PatternMeasure = declare_member('PatternMeasure', (NodeCount,), occurrences=classmethod(lambda cls, node: int(cls.matches(node))), matches=classmethod(abstractmethod(lambda cls, node: None)))

ForeignAttributeProbe = declare_member('ForeignAttributeProbe', (NodeCount,), attribute=staticmethod(abstractmethod(lambda node: None)), occurrences=classmethod(lambda cls, node: int((attribute := cls.attribute(node)) is not None and (not _is_self(attribute.value)))))

class ForeignNegation(ForeignAttributeProbe, Measure):
    node_types = (ast.UnaryOp,)
    @staticmethod
    def attribute(node: ast.AST) -> ast.Attribute | None:
        match node:
            case ast.UnaryOp(op=ast.Not(), operand=ast.Attribute() as attribute): return attribute
        return None

def _is_self(node: ast.expr) -> bool:
    match node:
        case ast.Name(id='self'): return True
    return False

class LiteralKeyGet(PatternMeasure):
    weight = 1
    node_types = CallExpression.members
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Attribute(attr='get'), args=[ast.Constant(value=str()), *_]): return True
        return False

class StringEquality(NodeCount):
    weight = 1
    node_types = (ast.Compare,)
    @classmethod
    def occurrences(cls, node: ast.AST) -> int:
        match node:
            case ast.Compare(ops=ops, comparators=comparators): return sum((1 for op, cmp in zip(ops, comparators) if isinstance(op, (ast.Eq, ast.NotEq)) and _is_string_constant(cmp)))
        return 0

class IsinstanceCall(PatternMeasure):
    weight = 1
    node_types = CallExpression.members
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Name(id='isinstance')): return True
        return False

class AttributeByName(PatternMeasure):
    weight = 3
    node_types = CallExpression.members
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Name(id='getattr' | 'hasattr'), args=[_, ast.Constant(value=str()), *_]): return True
        return False

class GetattrDefault(PatternMeasure):
    weight = 3
    node_types = CallExpression.members
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Name(id='getattr'), args=[_, ast.Constant(value=str()), _]): return True
        return False

class JsonLoads(PatternMeasure):
    node_types = CallExpression.members
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name(id='json'), attr='loads')): return True
        return False

class LongFunction(PatternMeasure):
    node_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    lines: ClassVar[int] = 100
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.FunctionDef(lineno=start, end_lineno=int() as end) | ast.AsyncFunctionDef(lineno=start, end_lineno=int() as end): return end - start + 1 > cls.lines
        return False

ClassDefinition = declare_member('ClassDefinition', (PatternMeasure,), node_types=(ast.ClassDef,), matches=classmethod(lambda cls, node: True))

class AbstractBase(PatternMeasure):
    node_types = (ast.ClassDef,)
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.ClassDef(bases=bases): return any((_base_name(base) in ('ABC', 'Protocol') for base in bases))
        return False

def _is_string_constant(node: ast.AST) -> bool:
    match node:
        case ast.Constant(value=str()): return True
    return False

def _base_name(node: ast.AST) -> str:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name): return name
    return ''

@dataclass
class Tally:
    counts: collections.Counter = field(default_factory=collections.Counter)
    code_lines: int = 0
    def __add__(self, other: Tally) -> Tally:
        counts = collections.Counter(self.counts)
        counts.update(other.counts)        # Counter's + would drop negative totals; changes can be negative
        return Tally(counts, self.code_lines + other.code_lines)
    def __sub__(self, other: Tally) -> Tally:
        counts = collections.Counter(self.counts)
        counts.subtract(other.counts)
        return Tally(counts, self.code_lines - other.code_lines)
    def __getitem__(self, measure: type[Measure]) -> int: return self.counts[measure]
    def density(self, measure: type[Measure]) -> float: return 1000 * self.counts[measure] / max(self.code_lines, 1)
    def score(self) -> int: return sum(measure.weight * count for measure, count in self.counts.items())
    def headline(self) -> float: return sum(self.density(measure) for measure in Headline.members())
    def as_record(self, measures: tuple[type[Measure], ...]) -> dict[str, int]: return {measure.family_name: self.counts[measure] for measure in measures} | {"code_lines": self.code_lines}

ParseOutcome = declare_record('ParseOutcome', [('path', 'str'), ('code_lines', 'int')], _bases=(ABC,), namespace={'measured': lambda self: (), 'unparsed': lambda self: (), 'record_measure_attribution': lambda self, origin, foundation, attribution, args, path: None})

@dataclass(frozen=True)
class Measured(ParseOutcome):
    tally: Tally
    def measured(self) -> tuple[Measured, ...]: return (self,)
    def record_measure_attribution(self, origin, foundation, attribution, args, path): attribution.record(origin, origin.kind(args.refactor_branches), self, foundation)

@dataclass(frozen=True)
class Unparsed(ParseOutcome):
    error: str
    def unparsed(self) -> tuple[Unparsed, ...]: return (self,)
    def record_measure_attribution(self, origin, foundation, attribution, args, path): attribution.unparsed.append(path)

def code_lines(text: str) -> int: return sum((1 for line in text.splitlines() if line.strip() and (not line.lstrip().startswith('#'))))

@dataclass(frozen=True)
class NodeTable:
    measures: tuple[type[NodeCount], ...]
    by_node: dict[type[ast.AST], tuple[type[NodeCount], ...]]
    @classmethod
    def of_family(cls) -> NodeTable:
        measures = NodeCount.members()
        table: dict[type[ast.AST], list[type[NodeCount]]] = collections.defaultdict(list)
        for measure in measures:
            for node_type in measure.node_types: table[node_type].append(measure)
        return cls(measures, {node_type: tuple(found) for node_type, found in table.items()})
    def measure(self, owners: MechanismOwners, path: str, text: str) -> ParseOutcome:
        lines = code_lines(text)
        try: tree = ast.parse(text)
        except SyntaxError as error: return Unparsed(path, lines, str(error))
        tally = Tally(code_lines=lines)
        for node in ast.walk(tree):
            for measure in self.by_node.get(type(node), ()):
                if measure.admits(owners, path): tally.counts[measure] += measure.occurrences(node)
        return Measured(path, lines, tally)

def interpreter() -> str: return sys.version.split()[0]
