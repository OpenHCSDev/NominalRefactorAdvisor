from __future__ import annotations
import ast
import collections
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import ClassVar
from nominal_refactor_advisor.audit.family import Family, snake_case
from nominal_refactor_advisor.audit.lexical import ModuleScope

@dataclass(frozen=True, kw_only=True)
class MechanismOwners(ABC):
    def owns_mechanism(self, path): return self._fn_owns_mechanism(path)
    _fn_owns_mechanism: object = None

class Measure(Family, ABC, root=True): pass

class NodeCount(Measure, ABC):
    node_types: ClassVar[tuple[type[ast.AST], ...]]
    weight: ClassVar[int] = 0          # contribution to a file's ranking score
    @classmethod
    @abstractmethod
    def occurrences(cls, node: ast.AST) -> int: """This node's contribution, excluding its descendants."""
    @classmethod
    def admits(cls, repo: MechanismOwners, path: str) -> bool: return True

class Headline(NodeCount, ABC): pass

class WholeModule(NodeCount, ABC):
    node_types = (ast.Module,)
    @classmethod
    def occurrences(cls, node: ast.AST) -> int:
        return cls.module_occurrences(node) if isinstance(node, ast.Module) else 0
    @classmethod
    @abstractmethod
    def module_occurrences(cls, module: ast.Module) -> int: """The whole module's count."""

@lru_cache(maxsize=4)
def parsed(source: bytes, filename: str) -> ast.Module: return ast.parse(source, filename)

@lru_cache(maxsize=4)
def scoped(source: bytes, filename: str) -> ModuleScope: return ModuleScope(parsed(source, filename), filename)

class PatternMeasure(NodeCount):
    @classmethod
    def occurrences(cls, node): return int(cls.matches(node))
    @classmethod
    @abstractmethod
    def matches(cls, node): return None

class ForeignAttributeProbe(NodeCount):
    @staticmethod
    @abstractmethod
    def attribute(node): return None
    @classmethod
    def occurrences(cls, node): return int((attribute := cls.attribute(node)) is not None and (not _is_self(attribute.value)))

@dataclass(frozen=True)
class NodeMeasureSpec(NodeCount, abstract=True):
    name: str
    node_types: tuple[type[ast.AST], ...]
    occurrences_fn: Callable[[ast.AST], int]
    weight: int = 0
    admits_fn: Callable[[MechanismOwners, str], bool] | None = None
    lines: int = 100
    def __post_init__(self) -> None:
        object.__setattr__(self, '__name__', self.name)
        object.__setattr__(self, 'family_name', snake_case(self.name))
        Measure._declared.append(self)  # type: ignore[arg-type]
    def occurrences(self, node: ast.AST) -> int: return self.occurrences_fn(node)
    def admits(self, repo: MechanismOwners, path: str) -> bool: return True if self.admits_fn is None else self.admits_fn(repo, path)

def _is_self(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id == 'self'

def _is_string_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)

def _base_name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ''

def _foreign_negation_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Attribute) and not _is_self(node.operand.value))

def _literal_key_get_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and bool(node.args) and _is_string_constant(node.args[0]))

def _string_eq_occ(node: ast.AST) -> int:
    return sum(1 for op, cmp in zip(node.ops, node.comparators) if isinstance(op, (ast.Eq, ast.NotEq)) and _is_string_constant(cmp)) if isinstance(node, ast.Compare) else 0

def _isinstance_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'isinstance')

def _attr_by_name_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2 and _is_string_constant(node.args[1]))

def _getattr_default_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'getattr' and len(node.args) == 3 and _is_string_constant(node.args[1]))

def _json_loads_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'json' and node.func.attr == 'loads')

def _long_function_occ(node: ast.AST) -> int:
    return int(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and isinstance(node.end_lineno, int) and (node.end_lineno - node.lineno + 1 > 100))

def _abstract_base_occ(node: ast.AST) -> int:
    return int(isinstance(node, ast.ClassDef) and any(_base_name(base) in ('ABC', 'Protocol') for base in node.bases))

ForeignNegation = NodeMeasureSpec('ForeignNegation', (ast.UnaryOp,), _foreign_negation_occ)
LiteralKeyGet = NodeMeasureSpec('LiteralKeyGet', (ast.Call,), _literal_key_get_occ, weight=1)
StringEquality = NodeMeasureSpec('StringEquality', (ast.Compare,), _string_eq_occ, weight=1)
IsinstanceCall = NodeMeasureSpec('IsinstanceCall', (ast.Call,), _isinstance_occ, weight=1)
AttributeByName = NodeMeasureSpec('AttributeByName', (ast.Call,), _attr_by_name_occ, weight=3)
GetattrDefault = NodeMeasureSpec('GetattrDefault', (ast.Call,), _getattr_default_occ, weight=3)
JsonLoads = NodeMeasureSpec('JsonLoads', (ast.Call,), _json_loads_occ)
LongFunction = NodeMeasureSpec('LongFunction', (ast.FunctionDef, ast.AsyncFunctionDef), _long_function_occ)
ClassDefinition = NodeMeasureSpec('ClassDefinition', (ast.ClassDef,), lambda _n: 1)
AbstractBase = NodeMeasureSpec('AbstractBase', (ast.ClassDef,), _abstract_base_occ)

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

@dataclass(frozen=True)
class ParseOutcome(ABC):
    path: str
    code_lines: int
    def measured(self): return ()
    def unparsed(self): return ()
    def record_measure_attribution(self, origin, foundation, attribution, args, path): return None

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
