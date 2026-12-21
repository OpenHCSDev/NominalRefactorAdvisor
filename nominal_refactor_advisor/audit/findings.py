"""The left-rung overlay: debt that family-based detectors (NRA) cannot see.

Each finding class owns its detection, its identity (for comparing against a baseline such
as upstream), and its rendering. Findings shown in detail declare the ``Listed`` capability.
"""
from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import collections
import re
import tomllib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Iterator, Self

from nominal_refactor_advisor.foreign_family import ClassDefinition
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.audit.checkers import GodClassExcess
from nominal_refactor_advisor.audit.dispatch import (
    DispatchMeasure,
    StringDispatch as LiteralDispatch,
    TypeSwitch,
)
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.audit.measures import AttributeByName, LongFunction
from nominal_refactor_advisor.audit.repository import Repository


# ---------------------------------------------------------------- parsed package

def _operand(term: ast.expr) -> ast.expr:
    match term:
        case ast.UnaryOp(op=ast.Not(), operand=inner):
            return inner
    return term


class TermKind(Family, ABC, root=True, affix="Term"):
    pattern: ClassVar[str | None]
    clean_form: ClassVar[str]

    @classmethod
    @abstractmethod
    def matches(cls, term: ast.expr) -> bool: ...

    @staticmethod
    def of(term: ast.expr) -> type[TermKind]:
        target = _operand(term)
        return next(kind for kind in TermKind.members() if kind.matches(target))


class TypeTerm(TermKind):
    pattern = "BOUND-1"
    clean_form = "decode once at the boundary into a type; the checks disappear"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        match term:
            case ast.Call(func=ast.Name(id="isinstance")) | ast.Compare(left=ast.Call(func=ast.Name(id="type"))):
                return True
        return False


def _rooted_at_self(node: ast.expr) -> bool:
    match node:
        case ast.Name(id="self"):
            return True
        case ast.Attribute(value=inner) | ast.Subscript(value=inner) | ast.Call(func=ast.Attribute(value=inner)):
            return _rooted_at_self(inner)
    return False


class AbsenceTerm(TermKind):
    """`x is None`, or the truthiness of another object's attribute: absence encoding a state."""
    pattern = "IDEN-3"
    clean_form = "the owner answers with one property or state; its optional and empty fields stop being probed"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        match term:
            case ast.Compare(ops=[ast.Is() | ast.IsNot()], comparators=[ast.Constant(value=None)]):
                return True
            case ast.Attribute() if not _rooted_at_self(term):
                return True
        return False


class FlagTerm(TermKind):
    """The truthiness of this object's own attribute: an implicit lifecycle kept as flags."""
    pattern = "IMPL-10"
    clean_form = "an explicit lifecycle state that answers the question; the flags go"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        match term:
            case ast.Attribute() if _rooted_at_self(term):
                return True
        return False


class SameValueTerm(TermKind):
    """Two computed values compared: an identity or a captured snapshot, compared piece by piece."""
    pattern = "IDEN-1"
    clean_form = "one identity or snapshot value compared once (a == b); its parts stop being compared by hand"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        match term:
            case ast.Compare(ops=[ast.Eq() | ast.NotEq() | ast.Is() | ast.IsNot()], left=left, comparators=[right]):
                return not isinstance(left, ast.Constant) and not isinstance(right, ast.Constant)
        return False


class PredicateTerm(TermKind):
    """A predicate call: its declaration, not its spelling, determines ownership."""
    pattern = None
    clean_form = "inspect the predicate declarations; existing owner queries may already be correct"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        match term:
            case ast.Call():
                return True
        return False


class LiteralTerm(TermKind):
    pattern = "IMPL-1"
    clean_form = "a family whose members own the case; the literals go"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        match term:
            case ast.Compare(comparators=[ast.Constant(value=str() | int() | float())]):
                return True
            case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[ast.Set() | ast.Tuple() | ast.List()]):
                return True
        return False


class RuleTerm(TermKind):
    pattern = "IMPL-14"
    clean_form = "a rule family; the failed rule names itself"

    @classmethod
    def matches(cls, term: ast.expr) -> bool:
        return True


@dataclass(frozen=True)
class ChainProfile:
    kinds: tuple[tuple[str, int], ...]

    @classmethod
    def of(cls, chain: ast.BoolOp) -> ChainProfile:
        counts = collections.Counter(TermKind.of(term) for term in chain.values)
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].declared_position()))
        return cls(tuple((kind.family_name, count) for kind, count in ordered))

    @property
    def dominant(self) -> type[TermKind]:
        return TermKind.decode(self.kinds[0][0])

    @property
    def lead(self) -> str:
        return self.dominant.pattern or "OPEN: inspect predicate ownership"

    def render(self) -> str:
        return ", ".join(f"{name} {count}" for name, count in self.kinds)


@dataclass
class FunctionFacts(ast.NodeVisitor):
    """What one function reads by key and which literal sets it writes. Collected once per
    function; what it decides case by case is the dispatch measures' (dispatch.py)."""
    node: ast.FunctionDef | ast.AsyncFunctionDef
    qualname: str
    size: int
    keys: dict[str, set[str]] = field(default_factory=lambda: collections.defaultdict(set))
    literal_sets: list[tuple[str, ...]] = field(default_factory=list)
    constructed: set[str] = field(default_factory=set)

    def visit_Compare(self, node: ast.Compare) -> None:
        for op, comparator in zip(node.ops, node.comparators):
            match op, comparator:
                case ast.In() | ast.NotIn(), ast.Set(elts=elements) | ast.Tuple(elts=elements) | ast.List(elts=elements):
                    values = _string_literals(elements)
                    if values:
                        self.literal_sets.append(values)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        match node:
            case ast.Subscript(value=container, slice=ast.Constant(value=str() as key)):
                self.keys[ast.unparse(container)[:30]].add(key)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        match node.func:
            case ast.Name(id=callee) | ast.Attribute(attr=callee):
                self.constructed.add(callee)
        match node:
            case ast.Call(func=ast.Attribute(value=container, attr="get"), args=[ast.Constant(value=str() as key), *_]):
                self.keys[ast.unparse(container)[:30]].add(key)
        self.generic_visit(node)


def _string_literals(elements: list[ast.expr]) -> tuple[str, ...]:
    values = []
    for element in elements:
        match element:
            case ast.Constant(value=str() as value):
                values.append(value)
            case _:
                return ()
    return tuple(sorted(values))


def _entry_points(pyproject: str) -> frozenset[str]:
    match tomllib.loads(pyproject):
        case {"project": {"scripts": dict(scripts)}}:
            return frozenset(target.partition(":")[0] for target in scripts.values())
    return frozenset()


@dataclass(frozen=True)
class Package:
    repo: Repository
    rev: str
    root: str
    modules: tuple[ParsedModule, ...]
    unparsed: tuple[str, ...]

    @classmethod
    def load(cls, repo: Repository, rev: str, root: str) -> Package:
        parent = Path(root).parent
        modules, unparsed = [], []
        for path in sorted(repo.python_paths(rev, root)):
            text = repo.source(rev, path)
            name = PythonModulePathIdentity.import_name_of(Path(path).relative_to(parent))
            try:
                modules.append(ParsedModule(path=Path(path), module_name=name, module=ast.parse(text), source=text))
            except SyntaxError:
                unparsed.append(path)
        return cls(repo, rev, root, tuple(modules), tuple(unparsed))

    @cached_property
    def functions(self) -> dict[str, tuple[FunctionFacts, ...]]:
        facts: dict[str, tuple[FunctionFacts, ...]] = {}
        for module in self.modules:
            collected = []
            for node in ast.walk(module.module):
                match node:
                    case ast.FunctionDef(name=name, lineno=start, end_lineno=int() as end) | \
                         ast.AsyncFunctionDef(name=name, lineno=start, end_lineno=int() as end):
                        visitor = FunctionFacts(node, f"{module.file_path}::{name}", end - start + 1)
                        visitor.generic_visit(node)
                        collected.append(visitor)
            facts[module.file_path] = tuple(collected)
        return facts

    @cached_property
    def class_fields(self) -> dict[str, frozenset[str]]:
        index = {}
        for module in self.modules:
            for node in ast.walk(module.module):
                match node:
                    case ast.ClassDef(name=name, body=body):
                        names = frozenset(ast.unparse(item.target) for item in body if isinstance(item, ast.AnnAssign))
                        if len(names) >= 2:
                            index[f"{module.file_path}::{name}"] = names
        return index

    @cached_property
    def sizes(self) -> dict[str, int]:
        sizes = {}
        for module in self.modules:
            for node in ast.walk(module.module):
                match node:
                    case ast.ClassDef(name=name, lineno=start, end_lineno=int() as end) | \
                         ast.FunctionDef(name=name, lineno=start, end_lineno=int() as end) | \
                         ast.AsyncFunctionDef(name=name, lineno=start, end_lineno=int() as end):
                        sizes[f"{module.file_path}::{name}"] = end - start + 1
        return sizes

    @cached_property
    def imported(self) -> frozenset[str]:
        names: set[str] = set()
        for module in self.modules:
            for node in ast.walk(module.module):
                match node:
                    case ast.Import(names=aliases):
                        names.update(alias.name for alias in aliases)
                    case ast.ImportFrom(module=target, level=level, names=aliases):
                        match module.module_path_identity.resolve_import_from_module(
                                imported_module=target, level=level):
                            case str() as base:
                                names.add(base)
                                names.update(f"{base}.{alias.name}" for alias in aliases)
        return frozenset(names)

    @cached_property
    def entry_points(self) -> frozenset[str]:
        return _entry_points(self.repo.contents(self.rev, "pyproject.toml").decode())

    @cached_property
    def all_text(self) -> str:
        return "\n".join(module.source for module in self.modules)


# ---------------------------------------------------------------- origins against a baseline

Baseline = declare_record('Baseline', [('identities', 'frozenset[tuple]'), ('sizes', 'dict[str, int]')])


class Origin(ABC):
    def tag(self) -> str:
        return self._tag

    def __init__(self, *, tag: str) -> None:
        self._tag = tag








@dataclass(frozen=True)
class Grown(Origin):
    before: int

    def tag(self) -> str:
        return f"(base {self.before:>5}) "




# ---------------------------------------------------------------- findings

class Listed:
    """Capability: shown in detail, not only counted."""


@dataclass(frozen=True)
class Finding(Family, ABC, root=True):
    title: ClassVar[str]

    @classmethod
    @abstractmethod
    def detect(cls, package: Package) -> Iterator[Self]: ...

    @abstractmethod
    def identity(self) -> tuple: ...

    def rank(self) -> int:
        return 0

    def line(self) -> str:
        return ""

    def origin(self, baseline: Baseline) -> Origin:
        return Origin(tag="up   ") if self.identity() in baseline.identities else Origin(tag="new  ")

    @classmethod
    def summary_note(cls, findings: list[Self]) -> str:
        return ""


@dataclass(frozen=True)
class PerFunctionFinding(Finding, Listed):
    function: str
    subject: str

    def identity(self) -> tuple:
        return (self.family_name, self.function, self.subject)

    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for facts in package.functions.values():
            for fact in facts:
                yield from cls.from_facts(fact, package)

    @classmethod
    @abstractmethod
    def from_facts(cls, facts: FunctionFacts, package: Package) -> Iterator[Self]: ...


class DecidedFinding(PerFunctionFinding):
    """A function's subject decided case by case, as its dispatch measure counts it."""

    @classmethod
    @abstractmethod
    def measure(cls) -> type[DispatchMeasure]: ...

    @classmethod
    @abstractmethod
    def found(cls, facts: FunctionFacts, subject: ast.AST, cases: frozenset[str]) -> Self: ...

    @classmethod
    def from_facts(cls, facts: FunctionFacts, package: Package) -> Iterator[Self]:
        for subject, cases in cls.measure().decided(facts.node):
            yield cls.found(facts, subject, cases)


@dataclass(frozen=True)
class StringDispatch(DecidedFinding):
    title = "STRING DISPATCH: one subject compared against several literals"
    values: tuple[str, ...]

    @classmethod
    def measure(cls) -> type[DispatchMeasure]:
        return LiteralDispatch

    @classmethod
    def found(cls, facts: FunctionFacts, subject: ast.AST, cases: frozenset[str]) -> Self:
        return cls(facts.qualname, ast.unparse(subject)[:40], tuple(sorted(cases)))

    def rank(self) -> int:
        return len(self.values)

    def line(self) -> str:
        return f"{len(self.values):>3}  {self.function}  on {self.subject}  {list(self.values[:8])}"


@dataclass(frozen=True)
class IsinstanceSwitch(DecidedFinding):
    title = "TYPE SWITCHES: several type tests on one subject"
    checks: int

    @classmethod
    def measure(cls) -> type[DispatchMeasure]:
        return TypeSwitch

    @classmethod
    def found(cls, facts: FunctionFacts, subject: ast.AST, cases: frozenset[str]) -> Self:
        return cls(facts.qualname, ast.unparse(subject)[:30], len(cases))

    def rank(self) -> int:
        return self.checks

    def line(self) -> str:
        return f"{self.checks:>3}  {self.function}  on {self.subject}"


class ShapeModel(ABC):
    bypasses: ClassVar[bool]
    hand_mapped: ClassVar[bool] = False

    @abstractmethod
    def describe(self) -> str: ...

    def bypass_count(self):
        """Return 1 when this shape bypasses an existing class, else 0."""
        return 0

    def hand_mapped_count(self):
        """Return 1 when this shape is hand-mapped into a class, else 0."""
        return 0


@dataclass(frozen=True)
class ModeledBy(ShapeModel):
    model: str
    bypasses = True

    def describe(self) -> str:
        return f"MATCHES {self.model}: a bypass, unless the data is copied into it elsewhere"

    def bypass_count(self):
        return 1


@dataclass(frozen=True)
class HandMapped(ShapeModel):
    """The function builds this class from the keys it reads: a second copy of the shape, not a bypass."""
    model: str
    bypasses = False
    hand_mapped = True

    def describe(self) -> str:
        return f"HAND-MAPPED into {self.model} (check whether that class decodes this data or presents it)"

    def hand_mapped_count(self):
        return 1


@dataclass(frozen=True)
class Unmodeled(ShapeModel):
    bypasses = False

    def describe(self) -> str:
        return "unmodeled"


@dataclass(frozen=True)
class RawShape(PerFunctionFinding):
    title = "RAW SHAPES: one subject read by several string keys"
    threshold: ClassVar[int] = 3
    external: ClassVar[re.Pattern] = re.compile(r"environ|\benv\b")
    keys: tuple[str, ...]
    model: ShapeModel

    @classmethod
    def from_facts(cls, facts: FunctionFacts, package: Package) -> Iterator[Self]:
        for subject, keys in facts.keys.items():
            if len(keys) >= cls.threshold and not cls.external.search(subject):
                yield cls(facts.qualname, subject, tuple(sorted(keys)), cls.model_for(frozenset(keys), facts, package))

    @staticmethod
    def model_for(keys: frozenset[str], facts: FunctionFacts, package: Package) -> ShapeModel:
        fields = package.class_fields
        best = max(fields, key=lambda name: len(fields[name] & keys), default=None)
        if best is None or len(fields[best] & keys) < min(3, 0.6 * len(keys)):
            return Unmodeled()
        if best.rpartition("::")[2] in facts.constructed:
            return HandMapped(best)
        return ModeledBy(best)

    def rank(self) -> int:
        return len(self.keys)

    def line(self) -> str:
        return f"{len(self.keys):>3}  {self.function}  {self.subject}  {list(self.keys[:6])}  -> {self.model.describe()}"

    @classmethod
    def summary_note(cls, findings: list[Self]) -> str:
        hand_mapped = sum(f.model.hand_mapped_count() for f in findings)
        return f"(bypassing an existing class: {sum(f.model.bypass_count() for f in findings)}; hand-mapped into one: {hand_mapped})"


class PerNodeFinding(Finding):
    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for module in package.modules:
            for node in ast.walk(module.module):
                yield from cls.from_node(node, module)

    @classmethod
    @abstractmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]: ...


@dataclass(frozen=True)
class ExactKeySet(PerNodeFinding):
    title = "EXACT KEY SETS: hand-written set(x) == {...} validation"
    location: str

    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Compare(left=ast.Call(func=ast.Name(id="set")), comparators=[ast.Set(), *_], lineno=line):
                yield cls(f"{module.file_path}:{line}")

    def identity(self) -> tuple:
        return (self.family_name, self.location)


@dataclass(frozen=True)
class NamedAttribute(PerNodeFinding):
    title = "ACCESS BY ATTRIBUTE NAME"
    location: str
    name: str

    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Call(args=[_, ast.Constant(value=str() as name), *_], lineno=line) if AttributeByName.matches(node):
                yield cls(f"{module.file_path}:{line}", name)

    def identity(self) -> tuple:
        return (self.family_name, self.location.rpartition(":")[0], self.name)

    @classmethod
    def summary_note(cls, findings: list[Self]) -> str:
        common = collections.Counter(f.name for f in findings).most_common(6)
        return f"(most probed: {', '.join(f'{name} x{n}' for name, n in common)})" if common else ""


class LocatedTextFinding(Finding, abstract=True):
    """Finding whose identity is its file path and matched source text."""

    location: str
    text: str

    def identity(self) -> tuple:
        return (self.family_name, self.location.rpartition(":")[0], self.text)


@dataclass(frozen=True)
class LongCondition(PerNodeFinding, LocatedTextFinding, Listed):
    title = "LONG CONDITIONS: syntactic ownership leads, verify before choosing a target"
    terms_threshold: ClassVar[int] = 6
    location: str
    terms: int
    profile: ChainProfile
    text: str

    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.BoolOp(values=values, lineno=line) if len(values) >= cls.terms_threshold:
                yield cls(f"{module.file_path}:{line}", len(values), ChainProfile.of(node), " ".join(ast.unparse(node).split())[:90])

    def rank(self) -> int:
        return self.terms

    def line(self) -> str:
        return f"{self.terms:>3} terms  {self.location}  [{self.profile.render()}] -> lead: {self.profile.lead}"

    @classmethod
    def summary_note(cls, findings: list[Self]) -> str:
        dominant = collections.Counter(f.profile.lead for f in findings)
        return "(leads by dominant term: " + ", ".join(f"{pattern} {n}" for pattern, n in dominant.most_common()) + ")" if findings else ""


@dataclass(frozen=True)
class GodObject(PerNodeFinding, Listed):
    qualname: str
    size: int
    node_types: ClassVar[tuple[type[ast.AST], ...]]

    @classmethod
    @abstractmethod
    def threshold(cls) -> int:
        """The most lines one declaration may span, owned by the measure of its size."""

    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case (ast.ClassDef(name=name, lineno=start, end_lineno=int() as end)
                  | ast.FunctionDef(name=name, lineno=start, end_lineno=int() as end)
                  | ast.AsyncFunctionDef(name=name, lineno=start, end_lineno=int() as end)
                  ) if isinstance(node, cls.node_types) and end - start + 1 > cls.threshold():
                yield cls(f"{module.file_path}::{name}", end - start + 1)

    def identity(self) -> tuple:
        return (self.family_name, self.qualname)

    def rank(self) -> int:
        return self.size

    def line(self) -> str:
        return f"{self.size:>5}  {self.qualname}"

    def origin(self, baseline: Baseline) -> Origin:
        before = baseline.sizes.get(self.qualname)
        return Origin(tag="(new)        ") if before is None else Grown(before)


@dataclass(frozen=True)
class GodClass(GodObject):
    title = f"GOD CLASSES (over {GodClassExcess.threshold} lines)"
    node_types = ClassDefinition.members

    @classmethod
    def threshold(cls) -> int:
        return GodClassExcess.threshold


@dataclass(frozen=True)
class GodFunction(GodObject):
    title = f"GOD FUNCTIONS (over {LongFunction.lines} lines)"
    node_types = (ast.FunctionDef, ast.AsyncFunctionDef)

    @classmethod
    def threshold(cls) -> int:
        return LongFunction.lines


@dataclass(frozen=True)
class PerLineFinding(LocatedTextFinding):
    pattern: ClassVar[re.Pattern]
    location: str
    text: str

    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for module in package.modules:
            for number, text in enumerate(module.source.splitlines(), 1):
                if cls.pattern.search(text):
                    yield cls(f"{module.file_path}:{number}", text.strip()[:100])


# Intermediate: PerNodeFinding declares @abstractmethod from_node to stay abstract; this does
# the equivalent for the per-line rung without rewriting every concrete member's pattern-as-ClassVar
# into a classmethod. Each concrete subclass declares `pattern = re.compile(...)` which ABCMeta sees
# as a non-abstract override, so its __abstractmethods__ is empty and it registers as a member.
PerLineFinding.__abstractmethods__ = frozenset({"pattern"})


LegacyMarker = declare_record('LegacyMarker', _bases=(PerLineFinding,), namespace={'title': 'LEGACY MARKERS', 'pattern': re.compile('legacy|compat\\w*|deprecat\\w*|backward|fallback|shim', re.I)})


PositionalInsert = declare_record('PositionalInsert', _bases=(PerLineFinding,), namespace={'title': 'POSITIONAL INSERTS (column order implied)', 'pattern': re.compile('INSERT(?:\\s+OR\\s+\\w+)?\\s+INTO\\s+\\w+\\s+VALUES', re.I)})


ColumnInsert = declare_record('ColumnInsert', _bases=(PerLineFinding,), namespace={'title': 'INSERTS WITH COLUMN LISTS', 'pattern': re.compile('INSERT(?:\\s+OR\\s+\\w+)?\\s+INTO\\s+\\w+\\s*\\(', re.I)})


@dataclass(frozen=True)
class EmbeddedScript(PerNodeFinding):
    title = "JAVASCRIPT EMBEDDED IN STRINGS"
    javascript: ClassVar[re.Pattern] = re.compile(r"\bconst\s+\w+\s*=|\bawait import\(|\brequire\(|JSON\.stringify|process\.stdout\.write")
    location: str
    length: int

    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Constant(value=str() as text, lineno=line) if len(text) > 200 and cls.javascript.search(text):
                yield cls(f"{module.file_path}:{line}", len(text))

    def identity(self) -> tuple:
        return (self.family_name, self.location.rpartition(":")[0])


@dataclass(frozen=True)
class ChildProcessSite(PerNodeFinding):
    title = "CHILD PROCESS SITES (spawn and kill)"
    calls: ClassVar[re.Pattern] = re.compile(r"create_subprocess_exec|subprocess\.(Popen|run)|os\.kill|killpg")
    location: str
    call: str

    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Call(func=function, lineno=line) if cls.calls.search(ast.unparse(function)):
                yield cls(f"{module.file_path}:{line}", ast.unparse(function))

    def identity(self) -> tuple:
        return (self.family_name, self.location.rpartition(":")[0], self.call)


@dataclass(frozen=True)
class LiteralRoster(Finding, Listed):
    title = "LITERAL ROSTERS: one set of string literals written in several places"
    values: tuple[str, ...]
    copies: int

    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        written = collections.Counter(values for facts in package.functions.values()
                                      for fact in facts for values in fact.literal_sets)
        for values, copies in written.items():
            if copies >= 2:
                yield cls(values, copies)

    def identity(self) -> tuple:
        return (self.family_name, self.values)

    def rank(self) -> int:
        return self.copies

    def line(self) -> str:
        return f"{self.copies:>3}x  {list(self.values)}"


@dataclass(frozen=True)
class DeadModule(Finding, Listed):
    title = "DEAD MODULES: imported by nothing in the package"
    path: str
    lines: int
    named_in_strings: bool

    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for module in package.modules:
            if module.file_path.endswith(("__init__.py", "__main__.py")) or module.module_name in package.imported \
                    or module.module_name in package.entry_points:
                continue
            short = module.module_name.rpartition(".")[2]
            mention = re.compile(rf"['\"]{re.escape(module.module_name)}['\"]|-m\s+{re.escape(module.module_name)}|['\"]{re.escape(short)}['\"]")
            yield cls(module.file_path, module.source.count("\n"), bool(mention.search(package.all_text)))

    def identity(self) -> tuple:
        return (self.family_name, self.path)

    def line(self) -> str:
        note = "  named in a string: check it is not launched by name" if self.named_in_strings else ""
        return f"{self.lines:>5}  {self.path}{note}"


# ---------------------------------------------------------------- the overlay

@dataclass(frozen=True)
class Overlay:
    package: Package
    findings: dict[type[Finding], list[Finding]]

    @classmethod
    def run(cls, package: Package) -> Overlay:
        return cls(package, {kind: list(kind.detect(package)) for kind in Finding.members()})

    def baseline(self) -> Baseline:
        return Baseline(frozenset(f.identity() for found in self.findings.values() for f in found), self.package.sizes)

    def render(self, top: int, baseline: Baseline | None) -> str:
        lines = [f"WARNING: {len(self.package.unparsed)} files did not parse; re-run with the project's Python."] \
            if self.package.unparsed else []
        lines.append("SUMMARY")
        for kind, found in self.findings.items():
            lines.append(f"  {kind.family_name:<22}{len(found):>5}  {kind.summary_note(found)}")
        for kind in Finding.members_with(Listed):
            ranked = sorted(self.findings[kind], key=lambda f: -f.rank())[:top]
            if ranked:
                lines += ["", kind.title]
                lines += [f"  {(f.origin(baseline) if baseline else Origin(tag="")).tag()}{f.line()}" for f in ranked]
        return "\n".join(lines)

    def record(self) -> dict[str, list[dict]]:
        return {kind.family_name: [asdict(f) for f in found] for kind, found in self.findings.items()}
