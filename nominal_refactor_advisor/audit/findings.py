from __future__ import annotations
import ast
import collections
import re
import tomllib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Iterator, Self
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.audit.checkers import GodClassExcess
from nominal_refactor_advisor.audit.dispatch import DispatchMeasure, StringDispatch as LiteralDispatch, TypeSwitchArms
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.audit.measures import AttributeByName, LongFunction
from nominal_refactor_advisor.audit.repository import Repository

def _operand(term: ast.expr) -> ast.expr:
    match term:
        case ast.UnaryOp(op=ast.Not(), operand=inner): return inner
    return term

class TermKind(Family, ABC, root=True, affix='Term'):
    pattern: ClassVar[str | None]
    clean_form: ClassVar[str]
    @classmethod
    @abstractmethod
    def matches(cls, term: ast.expr) -> bool: ...
    @staticmethod
    def of(term: ast.expr) -> type[TermKind]:
        target = _operand(term)
        return next((kind for kind in TermKind.members() if kind.matches(target)))

@dataclass(frozen=True)
class TermKindSpec(TermKind, abstract=True):
    name: str
    pattern: str | None
    clean_form: str
    matcher: object
    def __post_init__(self) -> None:
        object.__setattr__(self, '__name__', self.name)
        object.__setattr__(self, 'family_name', self.name.removesuffix('Term').lower())
        TermKind._declared.append(self)  # type: ignore[arg-type]
    def matches(self, term: ast.expr) -> bool: return bool(self.matcher(term))  # type: ignore[operator]
    def declared_position(self) -> int: return tuple(TermKind._named().values()).index(self)  # type: ignore[arg-type]

def _rooted_at_self(node: ast.expr) -> bool:
    while isinstance(node, (ast.Attribute, ast.Subscript)) or (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        node = node.func.value if isinstance(node, ast.Call) else node.value
    return isinstance(node, ast.Name) and node.id == 'self'

TypeTerm = TermKindSpec('TypeTerm', 'BOUND-1', 'decode once at the boundary into a type; the checks disappear', lambda t: (isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and t.func.id == 'isinstance') or (isinstance(t, ast.Compare) and isinstance(t.left, ast.Call) and isinstance(t.left.func, ast.Name) and t.left.func.id == 'type'))
AbsenceTerm = TermKindSpec('AbsenceTerm', 'IDEN-3', 'the owner answers with one property or state; its optional and empty fields stop being probed', lambda t: (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Is, ast.IsNot)) and len(t.comparators) == 1 and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None) or (isinstance(t, ast.Attribute) and not _rooted_at_self(t)))
FlagTerm = TermKindSpec('FlagTerm', 'IMPL-10', 'an explicit lifecycle state that answers the question; the flags go', lambda t: isinstance(t, ast.Attribute) and _rooted_at_self(t))
SameValueTerm = TermKindSpec('SameValueTerm', 'IDEN-1', 'one identity or snapshot value compared once (a == b); its parts stop being compared by hand', lambda t: isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)) and len(t.comparators) == 1 and not isinstance(t.left, ast.Constant) and not isinstance(t.comparators[0], ast.Constant))
PredicateTerm = TermKindSpec('PredicateTerm', None, 'inspect the predicate declarations; existing owner queries may already be correct', lambda t: isinstance(t, ast.Call))
LiteralTerm = TermKindSpec('LiteralTerm', 'IMPL-1', 'a family whose members own the case; the literals go', lambda t: isinstance(t, ast.Compare) and len(t.comparators) == 1 and ((isinstance(t.comparators[0], ast.Constant) and isinstance(t.comparators[0].value, (str, int, float))) or (len(t.ops) == 1 and isinstance(t.ops[0], (ast.In, ast.NotIn)) and isinstance(t.comparators[0], (ast.Set, ast.Tuple, ast.List)))))
RuleTerm = TermKindSpec('RuleTerm', 'IMPL-14', 'a rule family; the failed rule names itself', lambda _t: True)

@dataclass(frozen=True)
class ChainProfile:
    kinds: tuple[tuple[str, int], ...]
    @classmethod
    def of(cls, chain): return cls(tuple(((kind.family_name, count) for kind, count in sorted(collections.Counter((TermKind.of(term) for term in chain.values)).items(), key=lambda item: (-item[1], item[0].declared_position())))))
    @property
    def dominant(self): return TermKind.decode(self.kinds[0][0])
    @property
    def lead(self): return self.dominant.pattern or 'OPEN: inspect predicate ownership'
    def render(self): return ', '.join((f'{name} {count}' for name, count in self.kinds))

@dataclass
class FunctionFacts:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    qualname: str
    size: int
    keys: dict[str, set[str]] = field(default_factory=lambda: collections.defaultdict(set))
    literal_sets: list[tuple[str, ...]] = field(default_factory=list)
    constructed: set[str] = field(default_factory=set)
    def collect(self) -> Self:
        for child in ast.walk(self.node):
            if child is self.node: continue
            if isinstance(child, ast.Compare):
                for op, comp in zip(child.ops, child.comparators):
                    if isinstance(op, (ast.In, ast.NotIn)) and isinstance(comp, (ast.Set, ast.Tuple, ast.List)) and (values := _string_literals(comp.elts)):
                        self.literal_sets.append(values)
            elif isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Constant) and isinstance(child.slice.value, str):
                self.keys[ast.unparse(child.value)[:30]].add(child.slice.value)
            elif isinstance(child, ast.Call):
                match child.func:
                    case ast.Name(id=callee) | ast.Attribute(attr=callee): self.constructed.add(callee)
                if isinstance(child.func, ast.Attribute) and child.func.attr == 'get' and child.args and isinstance(child.args[0], ast.Constant) and isinstance(child.args[0].value, str):
                    self.keys[ast.unparse(child.func.value)[:30]].add(child.args[0].value)
        return self

def _string_literals(elements: list[ast.expr]) -> tuple[str, ...]:
    values = []
    for element in elements:
        match element:
            case ast.Constant(value=str() as value): values.append(value)
            case _: return ()
    return tuple(sorted(values))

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
        modules, unparsed = ([], [])
        for path in sorted(repo.python_paths(rev, root)):
            text = repo.source(rev, path)
            name = PythonModulePathIdentity.import_name_of(Path(path).relative_to(parent))
            try: modules.append(ParsedModule(path=Path(path), module_name=name, module=ast.parse(text), source=text))
            except SyntaxError: unparsed.append(path)
        return cls(repo, rev, root, tuple(modules), tuple(unparsed))
    @cached_property
    def functions(self) -> dict[str, tuple[FunctionFacts, ...]]:
        facts: dict[str, tuple[FunctionFacts, ...]] = {}
        for module in self.modules:
            collected = []
            for node in ast.walk(module.module):
                match node:
                    case ast.FunctionDef(name=name, lineno=start, end_lineno=int() as end) | ast.AsyncFunctionDef(name=name, lineno=start, end_lineno=int() as end):
                        collected.append(FunctionFacts(node, f'{module.file_path}::{name}', end - start + 1).collect())
            facts[module.file_path] = tuple(collected)
        return facts
    @cached_property
    def class_fields(self) -> dict[str, frozenset[str]]:
        index = {}
        for module in self.modules:
            for node in ast.walk(module.module):
                match node:
                    case ast.ClassDef(name=name, body=body):
                        if len((names := frozenset((ast.unparse(item.target) for item in body if isinstance(item, ast.AnnAssign))))) >= 2: index[f'{module.file_path}::{name}'] = names
        return index
    @cached_property
    def sizes(self) -> dict[str, int]:
        sizes = {}
        for module in self.modules:
            for node in ast.walk(module.module):
                match node:
                    case ast.ClassDef(name=name, lineno=start, end_lineno=int() as end) | ast.FunctionDef(name=name, lineno=start, end_lineno=int() as end) | ast.AsyncFunctionDef(name=name, lineno=start, end_lineno=int() as end):
                        sizes[f'{module.file_path}::{name}'] = end - start + 1
        return sizes
    @cached_property
    def imported(self) -> frozenset[str]:
        names: set[str] = set()
        for module in self.modules:
            for node in ast.walk(module.module):
                match node:
                    case ast.Import(names=aliases): names.update((alias.name for alias in aliases))
                    case ast.ImportFrom(module=target, level=level, names=aliases):
                        match module.module_path_identity.resolve_import_from_module(imported_module=target, level=level):
                            case str() as base:
                                names.add(base)
                                names.update((f'{base}.{alias.name}' for alias in aliases))
        return frozenset(names)
    @cached_property
    def entry_points(self) -> frozenset[str]:
        match tomllib.loads(self.repo.contents(self.rev, 'pyproject.toml').decode()):
            case {'project': {'scripts': dict(scripts)}}: return frozenset((target.partition(':')[0] for target in scripts.values()))
        return frozenset()
    @cached_property
    def all_text(self) -> str: return '\n'.join((module.source for module in self.modules))
@dataclass(frozen=True)
class Baseline:
    identities: frozenset[tuple]
    sizes: dict[str, int]

class Origin(ABC):
    def tag(self) -> str: return self._tag
    def __init__(self, *, tag: str) -> None: self._tag = tag
@dataclass(frozen=True)
class Grown(Origin):
    before: int
    def tag(self): return f'(base {self.before:>5}) '

class Listed: pass

@dataclass(frozen=True)
class Finding(Family, ABC, root=True):
    title: ClassVar[str]
    @classmethod
    @abstractmethod
    def detect(cls, package: Package) -> Iterator[Self]: ...
    @abstractmethod
    def identity(self) -> tuple: ...
    def rank(self) -> int: return 0
    def line(self) -> str: return ''
    def origin(self, baseline: Baseline) -> Origin: return Origin(tag='up   ') if self.identity() in baseline.identities else Origin(tag='new  ')
    @classmethod
    def summary_note(cls, findings: list[Self]) -> str: return ''

@dataclass(frozen=True)
class PerFunctionFinding(Finding, Listed):
    function: str
    subject: str
    def identity(self) -> tuple: return (self.family_name, self.function, self.subject)
    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for facts in package.functions.values():
            for fact in facts: yield from cls.from_facts(fact, package)
    @classmethod
    @abstractmethod
    def from_facts(cls, facts: FunctionFacts, package: Package) -> Iterator[Self]: ...

class DecidedFinding(PerFunctionFinding):
    @classmethod
    @abstractmethod
    def measure(cls) -> type[DispatchMeasure]: ...
    @classmethod
    @abstractmethod
    def found(cls, facts: FunctionFacts, subject: ast.AST, cases: frozenset[str]) -> Self: ...
    @classmethod
    def from_facts(cls, facts: FunctionFacts, package: Package) -> Iterator[Self]:
        for subject, cases in cls.measure().decided(facts.node): yield cls.found(facts, subject, cases)
@dataclass(frozen=True)
class StringDispatch(DecidedFinding):
    values: tuple[str, ...]
    title = 'STRING DISPATCH: one subject compared against several literals'
    @classmethod
    def measure(cls): return LiteralDispatch
    @classmethod
    def found(cls, facts, subject, cases): return cls(facts.qualname, ast.unparse(subject)[:40], tuple(sorted(cases)))
    def rank(self): return len(self.values)
    def line(self): return f'{len(self.values):>3}  {self.function}  on {self.subject}  {list(self.values[:8])}'
@dataclass(frozen=True)
class IsinstanceSwitch(DecidedFinding):
    checks: int
    title = 'TYPE SWITCHES: several type tests on one subject'
    @classmethod
    def measure(cls): return TypeSwitchArms
    @classmethod
    def found(cls, facts, subject, cases): return cls(facts.qualname, ast.unparse(subject)[:30], len(cases))
    def rank(self): return self.checks
    def line(self): return f'{self.checks:>3}  {self.function}  on {self.subject}'

@dataclass(frozen=True, kw_only=True)
class ShapeModel(ABC):
    bypasses: bool | None = None
    hand_mapped: bool = False
    _state: tuple[object, ...] = ()
    _fn_hand_mapped_count: object = None
    _fn_bypass_count: object = None
    _fn_describe: object = None
    def describe(self):
        if self._fn_describe is not None: return self._fn_describe(self)
        raise NotImplementedError
    def bypass_count(self):
        if self._fn_bypass_count is not None: return self._fn_bypass_count
        return 0
    def hand_mapped_count(self):
        if self._fn_hand_mapped_count is not None: return self._fn_hand_mapped_count
        return 0
def _modeledby_describe(self): return f'MATCHES {self._state[0]}: a bypass, unless the data is copied into it elsewhere'
def ModeledBy(model: str) -> ShapeModel: return ShapeModel(_state=(model,), bypasses=True, _fn_bypass_count=1, _fn_describe=_modeledby_describe)
def _handmapped_describe(self): return f'HAND-MAPPED into {self._state[0]} (check whether that class decodes this data or presents it)'
def HandMapped(model: str) -> ShapeModel: return ShapeModel(_state=(model,), bypasses=False, hand_mapped=True, _fn_hand_mapped_count=1, _fn_describe=_handmapped_describe)
@dataclass(frozen=True)
class Unmodeled(ShapeModel):
    bypasses = False
    def describe(self): return 'unmodeled'

@dataclass(frozen=True)
class RawShape(PerFunctionFinding):
    title = 'RAW SHAPES: one subject read by several string keys'
    threshold: ClassVar[int] = 3
    external: ClassVar[re.Pattern] = re.compile('environ|\\benv\\b')
    keys: tuple[str, ...]
    model: ShapeModel
    @classmethod
    def from_facts(cls, facts: FunctionFacts, package: Package) -> Iterator[Self]:
        for subject, keys in facts.keys.items():
            if len(keys) >= cls.threshold and (not cls.external.search(subject)): yield cls(facts.qualname, subject, tuple(sorted(keys)), cls.model_for(frozenset(keys), facts, package))
    @staticmethod
    def model_for(keys: frozenset[str], facts: FunctionFacts, package: Package) -> ShapeModel:
        fields = package.class_fields
        return Unmodeled() if (best := max(fields, key=lambda name: len(fields[name] & keys), default=None)) is None or len(fields[best] & keys) < min(3, 0.6 * len(keys)) else HandMapped(best) if best.rpartition('::')[2] in facts.constructed else ModeledBy(best)
    def rank(self) -> int: return len(self.keys)
    def line(self) -> str: return f'{len(self.keys):>3}  {self.function}  {self.subject}  {list(self.keys[:6])}  -> {self.model.describe()}'
    @classmethod
    def summary_note(cls, findings: list[Self]) -> str: return f'(bypassing an existing class: {sum((f.model.bypass_count() for f in findings))}; hand-mapped into one: {sum((f.model.hand_mapped_count() for f in findings))})'

class PerNodeFinding(Finding):
    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for module in package.modules:
            for node in ast.walk(module.module): yield from cls.from_node(node, module)
    @classmethod
    @abstractmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]: ...

@dataclass(frozen=True)
class ExactKeySet(PerNodeFinding):
    title = 'EXACT KEY SETS: hand-written set(x) == {...} validation'
    location: str
    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Compare(left=ast.Call(func=ast.Name(id='set')), comparators=[ast.Set(), *_], lineno=line): yield cls(f'{module.file_path}:{line}')
    def identity(self) -> tuple: return (self.family_name, self.location)

@dataclass(frozen=True)
class NamedAttribute(PerNodeFinding):
    title = 'ACCESS BY ATTRIBUTE NAME'
    location: str
    name: str
    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Call(args=[_, ast.Constant(value=str() as name), *_], lineno=line) if AttributeByName.matches(node): yield cls(f'{module.file_path}:{line}', name)
    def identity(self) -> tuple: return (self.family_name, self.location.rpartition(':')[0], self.name)
    @classmethod
    def summary_note(cls, findings: list[Self]) -> str: return f"(most probed: {', '.join((f'{name} x{n}' for name, n in common))})" if (common := collections.Counter((f.name for f in findings)).most_common(6)) else ''
class LocatedTextFinding(Finding, abstract=True):
    location: str
    text: str
    def identity(self): return (self.family_name, self.location.rpartition(':')[0], self.text)

@dataclass(frozen=True)
class LongCondition(PerNodeFinding, LocatedTextFinding, Listed):
    title = 'LONG CONDITIONS: syntactic ownership leads, verify before choosing a target'
    terms_threshold: ClassVar[int] = 6
    location: str
    terms: int
    profile: ChainProfile
    text: str
    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.BoolOp(values=values, lineno=line) if len(values) >= cls.terms_threshold: yield cls(f'{module.file_path}:{line}', len(values), ChainProfile.of(node), ' '.join(ast.unparse(node).split())[:90])
    def rank(self) -> int: return self.terms
    def line(self) -> str: return f'{self.terms:>3} terms  {self.location}  [{self.profile.render()}] -> lead: {self.profile.lead}'
    @classmethod
    def summary_note(cls, findings: list[Self]) -> str:
        dominant = collections.Counter((f.profile.lead for f in findings))
        return '(leads by dominant term: ' + ', '.join((f'{pattern} {n}' for pattern, n in dominant.most_common())) + ')' if findings else ''

@dataclass(frozen=True)
class GodObject(PerNodeFinding, Listed):
    qualname: str
    size: int
    node_types: ClassVar[tuple[type[ast.AST], ...]]
    @classmethod
    @abstractmethod
    def threshold(cls) -> int: pass
    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.ClassDef(name=name, lineno=start, end_lineno=int() as end) | ast.FunctionDef(name=name, lineno=start, end_lineno=int() as end) | ast.AsyncFunctionDef(name=name, lineno=start, end_lineno=int() as end) if isinstance(node, cls.node_types) and end - start + 1 > cls.threshold():
                yield cls(f'{module.file_path}::{name}', end - start + 1)
    def identity(self) -> tuple: return (self.family_name, self.qualname)
    def rank(self) -> int: return self.size
    def line(self) -> str: return f'{self.size:>5}  {self.qualname}'
    def origin(self, baseline: Baseline) -> Origin: return Origin(tag='(new)        ') if (before := baseline.sizes.get(self.qualname)) is None else Grown(before)
@dataclass(frozen=True)
class GodClass(GodObject):
    title = f'GOD CLASSES (over {GodClassExcess.threshold} lines)'
    node_types = (ast.ClassDef,)
    @classmethod
    def threshold(cls): return GodClassExcess.threshold
@dataclass(frozen=True)
class GodFunction(GodObject):
    title = f'GOD FUNCTIONS (over {LongFunction.lines} lines)'
    node_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    @classmethod
    def threshold(cls): return LongFunction.lines

@dataclass(frozen=True)
class PerLineFinding(LocatedTextFinding):
    pattern: ClassVar[re.Pattern]
    location: str
    text: str
    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for module in package.modules:
            for number, text in enumerate(module.source.splitlines(), 1):
                if cls.pattern.search(text): yield cls(f'{module.file_path}:{number}', text.strip()[:100])
PerLineFinding.__abstractmethods__ = frozenset({'pattern'})
@dataclass(frozen=True)
class LegacyMarker(PerLineFinding):
    title = 'LEGACY MARKERS'
    pattern = re.compile('legacy|compat\\w*|deprecat\\w*|backward|fallback|shim', re.I)
@dataclass(frozen=True)
class PositionalInsert(PerLineFinding):
    title = 'POSITIONAL INSERTS (column order implied)'
    pattern = re.compile('INSERT(?:\\s+OR\\s+\\w+)?\\s+INTO\\s+\\w+\\s+VALUES', re.I)
@dataclass(frozen=True)
class ColumnInsert(PerLineFinding):
    title = 'INSERTS WITH COLUMN LISTS'
    pattern = re.compile('INSERT(?:\\s+OR\\s+\\w+)?\\s+INTO\\s+\\w+\\s*\\(', re.I)

@dataclass(frozen=True)
class EmbeddedScript(PerNodeFinding):
    title = 'JAVASCRIPT EMBEDDED IN STRINGS'
    javascript: ClassVar[re.Pattern] = re.compile('\\bconst\\s+\\w+\\s*=|\\bawait import\\(|\\brequire\\(|JSON\\.stringify|process\\.stdout\\.write')
    location: str
    length: int
    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Constant(value=str() as text, lineno=line) if len(text) > 200 and cls.javascript.search(text): yield cls(f'{module.file_path}:{line}', len(text))
    def identity(self) -> tuple: return (self.family_name, self.location.rpartition(':')[0])

@dataclass(frozen=True)
class ChildProcessSite(PerNodeFinding):
    title = 'CHILD PROCESS SITES (spawn and kill)'
    calls: ClassVar[re.Pattern] = re.compile('create_subprocess_exec|subprocess\\.(Popen|run)|os\\.kill|killpg')
    location: str
    call: str
    @classmethod
    def from_node(cls, node: ast.AST, module: ParsedModule) -> Iterator[Self]:
        match node:
            case ast.Call(func=function, lineno=line) if cls.calls.search(ast.unparse(function)): yield cls(f'{module.file_path}:{line}', ast.unparse(function))
    def identity(self) -> tuple: return (self.family_name, self.location.rpartition(':')[0], self.call)

@dataclass(frozen=True)
class LiteralRoster(Finding, Listed):
    title = 'LITERAL ROSTERS: one set of string literals written in several places'
    values: tuple[str, ...]
    copies: int
    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for values, copies in collections.Counter((values for facts in package.functions.values() for fact in facts for values in fact.literal_sets)).items():
            if copies >= 2: yield cls(values, copies)
    def identity(self) -> tuple: return (self.family_name, self.values)
    def rank(self) -> int: return self.copies
    def line(self) -> str: return f'{self.copies:>3}x  {list(self.values)}'

@dataclass(frozen=True)
class DeadModule(Finding, Listed):
    title = 'DEAD MODULES: imported by nothing in the package'
    path: str
    lines: int
    named_in_strings: bool
    @classmethod
    def detect(cls, package: Package) -> Iterator[Self]:
        for module in package.modules:
            if module.file_path.endswith(('__init__.py', '__main__.py')) or module.module_name in package.imported or module.module_name in package.entry_points: continue
            short = module.module_name.rpartition('.')[2]
            mention = re.compile(f"""['\\"]{re.escape(module.module_name)}['\\"]|-m\\s+{re.escape(module.module_name)}|['\\"]{re.escape(short)}['\\"]""")
            yield cls(module.file_path, module.source.count('\n'), bool(mention.search(package.all_text)))
    def identity(self) -> tuple: return (self.family_name, self.path)
    def line(self) -> str: return f"{self.lines:>5}  {self.path}{('  named in a string: check it is not launched by name' if self.named_in_strings else '')}"

@dataclass(frozen=True)
class Overlay:
    package: Package
    findings: dict[type[Finding], list[Finding]]
    @classmethod
    def run(cls, package: Package) -> Overlay: return cls(package, {kind: list(kind.detect(package)) for kind in Finding.members()})
    def baseline(self) -> Baseline: return Baseline(frozenset((f.identity() for found in self.findings.values() for f in found)), self.package.sizes)
    def render(self, top: int, baseline: Baseline | None) -> str:
        lines = [f"WARNING: {len(self.package.unparsed)} files did not parse; re-run with the project's Python."] if self.package.unparsed else []
        lines.append('SUMMARY')
        lines.extend((f'  {kind.family_name:<22}{len(found):>5}  {kind.summary_note(found)}' for kind, found in self.findings.items()))
        for kind in Finding.members_with(Listed):
            if (ranked := sorted(self.findings[kind], key=lambda f: -f.rank())[:top]):
                lines += ['', kind.title]
                lines += [f"  {(f.origin(baseline) if baseline else Origin(tag='')).tag()}{f.line()}" for f in ranked]
        return '\n'.join(lines)
    def record(self) -> dict[str, list[dict]]: return {kind.family_name: [asdict(f) for f in found] for kind, found in self.findings.items()}
