"""Restating sites: places that spell out a fact some other declaration should own.

Every site records where a fact is written again (`RestatingSite`) and which
restater it belongs to (`group`), so one detector base can turn any family of
sites into findings. A family differs from another only in what it matches.
"""

from __future__ import annotations

import ast
import builtins
import configparser
import dataclasses
import os
import re
import sys
import tomllib
from abc import ABC, abstractmethod

from metaclass_registry import AutoRegisterMeta
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from nominal_refactor_advisor.ast_field_decoders import (
    ParameterAnnotations,
    kwarg_parameters,
    vararg_parameters,
)
from nominal_refactor_advisor.builtin_calls import (
    AttributeAccessCall,
    BuiltinCall,
    BuiltinCallName,
)
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.lexical_bindings import (
    ImportAlias,
    ImportBoundNameProjection,
)
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    StatementValues,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    FocusedSiteModuleFamilyMixin,
    ModuleSyntaxIndex,
    NonNestedScopeVisitor,
    ParsedModule,
    PythonModuleInputs,
    SourceModule,
)
from nominal_refactor_advisor.class_symbols import iter_class_definitions
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.observation_families import ShapeFamily
from nominal_refactor_advisor.observation_shapes import AssertedSubject, RestatingSite
from nominal_refactor_advisor.package_walks import WALKS_RECURSIVELY
from nominal_refactor_advisor.probe_owner import (
    DeclaredPathProbeOwner,
    ProbeOwner,
    ProbeOwnerResolver,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.registration_facets import (
    PackageWalkRoot,
    registry_config_walk_root,
    static_module_name,
)
from nominal_refactor_advisor.source_location import SourceLocation

# A subject needs this many distinct string arms before it is a family spelled out.
STRING_DISPATCH_MIN_ARMS = 3
# A key set needs this many keys before it is a record rather than one probe.
EXACT_KEY_SET_MIN_KEYS = 2
COMPREHENSION_NODES = (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)


@dataclass(frozen=True)
class RestatingSiteModule:
    """One module's restating sites, kept even when empty so a scan knows its modules."""

    module_name: str
    sites: tuple[RestatingSite, ...]


RestatingSiteModuleT = TypeVar("RestatingSiteModuleT", bound=RestatingSiteModule)


class SiteModuleFamily(ShapeFamily[RestatingSiteModuleT]):
    """A family of restating-site modules; subclasses declare what they match."""

    _registry_skip = True

    @classmethod
    @abstractmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        raise NotImplementedError

    @staticmethod
    def site(
        parsed_module: ParsedModule,
        node: ast.expr | ast.stmt | ast.arg | ast.alias,
        symbol: str,
        group: str,
        detail: tuple[str, ...],
    ) -> RestatingSite:
        return RestatingSite(
            file_path=parsed_module.file_path,
            lineno=node.lineno,
            symbol=symbol,
            group=group,
            detail=detail,
        )


class RestatingSiteFamily(
    FocusedSiteModuleFamilyMixin, SiteModuleFamily[RestatingSiteModuleT]
):
    """A local-only site family whose focused-report scan needs only target modules."""

    _registry_skip = True

    @classmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[RestatingSite, ...]
    ) -> RestatingSiteModuleT:
        return cls.item_type(module_name=parsed_module.module_name, sites=sites)

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[RestatingSiteModuleT]:
        return [cls.build_module(parsed_module, tuple(cls.sites(parsed_module)))]


class ModuleBuiltSiteFamily(RestatingSiteFamily[RestatingSiteModuleT]):
    """A site family that builds each module's record whole in `build_module`, because one
    walk fills several kinds of site; it yields no sites one at a time."""

    _registry_skip = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        return iter(())

    @classmethod
    @abstractmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[RestatingSite, ...]
    ) -> RestatingSiteModuleT:
        raise NotImplementedError


class NestedClassSiteFamily(RestatingSiteFamily[RestatingSiteModuleT]):
    """A site family that reads every class body of a module, nested classes included;
    each member says only what one class body yields."""

    _registry_skip = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        yield from cls._nested_class_sites(parsed_module, parsed_module.module.body, ())

    @classmethod
    def _nested_class_sites(
        cls, parsed_module: ParsedModule, body: Sequence[ast.stmt], outer: tuple[str, ...]
    ) -> Iterator[RestatingSite]:
        for statement in body:
            if isinstance(statement, ast.ClassDef):
                qualname = (*outer, statement.name)
                yield from cls.class_sites(parsed_module, statement, qualname)
                yield from cls._nested_class_sites(parsed_module, statement.body, qualname)

    @classmethod
    @abstractmethod
    def class_sites(
        cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]
    ) -> Iterator[RestatingSite]:
        raise NotImplementedError

def _string_constants(elements: list[ast.expr]) -> tuple[str, ...] | None:
    """The string values of a literal collection, or None if any element is not one."""

    values = tuple(
        element.value
        for element in elements
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    )
    return values if len(values) == len(elements) else None


def _literal_strings(node: ast.expr) -> tuple[str, ...] | None:
    """The string keys of a literal set, tuple, list or frozenset/set call."""

    match node:
        case (
            ast.Set(elts=elements) | ast.Tuple(elts=elements) | ast.List(elts=elements)
        ):
            return _string_constants(elements)
        case ast.Call(
            func=ast.Name(id=name),
            args=[
                ast.Set(elts=elements)
                | ast.Tuple(elts=elements)
                | ast.List(elts=elements)
            ],
        ) if (
            name in BuiltinCallName.set_constructor_names()
        ):
            return _string_constants(elements)
    return None


def _inside_assert(index: ModuleSyntaxIndex, node_index: int) -> bool:
    """Whether `node_index` lies inside an `assert` statement within its function."""

    nodes = index.depth_first_nodes
    parent_indices = index.parent_indices
    current = parent_indices[node_index]
    while current >= 0:
        parent = nodes[current]
        if isinstance(parent, ast.Assert):
            return True
        if isinstance(
            parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
        ):
            return False
        current = parent_indices[current]
    return False


_SUBJECT_ROOT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*")


def _comprehension_scope_for_subject(
    index: ModuleSyntaxIndex, node_index: int, subject: str
) -> int:
    """Return the enclosing comprehension node index if it binds `subject`'s root variable."""

    match = _SUBJECT_ROOT_RE.match(subject)
    if match is None:
        return -1
    root_name = match.group(0)
    nodes = index.depth_first_nodes
    parent_indices = index.parent_indices
    current = parent_indices[node_index]
    while current >= 0:
        parent = nodes[current]
        if isinstance(parent, COMPREHENSION_NODES):
            for generator in parent.generators:
                for target_node in ast.walk(generator.target):
                    if (
                        isinstance(target_node, ast.Name)
                        and target_node.id == root_name
                    ):
                        return current
        elif isinstance(
            parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
        ):
            return -1
        current = parent_indices[current]
    return -1


class StringDispatchSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """One subject compared against several string literals across multiple arms inside one function."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        index = parsed_module.syntax_index
        # (function, comp_scope, subject) -> node -> (symbol, literals compared at that node)
        arms: dict[tuple[int, int, str], dict[ast.AST, tuple[str, set[str]]]] = (
            defaultdict(dict)
        )
        branch_counts: dict[ast.AST, int] = {}

        def record(
            node_index: int,
            node: ast.AST,
            pairs: Iterable[tuple[str, str]],
            branches: int,
        ) -> None:
            function = index.scopes[
                index.scope_ids[node_index]
            ].executable_function_index
            if function < 0:
                return
            symbol = index.lexical_symbol(node_index)
            for subject, literal in pairs:
                comp_scope = _comprehension_scope_for_subject(index, node_index, subject)
                _symbol, literals = arms[(function, comp_scope, subject)].setdefault(
                    node, (symbol, set())
                )
                literals.add(literal)
                branch_counts[node] = branches

        for node_index, compare_node in index.indexed_nodes_of_type(ast.Compare):
            if _inside_assert(index, node_index):
                continue
            record(
                node_index,
                compare_node,
                cls.compare_node_arms(compare_node),
                1,
            )
        for node_index, match_node in index.indexed_nodes_of_type(ast.Match):
            match_arms, matched_cases = cls.match_node_arms(match_node)
            record(node_index, match_node, match_arms, matched_cases)

        for (_function, _comp_scope, subject), nodes in arms.items():
            if sum(branch_counts[node] for node in nodes) < 2:
                continue
            if (
                len(set().union(*(literals for _symbol, literals in nodes.values())))
                < STRING_DISPATCH_MIN_ARMS
            ):
                continue
            for node, (symbol, literals) in nodes.items():
                yield cls.site(
                    parsed_module, node, symbol, subject, tuple(sorted(literals))
                )

    @classmethod
    def compare_node_arms(cls, node: ast.Compare) -> Iterator[tuple[str, str]]:
        for operator, right in zip(node.ops, node.comparators):
            yield from cls.compare_arms(node.left, operator, right)

    @classmethod
    def match_node_arms(
        cls, node: ast.Match
    ) -> tuple[tuple[tuple[str, str], ...], int]:
        """Return `(subject, literal)` pairs and the count of distinct `case` arms
        with string patterns.

        A single `x in {'a', 'b', 'c'}` or single-case `match` tests one
        binary membership predicate (every literal yields the same branch),
        not multi-arm kind dispatch; cross-site rosters belong to
        `StringKeyedFamilyDetector` and `RestatedIdentityDetector`."""

        subject = ast.unparse(node.subject)
        pairs: list[tuple[str, str]] = []
        matched_cases = 0
        for case in node.cases:
            literals = tuple(cls.pattern_literals(case.pattern))
            if literals:
                matched_cases += 1
                pairs.extend((subject, literal) for literal in literals)
        return tuple(pairs), matched_cases

    @staticmethod
    def compare_arms(
        left: ast.expr, operator: ast.cmpop, right: ast.expr
    ) -> Iterator[tuple[str, str]]:
        match operator, left, right:
            case ast.Eq() | ast.NotEq(), _, ast.Constant(value=str() as literal):
                if not isinstance(left, ast.Constant):
                    yield ast.unparse(left), literal
            case ast.Eq() | ast.NotEq(), ast.Constant(value=str() as literal), _:
                yield ast.unparse(right), literal
            case (
                ast.In() | ast.NotIn(),
                _,
                ast.Set(elts=elements)
                | ast.Tuple(elts=elements)
                | ast.List(elts=elements),
            ):
                for literal in _string_constants(elements) or ():
                    yield ast.unparse(left), literal

    @classmethod
    def pattern_literals(cls, pattern: ast.pattern) -> Iterator[str]:
        match pattern:
            case ast.MatchValue(value=ast.Constant(value=str() as literal)):
                yield literal
            case ast.MatchOr(patterns=alternatives):
                for alternative in alternatives:
                    yield from cls.pattern_literals(alternative)


@dataclass(frozen=True)
class ErasedRecordSite(RestatingSite):
    """The one construction of an erased record: `group` names the record,
    `detail` the keys its construction reads, `record_line` its declaration."""

    record_line: int

    @property
    def record_location(self) -> SourceLocation:
        return SourceLocation(self.file_path, self.record_line, self.group)


class ErasedRecordSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A module-private dataclass whose every field is typed `object`/`Any`, built at
    exactly one call site whose every keyword reads one mapping by a literal key.

    Such a record says nothing the read site did not: one key per field, no type.
    A record built at a second site, or from anything but the reads, consolidates
    a shape and is not this site. Module-private (`_Name`) is the record's own
    visibility declaration, so its module holds every construction.
    """

    item_type = RestatingSiteModule
    ERASED_ANNOTATIONS: ClassVar[frozenset[str]] = frozenset(
        {object.__name__, Any.__name__}
    )
    DATACLASS_DECORATOR: ClassVar[str] = dataclasses.dataclass.__name__
    MAPPING_GET: ClassVar[str] = dict.get.__name__
    PRIVATE_PREFIX: ClassVar[str] = "_"

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        records = {
            node.name: node
            for node in parsed_module.module.body
            if isinstance(node, ast.ClassDef) and cls.is_erased_record(node)
        }
        if not records:
            return
        index = parsed_module.syntax_index
        constructions: dict[str, list[tuple[int, ast.Call]]] = defaultdict(list)
        for node_index, call in index.indexed_nodes_of_type(ast.Call):
            match call.func:
                case ast.Name(id=name) if name in records:
                    constructions[name].append((node_index, call))
        for name, calls in constructions.items():
            if len(calls) != 1:
                continue
            ((node_index, call),) = calls
            keys = cls.read_keys(call)
            if keys is None:
                continue
            yield ErasedRecordSite(
                file_path=parsed_module.file_path,
                lineno=call.lineno,
                symbol=index.lexical_symbol(node_index),
                group=name,
                detail=keys,
                record_line=records[name].lineno,
            )

    @classmethod
    def is_erased_record(cls, node: ast.ClassDef) -> bool:
        if not node.name.startswith(cls.PRIVATE_PREFIX):
            return False
        if not any(cls.is_dataclass_decorator(decorator) for decorator in node.decorator_list):
            return False
        annotations = tuple(
            statement.annotation
            for statement in node.body
            if isinstance(statement, ast.AnnAssign)
        )
        return bool(annotations) and all(
            cls.is_erased(annotation) for annotation in annotations
        )

    @classmethod
    def is_dataclass_decorator(cls, decorator: ast.expr) -> bool:
        match decorator:
            case ast.Call(func=callee):
                return cls.is_dataclass_decorator(callee)
            case ast.Name(id=name) | ast.Attribute(attr=name):
                return name == cls.DATACLASS_DECORATOR
        return False

    @classmethod
    def is_erased(cls, annotation: ast.expr) -> bool:
        match annotation:
            case ast.Name(id=name) | ast.Attribute(attr=name):
                return name in cls.ERASED_ANNOTATIONS
            case ast.Constant(value=str() as text):
                return text.rpartition(".")[2] in cls.ERASED_ANNOTATIONS
        return False

    @classmethod
    def read_keys(cls, call: ast.Call) -> tuple[str, ...] | None:
        """The keys the construction reads off one mapping, or None unless every
        argument is a keyword whose value is such a read."""

        keywords = CallKeywords.of(call.keywords)
        if call.args or keywords.splats or not keywords.named:
            return None
        reads = tuple(cls.mapping_read(value) for value in keywords.by_name.values())
        if None in reads:
            return None
        subjects = {subject for subject, _key in reads}
        if len(subjects) != 1:
            return None
        return tuple(sorted(key for _subject, key in reads))

    @classmethod
    def mapping_read(cls, value: ast.expr) -> tuple[str, str] | None:
        match value:
            case ast.Call(
                func=ast.Attribute(value=subject, attr=method),
                args=[ast.Constant(value=str() as key), *defaults],
                keywords=[],
            ) if method == cls.MAPPING_GET and len(defaults) <= 1:
                return ast.unparse(subject), key
            case ast.Subscript(value=subject, slice=ast.Constant(value=str() as key)):
                return ast.unparse(subject), key
        return None


def imported_module_names(parsed_module: ParsedModule) -> frozenset[str]:
    """Names this module binds with `import x` / `import x as y`: modules, not instances."""

    return frozenset(
        name
        for _node_index, node in parsed_module.syntax_index.indexed_nodes_of_type(ast.Import)
        for name in ImportBoundNameProjection(node).names()
    )


@dataclass(frozen=True)
class AttributeProbeSyntax:
    """One call that reaches an attribute by a literal name, with the syntax around it."""

    access: AttributeAccessCall
    name: str
    node_index: int
    index: ModuleSyntaxIndex
    module: ast.Module
    imported_modules: Mapping[str, str]
    """Each name `import` binds in the module, and the module it binds."""

    @property
    def receiver(self) -> ast.expr:
        return self.access.object_argument

    @cached_property
    def ancestors(self) -> tuple[ast.AST, ...]:
        return self.index.ancestor_nodes(self.node_index)

    @cached_property
    def function(self) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        """The function the call runs in, or None at module or class level."""

        position = self.index.scopes[self.index.scope_ids[self.node_index]].executable_function_index
        if position < 0:
            return None
        return self.index.depth_first_nodes[position]

    @property
    def scope(self) -> ast.AST:
        """What the call's names are bound in: its function, else its module."""

        return self.function or self.module

    @cached_property
    def receiver_spelled(self) -> str:
        return ast.unparse(self.receiver)

    def receiver_bindings(self) -> tuple[ast.expr, ...] | None:
        """The values the receiver name is assigned in its scope, when plain
        assignments are its only bindings; None for any other receiver."""

        return _assigned_values(self.receiver, self.scope)

    def receiver_iterated_from(self) -> tuple[ast.expr, ...]:
        """What a comprehension around the call iterates when its target is the receiver name."""

        if not isinstance(self.receiver, ast.Name):
            return ()
        return tuple(
            generator.iter
            for ancestor in self.ancestors
            if isinstance(ancestor, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp)
            for generator in ancestor.generators
            if isinstance(generator.target, ast.Name) and generator.target.id == self.receiver.id
        )

    def receiver_is_argument_of(self, callees: frozenset[str]) -> bool:
        """Whether the call's scope passes the receiver, first, to a callee of these names."""

        return any(
            isinstance(node, ast.Call)
            and node.args
            and ast.unparse(node.args[0]) == self.receiver_spelled
            and ExpressionReference.decoded(node.func).terminal_name in callees
            for node in ast.walk(self.scope)
        )


def _assigned_values(receiver: ast.expr, scope: ast.AST) -> tuple[ast.expr, ...] | None:
    """The values `scope` assigns the name `receiver`, when `name = value` is the
    only way the scope binds it: None for a parameter, a loop or `with` target,
    a walrus, an augmented assignment or any receiver that is not a name."""

    if not isinstance(receiver, ast.Name):
        return None
    name = receiver.id
    values: list[ast.expr] = []
    plain_targets: set[int] = set()
    for node in ast.walk(scope):
        match node:
            case ast.Assign(targets=targets, value=value):
                for target in targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        values.append(value)
                        plain_targets.add(id(target))
            case ast.AnnAssign(target=ast.Name(id=bound) as target, value=value) if bound == name:
                plain_targets.add(id(target))
                if value is not None:
                    values.append(value)
            case ast.arg(arg=bound) if bound == name:
                return None
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Name)
            and node.id == name
            and not isinstance(node.ctx, ast.Load)
            and id(node) not in plain_targets
        ):
            return None
    return tuple(values)


class AttributeProbeExemption(ABC):
    """A probe by literal name that restates no declaration of the scan's.

    Each member recognises one shape and says why that shape holds no type
    fact; the members are tried in declaration order and the first that
    recognises a probe exempts it.
    """

    reason: ClassVar[str]

    @classmethod
    @abstractmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        raise NotImplementedError

    @classmethod
    def first_for(cls, probe: AttributeProbeSyntax) -> str | None:
        """The reason of the first exemption that recognises the probe, or None."""

        return next(
            (exemption.reason for exemption in EXEMPTIONS if exemption.exempts(probe)),
            None,
        )


class CallableMetadataProbe(AttributeProbeExemption):
    """`__qualname__` and `__name__` are what the runtime gives every function and
    class; `func`, `args` and `keywords` are `functools.partial`'s, read from a
    callable the same function inspects. No declaration of ours holds either."""

    reason = "stdlib attribute of a callable"
    RUNTIME_NAMES: ClassVar[frozenset[str]] = frozenset(("__qualname__", "__name__"))
    PARTIAL_NAMES: ClassVar[frozenset[str]] = frozenset(("func", "args", "keywords"))
    INSPECTIONS: ClassVar[frozenset[str]] = frozenset(
        (
            "callable",
            "iscoroutinefunction",
            "isfunction",
            "ismethod",
            "isgeneratorfunction",
            "isasyncgenfunction",
            "signature",
        )
    )

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        if probe.name in cls.RUNTIME_NAMES:
            return True
        return probe.name in cls.PARTIAL_NAMES and probe.receiver_is_argument_of(cls.INSPECTIONS)


class StdlibObjectProbe(AttributeProbeExemption):
    """The receiver is a local the function binds only from a standard-library call
    (`ctypes.CDLL(...)`, `iter(...)`, `open(...)`): an object no declaration of the
    scan's types, so its probe belongs where it already is, at that boundary."""

    reason = "standard-library object"
    BUILTIN_CONSTRUCTORS: ClassVar[frozenset[str]] = frozenset(("iter", "open", "memoryview"))

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        bindings = probe.receiver_bindings()
        if not bindings:
            return False
        values = [value for value in bindings if not cls.is_none(value)]
        return bool(values) and all(cls.is_stdlib_call(value, probe) for value in values)

    @staticmethod
    def is_none(value: ast.expr) -> bool:
        return isinstance(value, ast.Constant) and value.value is None

    @classmethod
    def is_stdlib_call(cls, value: ast.expr, probe: AttributeProbeSyntax) -> bool:
        if not isinstance(value, ast.Call):
            return False
        callee = value.func
        if isinstance(callee, ast.Name):
            return callee.id in cls.BUILTIN_CONSTRUCTORS
        while isinstance(callee, ast.Attribute):
            callee = callee.value
        if not isinstance(callee, ast.Name) or callee.id not in probe.imported_modules:
            return False
        module = probe.imported_modules[callee.id]
        return module.partition(".")[0] in sys.stdlib_module_names


class StdlibExceptionProbe(AttributeProbeExemption):
    """The receiver is the bound exception of an enclosing `except` catching a
    concrete builtin or standard-library exception (such as `except OSError as error:
    getattr(error, "winerror", None)`): platform-conditional attributes on stdlib
    exceptions cannot be declared by the scanned codebase."""

    reason = "standard-library exception"

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        match probe.receiver:
            case ast.Name(id=receiver_name):
                pass
            case _:
                return False
        for ancestor in reversed(probe.ancestors):
            match ancestor:
                case ast.ExceptHandler(
                    name=bound_name, type=exc_type
                ) if bound_name == receiver_name:
                    return cls.is_stdlib_exception_type(exc_type, probe)
        return False

    @classmethod
    def is_stdlib_exception_type(
        cls, exc_type: ast.expr | None, probe: AttributeProbeSyntax
    ) -> bool:
        match exc_type:
            case ast.Tuple(elts=elements):
                return bool(elements) and all(
                    cls.is_stdlib_exception_type(element, probe)
                    for element in elements
                )
            case ast.Name(id=name):
                if name in probe.imported_modules:
                    module = probe.imported_modules[name]
                    return module.partition(".")[0] in sys.stdlib_module_names
                builtin_value = builtins.__dict__.get(name)
                return (
                    builtin_value.__class__ is type
                    and builtin_value not in (BaseException, Exception)
                    and BaseException in builtin_value.__mro__
                )
            case ast.Attribute():
                root: ast.expr = exc_type
                while isinstance(root, ast.Attribute):
                    root = root.value
                match root:
                    case ast.Name(id=root_name) if root_name in probe.imported_modules:
                        module = probe.imported_modules[root_name]
                        return module.partition(".")[0] in sys.stdlib_module_names
                return False
            case _:
                return False


class DunderProtocolProbe(AttributeProbeExemption):
    """A `__name__` the data model or a published protocol defines (`__rich__`,
    `__rich_measure__`): any object may answer it, so it is a protocol of every
    object, not an attribute list of one of the scan's types."""

    reason = "dunder protocol"

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        return is_dunder(probe.name)


class ModuleObjectProbe(AttributeProbeExemption):
    """The receiver is a module `import_module` loaded: what a module defines is
    its own namespace, which no class declaration holds."""

    reason = "module object"
    LOADER = "import_module"

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        bound = probe.receiver_bindings()
        iterated = probe.receiver_iterated_from()
        sources = (*iterated, *(bound or ())) if iterated else bound
        return bool(sources) and all(
            cls.loads_modules(source, probe.scope, frozenset()) for source in sources
        )

    @classmethod
    def loads_modules(cls, value: ast.expr, scope: ast.AST, seen: frozenset[str]) -> bool:
        """A call of `import_module`, a comprehension of them, or a name the scope
        binds only to those."""

        match value:
            case ast.Call(func=callee):
                return ExpressionReference.decoded(callee).terminal_name == cls.LOADER
            case ast.ListComp(elt=element) | ast.SetComp(elt=element) | ast.GeneratorExp(elt=element):
                return cls.loads_modules(element, scope, seen)
            case ast.Name(id=name) if name not in seen:
                values = _assigned_values(value, scope)
                return bool(values) and all(
                    cls.loads_modules(bound, scope, seen | {name}) for bound in values
                )
        return False


class InitializationGuardProbe(AttributeProbeExemption):
    """The probe guards against an object whose `__init__` has not run: inside a
    `__repr__` on the method's own object, or as the test of a branch that only
    raises or warns (a forgotten `super().__init__()`, `CSS` set on a widget).
    The attribute is declared; the probe checks the declaration was carried out."""

    reason = "initialization or misuse guard"
    REPRESENTATIONS: ClassVar[frozenset[str]] = frozenset(("__repr__", "__rich_repr__", "__str__"))
    REPORTS: ClassVar[frozenset[str]] = frozenset(
        ("warn", "warning", "error", "exception", "critical")
    )

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        return cls.in_own_representation(probe) or cls.tests_a_report(probe)

    @classmethod
    def in_own_representation(cls, probe: AttributeProbeSyntax) -> bool:
        function = probe.function
        if function is None or function.name not in cls.REPRESENTATIONS:
            return False
        arguments = [*function.args.posonlyargs, *function.args.args]
        return (
            bool(arguments)
            and isinstance(probe.receiver, ast.Name)
            and probe.receiver.id == arguments[0].arg
        )

    @classmethod
    def tests_a_report(cls, probe: AttributeProbeSyntax) -> bool:
        tested = probe.access.node
        ancestors = probe.ancestors
        if ancestors and isinstance(ancestors[-1], ast.UnaryOp) and isinstance(ancestors[-1].op, ast.Not):
            tested, ancestors = ancestors[-1], ancestors[:-1]
        return (
            bool(ancestors)
            and isinstance(ancestors[-1], ast.If)
            and ancestors[-1].test is tested
            and cls.only_reports(ancestors[-1].body)
        )

    @classmethod
    def only_reports(cls, statements: list[ast.stmt]) -> bool:
        return bool(statements) and all(cls.reports(statement) for statement in statements)

    @classmethod
    def reports(cls, statement: ast.stmt) -> bool:
        match statement:
            case ast.Raise() | ast.Pass() | ast.Import() | ast.ImportFrom():
                return True
            case ast.Expr(value=ast.Call(func=callee)):
                return ExpressionReference.decoded(callee).terminal_name in cls.REPORTS
            case ast.If(body=body, orelse=orelse):
                return cls.only_reports(body) and (not orelse or cls.only_reports(orelse))
        return False


class LambdaAssignmentProbe(AttributeProbeExemption):
    """`lambda value: setattr(target, "name", value)`: a lambda cannot hold an
    assignment statement, so `setattr` is how it spells `target.name = value`."""

    reason = "assignment inside a lambda"

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        ancestors = probe.ancestors
        return (
            probe.access.assigns
            and bool(ancestors)
            and isinstance(ancestors[-1], ast.Lambda)
            and ancestors[-1].body is probe.access.node
        )


class NominalFallbackProbe(AttributeProbeExemption):
    """The probe runs only where an `isinstance` test of the same receiver said
    no: it is the open protocol a nominal decoder falls back to for every other
    object. That is a later operand of an `or` after the test (`isinstance(obj,
    Visual) or hasattr(obj, "textualize")`), the `else` of an `if` on the test,
    or a statement after `if isinstance(obj, C): return ...`. A probe after a
    test that said yes asks for a member the tested type does not declare, and
    stays a finding."""

    reason = "fallback of an isinstance decoder"
    TEST = "isinstance"
    EXITS: ClassVar[tuple[type[ast.stmt], ...]] = (ast.Return, ast.Raise, ast.Continue, ast.Break)

    @classmethod
    def exempts(cls, probe: AttributeProbeSyntax) -> bool:
        chain = (*probe.ancestors, probe.access.node)
        return any(
            cls.reached_when_refused(parent, child, probe)
            for parent, child in zip(chain, chain[1:])
        )

    @classmethod
    def tests_receiver(cls, expression: ast.AST, probe: AttributeProbeSyntax) -> bool:
        return (
            isinstance(expression, ast.Call)
            and ExpressionReference.decoded(expression.func).terminal_name == cls.TEST
            and bool(expression.args)
            and ast.unparse(expression.args[0]) == probe.receiver_spelled
        )

    @classmethod
    def reached_when_refused(cls, parent: ast.AST, child: ast.AST, probe: AttributeProbeSyntax) -> bool:
        match parent:
            case ast.BoolOp(op=ast.Or(), values=values):
                return any(cls.tests_receiver(value, probe) for value in values[: values.index(child)])
            case ast.If(test=test, orelse=orelse) if child in orelse:
                return cls.tests_receiver(test, probe)
        for field in ("body", "orelse", "finalbody"):
            statements = getattr(parent, field, None)
            if isinstance(statements, list) and child in statements:
                return any(
                    isinstance(earlier, ast.If)
                    and cls.tests_receiver(earlier.test, probe)
                    and bool(earlier.body)
                    and isinstance(earlier.body[-1], cls.EXITS)
                    for earlier in statements[: statements.index(child)]
                )
        return False


EXEMPTIONS: tuple[type[AttributeProbeExemption], ...] = tuple(AttributeProbeExemption.__subclasses__())


def is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


@dataclass(frozen=True)
class NamedAttributeSite(RestatingSite):
    """A call reaching an attribute by a literal name, with its receiver's declared path.

    `exemption` is the reason no declaration of the scan's can hold the probe,
    or None when one can.
    """

    owner: DeclaredPathProbeOwner
    looks_up: bool
    exemption: str | None

    @property
    def probed_name(self) -> str:
        return self.detail[1]


@dataclass(frozen=True)
class AttributeStores:
    """The attribute names one module stores, by where it stores them.

    A method stores on its own object (`self.name = ...`, `setattr(self, "name",
    ...)`): those names belong to its class. A class whose methods store on
    their object by a computed name, or through `__dict__` or `vars`, can hold
    any name. Every other store, on any other receiver, could reach any object.
    """

    by_class: tuple[tuple[str, tuple[str, ...]], ...] = ()
    unbounded_classes: tuple[str, ...] = ()
    elsewhere: tuple[str, ...] = ()

    NAMESPACES: ClassVar[frozenset[str]] = frozenset(("__dict__",))
    NAMESPACE_CALLS: ClassVar[frozenset[str]] = frozenset(("vars",))
    SETTERS: ClassVar[frozenset[str]] = frozenset(("setattr", "__setattr__", "delattr", "__delattr__"))

    @classmethod
    def of(cls, parsed_module: ParsedModule) -> AttributeStores:
        index = parsed_module.syntax_index
        names_by_symbol: dict[str, set[str]] = {}
        symbol_order: list[str] = []
        method_info_by_id: dict[int, tuple[str, str]] = {}
        for qualname, class_node in iter_class_definitions(list(parsed_module.module.body)):
            symbol = f"{parsed_module.module_name}.{qualname}"
            symbol_order.append(symbol)
            names_by_symbol[symbol] = set()
            for method in FunctionDefinition.within(class_node.body):
                arguments = [*method.args.posonlyargs, *method.args.args]
                if not arguments:
                    continue
                method_info_by_id[id(method)] = (symbol, arguments[0].arg)
        unbounded: set[str] = set()
        elsewhere: set[str] = set()
        scopes = index.scopes
        scope_ids = index.scope_ids
        depth_first = index.depth_first_nodes
        scope_method_cache: dict[int, tuple[tuple[str, str], ...]] = {}
        for node_index, node in (
            *index.indexed_nodes_of_type(ast.Attribute),
            *index.indexed_nodes_of_type(ast.Call),
        ):
            scope_id = scope_ids[node_index]
            enclosing = scope_method_cache.get(scope_id)
            if enclosing is None:
                enclosing = tuple(
                    info
                    for fn_idx in scopes[scope_id].function_node_indices
                    if (info := method_info_by_id.get(id(depth_first[fn_idx]))) is not None
                )
                scope_method_cache[scope_id] = enclosing
            was_attributed = False
            for symbol, own in enclosing:
                stored = cls.stored_name(node, own)
                if stored is None:
                    continue
                was_attributed = True
                if stored == "":
                    unbounded.add(symbol)
                else:
                    names_by_symbol[symbol].add(stored)
            if not was_attributed:
                stored = cls.stored_name(node, None)
                if stored:
                    elsewhere.add(stored)
        by_class = tuple(
            (symbol, tuple(sorted(names_by_symbol[symbol])))
            for symbol in symbol_order
        )
        return cls(by_class, tuple(sorted(unbounded)), tuple(sorted(elsewhere)))

    @classmethod
    def stored_name(cls, node: ast.AST, own: str | None) -> str | None:
        """The name `node` stores on `own` (any receiver when None); "" for a name
        computed at run time or a namespace write; None when it stores nothing there."""

        match node:
            case ast.Attribute(value=receiver, attr=name, ctx=ast.Store() | ast.Del()):
                if cls.is_own(receiver, own):
                    return "" if name in cls.NAMESPACES else name
            case ast.Attribute(value=receiver, attr=name) if name in cls.NAMESPACES and own is not None:
                if cls.is_own(receiver, own):
                    return ""
            case ast.Call(func=callee, args=[receiver, *rest]) if ExpressionReference.decoded(callee).terminal_name in cls.NAMESPACE_CALLS:
                if own is not None and not rest and cls.is_own(receiver, own):
                    return ""
            case ast.Call(func=callee, args=[receiver, name, *_]) if ExpressionReference.decoded(callee).terminal_name in cls.SETTERS:
                if cls.is_own(receiver, own):
                    match name:
                        case ast.Constant(value=str() as literal):
                            return literal
                    return "" if own is not None else None
        return None

    @staticmethod
    def is_own(receiver: ast.expr, own: str | None) -> bool:
        return own is None or (isinstance(receiver, ast.Name) and receiver.id == own)


@dataclass(frozen=True)
class NamedAttributeSiteModule(RestatingSiteModule):
    """One module's probes by literal name and the attribute names it stores."""

    sites: tuple[NamedAttributeSite, ...]
    stores: AttributeStores


class NamedAttributeSiteFamily(RestatingSiteFamily[NamedAttributeSiteModule]):
    """getattr/hasattr/setattr/delattr by a literal name, or by a module constant holding one.

    A name computed at run time (read from `_fields`, a loop variable) restates
    nothing: the attribute list is whatever the owner supplies. A literal, or a
    module-level string constant, spells one attribute of the receiver's type.
    An imported module is not a type of ours: `hasattr(os, "pidfd_open")` asks
    what this platform build provides, which no declaration of ours can hold.
    Each site carries its receiver's declared path, for the scan to type, and
    the first `AttributeProbeExemption` that recognises it.
    """

    item_type = NamedAttributeSiteModule

    @classmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[RestatingSite, ...]
    ) -> NamedAttributeSiteModule:
        return NamedAttributeSiteModule(
            module_name=parsed_module.module_name,
            sites=sites,
            stores=AttributeStores.of(parsed_module),
        )

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[NamedAttributeSite]:
        index = parsed_module.syntax_index
        constants = cls.string_constants(parsed_module)
        imported = cls.imported_modules(parsed_module)
        resolver = ProbeOwnerResolver.of(parsed_module)
        for node_index, call in index.indexed_nodes_of_type(ast.Call):
            access = BuiltinCall.decoded(call).as_attribute_access()
            if access is not None and isinstance(call.func, ast.Name):
                receiver = access.object_argument
                if isinstance(receiver, ast.Name) and receiver.id in imported:
                    continue
                spelled = cls.attribute_name(access.name_argument, constants)
                if spelled is None:
                    if (
                        call.func.id == "getattr"
                        and len(call.args) == 3
                        and isinstance(access.name_argument, ast.JoinedStr)
                    ):
                        yield NamedAttributeSite(
                            file_path=parsed_module.file_path,
                            lineno=call.lineno,
                            symbol=index.lexical_symbol(node_index),
                            group=ast.unparse(receiver),
                            detail=(access.description, ast.unparse(access.name_argument)),
                            owner=resolver.owner(receiver),
                            looks_up=False,
                            exemption=None,
                        )
                    continue
                probe = AttributeProbeSyntax(
                    access, spelled, node_index, index, parsed_module.module, imported
                )
                yield NamedAttributeSite(
                    file_path=parsed_module.file_path,
                    lineno=call.lineno,
                    symbol=index.lexical_symbol(node_index),
                    group=ast.unparse(receiver),
                    detail=(access.description, spelled),
                    owner=resolver.owner(receiver),
                    looks_up=access.looks_up,
                    exemption=AttributeProbeExemption.first_for(probe),
                )
                continue
            namespace_probe = cls._namespace_get_probe(call, constants, imported)
            if namespace_probe is not None:
                desc, receiver, spelled = namespace_probe
                yield NamedAttributeSite(
                    file_path=parsed_module.file_path,
                    lineno=call.lineno,
                    symbol=index.lexical_symbol(node_index),
                    group=ast.unparse(receiver),
                    detail=(desc, spelled),
                    owner=resolver.owner(receiver),
                    looks_up=True,
                    exemption=None,
                )

    _CLASS_LOCAL_DICT_RECEIVERS: ClassVar[frozenset[str]] = frozenset(
        {"self", "cls", "owner", "root", "ancestor", "module"}
    )

    @classmethod
    def _namespace_get_probe(
        cls,
        call: ast.Call,
        constants: dict[str, str],
        imported: dict[str, str],
    ) -> tuple[str, ast.expr, str] | None:
        """Recognise `vars(obj).get('attr', ...)` and foreign `obj.__dict__.get('attr', ...)`."""

        match call:
            case ast.Call(
                func=ast.Attribute(value=namespace, attr="get"),
                args=[key_arg, *_],
            ):
                pass
            case _:
                return None
        spelled = cls.attribute_name(key_arg, constants)
        if spelled is None or is_dunder(spelled):
            return None
        match namespace:
            case ast.Call(func=ast.Name(id="vars"), args=[receiver], keywords=[]):
                if isinstance(receiver, ast.Name) and receiver.id in imported:
                    return None
                return ("vars().get", receiver, spelled)
            case ast.Attribute(value=receiver, attr="__dict__"):
                if isinstance(receiver, ast.Name) and (
                    receiver.id in imported
                    or receiver.id in cls._CLASS_LOCAL_DICT_RECEIVERS
                ):
                    return None
                return ("__dict__.get", receiver, spelled)
        return None

    @staticmethod
    def imported_modules(parsed_module: ParsedModule) -> dict[str, str]:
        """Each name `import x` / `import x as y` binds, and the module it binds."""

        return {
            alias.asname or alias.name.partition(".")[0]: (
                alias.name if alias.asname else alias.name.partition(".")[0]
            )
            for _node_index, node in parsed_module.syntax_index.indexed_nodes_of_type(ast.Import)
            for alias in node.names
        }

    @staticmethod
    def string_constants(parsed_module: ParsedModule) -> dict[str, str]:
        """Module-level `NAME = "literal"` bindings."""

        constants: dict[str, str] = {}
        for statement in parsed_module.module.body:
            match statement:
                case ast.Assign(
                    targets=[ast.Name(id=name)],
                    value=ast.Constant(value=str() as value),
                ) | ast.AnnAssign(
                    target=ast.Name(id=name), value=ast.Constant(value=str() as value)
                ):
                    constants[name] = value
        return constants

    @staticmethod
    def attribute_name(expression: ast.expr, constants: dict[str, str]) -> str | None:
        match expression:
            case ast.Constant(value=str() as value):
                return value
            case ast.Name(id=name):
                return constants.get(name)
        return None


WRAPPERS = BuiltinCallName.key_view_wrapper_names()

SET_METHODS = frozenset(
    ("issubset", "issuperset", "isdisjoint", "difference", "symmetric_difference")
)

KEYS = "keys"

def mapping_of(node: ast.expr) -> tuple[ast.expr, bool] | None:
    """The expression whose keys `node` collects, and whether `.keys()` says it is a mapping.

    A bare `set(x)` collects a mapping's keys only if `x` is a mapping, which the
    caller must establish; `x.keys()` establishes it.
    """

    match node:
        case ast.Call(func=ast.Attribute(value=receiver, attr=KEYS), args=[]):
            return receiver, True
        case ast.Call(func=ast.Name(id=name), args=[inner]) if name in WRAPPERS:
            keys_of = mapping_of(inner)
            if keys_of is not None:
                return keys_of
            if isinstance(inner, (ast.Name, ast.Attribute, ast.Subscript)):
                return inner, False
    return None

def literal_keys(node: ast.expr) -> tuple[str, ...] | None:
    keys = _literal_strings(node)
    if keys is None or len(set(keys)) < EXACT_KEY_SET_MIN_KEYS:
        return None
    return tuple(sorted(set(keys)))


class ExactKeySetSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A literal key collection compared with, or subtracted from, a mapping's keys."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        index = parsed_module.syntax_index
        keyed = cls.string_keyed_receivers(index)
        for node_index, node in (
            *index.indexed_nodes_of_type(ast.Compare),
            *index.indexed_nodes_of_type(ast.BinOp),
            *index.indexed_nodes_of_type(ast.Call),
            *index.indexed_nodes_of_type(ast.GeneratorExp),
        ):
            function = index.scopes[
                index.scope_ids[node_index]
            ].executable_function_index
            for mapping, keys in cls.restatements(node, keyed[function]):
                yield cls.site(
                    parsed_module,
                    node,
                    index.lexical_symbol(node_index),
                    f"{node.lineno}:{node.col_offset}",
                    (ast.unparse(mapping), *keys),
                )

    @staticmethod
    def string_keyed_receivers(index) -> dict[int, set[str]]:
        """Per function, the expressions it reads by a string key: those are mappings."""

        keyed: dict[int, set[str]] = defaultdict(set)
        for node_index, node in index.indexed_nodes_of_type(ast.Subscript):
            if isinstance(node.slice, ast.Constant) and isinstance(
                node.slice.value, str
            ):
                function = index.scopes[
                    index.scope_ids[node_index]
                ].executable_function_index
                keyed[function].add(ast.unparse(node.value))
        for node_index, node in index.indexed_nodes_of_type(ast.Call):
            match node:
                case ast.Call(
                    func=ast.Attribute(
                        value=receiver, attr="get" | "pop" | "setdefault"
                    ),
                    args=[ast.Constant(value=str()), *_],
                ):
                    function = index.scopes[
                        index.scope_ids[node_index]
                    ].executable_function_index
                    keyed[function].add(ast.unparse(receiver))
        return keyed

    @classmethod
    def restatements(
        cls, node: ast.AST, keyed: set[str]
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        match node:
            case ast.Compare(
                left=left,
                ops=[
                    ast.Eq() | ast.NotEq() | ast.Lt() | ast.LtE() | ast.Gt() | ast.GtE()
                ],
                comparators=[right],
            ):
                yield from cls.pair(left, right, keyed)
            case ast.BinOp(
                left=left,
                op=ast.Sub() | ast.BitAnd() | ast.BitOr() | ast.BitXor(),
                right=right,
            ):
                yield from cls.pair(left, right, keyed)
            case ast.Call(
                func=ast.Attribute(value=viewed, attr=method), args=[literal]
            ) if (method in SET_METHODS):
                yield from cls.pair(viewed, literal, keyed)
            case ast.GeneratorExp(
                elt=ast.Compare(
                    left=ast.Name(id=key),
                    ops=[ast.In() | ast.NotIn()],
                    comparators=[mapping],
                ),
                generators=[
                    ast.comprehension(target=ast.Name(id=target), iter=literal)
                ],
            ) if (
                key == target
            ):
                keys = literal_keys(literal)
                if keys is not None and ast.unparse(mapping) in keyed:
                    yield mapping, keys

    @staticmethod
    def pair(
        first: ast.expr, second: ast.expr, keyed: set[str]
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for viewed, literal in ((first, second), (second, first)):
            found = mapping_of(viewed)
            keys = literal_keys(literal)
            if found is None or keys is None:
                continue
            mapping, by_keys_view = found
            if by_keys_view or ast.unparse(mapping) in keyed:
                yield mapping, keys
                return


@dataclass(frozen=True)
class ForeignAbsenceSite(RestatingSite):
    """A foreign absence probe with the class its receiver is declared as."""

    owner: ProbeOwner


@dataclass(frozen=True)
class ForeignAbsenceSiteModule(RestatingSiteModule):
    """One module's foreign absence probes, each with its owner."""

    sites: tuple[ForeignAbsenceSite, ...]


class ForeignAbsenceSiteFamily(RestatingSiteFamily[ForeignAbsenceSiteModule]):
    """`other.attr is None` and `is not None` on an object that is not the method's own.
    A probe in an `assert`'s condition observes a state and selects no behaviour, as a type
    test there does (`AssertedSubject`), so no state the type declares could replace it."""

    item_type = ForeignAbsenceSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ForeignAbsenceSite]:
        index = parsed_module.syntax_index
        modules = imported_module_names(parsed_module)
        resolver = ProbeOwnerResolver.of(parsed_module)
        for node_index, node in index.indexed_nodes_of_type(ast.Compare):
            match node:
                case ast.Compare(
                    left=ast.Attribute(value=receiver, attr=attribute),
                    ops=[ast.Is() | ast.IsNot() as operator],
                    comparators=[ast.Constant(value=None)],
                ):
                    pass
                case _:
                    continue
            if cls.is_own_or_module(receiver, node_index, index, modules):
                continue
            if AssertedSubject.asserts((*index.ancestor_nodes(node_index), node)):
                continue
            yield ForeignAbsenceSite(
                file_path=parsed_module.file_path,
                lineno=node.lineno,
                symbol=index.lexical_symbol(node_index),
                group=ast.unparse(receiver),
                detail=(
                    attribute,
                    "is None" if isinstance(operator, ast.Is) else "is not None",
                ),
                owner=resolver.owner(receiver),
            )

    @staticmethod
    def is_own_or_module(
        receiver: ast.expr, node_index: int, index, modules: frozenset[str]
    ) -> bool:
        root = receiver
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return False
        if root.id in modules and root is receiver:
            return True
        function = index.scopes[index.scope_ids[node_index]].executable_function_index
        if function < 0:
            return False
        method = index.depth_first_nodes[function]
        owner = index.parent_node(function)
        arguments = [*method.args.posonlyargs, *method.args.args]
        return (
            isinstance(owner, ast.ClassDef)
            and bool(arguments)
            and arguments[0].arg == root.id
        )


class ForwardingFacadeSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A class whose members only forward to an object it holds in an attribute.

    The first site of a facade is the class itself (detail: held class, or "" when
    unresolved); every further site is one forwarding member (detail: member name,
    kind, target). A facade needs two forwards to one held attribute.
    """

    item_type = RestatingSiteModule

    MIN_FORWARDS = 2
    CLASS_SITE = "class"

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        index = parsed_module.syntax_index
        for node_index, node in index.indexed_nodes_of_type(ast.ClassDef):
            held = cls.held_attributes(node)
            forwards: dict[str, list[tuple[ast.FunctionDef, str, str]]] = defaultdict(
                list
            )
            for member in node.body:
                if isinstance(member, ast.FunctionDef):
                    forwarded = cls.forward(member, frozenset(held))
                    if forwarded is not None:
                        forwards[forwarded[0]].append(
                            (member, forwarded[1], forwarded[2])
                        )
            outer = index.lexical_symbol(node_index)
            symbol = node.name if outer == "<module>" else f"{outer}.{node.name}"
            for attribute, members in forwards.items():
                if len(members) < cls.MIN_FORWARDS:
                    continue
                yield cls.site(
                    parsed_module,
                    node,
                    symbol,
                    attribute,
                    (cls.CLASS_SITE, held[attribute]),
                )
                for member, kind, target in members:
                    yield cls.site(
                        parsed_module,
                        member,
                        symbol,
                        attribute,
                        (member.name, kind, target),
                    )

    @classmethod
    def held_attributes(cls, node: ast.ClassDef) -> dict[str, str]:
        """Attributes the class declares as fields or sets in __init__, with their class text."""

        held: dict[str, str] = {}
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(
                statement.target, ast.Name
            ):
                held[statement.target.id] = cls.annotated_class(statement.annotation)
            if isinstance(statement, ast.FunctionDef) and statement.name == "__init__":
                annotations = {
                    argument.arg: cls.annotated_class(
                        argument.annotation
                    )
                    for argument in ParameterAnnotations.of(
                        (
                            *statement.args.posonlyargs,
                            *statement.args.args,
                            *statement.args.kwonlyargs,
                        )
                    ).annotated
                }
                for assigned in statement.body:
                    match assigned:
                        case ast.Assign(
                            targets=[
                                ast.Attribute(value=ast.Name(id="self"), attr=name)
                            ],
                            value=value,
                        ) | ast.AnnAssign(
                            target=ast.Attribute(value=ast.Name(id="self"), attr=name),
                            value=value,
                        ) if (
                            value is not None
                        ):
                            held.setdefault(name, cls.class_text(value, annotations))
        return held

    @staticmethod
    def annotated_class(annotation: ast.expr) -> str:
        """The class text of an annotation, without an `Annotated[...]` wrapper's metadata."""

        match annotation:
            case ast.Subscript(
                value=ast.Name(id="Annotated") | ast.Attribute(attr="Annotated"),
                slice=ast.Tuple(elts=[wrapped, *_]),
            ):
                return ast.unparse(wrapped)
        return ast.unparse(annotation)

    @staticmethod
    def class_text(value: ast.expr, annotations: dict[str, str]) -> str:
        match value:
            case ast.Name(id=name):
                return annotations.get(name, "")
            case ast.Call(func=callee):
                return f"{ast.unparse(callee)}(...)"
        return ""

    @classmethod
    def forward(
        cls, member: ast.FunctionDef, held: frozenset[str]
    ) -> tuple[str, str, str] | None:
        """(held attribute, kind, target) when the member only forwards to a held attribute."""

        body = [
            statement
            for statement in member.body
            if not (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant)
            )
        ]
        match body:
            case [ast.Return(value=value)] if value is not None:
                pass
            case _:
                return None
        decorators = [ast.unparse(decorator) for decorator in member.decorator_list]
        match value, decorators:
            case ast.Attribute(
                value=ast.Attribute(value=ast.Name(id="self"), attr=attribute),
                attr=target,
            ), ["property"] if (
                attribute in held
            ):
                return attribute, "property", f"{attribute}.{target}"
            case (
                ast.Call(
                    func=ast.Attribute(
                        value=ast.Attribute(value=ast.Name(id="self"), attr=attribute),
                        attr=target,
                    ),
                    args=arguments,
                    keywords=keywords,
                ),
                [],
            ) if attribute in held and cls.passes_own_parameters(
                member, arguments, keywords
            ):
                return attribute, "method", f"{attribute}.{target}()"
        return None

    @staticmethod
    def passes_own_parameters(
        member: ast.FunctionDef, arguments: list[ast.expr], keywords: list[ast.keyword]
    ) -> bool:
        """Whether the call passes exactly the member's own parameters, unchanged and in order."""

        signature = member.args
        own = [*signature.posonlyargs, *signature.args][1:]
        expected_arguments = [
            ast.Name(id=argument.arg, ctx=ast.Load()) for argument in own
        ]
        for vararg_parameter in vararg_parameters(signature):
            expected_arguments.append(
                ast.Starred(
                    value=ast.Name(id=vararg_parameter.arg, ctx=ast.Load()),
                    ctx=ast.Load(),
                )
            )
        expected_keywords = [
            ast.keyword(
                arg=argument.arg, value=ast.Name(id=argument.arg, ctx=ast.Load())
            )
            for argument in signature.kwonlyargs
        ]
        for kwarg_parameter in kwarg_parameters(signature):
            expected_keywords.append(
                ast.keyword(
                    arg=None, value=ast.Name(id=kwarg_parameter.arg, ctx=ast.Load())
                )
            )
        return [ast.dump(item) for item in arguments] == [
            ast.dump(item) for item in expected_arguments
        ] and [ast.dump(item) for item in keywords] == [
            ast.dump(item) for item in expected_keywords
        ]


_LEGACY_WORD_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")
_LEGACY_PROSE_WORD_RE = re.compile(r"[a-z]+")
_LEGACY_BACKCOMPAT_RE = re.compile(
    r"backwards?[ -]compatib|(?:kept|retained)\s+for\s+compatib"
)
_LEGACY_SELF_DECLARATION_RE = re.compile(
    r"\blegacy\s+(?:[\w-]+\s+){0,2}"
    r"(?:function|method|class|wrapper|adapter|alias|shim|fallback|"
    r"entry\s*point|entrypoint|implementation|api|helper|handler|store)\b"
    r"|\blegacy\s+(?:code\s+)?path\b"
    r"|\b(?:for|kept\s+for|retained\s+for)\s+legacy\s+"
    r"(?:callers?|clients?|code|users?|usage|compat(?:ibility)?)\b"
)


class LegacyWord(StrEnum):
    """Words with which a path declares itself the old one, kept for an old caller."""

    LEGACY = "legacy"
    COMPAT = "compat"
    BACKCOMPAT = "backcompat"
    DEPRECATED = "deprecated"
    DEPRECATE = "deprecate"
    DEPRECATION = "deprecation"
    SHIM = "shim"

    @classmethod
    def words(cls, identifier: str) -> list[str]:
        return [word.lower() for word in _LEGACY_WORD_RE.findall(identifier)]

    @classmethod
    def spellings(cls) -> frozenset[str]:
        """The member values: a word is one of them by value, which Python 3.11 cannot test
        with ``str in EnumType``."""

        return _LEGACY_WORD_SPELLINGS

    @classmethod
    def in_identifier(cls, identifier: str) -> bool:
        """Whether a snake_case or CamelCase identifier has one of these as a word."""

        lowered = identifier.lower()
        if not any(word in lowered for word in _LEGACY_WORD_SPELLINGS):
            return False
        return any(word in _LEGACY_WORD_SPELLINGS for word in cls.words(identifier))

    @classmethod
    def stem(cls, identifier: str) -> str:
        """The identifier without these words: what the old path is the old form of."""

        return "".join(
            word for word in cls.words(identifier) if word not in _LEGACY_WORD_SPELLINGS
        )

    @classmethod
    def in_prose(cls, text: str) -> bool:
        """Whether summary prose marks the declared path itself as an old fallback.

        Unambiguous markers (`deprecated`, `compat`, `backcompat`, `shim`) always
        count as whole words, along with backward-compatibility phrases. The word
        `legacy` alone counts only when it characterizes the code construct/path
        itself (e.g. `legacy function`, `legacy path`, `for legacy callers`), not
        when prose merely names an upstream algorithm or old input format."""

        lowered = text.lower()
        if not any(word in lowered for word in _LEGACY_SOURCE_MARKERS):
            return False
        if any(
            word in _LEGACY_PROSE_UNAMBIGUOUS_WORDS
            for word in _LEGACY_PROSE_WORD_RE.findall(lowered)
        ):
            return True
        return bool(
            _LEGACY_BACKCOMPAT_RE.search(lowered)
            or _LEGACY_SELF_DECLARATION_RE.search(lowered)
        )


_LEGACY_WORD_SPELLINGS: frozenset[str] = frozenset(member.value for member in LegacyWord)
_LEGACY_PROSE_UNAMBIGUOUS_WORDS: frozenset[str] = _LEGACY_WORD_SPELLINGS - frozenset(
    (LegacyWord.LEGACY.value,)
)
_LEGACY_SOURCE_MARKERS: frozenset[str] = _LEGACY_WORD_SPELLINGS | frozenset(("compatib",))


class LegacyMarkerSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A path that says it is the old one, beside what replaces it.

    Three self-declarations count: a deprecation mechanism (a `warn` of a
    deprecation class, a deprecation decorator), prose in the docstring's summary line, and an
    identifier with a marker word *beside a sibling of the same stem* (the old
    path kept next to its replacement), or an alias `old = new` of a replacement.
    A name that merely contains a marker word, with no sibling, is not one.
    """

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        source_lower = parsed_module.source.lower()
        if not any(marker in source_lower for marker in _LEGACY_SOURCE_MARKERS):
            return
        index = parsed_module.syntax_index
        for node_type in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef):
            for node_index, node in index.indexed_nodes_of_type(node_type):
                yield from cls.declaration(parsed_module, index, node_index, node)
        for node_index, node in index.indexed_nodes_of_type(ast.arguments):
            siblings = {
                argument.arg
                for argument in (
                    *node.posonlyargs,
                    *node.args,
                    *node.kwonlyargs,
                    *([node.vararg] if node.vararg else []),
                    *([node.kwarg] if node.kwarg else []),
                )
            }
            for argument in sorted(siblings):
                if cls.has_replacement(argument, siblings):
                    argument_node = next(
                        candidate
                        for candidate in (
                            *node.posonlyargs,
                            *node.args,
                            *node.kwonlyargs,
                        )
                        if candidate.arg == argument
                    )
                    yield cls.site(
                        parsed_module,
                        argument_node,
                        cls.declared_symbol(index.lexical_symbol(node_index), argument),
                        argument,
                        ("parameter", "beside its replacement"),
                    )
        for node_index, assigned in StatementValues.keyed(
            (*index.indexed_nodes_of_type(ast.Assign),
             *index.indexed_nodes_of_type(ast.AnnAssign))
        ).supplied:
            node = assigned.statement
            owner = index.parent_node(node_index)
            if not isinstance(owner, (ast.Module, ast.ClassDef)):
                continue
            replacement = cls.aliased(assigned.value)
            for target in cls.assigned_names(node):
                if replacement is not None and LegacyWord.in_identifier(target):
                    yield cls.site(
                        parsed_module,
                        node,
                        cls.declared_symbol(
                            index.lexical_symbol(node_index), target
                        ),
                        target,
                        ("alias", f"of {replacement}"),
                    )
        for node_index, node in index.indexed_nodes_of_type(ast.alias):
            # An alias renames the old path; a plain import of a marked name is its consumer.
            if LegacyWord.in_identifier(node.name):
                continue
            for bound in ImportAlias.from_alias(node).legacy_marker_spellings():
                if LegacyWord.in_identifier(bound):
                    yield cls.site(
                        parsed_module,
                        node,
                        cls.declared_symbol(index.lexical_symbol(node_index), bound),
                        bound,
                        ("import alias", f"of {node.name}"),
                    )
        for node_index, call in index.indexed_nodes_of_type(ast.Call):
            warned = cls.warned_legacy_class(call)
            if warned is not None:
                symbol = index.lexical_symbol(node_index)
                yield cls.site(
                    parsed_module,
                    call,
                    symbol,
                    symbol.rpartition(".")[2],
                    ("warning", warned),
                )

    @classmethod
    def declaration(
        cls,
        parsed_module: ParsedModule,
        index,
        node_index: int,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> Iterator[RestatingSite]:
        parent = index.parent_node(node_index)
        siblings = {
            name
            for statement in index.children_by_node.get(parent, ())
            if isinstance(statement, ast.stmt)
            for name in cls.declared_names(statement)
        }
        why = cls.reason(node, siblings)
        if why is None:
            return
        symbol = cls.declared_symbol(index.lexical_symbol(node_index), node.name)
        yield cls.site(
            parsed_module, node, symbol, node.name, (type(node).__name__, why)
        )

    @staticmethod
    def declared_symbol(owner: str, name: str) -> str:
        """The dotted symbol of a name declared inside `owner`."""

        return name if owner == "<module>" else f"{owner}.{name}"

    @staticmethod
    def has_replacement(name: str, siblings: set[str]) -> bool:
        """Whether `name` has a marker word and a sibling of the same stem without one."""

        if not LegacyWord.in_identifier(name):
            return False
        stem = LegacyWord.stem(name)
        return (
            bool(stem)
            and any(
                sibling != name
                and not LegacyWord.in_identifier(sibling)
                and LegacyWord.stem(sibling) == stem
                for sibling in siblings
            )
        )

    @classmethod
    def reason(
        cls,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
        siblings: set[str],
    ) -> str | None:
        if cls.has_replacement(node.name, siblings):
            return "named so, beside its replacement"
        if any(
            LegacyWord.in_identifier(ast.unparse(decorator))
            for decorator in node.decorator_list
        ):
            return "decorated so"
        docstring = ast.get_docstring(node)
        # The summary line says what the thing is; later lines may merely discuss the idea.
        if docstring:
            summary_lines = docstring.splitlines()
            if summary_lines and LegacyWord.in_prose(summary_lines[0]):
                return "documented so"
        return None

    @staticmethod
    def declared_names(statement: ast.stmt) -> Iterator[str]:
        match statement:
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                yield name
            case ast.Assign(targets=targets):
                for target in targets:
                    if isinstance(target, ast.Name):
                        yield target.id
            case ast.AnnAssign(target=ast.Name(id=name)):
                yield name

    @staticmethod
    def aliased(value: ast.expr) -> str | None:
        """The replacement an assignment aliases, when its value is a plain reference."""

        return (
            ast.unparse(value) if isinstance(value, (ast.Name, ast.Attribute)) else None
        )

    @staticmethod
    def assigned_names(node: ast.Assign | ast.AnnAssign) -> Iterator[str]:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                yield target.id

    @staticmethod
    def warned_legacy_class(call: ast.Call) -> str | None:
        """The warning class, named for an old path, that a `warn(...)` call raises."""

        match call.func:
            case ast.Attribute(attr="warn") | ast.Name(id="warn"):
                pass
            case _:
                return None
        for argument in (*call.args, *(keyword.value for keyword in call.keywords)):
            spelled = ast.unparse(argument)
            if isinstance(
                argument, (ast.Name, ast.Attribute)
            ) and LegacyWord.in_identifier(spelled):
                return spelled
        return None


@dataclass(frozen=True)
class ModuleReferenceFacts:
    """What one module imports, names and uses, for finding who still reaches a path."""

    module_name: str
    file_path: str
    runs_as_script: bool
    enumerates_modules: bool
    imported: tuple[str, ...]
    named: tuple[str, ...]
    referenced: tuple[tuple[str, int], ...]
    enumerated: tuple[PackageWalkRoot, ...] = ()
    """Package walks this module declares via `iter_modules`/`walk_packages`,
    `RegistryConfig(discovery_package=...)`, or a `discovery_package=` class header."""
    paths: tuple[str, ...] = ()
    """Path strings this module spells: a file it runs or reads, or a directory of them."""

    def reached_files(self) -> Iterator[str]:
        """Each path string resolved against this module's directory: a file or a
        directory that exists, never one holding this module (`..` reaches no file)."""

        directory = Path(self.file_path).parent
        for path in self.paths:
            candidate = Path(os.path.normpath(directory / path))
            if candidate.exists() and not directory.is_relative_to(candidate):
                yield str(candidate)

    @property
    def module_identity(self) -> PythonModulePathIdentity:
        return PythonModulePathIdentity(
            path=Path(self.file_path), import_name=self.module_name
        )

    @property
    def package_name(self) -> str:
        """The package this module sits in (itself, if it is a package's `__init__`)."""

        return self.module_identity.package_name

    @property
    def is_package_entry_file(self) -> bool:
        """`__init__.py` and `__main__.py` are reached by their package, not by import."""

        return (
            self.module_identity.is_package_init
            or Path(self.file_path).name == "__main__.py"
        )




class _PathAttrVisitor(ast.NodeVisitor):
    def matches(self, node: ast.AST) -> bool:
        return bool(self.visit(node))

    def generic_visit(self, node: ast.AST) -> bool:
        del node
        return False

    def visit_Attribute(self, node: ast.Attribute) -> bool:
        return node.attr == "path"


_PATH_ATTR_VISITOR = _PathAttrVisitor()


class PathJoinMethod(ABC, metaclass=AutoRegisterMeta):
    """One attribute-call form that builds a child path under a candidate root."""

    __registry__: ClassVar[dict[object, type[PathJoinMethod]]] = {}
    __registry_key__ = "attr"
    __skip_if_no_key__ = True
    attr: ClassVar[str]

    @classmethod
    @abstractmethod
    def matches(cls, node: ast.Attribute, arg_count: int) -> bool:
        raise NotImplementedError


class _JoinpathMethod(PathJoinMethod):
    attr = "joinpath"

    @classmethod
    def matches(cls, node: ast.Attribute, arg_count: int) -> bool:
        del node
        return arg_count >= 1


class _OsPathJoinMethod(PathJoinMethod):
    attr = "join"

    @classmethod
    def matches(cls, node: ast.Attribute, arg_count: int) -> bool:
        return arg_count >= 2 and _PATH_ATTR_VISITOR.matches(node.value)


class ModuleReferenceFamily(ShapeFamily[ModuleReferenceFacts]):
    item_type = ModuleReferenceFacts
    DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
    RELATIVE_DOTTED_NAME = re.compile(r"\.+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
    DYNAMIC_IMPORT_NAMES = frozenset({"import_module", "__import__"})
    DYNAMIC_IMPORT_MARKERS = ("import_module", "__import__", "def __getattr__")

    @classmethod
    def has_dynamic_import_marker(cls, source: str) -> bool:
        """Cheap source prefilter for modules using dynamic imports or lazy `__getattr__`."""
        return any(marker in source for marker in cls.DYNAMIC_IMPORT_MARKERS)

    @classmethod
    def _module_uses_dynamic_import(
        cls,
        parsed_module: ParsedModule,
        referenced: Mapping[str, int],
    ) -> bool:
        if any(name in referenced for name in cls.DYNAMIC_IMPORT_NAMES):
            return True
        return any(
            func.name == "__getattr__" and func.col_offset == 0
            for _i, func in parsed_module.syntax_index.indexed_nodes_of_type(
                ast.FunctionDef
            )
        )

    @classmethod
    def _resolve_relative_module_names(
        cls,
        identity: PythonModulePathIdentity,
        texts: tuple[str, ...],
    ) -> Iterator[str]:
        for text in texts:
            if not cls.RELATIVE_DOTTED_NAME.fullmatch(text):
                continue
            stripped = text.lstrip(".")
            resolved = identity.resolve_import_from_module(
                imported_module=stripped,
                level=len(text) - len(stripped),
            )
            if resolved is not None:
                yield resolved

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ModuleReferenceFacts]:
        index = parsed_module.syntax_index
        identity = parsed_module.module_path_identity
        imported: set[str] = set()
        for _node_index, node in index.indexed_nodes_of_type(ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                imported.update(
                    ".".join(parts[: stop + 1]) for stop in range(len(parts))
                )
        for _node_index, node in index.indexed_nodes_of_type(ast.ImportFrom):
            base = identity.resolve_import_from_module(
                imported_module=node.module, level=node.level
            )
            if base is None:
                continue
            imported.add(base)
            imported.update(
                f"{base}.{alias.name}" for alias in node.names if alias.name != "*"
            )
        used: list[tuple[str, int]] = [
            *(
                (node.id, node.lineno)
                for _i, node in index.indexed_nodes_of_type(ast.Name)
            ),
            *(
                (node.attr, node.lineno)
                for _i, node in index.indexed_nodes_of_type(ast.Attribute)
            ),
            *(
                (keyword.name, keyword.value.lineno)
                for keyword in CallKeywords.of(
                    node for _i, node in index.indexed_nodes_of_type(ast.keyword)
                ).named
            ),
        ]
        referenced: dict[str, int] = {}
        for name, line in used:
            referenced[name] = min(line, referenced.get(name, line))
        string_constants: dict[ast.AST, str] = {
            node: node.value
            for _node_index, node in index.indexed_nodes_of_type(ast.Constant)
            if isinstance(node.value, str)
        }
        texts = tuple(string_constants.values())
        named = {text for text in texts if cls.DOTTED_NAME.fullmatch(text)}
        named.update(name for text in texts for name in cls.code_imports(text))
        if cls._module_uses_dynamic_import(parsed_module, referenced):
            named.update(cls._resolve_relative_module_names(identity, texts))
        bound = cls.bound_modules(parsed_module)
        enumerated: set[PackageWalkRoot] = set()
        for _i, call in index.indexed_nodes_of_type(ast.Call):
            recursive = cls.enumerator_recursive(call)
            if recursive is None:
                continue
            for argument in call.args[:1]:
                if (
                    isinstance(argument, ast.Attribute)
                    and argument.attr == "__path__"
                    and isinstance(argument.value, ast.Name)
                    and argument.value.id in bound
                ):
                    enumerated.add(
                        PackageWalkRoot(bound[argument.value.id], recursive=recursive)
                    )
            prefix_node = (
                call.args[1]
                if len(call.args) >= 2
                else next(
                    (kw.value for kw in call.keywords if kw.arg == "prefix"),
                    None,
                )
            )
            if (
                isinstance(prefix_node, ast.Constant)
                and isinstance(prefix_node.value, str)
                and prefix_node.value.endswith(".")
            ):
                prefix_pkg = prefix_node.value.rstrip(".")
                if prefix_pkg:
                    enumerated.add(
                        PackageWalkRoot(prefix_pkg, recursive=recursive)
                    )
        for _i, class_node in index.indexed_nodes_of_type(ast.ClassDef):
            config_walk = registry_config_walk_root(parsed_module, class_node)
            config_walk.collect_walk_references(enumerated)
            header_walk = cls.class_keyword_walk_root(parsed_module, class_node)
            if header_walk is not None:
                enumerated.add(header_walk)
        return [
            ModuleReferenceFacts(
                module_name=parsed_module.module_name,
                file_path=parsed_module.file_path,
                runs_as_script=any(
                    cls.is_main_guard(node) for node in parsed_module.module.body
                ),
                enumerates_modules=any(
                    cls.is_enumerator(call)
                    for _i, call in index.indexed_nodes_of_type(ast.Call)
                ),
                imported=tuple(sorted(imported)),
                named=tuple(sorted(named)),
                referenced=tuple(sorted(referenced.items())),
                enumerated=tuple(
                    sorted(enumerated, key=lambda walk: (walk.package, walk.recursive))
                ),
                paths=tuple(
                    sorted(
                        {text for text in texts if cls.is_path(text)}
                        | cls._path_join_paths(index, string_constants)
                    )
                ),
            )
        ]

    @staticmethod
    def is_path(text: str) -> bool:
        """A relative or absolute file-system path: a `.py` file or a directory with a
        separator, never a URL or a sentence."""

        return (
            "://" not in text
            and not any(character.isspace() for character in text)
            and (text.endswith(".py") or "/" in text)
        )

    @staticmethod
    def _is_path_segment(text: str) -> bool:
        """A single relative path segment joined via `Path / 'dir'` or `join(..., 'dir')`."""

        return (
            bool(text)
            and text not in (".", "..")
            and "://" not in text
            and not any(character.isspace() for character in text)
        )

    _PATH_CTOR_NAMES: ClassVar[frozenset[str]] = frozenset({"Path", "PurePath", "PosixPath"})

    @classmethod
    def _path_join_paths(
        cls,
        index: ModuleSyntaxIndex,
        string_constants: dict[ast.AST, str],
    ) -> set[str]:
        """Relative directory or file paths assembled via `Path / 'seg'` or `join`/`Path` calls."""

        found: set[str] = set()
        div_ops = {node for _i, node in index.indexed_nodes_of_type(ast.Div)}
        div_by_node = {
            node: node
            for _i, node in index.indexed_nodes_of_type(ast.BinOp)
            if node.op in div_ops
        }
        ctor_callees: set[ast.AST] = {
            *(node for _i, node in index.indexed_nodes_of_type(ast.Name) if node.id in cls._PATH_CTOR_NAMES),
            *(node for _i, node in index.indexed_nodes_of_type(ast.Attribute) if node.attr in cls._PATH_CTOR_NAMES),
        }
        join_names = cls._PATH_CTOR_NAMES | frozenset({_OsPathJoinMethod.attr})
        join_attrs = cls._PATH_CTOR_NAMES | frozenset(
            method_cls.attr for method_cls in PathJoinMethod.__registry__.values()
        )
        join_callees: set[ast.AST] = {
            *(node for _i, node in index.indexed_nodes_of_type(ast.Name) if node.id in join_names),
            *(node for _i, node in index.indexed_nodes_of_type(ast.Attribute) if node.attr in join_attrs),
        }
        ctor_calls_by_node = {
            node: node
            for _i, node in index.indexed_nodes_of_type(ast.Call)
            if node.func in ctor_callees
        }
        for binop in div_by_node.values():
            right_seg = string_constants.get(binop.right)
            if right_seg is None or not cls._is_path_segment(right_seg):
                continue
            segments = [right_seg]
            cursor: ast.expr = binop.left
            while True:
                if cursor in div_by_node:
                    inner = div_by_node[cursor]
                    seg = string_constants.get(inner.right)
                    if seg is None or not cls._is_path_segment(seg):
                        break
                    segments.append(seg)
                    cursor = inner.left
                    continue
                if cursor in ctor_calls_by_node:
                    call = ctor_calls_by_node[cursor]
                    if call.args:
                        base_seg = string_constants.get(call.args[0])
                        if base_seg is not None and cls._is_path_segment(base_seg):
                            segments.append(base_seg)
                break
            segments.reverse()
            for start in range(len(segments)):
                found.add("/".join(segments[start:]))
        for _i, call in index.indexed_nodes_of_type(ast.Call):
            if call.func not in join_callees:
                continue
            call_segments: list[str] = []
            for arg in call.args:
                seg = string_constants.get(arg)
                if seg is not None and cls._is_path_segment(seg):
                    call_segments.append(seg)
                else:
                    call_segments.clear()
            for start in range(len(call_segments)):
                found.add("/".join(call_segments[start:]))
        return found

    @staticmethod
    def code_imports(text: str) -> Iterator[str]:
        """The modules an import line inside a string of code names: a generated
        script imports them as surely as this module would."""

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith(("import ", "from ")):
                continue
            try:
                statement = ast.parse(stripped).body
            except SyntaxError:
                continue
            for node in statement:
                if isinstance(node, ast.Import):
                    yield from (alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    yield node.module

    @staticmethod
    def bound_modules(parsed_module: ParsedModule) -> dict[str, str]:
        """Each name an import binds to a module: `import a.b` binds `a`, `import a.b as c`
        binds `c` to `a.b`, `from a import b` binds `b` to `a.b`."""

        bound: dict[str, str] = {}
        identity = parsed_module.module_path_identity
        index = parsed_module.syntax_index
        import_nodes = sorted(
            (
                *index.indexed_nodes_of_type(ast.Import),
                *index.indexed_nodes_of_type(ast.ImportFrom),
            ),
            key=lambda pair: pair[0],
        )
        for _node_index, node in import_nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        bound[alias.asname] = alias.name
                    else:
                        first = alias.name.partition(".")[0]
                        bound[first] = first
            elif isinstance(node, ast.ImportFrom):
                base = identity.resolve_import_from_module(imported_module=node.module, level=node.level)
                if base is not None:
                    for alias in node.names:
                        bound[alias.asname or alias.name] = f"{base}.{alias.name}"
        return bound

    @staticmethod
    def enumerator_recursive(call: ast.Call) -> bool | None:
        """Whether `call` lists a package's modules (`iter_modules`/`walk_packages`),
        returning whether the walk recurses into subpackages, or `None`."""

        match call.func:
            case ast.Attribute(attr=name) | ast.Name(id=name):
                return WALKS_RECURSIVELY.get(name)
        return None

    @classmethod
    def is_enumerator(cls, call: ast.Call) -> bool:
        """Whether the call lists a package's modules, which a loader then imports."""

        return cls.enumerator_recursive(call) is not None

    @staticmethod
    def class_keyword_walk_root(
        parsed_module: ParsedModule,
        class_node: ast.ClassDef,
    ) -> PackageWalkRoot | None:
        """A package walk declared directly in a class header (`discovery_package=...`)."""

        keywords = {
            keyword.name: keyword.value
            for keyword in CallKeywords.of(class_node.keywords).named
        }
        package_expr = keywords.get("discovery_package")
        if package_expr is None:
            return None
        package = static_module_name(package_expr, parsed_module)
        if package is None:
            return None
        recursive_expr = keywords.get("discovery_recursive")
        recursive = not (
            isinstance(recursive_expr, ast.Constant) and recursive_expr.value is False
        )
        return PackageWalkRoot(package=package, recursive=recursive)

    @staticmethod
    def is_main_guard(node: ast.stmt) -> bool:
        """Whether a statement is `if __name__ == "__main__":`, what running the module
        as a script does."""

        match node:
            case ast.If(
                test=ast.Compare(
                    left=ast.Name(id="__name__"),
                    ops=[ast.Eq()],
                    comparators=[ast.Constant(value="__main__")],
                )
            ):
                return True
        return False


@ScanCache.cached
def _nearest_pyproject_for_dir(directory: Path) -> Path | None:
    return DeclaredRoot.nearest_pyproject(directory)


def _entry_point_module_name(target: str) -> str:
    """Return the dotted module name portion of a pyproject entry-point target."""

    return target.partition("[")[0].partition(":")[0].strip()


@ScanCache.cached
def _pyproject_entry_points(pyproject: Path) -> ProjectEntryPoints:
    return ProjectEntryPoints.from_pyproject(pyproject)


@ScanCache.cached
def _test_collection_for_dir(directory: Path) -> TestCollection:
    for candidate in (directory, *directory.parents):
        options = TestCollection.options_in(candidate)
        if options is not None:
            return TestCollection(
                candidate,
                TestCollection.listed(options.get("testpaths")),
                TestCollection.listed(options.get("python_files"))
                or TestCollection.DEFAULT_FILES,
            )
    return TestCollection(None, (), TestCollection.DEFAULT_FILES)


@dataclass(frozen=True)
class _ReferenceIndexBaseline:
    by_path: dict[str, ModuleReferenceFacts]
    uses_by_name: dict[str, tuple[tuple[str, int], ...]]
    index: ReferenceIndex


@ScanCache.cached
def _base_reference_index_slot() -> list[_ReferenceIndexBaseline | None]:
    return [None]


_MANIFEST_PYTHON_NAME_RE = re.compile(
    r"^\s*(?:-\s*)?python_name\s*:\s*['\"]?"
    r"([A-Za-z_][A-Za-z0-9_.]*(?::[A-Za-z_][A-Za-z0-9_.]*)?)"
    r"['\"]?\s*(?:#.*)?$",
    re.MULTILINE,
)


def _manifest_entry_point_targets(
    pyproject: Path, name: str, target: str
) -> tuple[tuple[str, str], ...]:
    """Expand YAML plugin manifests declared in `[project.entry-points.*]`
    (such as `napari.manifest` / `npe2` `pkg:napari.yaml`) into their declared
    `python_name:` module targets."""

    pkg, colon, attr = target.partition("[")[0].strip().partition(":")
    attr_name = attr.strip()
    if not colon or not attr_name.lower().endswith((".yaml", ".yml")):
        return ()
    pkg_parts = tuple(part for part in pkg.strip().split(".") if part)
    if not pkg_parts:
        return ()
    pkg_rel = Path(*pkg_parts)
    manifest_path = next(
        (
            candidate
            for base in (pyproject.parent, pyproject.parent / "src")
            if (candidate := base / pkg_rel / attr_name).is_file()
        ),
        None,
    )
    if manifest_path is None:
        return ()
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ()
    targets = tuple(dict.fromkeys(_MANIFEST_PYTHON_NAME_RE.findall(manifest_text)))
    return tuple((f"{name} ({attr_name})", entry_target) for entry_target in targets)


@dataclass(frozen=True)
class ProjectEntryPoints:
    """Exact entry-point modules and public package prefixes declared in pyproject.toml.

    Entry points (`[project.scripts]`, `[project.gui-scripts]`, `[project.entry-points.*]`,
    and expanded YAML plugin manifests) protect only their exact declared module (`module_names`);
    only `[tool.nominal-refactor-advisor] public-modules` (`public_prefixes`) protects an entire
    package subtree.
    """

    module_names: frozenset[str]
    public_prefixes: frozenset[str] = frozenset()

    SCRIPT_TABLES = ("scripts", "gui-scripts")

    def protects(self, module_name: str) -> bool:
        """True when `module_name` is an exact declared entry point or under a declared `public-modules` prefix."""

        if module_name in self.module_names or module_name in self.public_prefixes:
            return True
        return any(module_name.startswith(f"{prefix}.") for prefix in self.public_prefixes)

    def protects_entry_point(self, module_name: str) -> bool:
        """True when `module_name` is an exact declared script/gui/manifest entry point."""

        return module_name in self.module_names

    @classmethod
    def from_pyproject(cls, pyproject: Path) -> ProjectEntryPoints:
        modules = frozenset(
            module_name
            for _name, target in cls.declared_targets(pyproject)
            if (module_name := _entry_point_module_name(target))
        )
        return cls(
            module_names=modules,
            public_prefixes=DeclaredRoot.public_modules_for(pyproject),
        )

    @classmethod
    def declared_for(cls, source_paths: Iterable[Path]) -> ProjectEntryPoints:
        if ScanCache.active() is not None:
            parent_dirs = {source_path.parent for source_path in source_paths}
            pyprojects = {
                pyproject
                for directory in parent_dirs
                if (pyproject := _nearest_pyproject_for_dir(directory)) is not None
            }
            per_file = tuple(_pyproject_entry_points(pyproject) for pyproject in sorted(pyprojects))
        else:
            pyprojects = {
                pyproject
                for source_path in source_paths
                if (pyproject := DeclaredRoot.nearest_pyproject(source_path)) is not None
            }
            per_file = tuple(cls.from_pyproject(pyproject) for pyproject in sorted(pyprojects))
        if not per_file:
            return cls(frozenset(), frozenset())
        if len(per_file) == 1:
            return per_file[0]
        names: set[str] = set()
        prefixes: set[str] = set()
        for entry in per_file:
            names.update(entry.module_names)
            prefixes.update(entry.public_prefixes)
        return cls(frozenset(names), frozenset(prefixes))

    @classmethod
    def declared_targets(cls, pyproject: Path) -> tuple[tuple[str, str], ...]:
        """`(name, "module:attr")` for every `[project.scripts]`, `[project.gui-scripts]`
        and `[project.entry-points.<group>]` entry `pyproject` declares, including
        `python_name:` commands inside referenced YAML plugin manifests."""

        project = tomllib.loads(pyproject.read_text()).get("project", {})
        targets: list[tuple[str, str]] = [
            (name, target)
            for table in cls.SCRIPT_TABLES
            for name, target in project.get(table, {}).items()
        ]
        for group in project.get("entry-points", {}).values():
            for name, target in group.items():
                targets.append((name, target))
                targets.extend(_manifest_entry_point_targets(pyproject, name, target))
        return tuple(targets)


@dataclass(frozen=True)
class TestCollection:
    """The files a project's test runner loads by collection, read from its pytest
    configuration: a collected test is an entry point, like a console script."""

    root: Path | None
    testpaths: tuple[str, ...]
    python_files: tuple[str, ...]

    DEFAULT_FILES = ("test_*.py", "*_test.py")
    CONFTEST = "conftest.py"

    @classmethod
    def declared_for(cls, path: Path) -> TestCollection:
        """pytest's own precedence: the nearest directory holding `pytest.ini`, a
        `pyproject.toml` with `[tool.pytest.ini_options]`, `tox.ini` with `[pytest]` or
        `setup.cfg` with `[tool:pytest]` is the root, and its options apply."""

        if ScanCache.active() is not None:
            return _test_collection_for_dir(path.parent)
        for directory in path.parents:
            options = cls.options_in(directory)
            if options is not None:
                return cls(
                    directory,
                    cls.listed(options.get("testpaths")),
                    cls.listed(options.get("python_files")) or cls.DEFAULT_FILES,
                )
        return cls(None, (), cls.DEFAULT_FILES)

    @staticmethod
    def options_in(directory: Path) -> Mapping[str, object] | None:
        ini = directory / "pytest.ini"
        if ini.is_file():
            # pytest.ini is the root even with no [pytest] section; its options are then the defaults.
            return dict(TestCollection.ini_section(ini, "pytest") or {})
        pyproject = directory / "pyproject.toml"
        if pyproject.is_file():
            table = tomllib.loads(pyproject.read_text()).get("tool", {}).get("pytest", {})
            if "ini_options" in table:
                return table["ini_options"]
        for name, section in (("tox.ini", "pytest"), ("setup.cfg", "tool:pytest")):
            config = directory / name
            if config.is_file() and (found := TestCollection.ini_section(config, section)) is not None:
                return dict(found)
        return None

    @staticmethod
    def ini_section(path: Path, section: str) -> Mapping[str, str] | None:
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(path)
        return parser[section] if parser.has_section(section) else None

    @staticmethod
    def listed(value: object) -> tuple[str, ...]:
        """An ini option is one whitespace-separated string; a pyproject option is a list."""

        if isinstance(value, str):
            return tuple(value.split())
        return tuple(str(item) for item in value) if isinstance(value, list) else ()

    def collects(self, file_path: str) -> bool:
        path = Path(file_path)
        if path.name == self.CONFTEST:
            return True
        if not any(fnmatch(path.name, pattern) for pattern in self.python_files):
            return False
        if self.root is None or not self.testpaths:
            return True
        return any(path.is_relative_to(self.root / testpath) for testpath in self.testpaths)


@dataclass(frozen=True)
class UnreachedModules:
    """Scanned modules that nothing imports, names, lists as a package member, or declares as an entry point."""

    module_names: frozenset[str]

    @classmethod
    def from_facts(cls, facts: Sequence[ModuleReferenceFacts]) -> UnreachedModules:
        entry_points = ProjectEntryPoints.declared_for(
            Path(module.file_path) for module in facts
        )
        known = {module.module_name for module in facts}
        # With no import between scanned modules there is no import graph to be outside of:
        # a lone module, or modules that never use each other, are standalone scripts.
        if not any(
            name in known and name != module.module_name
            for module in facts
            for name in module.imported
        ):
            return cls(frozenset())
        reached_by: dict[str, set[str]] = defaultdict(set)
        for module in facts:
            for name in (*module.imported, *module.named):
                reached_by[name].add(module.module_name)
        collections: dict[Path, TestCollection] = {}

        def collected(file_path: str) -> bool:
            directory = Path(file_path).parent
            if directory not in collections:
                collections[directory] = TestCollection.declared_for(Path(file_path))
            return collections[directory].collects(file_path)

        # Explicit package walks (`iter_modules`/`walk_packages` over `__path__`,
        # `RegistryConfig(discovery_package=...)`, or `discovery_package=` class headers)
        # reach their package's modules even when the underlying loader lives in a dependency.
        # Test-only `walk_packages` audits enumerate whatever exists and never pin dead modules.
        prod_facts = tuple(module for module in facts if not collected(module.file_path))
        walks = tuple(walk for module in prod_facts for walk in module.enumerated)
        # A generic loader that lists modules reaches those of the packages it can list: its
        # own, and any a string names. Which one it lists is not decidable here.
        listable = (
            {module.package_name for module in prod_facts if module.enumerates_modules}
            | {name for module in prod_facts for name in module.named}
            if any(module.enumerates_modules for module in prod_facts)
            else set()
        )
        # A module run or read by its file path, or kept in a directory a path names.
        by_path = frozenset(path for module in facts for path in module.reached_files())

        def reached_by_path(file_path: str) -> bool:
            path = Path(os.path.normpath(file_path))
            return any(str(candidate) in by_path for candidate in (path, *path.parents))

        candidates = [
            module
            for module in facts
            if not module.is_package_entry_file
            and not module.runs_as_script
            and not entry_points.protects(module.module_name)
            and not reached_by[module.module_name] - {module.module_name}
            and not any(
                walk.walks(module.module_name) or walk.walks_file_path(module.file_path)
                for walk in walks
            )
            and not any(
                module.module_name.startswith(f"{package}.") for package in listable
            )
            and not collected(module.file_path)
            and not reached_by_path(module.file_path)
        ]
        if candidates:
            extra_facts = cls._enclosing_repo_reference_facts(facts, candidates)
            if extra_facts:
                for module in extra_facts:
                    for name in (*module.imported, *module.named):
                        reached_by[name].add(module.module_name)
                prod_extra = tuple(
                    module for module in extra_facts if not collected(module.file_path)
                )
                walks = (*walks, *(walk for module in prod_extra for walk in module.enumerated))
                if any(module.enumerates_modules for module in prod_extra):
                    listable = (
                        listable
                        | {
                            module.package_name
                            for module in prod_extra
                            if module.enumerates_modules
                        }
                        | {name for module in prod_extra for name in module.named}
                    )
                by_path = by_path | frozenset(
                    path for module in extra_facts for path in module.reached_files()
                )
                candidates = [
                    module
                    for module in candidates
                    if not reached_by[module.module_name] - {module.module_name}
                    and not any(
                walk.walks(module.module_name) or walk.walks_file_path(module.file_path)
                for walk in walks
            )
                    and not any(
                        module.module_name.startswith(f"{package}.")
                        for package in listable
                    )
                    and not reached_by_path(module.file_path)
                ]
        return cls(frozenset(module.module_name for module in candidates))

    _WALK_MARKERS: ClassVar[tuple[str, ...]] = (
        "iter_modules",
        "walk_packages",
        "discovery_package",
        "RegistryConfig",
    )

    @classmethod
    def _enclosing_repo_reference_facts(
        cls,
        scanned_facts: Sequence[ModuleReferenceFacts],
        candidates: Sequence[ModuleReferenceFacts],
    ) -> tuple[ModuleReferenceFacts, ...]:
        """Read candidate references from the admitted consumer context.

        Live readers discover enclosing repositories; submitted readers keep their
        complete primary/external roster. Candidate names and package-walk markers
        still filter source before collecting or loading cached reference facts.
        """

        inputs = PythonModuleInputs.current()
        seen_paths = {
            inputs.normalized_path(Path(module.file_path)) for module in scanned_facts
        }

        def live_repo_roots() -> tuple[Path, ...]:
            return tuple(sorted({
                root for module in candidates
                if (root := DeclaredRoot.enclosing_repo_root(Path(module.file_path))) is not None
            }))

        repo_roots = inputs.context_roots(live_repo_roots)
        if not repo_roots:
            return ()
        needles = tuple(
            sorted(
                {
                    *cls._WALK_MARKERS,
                    *(module.module_name.rpartition(".")[2] for module in candidates),
                    *(Path(module.file_path).name for module in candidates),
                }
            )
        )
        family_cache_dir = InstalledModule.current_family_cache_dir()
        repo_policy = PythonSourcePathPolicy(include_tests=True)
        extra: list[ModuleReferenceFacts] = []
        for repo_root in repo_roots:
            for path_obj in inputs.paths(repo_root, repo_policy):
                resolved = inputs.normalized_path(path_obj)
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                source = inputs.read_text(path_obj)
                if not any(needle in source for needle in needles):
                    continue
                identity = inputs.identity(path_obj, repo_root)
                cache_context = CollectedFamilyCacheContext.from_source(
                    path=path_obj,
                    module_name=identity.import_name,
                    source=source,
                    family_cache_dir=family_cache_dir,
                )
                cached_items = cache_context.load_items(ModuleReferenceFamily)
                if cached_items is not None:
                    extra.extend(cached_items)
                    continue
                parsed = SourceModule.from_path_identity(
                    identity, source, family_cache_dir=family_cache_dir,
                ).parse()
                collected = tuple(ModuleReferenceFamily.collect(parsed))
                cache_context.store_items(ModuleReferenceFamily, collected)
                extra.extend(collected)
        return tuple(extra)


@dataclass(frozen=True)
class ReferenceIndex:
    """Where scanned modules use each identifier: first use per module."""

    uses_by_name: Mapping[str, tuple[tuple[str, int], ...]]

    @classmethod
    def from_facts(cls, facts: Sequence[ModuleReferenceFacts]) -> ReferenceIndex:
        if ScanCache.active() is not None:
            slot = _base_reference_index_slot()
            base = slot[0]
            if base is not None:
                base_by_path = base.by_path
                changed_mods: list[ModuleReferenceFacts] = []
                cur_paths: set[str] = set()
                for mod in facts:
                    cur_paths.add(mod.file_path)
                    old_mod = base_by_path.get(mod.file_path)
                    if old_mod is mod or (
                        old_mod is not None and old_mod.referenced == mod.referenced
                    ):
                        continue
                    changed_mods.append(mod)
                removed_paths = (
                    frozenset()
                    if len(cur_paths) == len(base_by_path)
                    and not any(m.file_path not in base_by_path for m in changed_mods)
                    else frozenset(p for p in base_by_path if p not in cur_paths)
                )
                if not changed_mods and not removed_paths:
                    return base.index
                if len(changed_mods) + len(removed_paths) <= 64:
                    dirty_paths = removed_paths | frozenset(
                        m.file_path for m in changed_mods
                    )
                    affected_names: set[str] = set()
                    new_by_name: dict[str, list[tuple[str, int]]] = defaultdict(list)
                    for path in removed_paths:
                        for name, _line in base_by_path[path].referenced:
                            affected_names.add(name)
                    for mod in changed_mods:
                        old_mod = base_by_path.get(mod.file_path)
                        if old_mod is not None:
                            for name, _line in old_mod.referenced:
                                affected_names.add(name)
                        for name, line in mod.referenced:
                            affected_names.add(name)
                            new_by_name[name].append((mod.file_path, line))
                    path_order = {mod.file_path: idx for idx, mod in enumerate(facts)}
                    uses_map = dict(base.uses_by_name)
                    for name in affected_names:
                        kept = [
                            entry
                            for entry in base.uses_by_name.get(name, ())
                            if entry[0] not in dirty_paths
                        ]
                        added = new_by_name.get(name)
                        if added:
                            kept.extend(added)
                            kept.sort(key=lambda entry: path_order[entry[0]])
                        if kept:
                            uses_map[name] = tuple(kept)
                        else:
                            uses_map.pop(name, None)
                    return cls(uses_map)
        uses: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for module in facts:
            for name, line in module.referenced:
                uses[name].append((module.file_path, line))
        uses_map = {name: tuple(found) for name, found in uses.items()}
        built = cls(uses_map)
        if ScanCache.active() is not None and len(facts) >= 20:
            slot = _base_reference_index_slot()
            if slot[0] is None:
                slot[0] = _ReferenceIndexBaseline(
                    by_path={m.file_path: m for m in facts},
                    uses_by_name=uses_map,
                    index=built,
                )
        return built

    def consumers_of(
        self, name: str, declared_at: tuple[str, int]
    ) -> tuple[tuple[str, int], ...]:
        return tuple(
            use for use in self.uses_by_name.get(name, ()) if use != declared_at
        )


class DeadModuleSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A module's own site, so that a finding can point at the module file."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        yield RestatingSite(
            file_path=parsed_module.file_path,
            lineno=1,
            symbol=parsed_module.module_name,
            group=parsed_module.module_name,
            detail=(),
        )


@dataclass(frozen=True)
class ReceiverMethodCallSite(RestatingSite):
    """Public method calls made on one non-`self` receiver expression inside one function."""

    owner: ProbeOwner
    enclosing_class_symbol: str
    called_methods: tuple[tuple[str, int], ...]
    policy_flow_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ClassSelfCallProfile:
    """Public `self.<method>()` calls inside each public method of one scanned class."""

    class_symbol: str
    method_self_calls: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class ReceiverMethodCallModule(RestatingSiteModule):
    """One module's receiver method-call sites and class `self.<method>` profiles."""

    sites: tuple[ReceiverMethodCallSite, ...]
    class_self_calls: tuple[ClassSelfCallProfile, ...]


class ReceiverMethodCallSiteFamily(RestatingSiteFamily[ReceiverMethodCallModule]):
    """Collects per-function public method calls on non-`self` receiver expressions
    alongside each class's `self.<method>()` delegation graph."""

    item_type = ReceiverMethodCallModule
    focused_report_local_only = False
    cache_payload_max_bytes = 500_000

    @classmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[RestatingSite, ...]
    ) -> ReceiverMethodCallModule:
        return ReceiverMethodCallModule(
            module_name=parsed_module.module_name,
            sites=sites,
            class_self_calls=tuple(cls._class_self_calls(parsed_module)),
        )

    @staticmethod
    def _is_simple_receiver(expr: ast.expr) -> bool:
        current: ast.expr = expr
        while isinstance(current, ast.Attribute):
            current = current.value
        return isinstance(current, ast.Name)

    @staticmethod
    def _root_name(expr: ast.expr) -> str:
        current: ast.expr = expr
        while isinstance(current, ast.Attribute):
            current = current.value
        match current:
            case ast.Name(id=name):
                return name
        return ""

    @staticmethod
    def _enclosing_class_symbol(
        parsed_module: ParsedModule, function_index: int
    ) -> str:
        index = parsed_module.syntax_index
        nodes = index.depth_first_nodes
        parent_indices = index.parent_indices
        names: list[str] = []
        current = parent_indices[function_index]
        while current >= 0:
            node = nodes[current]
            if isinstance(node, ast.ClassDef):
                names.append(node.name)
            current = parent_indices[current]
        if not names:
            return ""
        return f"{parsed_module.module_name}.{'.'.join(reversed(names))}"

    @staticmethod
    def _first_param_name(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        params = (*fn.args.posonlyargs, *fn.args.args)
        return params[0].arg if params else ""

    @classmethod
    def _class_self_calls(
        cls, parsed_module: ParsedModule
    ) -> Iterator[ClassSelfCallProfile]:
        for qualname, class_node in iter_class_definitions(parsed_module.module.body):
            method_calls: list[tuple[str, tuple[str, ...]]] = []
            for stmt in FunctionDefinition.within(class_node.body):
                if stmt.name.startswith("_"):
                    continue
                first_param = cls._first_param_name(stmt)
                if not first_param:
                    continue
                called: set[str] = set()
                stack: list[ast.AST] = list(stmt.body)
                while stack:
                    node = stack.pop()
                    if isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    ):
                        continue
                    match node:
                        case ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id=recv),
                                attr=method_name,
                            )
                        ) if recv == first_param and not method_name.startswith("_"):
                            called.add(method_name)
                    stack.extend(ast.iter_child_nodes(node))
                if called:
                    method_calls.append((stmt.name, tuple(sorted(called))))
            if method_calls:
                yield ClassSelfCallProfile(
                    class_symbol=f"{parsed_module.module_name}.{qualname}",
                    method_self_calls=tuple(method_calls),
                )

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ReceiverMethodCallSite]:
        index = parsed_module.syntax_index
        nodes = index.depth_first_nodes
        imported = imported_module_names(parsed_module)
        resolver = ProbeOwnerResolver.of(parsed_module)
        grouped: dict[
            tuple[int, str],
            tuple[
                ast.FunctionDef | ast.AsyncFunctionDef,
                ast.expr,
                str,
                str,
                dict[str, int],
            ],
        ] = {}
        for node_index, call in index.indexed_nodes_of_type(ast.Call):
            match call.func:
                case ast.Attribute(value=receiver, attr=method_name) if (
                    not method_name.startswith("_")
                    and cls._is_simple_receiver(receiver)
                ):
                    pass
                case _:
                    continue
            function_index = index.scopes[
                index.scope_ids[node_index]
            ].executable_function_index
            if function_index < 0:
                continue
            fn_node = nodes[function_index]
            if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            root = cls._root_name(receiver)
            if root in imported:
                continue
            enclosing_class = cls._enclosing_class_symbol(parsed_module, function_index)
            if (
                enclosing_class
                and isinstance(receiver, ast.Name)
                and receiver.id == cls._first_param_name(fn_node)
            ):
                continue
            spelled = ast.unparse(receiver)
            key = (function_index, spelled)
            entry = grouped.get(key)
            if entry is None:
                grouped[key] = (
                    fn_node,
                    receiver,
                    index.lexical_symbol(node_index),
                    enclosing_class,
                    {method_name: call.lineno},
                )
            else:
                methods = entry[4]
                prev_line = methods.get(method_name)
                if prev_line is None or call.lineno < prev_line:
                    methods[method_name] = call.lineno

        for (fn_idx, spelled), (
            fn_node,
            receiver,
            symbol,
            enclosing_class,
            methods,
        ) in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1])
        ):
            ordered_methods = tuple(
                sorted(methods.items(), key=lambda pair: (pair[1], pair[0]))
            )
            flow_pairs: tuple[tuple[str, str], ...] = ()
            if len(ordered_methods) >= 2:
                flow_pairs = cls._policy_flow_pairs(
                    fn_node,
                    spelled,
                    frozenset(methods),
                )
            yield ReceiverMethodCallSite(
                file_path=parsed_module.file_path,
                lineno=ordered_methods[0][1],
                symbol=symbol,
                group=spelled,
                detail=tuple(name for name, _line in ordered_methods),
                owner=resolver.owner(receiver),
                enclosing_class_symbol=enclosing_class,
                called_methods=ordered_methods,
                policy_flow_pairs=flow_pairs,
            )

    @classmethod
    def _policy_flow_pairs(
        cls,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        spelled_receiver: str,
        method_names: frozenset[str],
    ) -> tuple[tuple[str, str], ...]:
        """Return ordered `(src_method, dst_method)` pairs connected by actual
        intra-function data flow (argument/variable/comprehension/walrus) or control
        guards (`if`/`while`/`IfExp`/`assert`/early-exit guard)."""

        walker = _PolicyStmtVisitor(spelled_receiver, method_names)
        walker.walk_block(fn_node.body, frozenset())
        return tuple(sorted(walker.pairs))


class _PolicyReceiverMethodFinder(ast.NodeVisitor):
    """Match `<spelled_receiver>.<method>` for one receiver/method set without `ast.unparse`."""

    def __init__(self, spelled_receiver: str, method_names: frozenset[str]) -> None:
        self._spelled_parts = tuple(spelled_receiver.split("."))
        self._method_names = method_names
        self._found = ""
        self._parts: list[str] = []
        self._valid = False

    def find_method(self, func: ast.expr) -> str:
        self._found = ""
        self.visit(func)
        return self._found

    def _collect_simple_receiver(self, node: ast.expr) -> None:
        self._parts.clear()
        self._valid = False
        self._walk_receiver(node)

    def _walk_receiver(self, node: ast.expr) -> None:
        self._in_receiver = True
        self.visit(node)
        self._in_receiver = False

    _in_receiver = False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self._in_receiver:
            self._parts.append(node.attr)
            self.visit(node.value)
            return
        if node.attr not in self._method_names:
            return
        self._collect_simple_receiver(node.value)
        if self._valid and tuple(reversed(self._parts)) == self._spelled_parts:
            self._found = node.attr

    def visit_Name(self, node: ast.Name) -> None:
        if self._in_receiver:
            self._parts.append(node.id)
            self._valid = True

    def generic_visit(self, node: ast.AST) -> None:
        if not self._in_receiver:
            super().generic_visit(node)


class _PolicyTargetBinder(ast.NodeVisitor):
    """Record tainted variable names bound by an assignment target."""

    def __init__(self, tainted_vars: dict[str, set[str]]) -> None:
        self._tainted_vars = tainted_vars
        self._srcs: set[str] = set()

    def bind(self, target: ast.AST, srcs: set[str]) -> None:
        self._srcs = srcs
        self.visit(target)

    def visit_Name(self, node: ast.Name) -> None:
        self._tainted_vars.setdefault(node.id, set()).update(self._srcs)


class _PolicyTerminalChecker(ast.NodeVisitor):
    """Check whether a statement terminates its enclosing block."""

    def __init__(self) -> None:
        self._is_terminal = False

    def terminates(self, stmts: Sequence[ast.stmt]) -> bool:
        if not stmts:
            return False
        self._is_terminal = False
        self.visit(stmts[-1])
        return self._is_terminal

    def visit_Return(self, node: ast.Return) -> None:
        self._is_terminal = True

    def visit_Raise(self, node: ast.Raise) -> None:
        self._is_terminal = True

    def visit_Continue(self, node: ast.Continue) -> None:
        self._is_terminal = True

    def visit_Break(self, node: ast.Break) -> None:
        self._is_terminal = True


class _PolicyExprCollector(ast.NodeVisitor):
    """Collect receiver-method sources flowing through an expression."""

    def __init__(
        self,
        tainted_vars: dict[str, set[str]],
        pairs: set[tuple[str, str]],
        finder: _PolicyReceiverMethodFinder,
        binder: _PolicyTargetBinder,
    ) -> None:
        self._tainted_vars = tainted_vars
        self._pairs = pairs
        self._finder = finder
        self._binder = binder
        self._active_guards: frozenset[str] = frozenset()
        self._sources: set[str] = set()

    def collect(self, expr: ast.AST, active_guards: frozenset[str]) -> set[str]:
        prev_guards = self._active_guards
        prev_sources = self._sources
        sources: set[str] = set()
        self._active_guards = active_guards
        self._sources = sources
        try:
            self.visit(expr)
        finally:
            self._active_guards = prev_guards
            self._sources = prev_sources
        return sources

    def visit_IfExp(self, node: ast.IfExp) -> None:
        guards = self._active_guards
        test_sources = self.collect(node.test, guards)
        combined = guards | test_sources
        self._sources.update(self.collect(node.body, combined))
        self._sources.update(self.collect(node.orelse, combined))

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        val_sources = self.collect(node.value, self._active_guards)
        if val_sources:
            self._binder.bind(node.target, val_sources)
        self._sources.update(val_sources)

    def visit_Name(self, node: ast.Name) -> None:
        tainted = self._tainted_vars.get(node.id)
        if tainted:
            self._sources.update(tainted)

    def visit_Call(self, node: ast.Call) -> None:
        guards = self._active_guards
        arg_sources: set[str] = set()
        for arg in node.args:
            arg_sources.update(self.collect(arg, guards))
        for kw in node.keywords:
            arg_sources.update(self.collect(kw.value, guards))
        dst = self._finder.find_method(node.func)
        if dst:
            for src in arg_sources | guards:
                if src != dst:
                    self._pairs.add((src, dst))
            self._sources.add(dst)
            return
        self._sources.update(self.collect(node.func, guards))
        self._sources.update(arg_sources)


class _PolicyStmtVisitor(NonNestedScopeVisitor):
    """Walk statement blocks tracking tainted variables and active control guards."""

    def __init__(self, spelled_receiver: str, method_names: frozenset[str]) -> None:
        self.pairs: set[tuple[str, str]] = set()
        tainted_vars: dict[str, set[str]] = {}
        self._binder = _PolicyTargetBinder(tainted_vars)
        self._terminal = _PolicyTerminalChecker()
        self._expr = _PolicyExprCollector(
            tainted_vars,
            self.pairs,
            _PolicyReceiverMethodFinder(spelled_receiver, method_names),
            self._binder,
        )
        self._block_guards: set[str] = set()

    def walk_block(self, stmts: Sequence[ast.stmt], guards: frozenset[str]) -> None:
        prev_guards = self._block_guards
        self._block_guards = set(guards)
        try:
            for stmt in stmts:
                self.visit(stmt)
        finally:
            self._block_guards = prev_guards

    def _cur(self) -> frozenset[str]:
        return frozenset(self._block_guards)

    def visit_Assign(self, node: ast.Assign) -> None:
        val_srcs = self._expr.collect(node.value, self._cur())
        if val_srcs:
            for target in node.targets:
                self._binder.bind(target, val_srcs)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            val_srcs = self._expr.collect(node.value, self._cur())
            if val_srcs:
                self._binder.bind(node.target, val_srcs)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        val_srcs = self._expr.collect(node.value, self._cur())
        if val_srcs:
            self._binder.bind(node.target, val_srcs)

    def visit_Assert(self, node: ast.Assert) -> None:
        cur = self._cur()
        test_srcs = self._expr.collect(node.test, cur)
        if node.msg:
            self._expr.collect(node.msg, cur | test_srcs)
        self._block_guards.update(test_srcs)

    def visit_If(self, node: ast.If) -> None:
        cur = self._cur()
        test_srcs = self._expr.collect(node.test, cur)
        branch_guards = cur | test_srcs
        self.walk_block(node.body, branch_guards)
        self.walk_block(node.orelse, branch_guards)
        if test_srcs and (
            (self._terminal.terminates(node.body) and not node.orelse)
            or (self._terminal.terminates(node.orelse) and not node.body)
        ):
            self._block_guards.update(test_srcs)

    def visit_While(self, node: ast.While) -> None:
        cur = self._cur()
        test_srcs = self._expr.collect(node.test, cur)
        self.walk_block(node.body, cur | test_srcs)
        self.walk_block(node.orelse, cur)

    def _visit_for(self, node: ast.For | ast.AsyncFor) -> None:
        cur = self._cur()
        iter_srcs = self._expr.collect(node.iter, cur)
        if iter_srcs:
            self._binder.bind(node.target, iter_srcs)
        self.walk_block(node.body, cur | iter_srcs)
        self.walk_block(node.orelse, cur)

    def visit_For(self, node: ast.For) -> None:
        self._visit_for(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_for(node)

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> None:
        cur = self._cur()
        with_srcs: set[str] = set()
        for item in node.items:
            item_srcs = self._expr.collect(item.context_expr, cur)
            with_srcs.update(item_srcs)
            if item_srcs and item.optional_vars:
                self._binder.bind(item.optional_vars, item_srcs)
        self.walk_block(node.body, cur | with_srcs)

    def visit_With(self, node: ast.With) -> None:
        self._visit_with(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_with(node)

    def visit_Try(self, node: ast.Try) -> None:
        cur = self._cur()
        self.walk_block(node.body, cur)
        for handler in node.handlers:
            self.walk_block(handler.body, cur)
        self.walk_block(node.orelse, cur)
        self.walk_block(node.finalbody, cur)

    def generic_visit(self, node: ast.AST) -> None:
        self._expr.collect(node, self._cur())
