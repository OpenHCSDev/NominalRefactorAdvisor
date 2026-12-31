from __future__ import annotations
import ast
import collections
import copy
import dataclasses
import enum
import fcntl
import inspect
import tokenize
import typing
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from metaclass_registry.mro_dispatch import MroDispatch, handles
from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.audit.findings import Package, RawShape
from nominal_refactor_advisor.audit.identity import NamespaceCallee, NamespaceDict, TypePositions
from nominal_refactor_advisor.audit.lexical import DecoratorBinding, ModuleScope, Scope
from nominal_refactor_advisor.audit.measures import ForeignAttributeProbe, Headline, MechanismOwners, NodeCount, PatternMeasure
from nominal_refactor_advisor.audit.project import Project
from nominal_refactor_advisor.audit.gate import (
    CleanChangedLines,
    LocatedSource,
    NamePosition,
    OccurrenceMeasure,
    PerFileMeasure,
    PerFileModuleMeasure,
    PerFileOccurrenceMeasure,
    RosterPosition,
)
from nominal_refactor_advisor.audit.repository import ChangedSource
from nominal_refactor_advisor.ast_projection import visit_children
def _metadata_key_count(node: ast.AST) -> int:
    return sum((_metadata_key_count(key) if key else 1 for key in node.keys)) if isinstance(node, ast.Dict) else int(isinstance(node.value, str)) if isinstance(node, ast.Constant) else 1

class StringFieldMetadata(PerFileOccurrenceMeasure):
    @staticmethod
    def sites(repo: Project, module: ModuleScope) -> Iterator[ast.AST]:
        binding = DecoratorBinding.of(dataclasses.field, module)
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Call) and binding.marks(node.func): yield node
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        metadata = inspect.getattr_static(dataclasses.Field, 'metadata').__name__
        return sum((_metadata_key_count(keyword.value) for keyword in typing.cast(ast.Call, node).keywords if keyword.arg == metadata))

class PlainStrIdAnnotation(PerFileOccurrenceMeasure):
    @staticmethod
    def sites(repo: Project, module: ModuleScope) -> Iterator[ast.AST]:
        for node in ast.walk(module.tree):
            match node:
                case ast.AnnAssign(target=ast.Name(id=name) | ast.Attribute(attr=name), annotation=annotation) | ast.arg(arg=name, annotation=annotation):
                    if not name.endswith(('_id', 'nonce', 'lookup', 'generation')): continue
                case _: continue
            while True:
                match annotation:
                    case ast.Name(id=str.__name__):
                        yield node
                        break
                    case ast.BinOp(left=inner, op=ast.BitOr(), right=ast.Constant(value=None)) | ast.BinOp(left=ast.Constant(value=None), op=ast.BitOr(), right=inner): annotation = inner
                    case ast.Subscript(value=ast.Name(id=TypePositions.annotated) | ast.Attribute(attr=TypePositions.annotated), slice=ast.Tuple(elts=[inner, *_])): annotation = inner
                    case _: break

    @staticmethod
    def occurrences(node):
        return 1

class WriteContext(MroDispatch):
    def __init__(self) -> None:
        self.found = False

    @handles(ast.Store, ast.Del)
    def writes(self, node: ast.expr_context) -> None:
        self.found = True

    @classmethod
    def matches(cls, node: ast.expr_context) -> bool:
        probe = cls()
        probe.dispatch_sync(node)
        return probe.found


class FrozenWriteProbe(MroDispatch):
    mutators: typing.ClassVar[frozenset[str]] = frozenset({'update', 'pop', 'popitem', 'clear', 'setdefault'})
    object_setattr: typing.ClassVar[str] = f'{object.__name__}.{object.__setattr__.__name__}'

    def __init__(self) -> None:
        self.found = 0
        self.receivers: list[str] = []

    @handles(ast.Call)
    def call(self, node: ast.Call) -> None:
        if ast.unparse(node.func) == self.object_setattr:
            self.found += 1
            self.receivers.extend(map(ast.unparse, node.args[:1]))
            return
        receivers = NamespaceCallee.receiver_names(node.func, self.mutators)
        if receivers:
            self.found += 1
            self.receivers.extend(receivers)

    @handles(ast.Subscript)
    def subscript(self, node: ast.Subscript) -> None:
        if WriteContext.matches(node.ctx):
            receivers = NamespaceDict.receiver_names(node.value)
            if receivers:
                self.found += 1
                self.receivers.extend(receivers)

    @classmethod
    def of(cls, node: ast.AST) -> FrozenWriteProbe:
        probe = cls()
        probe.dispatch_sync(node)
        return probe


class NestedScopeProbe(MroDispatch):
    def __init__(self) -> None:
        self.nested = False

    @handles(ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    def scope(self, node: ast.AST) -> None:
        self.nested = True

    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.dispatch_sync(node)
        return probe.nested


def _own_instance_writes(_roots, instance: str):
    _s_found = []
    def _visit(_node):
        if NestedScopeProbe.matches(_node):
            return
        probe = FrozenWriteProbe.of(_node)
        if probe.found and probe.receivers == [instance]:
            _s_found.append(_node)
        visit_children(_node, _visit)
    for _item in _roots:
        _visit(_item)
    return _s_found


class FrozenFieldWrite(CleanChangedLines, PerFileOccurrenceMeasure):
    construction: typing.ClassVar[str] = '__post_init__'
    @classmethod
    def sites(cls, repo: Project, module: ModuleScope) -> Iterator[ast.AST]:
        constructing = {id(write) for node in ast.walk(module.tree) for write in cls.constructing(node)}
        return (node for node in ast.walk(module.tree) if id(node) not in constructing)
    @classmethod
    def constructing(cls, node: ast.AST) -> Iterator[ast.AST]:
        match node:
            case ast.ClassDef(body=members):
                for member in members:
                    match member:
                        case ast.FunctionDef(name=FrozenFieldWrite.construction, args=ast.arguments(args=[instance, *_]), body=body):
                            yield from _own_instance_writes(body, instance.arg)
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        return FrozenWriteProbe.of(node).found

class BannedVocabulary(CleanChangedLines, PerFileOccurrenceMeasure):
    words: typing.ClassVar[tuple[str, ...]] = ('admission', 'admit', 'custody', 'receipt')
    @staticmethod
    def spelled(node: ast.AST) -> str:
        match node:
            case ast.Name(id=name) | ast.Attribute(attr=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) | ast.arg(arg=name) | ast.keyword(arg=str(name)): return name
        return ''
    @classmethod
    def occurrences(cls, node: ast.AST) -> int: return int(any((word in cls.spelled(node).casefold() for word in cls.words)))
    @classmethod
    def occurrence_text(cls, node: ast.AST) -> str: return cls.spelled(node)
    position = NamePosition()
    @classmethod
    def prose_lines(cls, source: ChangedSource) -> frozenset[int]:
        docstrings: set[int] = set()
        for node in ast.walk(source.head.tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                match node.body:
                    case [ast.Expr(value=ast.Constant(value=str(), lineno=first, end_lineno=int() as last)), *_]: docstrings.update(range(first, last + 1))
        return frozenset((line for token in source.tokens if token.type == tokenize.COMMENT or (token.type == tokenize.STRING and token.start[0] in docstrings) for line, text in enumerate(token.string.splitlines(), token.start[0]) if any((word in text.casefold() for word in cls.words))))
    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]: return sorted([*super().lines(repo, source, filename), *cls.prose_lines(ChangedSource(filename, source, frozenset(), b''))])
    @classmethod
    def changed_sites(cls, repo: Project, source: ChangedSource, departed: Counter[tuple[str, str]], extracted: Counter[ast.AST]) -> list[int]: return [*super().changed_sites(repo, source, departed, extracted), *cls.prose_lines(source) & source.lines]

class NoneSpelling(MroDispatch):
    def __init__(self) -> None: self.found = 0
    @staticmethod
    def absent(node: ast.AST) -> bool:
        match node:
            case ast.Constant(value=None): return True
        return False
    @handles(ast.Compare)
    def identity(self, node: ast.Compare) -> None:
        left = node.left
        for operator, right in zip(node.ops, node.comparators, strict=True):
            if isinstance(operator, (ast.Is, ast.IsNot)): self.found += self.absent(left) or self.absent(right)
            left = right
    @handles(ast.BinOp)
    def union(self, node: ast.BinOp) -> None:
        match node:
            case ast.BinOp(op=ast.BitOr(), left=left, right=right): self.found += self.absent(left) or self.absent(right)
    @handles(ast.Subscript)
    def typing_spelling(self, node: ast.Subscript) -> None:
        match (node.value, node.slice):
            case [ast.Name(id='Optional') | ast.Attribute(attr='Optional'), _]: self.found += 1
            case [ast.Name(id='Union') | ast.Attribute(attr='Union'), ast.Tuple(elts=members)]: self.found += any((self.absent(member) for member in members))
    @handles(ast.keyword)
    def default(self, node: ast.keyword) -> None:
        match node:
            case ast.keyword(arg='default', value=value): self.found += self.absent(value)

class OutsideAbsenceBoundaries(OccurrenceMeasure):
    @classmethod
    def sites(cls, repo: Project, module: ModuleScope) -> Iterator[ast.AST]:
        top = BoundaryView.of(repo, module)
        pending: list[tuple[ast.AST, BoundaryView, BoundaryView]] = [(module.tree, top, top)]
        while pending:
            node, decorating, enclosing = pending.pop()
            match node:
                case ast.FunctionDef(decorator_list=[_, *_]) | ast.AsyncFunctionDef(decorator_list=[_, *_]) if decorating.marks(node): continue
                case ast.FunctionDef() | ast.AsyncFunctionDef(): decorating = enclosing = enclosing.entering(node)
                case ast.ClassDef(): decorating = enclosing.entering(node)
            yield node
            pending.extend(((child, decorating, enclosing) for child in ast.iter_child_nodes(node)))

@dataclass(frozen=True)
class BoundaryView:
    module: ModuleScope
    boundaries: tuple[typing.Callable[..., object], ...]
    scopes: tuple[Scope, ...]
    markers: tuple[DecoratorBinding, ...]
    @classmethod
    def of(cls, repo: Project, module: ModuleScope) -> BoundaryView: return cls(module, (boundaries := repo.absence_boundaries()), (), tuple((DecoratorBinding.of(boundary, module) for boundary in boundaries)))
    def entering(self, scope: Scope) -> BoundaryView: return dataclasses.replace(self, scopes=(*self.scopes, scope), markers=tuple((marker.seen_from(self.module, scope) for marker in self.markers)))
    def marks(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool: return self.unshadowed(node) if any((ast.unparse(decorator).split('.')[0] == node.name for decorator in node.decorator_list)) else any((marker.marks(decorator) for marker in self.markers for decorator in node.decorator_list))
    def unshadowed(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        itself = frozenset({node})
        for boundary in self.boundaries:
            marker = DecoratorBinding.of(boundary, self.module, itself)
            for scope in self.scopes: marker = marker.seen_from(self.module, scope, itself)
            if any((marker.marks(decorator) for decorator in node.decorator_list)): return True
        return False

class NoneAbsence(CleanChangedLines, OutsideAbsenceBoundaries, PerFileOccurrenceMeasure):
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        spelling = NoneSpelling()
        spelling.dispatch_sync(node)
        return spelling.found

class NoneIdentity(NodeCount):
    weight = 1
    node_types = (ast.Compare,)
    @classmethod
    def occurrences(cls, node: ast.AST) -> int:
        spelling = NoneSpelling()
        if isinstance(node, ast.Compare): spelling.identity(node)
        return spelling.found

class RawRecordShapes(PerFileMeasure):
    @classmethod
    def count(cls, repo: Project, source: bytes, filename: str) -> int:
        text = source.decode()
        package = Package(repo, '', filename, (ParsedModule(path=Path(filename), module_name=filename, module=cls.tree(source, filename), source=text),), ())
        return sum((1 for facts in package.functions[filename] for _finding in RawShape.from_facts(facts, package)))

class FunctionLocalImport(PerFileMeasure, LocatedSource):
    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]:
        found: list[int] = []
        def walk(node: ast.AST, depth: int) -> None:
            if (nd := (depth + isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))) and isinstance(node, (ast.Import, ast.ImportFrom)): found.append(node.lineno)
            for child in ast.iter_child_nodes(node): walk(child, nd)
        walk(cls.tree(source, filename), 0)
        return found

class EnumDeclaration(PerFileOccurrenceMeasure, NodeCount):
    node_types = (ast.ClassDef,)
    bases: typing.ClassVar[frozenset[str]] = frozenset((name for name, value in vars(enum).items() if isinstance(value, type) and issubclass(value, enum.Enum)))
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        match node:
            case ast.ClassDef(bases=bases): return int(any((ast.unparse(base).rpartition('.')[2] in EnumDeclaration.bases for base in bases)))
        return 0

class ForeignFieldSpellings(PerFileOccurrenceMeasure):
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        match node:
            case ast.For(iter=ast.Tuple(elts=items)) | ast.AsyncFor(iter=ast.Tuple(elts=items)) | ast.comprehension(iter=ast.Tuple(elts=items)):
                return int(len(items) > 1 and all((isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.isidentifier() for item in items)))
        return 0
    position = RosterPosition()

class BroadExcept(PatternMeasure):
    weight = 2
    node_types = (ast.ExceptHandler,)
    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        match node:
            case ast.ExceptHandler(type=caught): return BroadSwallow.broad(caught)
        return False

class BroadSwallow(CleanChangedLines, PerFileOccurrenceMeasure):
    broad_names = frozenset({'Exception', 'BaseException', 'ValueError', 'RuntimeError', 'OSError', 'TypeError', 'KeyError', 'AttributeError', 'LookupError'})
    suppressed_names = broad_names | {'ConnectionError', 'TimeoutError'}
    stdlib_qualified_probes: typing.ClassVar[dict[tuple[str, str], str]] = {
        ('asyncio', 'get_running_loop'): 'RuntimeError',
        ('shlex', 'split'): 'ValueError',
        ('ipaddress', 'ip_address'): 'ValueError',
        ('ipaddress', 'ip_network'): 'ValueError',
        ('ipaddress', 'ip_interface'): 'ValueError',
    }
    stdlib_unqualified_probes: typing.ClassVar[dict[str, str]] = {
        'get_running_loop': 'RuntimeError',
        'ip_address': 'ValueError',
        'ip_network': 'ValueError',
        'ip_interface': 'ValueError',
    }

    @classmethod
    def broad(cls, node: ast.AST | None, *, names: frozenset[str] | None=None) -> bool:
        names = cls.broad_names if names is None else names
        match node:
            case None: return True
            case ast.Name(id=name) | ast.Attribute(attr=name): return name in names
            case ast.Tuple(elts=items): return any((cls.broad(item, names=names) for item in items))
        return False

    @staticmethod
    def default(node: ast.AST | None) -> bool:
        match node:
            case None | ast.Constant(value=None | False | 0 | ''): return True
            case ast.List(elts=[]) | ast.Tuple(elts=[]) | ast.Set(elts=[]) | ast.Dict(keys=[]): return True
        return False

    @classmethod
    def suppresses(cls, node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Name(id='suppress') | ast.Attribute(attr='suppress'), args=arguments): return any((cls.broad(argument, names=cls.suppressed_names) for argument in arguments))
        return False

    @staticmethod
    def constructor_arguments(node: ast.AST) -> list[ast.expr]:
        match node:
            case ast.Call(func=ast.Name(id=callee), args=args, keywords=keywords) if callee[:1].isupper():
                return [*args, *(keyword.value for keyword in keywords)]
            case ast.Call(func=ast.Attribute(value=ast.Name(id=owner)), args=args, keywords=keywords) if owner[:1].isupper():
                return [*args, *(keyword.value for keyword in keywords)]
            case ast.Call(func=ast.Attribute(attr=callee), args=args, keywords=keywords) if callee[:1].isupper():
                return [*args, *(keyword.value for keyword in keywords)]
        return []

    @classmethod
    def _contains_carrier_with_bound(cls, root: ast.AST, bound: str, ephemeral_receivers: set[int]) -> bool:
        return any(
            id(child) not in ephemeral_receivers
            and any(isinstance(name, ast.Name) and name.id == bound for argument in cls.constructor_arguments(child) for name in ast.walk(argument))
            for child in ast.walk(root)
        )

    @classmethod
    def _writes_uncarried_state(cls, handler: ast.ExceptHandler, bound: str, ephemeral_receivers: set[int]) -> bool:
        for child in ast.walk(handler):
            match child:
                case ast.Assign(targets=targets, value=value) if any(isinstance(t, (ast.Subscript, ast.Attribute)) for t in targets):
                    if not cls._contains_carrier_with_bound(value, bound, ephemeral_receivers):
                        return True
                case ast.AnnAssign(target=ast.Subscript() | ast.Attribute(), value=ast.expr() as value):
                    if not cls._contains_carrier_with_bound(value, bound, ephemeral_receivers):
                        return True
        return False

    @staticmethod
    def _chains_note_or_exec_exit(handler: ast.ExceptHandler, bound: str) -> bool:
        returned_names = {node.value.id for node in ast.walk(handler) if isinstance(node, ast.Return) and isinstance(node.value, ast.Name)}
        note_targets = {
            call.func.value.id
            for call in ast.walk(handler)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == 'add_note'
            and isinstance(call.func.value, ast.Name)
            and any(isinstance(n, ast.Name) and n.id == bound for arg in (*call.args, *(kw.value for kw in call.keywords)) for n in ast.walk(arg))
        }
        if returned_names & note_targets:
            return True
        has_os_exit = any(
            isinstance(call, ast.Call)
            and (
                (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == 'os' and call.func.attr == '_exit')
                or (isinstance(call.func, ast.Name) and call.func.id == '_exit')
            )
            for call in ast.walk(handler)
        )
        writes_bound = any(
            isinstance(call, ast.Call)
            and (
                (isinstance(call.func, ast.Attribute) and call.func.attr == 'write')
                or (isinstance(call.func, ast.Name) and call.func.id == 'write')
            )
            and any(isinstance(n, ast.Name) and n.id == bound for arg in call.args for n in ast.walk(arg))
            for call in ast.walk(handler)
        )
        return has_os_exit and writes_bound

    @classmethod
    def carries(cls, handler: ast.ExceptHandler) -> bool:
        match handler:
            case ast.ExceptHandler(name=str(bound)):
                ephemeral_receivers = {
                    id(child.func.value)
                    for child in ast.walk(handler)
                    if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                }
                constructed = cls._contains_carrier_with_bound(handler, bound, ephemeral_receivers)
                returns_value = any((cls.returns_replacement(node) for node in ast.walk(handler)))
                uncarried_mutation = cls._writes_uncarried_state(handler, bound, ephemeral_receivers)
                reported = any((
                    isinstance(argument, ast.Name) and argument.id == bound
                    for statement in handler.body
                    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) and isinstance(statement.value.func, ast.Attribute)
                    for argument in (*statement.value.args, *(keyword.value for keyword in statement.value.keywords))
                ))
                return constructed or cls._chains_note_or_exec_exit(handler, bound) or (reported and (not returns_value) and (not uncarried_mutation))
        return False

    @staticmethod
    def returns_replacement(node: ast.AST) -> bool:
        match node:
            case ast.Return(value=None | ast.Constant(value=None)): return False
            case ast.Return(): return True
        return False

    @classmethod
    def _single_try_call(cls, try_body: list[ast.stmt]) -> ast.Call | None:
        if len(try_body) != 1:
            return None
        match try_body[0]:
            case ast.Expr(value=ast.Call() as call) | ast.Return(value=ast.Call() as call) | ast.Assign(value=ast.Call() as call) | ast.AnnAssign(value=ast.Call() as call):
                return call
        return None

    @classmethod
    def is_stdlib_eafp_probe(cls, try_body: list[ast.stmt], handler: ast.ExceptHandler) -> bool:
        call = cls._single_try_call(try_body)
        if call is None:
            return False
        match handler.type:
            case ast.Name(id=caught_name): pass
            case _: return False
        match call.func:
            case ast.Attribute(value=ast.Name(id=mod_name), attr=fn_name):
                if cls.stdlib_qualified_probes.get((mod_name, fn_name)) == caught_name:
                    return True
            case ast.Name(id=fn_name):
                if cls.stdlib_unqualified_probes.get(fn_name) == caught_name:
                    return True
                if (
                    caught_name == 'TypeError'
                    and len(call.args) == 1
                    and not call.keywords
                    and len(handler.body) == 1
                    and isinstance(handler.body[0], ast.Continue)
                ):
                    return True
        return False

    @classmethod
    def handler_swallows(cls, handler: ast.ExceptHandler, *, try_body: list[ast.stmt] | None=None) -> bool:
        if not cls.broad(handler.type):
            return False
        if try_body is not None and cls.is_stdlib_eafp_probe(try_body, handler):
            return False
        if cls.carries(handler):
            return False
        return not any((isinstance(child, ast.Raise) for child in ast.walk(handler)))

    @classmethod
    def sites(cls, repo: Project, module: ModuleScope) -> Iterator[ast.AST]:
        for node in ast.walk(module.tree):
            match node:
                case ast.With() | ast.AsyncWith() if cls.occurrences(node):
                    yield node
                case ast.Try(body=try_body, handlers=handlers) | ast.TryStar(body=try_body, handlers=handlers):
                    for handler in handlers:
                        if cls.handler_swallows(handler, try_body=try_body):
                            yield handler

    @classmethod
    def occurrences(cls, node: ast.AST) -> int:
        match node:
            case ast.With(items=items) | ast.AsyncWith(items=items): return sum((cls.suppresses(item.context_expr) for item in items))
            case ast.ExceptHandler(): return int(cls.handler_swallows(node))
        return 0


class FamilyFlattened(PerFileModuleMeasure):
    weight = 3
    names: ClassVar[frozenset[str]] = frozenset({"declared_name", "family_name"})
    # Standard-library read-only descriptors whose getter result is the attribute's value.
    descriptors: ClassVar[frozenset[tuple[str, str]]] = frozenset({('builtins', 'property'), ('functools', 'cached_property')})
    @classmethod
    def _flattened(cls, node: ast.AST | None) -> int:
        match node:
            case ast.Attribute(attr=attr) if attr in cls.names: return 1
            case ast.BoolOp(values=values) | ast.Tuple(elts=values): return sum(cls._flattened(v) for v in values)
        return 0
    @classmethod
    def identity_return(cls, function: ast.FunctionDef, properties: set[str], modules: dict[str, str]) -> ast.Return | None:
        if len(function.decorator_list) != 1 or not (isinstance((decorator := function.decorator_list[0]), ast.Name) and decorator.id in properties or (isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name) and ((modules.get(decorator.value.id), decorator.attr) in cls.descriptors))):
            return None
        parameters = (*function.args.posonlyargs, *function.args.args)
        if (body := function.body) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str): body = body[1:]
        if len(parameters) != 1 or len(body) != 1 or (not isinstance(body[0], ast.Return)) or (not isinstance((value := body[0].value), ast.Attribute)) or (value.attr not in cls.names): return None
        owner = value.value
        while isinstance(owner, ast.Attribute):
            owner = owner.value
        return body[0] if isinstance(owner, ast.Name) and owner.id == parameters[0].arg else None
    @classmethod
    def flattened(cls, node: ast.Module) -> tuple[ast.AST, ...]:
        nodes = tuple(ast.walk(node))
        writes = collections.Counter((item.id for item in nodes if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del))))
        writes.update((item.arg for item in nodes if isinstance(item, ast.arg)))
        writes.update((item.name for item in nodes if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))))
        for item in nodes:
            if isinstance(item, (ast.Import, ast.ImportFrom)): writes.update((alias.asname or alias.name.split('.')[0] for alias in item.names))
        strings = {}
        for statement in node.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Constant(value=str() as value)) | ast.AnnAssign(target=ast.Name(id=name), value=ast.Constant(value=str() as value)):
                    if writes[name] == 1: strings[name] = value
        properties = {'property'} if not writes['property'] else set()
        modules: dict[str, str] = {}
        sources = {module for module, _ in cls.descriptors}
        for statement in node.body:
            if isinstance(statement, ast.ImportFrom):
                properties.update((alias.asname or alias.name for alias in statement.names if (statement.module, alias.name) in cls.descriptors and writes[alias.asname or alias.name] == 1))
            elif isinstance(statement, ast.Import): modules.update(((alias.asname or alias.name, alias.name) for alias in statement.names if alias.name in sources and writes[alias.asname or alias.name] == 1))
        identities = {returned for item in nodes if isinstance(item, ast.FunctionDef) and (returned := cls.identity_return(item, properties, modules)) is not None}
        def string_value(value: ast.AST) -> str | None: return value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else strings[value.id] if isinstance(value, ast.Name) and value.id in strings else None
        found: list[ast.AST] = []
        for item in nodes:
            match item:
                case ast.Call(args=args, keywords=keywords): found.extend([item] * (sum((cls._flattened(a) for a in args)) + sum((cls._flattened(k.value) for k in keywords))))
                case ast.Return(value=result) if item not in identities: found.extend([item] * cls._flattened(result))
                case ast.Compare(left=left, ops=operators, comparators=rights):
                    for operator, right in zip(operators, rights, strict=True):
                        left_string, right_string = (string_value(left), string_value(right))
                        if isinstance(operator, (ast.Eq, ast.NotEq)) and left_string != '' and (right_string != '') and ((left_string is None) != (right_string is None)): found.append(item)
                        left = right
        return tuple(found)
    @classmethod
    def admits(cls, repo: MechanismOwners, path: str) -> bool: return not repo.owns_mechanism(path)
    @classmethod
    def module_occurrences(cls, module: ast.Module) -> int:
        # The projection rewrites the module it reads, and the census and the syntax passes
        # share one parsed tree, so it reads a copy.
        copied, owners, round_trips = copy.deepcopy(module), [], 0
        for statement in copied.body:
            match statement:
                case ast.If(test=ast.Compare(left=ast.Name(id='__name__'), ops=[ast.Eq()], comparators=[ast.Constant(value='__main__')])):
                    statement.test = ast.copy_location(ast.Constant(value=None), statement.test)
        def _project(node: ast.AST) -> ast.AST:
            nonlocal round_trips
            if isinstance(node, ast.Attribute) and node.attr in FamilyFlattened.names and isinstance(node.value, ast.Name) and node.value.id in {'cls', 'self', *owners[-1:]}:
                return ast.copy_location(ast.Constant(value=None), node)
            match node:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=decoder), attr='decode'), args=[ast.Name(id='str'), ast.Call(func=ast.Attribute(value=ast.Name(id=encoder), attr='encode'), args=[_], keywords=[])], keywords=[]) if decoder == encoder:
                    round_trips += 1
                    return ast.copy_location(ast.Constant(value=None), node)
            if (pushed := isinstance(node, ast.ClassDef)): owners.append(node.name)
            try:
                for field, old in ast.iter_fields(node):
                    if isinstance(old, list): old[:] = [_project(it) if isinstance(it, ast.AST) else it for it in old]
                    elif isinstance(old, ast.AST): setattr(node, field, _project(old))
                return node
            finally:
                if pushed: owners.pop()
        return len(cls.flattened(_project(copied))) + round_trips

class TypeIdentity(OccurrenceMeasure, Headline):
    weight = 3
    node_types = (ast.Compare,)
    @staticmethod
    def is_type_call(node: ast.AST) -> bool:
        match node:
            case ast.Call(func=ast.Name(id='type'), args=[_], keywords=[]): return True
            case _: return False
    @staticmethod
    def occurrences(node: ast.AST) -> int: return 0 if not isinstance(node, ast.Compare) else sum((isinstance(operator, (ast.Is, ast.IsNot)) and (TypeIdentity.is_type_call(left) or TypeIdentity.is_type_call(right)) for left, operator, right in zip([node.left, *node.comparators[:-1]], node.ops, node.comparators, strict=True)))

class LongBooleanChain(OccurrenceMeasure, Headline):
    weight = 5
    node_types = (ast.BoolOp,)
    minimum_terms: typing.ClassVar[int] = 4
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        match node:
            case ast.BoolOp(values=values): return int(len(values) >= LongBooleanChain.minimum_terms)
        return 0

class BooleanChainTerms(PerFileOccurrenceMeasure, NodeCount):
    weight = 1
    node_types = (ast.BoolOp,)
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        match node:
            case ast.BoolOp(values=values) if len(values) >= LongBooleanChain.minimum_terms: return len(values)
        return 0

class ForeignAbsenceProbe(ForeignAttributeProbe, OutsideAbsenceBoundaries, PerFileOccurrenceMeasure):
    weight = 1
    node_types = (ast.Compare,)
    @staticmethod
    def attribute(node: ast.AST) -> ast.Attribute | None:
        match node:
            case ast.Compare(left=ast.Attribute() as attribute, ops=[ast.Is() | ast.IsNot()], comparators=[ast.Constant(value=None)]): return attribute
        return None

class CodecSubclass(PerFileOccurrenceMeasure, NodeCount):
    weight = 3
    node_types = (ast.ClassDef,)
    @staticmethod
    def codec_base(node: ast.AST) -> bool:
        match node:
            case ast.Name(id=name) | ast.Attribute(attr=name): return name.endswith('Codec')
        return False
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        match node:
            case ast.ClassDef(bases=bases): return int(any((CodecSubclass.codec_base(base) for base in bases)))
        return 0

class StoreLockCalls(PerFileOccurrenceMeasure):
    qualified: typing.ClassVar[frozenset[tuple[str, str]]] = frozenset({(fcntl.__name__, fcntl.flock.__name__)})
    @classmethod
    def sites(cls, repo: Project, module: ModuleScope) -> Iterator[ast.AST]:
        if module.path.endswith(repo.lock_owners()): return
        functions = repo.lock_functions()
        for node in ast.walk(module.tree):
            match node:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=owner), attr=name)) if (owner, name) in cls.qualified: yield node
                case ast.Call(func=ast.Attribute(attr=name)) | ast.Call(func=ast.Name(id=name)) if name in functions: yield node

    @staticmethod
    def occurrences(node):
        return 1

class UnannotatedParameter(PerFileOccurrenceMeasure):
    @staticmethod
    def occurrences(node: ast.AST) -> int:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): return 0
        arguments = node.args
        return sum((not declared_annotations(argument) and argument.arg not in ('self', 'cls') for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *filter(None, (arguments.vararg, arguments.kwarg)))))
