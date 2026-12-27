from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import restating_site
from nominal_refactor_advisor.ast_projection import iter_ast_preorder, ExpressionReference
import ast
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import ClassVar, Generic, TypeVar
from nominal_refactor_advisor.ast_tools import CollectedFamilySpec, ModuleSyntaxIndex, ParsedModule, _site_items_have_sites
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteModule
from nominal_refactor_advisor.semantic_match import as_ast, is_ast
from functools import partial
from nominal_refactor_advisor.observation_families import ShapeFamily
MODULE_SYMBOL = '<module>'
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef

def qualified(owners: str, name: str) -> str: return name if owners == MODULE_SYMBOL else f'{owners}.{name}'

def statements_after_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    match body:
        case [ast.Expr(value=ast.Constant(value=str())), *rest]: return rest
    return body

def local_base_names(node: ast.ClassDef) -> tuple[str, ...]: return tuple((chain[0] for base in node.bases if (chain := ExpressionReference.decoded(base).attribute_chain) is not None and len(chain) == 1))

def base_names(node: ast.ClassDef) -> tuple[str, ...]:
    names: list[str] = []
    for base in node.bases:
        match base.value if isinstance(base, ast.Subscript) else base:
            case ast.Name(id=name) | ast.Attribute(attr=name): names.append(name)
    return tuple(names)

ScanSiteT = TypeVar('ScanSiteT', bound=RestatingSite)
ScanFactsT = TypeVar('ScanFactsT')
@dataclass(frozen=True)
class ScanModule(RestatingSiteModule, Generic[ScanSiteT, ScanFactsT]):
    sites: tuple[ScanSiteT, ...]
    facts: ScanFactsT

class ScanSiteFamily(ShapeFamily[ScanModule[ScanSiteT, ScanFactsT]], Generic[ScanSiteT, ScanFactsT]):
    report_presence_predicate = staticmethod(_site_items_have_sites)
    _registry_skip = True
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ScanModule[ScanSiteT, ScanFactsT]]: return [cls.item_type(module_name=parsed_module.module_name, sites=tuple(cls.sites(parsed_module)), facts=cls.facts(parsed_module))]
    @classmethod
    @abstractmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ScanSiteT]: raise NotImplementedError
    @classmethod
    @abstractmethod
    def facts(cls, parsed_module: ParsedModule) -> ScanFactsT: """What this module says that decides another module's sites."""

    @staticmethod
    def site(
        parsed_module: ParsedModule,
        node: ast.expr | ast.stmt | ast.arg | ast.alias,
        symbol: str,
        group: str,
        detail: tuple[str, ...],
    ) -> RestatingSite: return RestatingSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=symbol, group=group, detail=detail)

def scan_site_family(name: str, sites_fn: Callable[[ParsedModule], Iterable[ScanSiteT]], facts_fn: Callable[[ParsedModule], ScanFactsT], *, item_type: type[ScanModule[ScanSiteT, ScanFactsT]]=ScanModule) -> CollectedFamilySpec[ScanModule[ScanSiteT, ScanFactsT]]:
    return CollectedFamilySpec(name=name, module_name=sites_fn.__module__, item_type=item_type, sites_fn=sites_fn, facts_fn=facts_fn, report_presence_predicate=_site_items_have_sites, firstlineno=getattr(getattr(sites_fn, '__code__', None), 'co_firstlineno', 0))

# ---------------------------------------------------------------------------
# Numbered siblings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DefinitionNames:
    class_names: frozenset[str]
    function_names_by_module: dict[str, frozenset[str]]

@dataclass(frozen=True)
class NumberedDefinitionSite(RestatingSite, ABC):
    module_name: str
    is_class_site: bool = False
    _fn_restater: object = None
    _fn_numbers_existing: object = None
    def restater(self) -> tuple[str, str, str]: return self._fn_restater(self)
    def numbers_existing(self, names: DefinitionNames) -> bool: return self._fn_numbers_existing(self, names)

def _numberedclasssite_numbers_existing(self, names: DefinitionNames) -> bool:
    _name, *bases = self.detail
    return self.group in names.class_names and self.group not in bases
def _numberedclasssite_restater(self): return ('', '', self.group)
def _numberedfunctionsite_restater(self): return (self.file_path, '', self.group)
def _numberedfunctionsite_numbers_existing(self, names): return self.group in names.function_names_by_module.get(self.module_name, frozenset())
NumberedClassSite = partial(NumberedDefinitionSite, is_class_site=True, _fn_restater=_numberedclasssite_restater, _fn_numbers_existing=_numberedclasssite_numbers_existing)
NumberedFunctionSite = partial(NumberedDefinitionSite, _fn_restater=_numberedfunctionsite_restater, _fn_numbers_existing=_numberedfunctionsite_numbers_existing)
@dataclass(frozen=True)
class ModuleDefinitionNames:
    class_names: tuple[str, ...]
    function_names: tuple[str, ...]
@dataclass(frozen=True)
class DefinitionNamesModule(ScanModule[NumberedDefinitionSite, ModuleDefinitionNames]): pass

_numbered_definition_site_family_NUMBERED = re.compile('^(?P<stem>.*[A-Za-z])_?(?P<number>\\d+)$')
_numbered_definition_site_family_FIRST_GENERATED_NUMBER = 2
_numbered_definition_site_family_FUNCTION_COUNTER_SEPARATOR = '_'
def _numbered_definition_site_family_facts(parsed_module: ParsedModule) -> ModuleDefinitionNames:
    index = parsed_module.syntax_index
    return ModuleDefinitionNames(class_names=tuple(sorted({node.name for _index, node in index.indexed_nodes_of_type(ast.ClassDef)})), function_names=tuple(sorted({node.name for _index, node in _numbered_definition_site_family_functions(index)})))
def _numbered_definition_site_family_functions(index: ModuleSyntaxIndex) -> Iterator[tuple[int, FunctionNode]]:
    yield from index.indexed_nodes_of_type(ast.FunctionDef)
    yield from index.indexed_nodes_of_type(ast.AsyncFunctionDef)
def _numbered_definition_site_family_stem_of(name: str) -> str | None:
    return None if (match := _numbered_definition_site_family_NUMBERED.match(name)) is None or int(match.group('number')) < _numbered_definition_site_family_FIRST_GENERATED_NUMBER else match.group('stem')
def _numbered_definition_site_family_sites(parsed_module: ParsedModule) -> Iterator[NumberedDefinitionSite]:
    index = parsed_module.syntax_index
    for node_index, node in index.indexed_nodes_of_type(ast.ClassDef):
        if (stem := _numbered_definition_site_family_stem_of(node.name)) is not None:
            yield NumberedClassSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=qualified(index.lexical_symbol(node_index), node.name), group=stem, detail=(node.name, *base_names(node)), module_name=parsed_module.module_name)
    for function_index, function in _numbered_definition_site_family_functions(index):
        if (stem := _numbered_definition_site_family_stem_of(function.name)) is not None and function.name.startswith(stem + _numbered_definition_site_family_FUNCTION_COUNTER_SEPARATOR):
            yield NumberedFunctionSite(file_path=parsed_module.file_path, lineno=function.lineno, symbol=qualified(index.lexical_symbol(function_index), function.name), group=stem, detail=(function.name,), module_name=parsed_module.module_name)
NumberedDefinitionSiteFamily = scan_site_family('NumberedDefinitionSiteFamily', _numbered_definition_site_family_sites, _numbered_definition_site_family_facts, item_type=DefinitionNamesModule)

# ---------------------------------------------------------------------------
# Single-site families
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FamilyMethodRead:
    name: str
    consumer: str
    owner: str
@dataclass(frozen=True)
class FamilyMethodReads:
    consumers_by_owner: dict[str, tuple[str, ...]]
    count: int
    def outside_count(self, owners): return self.count - sum((len(self.consumers_by_owner.get(owner, ())) for owner in owners))
    def outside_consumers(self, owners): return tuple((consumer for owner, consumers in self.consumers_by_owner.items() if owner not in owners for consumer in consumers))

@dataclass(frozen=True)
class SingleSiteModuleUses:
    named: tuple[str, ...]
    attr_read_counts: tuple[tuple[str, int], ...]
    method_reads: tuple[FamilyMethodRead, ...]
    @cached_property
    def reads_by_method(self) -> dict[str, FamilyMethodReads]:
        grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for read in self.method_reads: grouped[read.name][read.owner].append(read.consumer)
        return {name: FamilyMethodReads(consumers_by_owner={owner: tuple(consumers) for owner, consumers in owners.items()}, count=sum((len(consumers) for consumers in owners.values()))) for name, owners in grouped.items()}

@dataclass(frozen=True)
class SingleSiteFamilySite(RestatingSite):
    module_name: str
    selector: str
    asked: tuple[str, ...]
    consumers: tuple[str, ...]
    def projected(self, interface: frozenset[str], uses: SingleSiteModuleUses) -> SingleSiteFamilySite | None:
        if not interface: return None
        owners = frozenset((self.group, *self.detail))
        consumers: list[str] = []
        for name in sorted(interface):
            if (reads := uses.reads_by_method.get(name)) is None or reads.outside_count(owners) != 1: return None
            consumers.extend(reads.outside_consumers(owners))
        return replace(self, asked=tuple(sorted(interface)), consumers=tuple(sorted(set(consumers))))
    @property
    def confined_names(self) -> tuple[str, ...]: return (self.group, *self.detail, *self.asked)
    def record_focused_needs(self, needed_confined: set[str], needed_attr_counts: set[str]) -> None: needed_confined.update(self.confined_names)
    def admitted_by(self, modules_by_name: dict[str, frozenset[str]], attr_reads_by_name: dict[str, int]) -> bool: return all((modules_by_name.get(name, frozenset()) <= {self.module_name} for name in self.confined_names))
    def summary_sentence(self, listed_members: str, listed_asked: str, listed_consumers: str) -> str: return f'`{self.group}` and its {len(self.detail)} members ({listed_members}) are each constructed once, all in `{self.selector}`; {listed_asked} is asked once, in {listed_consumers}; no other module names them.'

@dataclass(frozen=True)
class RegistrySingleSiteFamilySite(SingleSiteFamilySite):
    query_count: int = 0
    empty_key_siblings: tuple[str, ...] = ()
    def projected(self, interface: frozenset[str], uses: SingleSiteModuleUses) -> SingleSiteFamilySite | None: return None if not interface else replace(self, asked=tuple(sorted(interface)))
    @property
    def confined_names(self) -> tuple[str, ...]: return (self.group, *self.detail)
    def summary_sentence(self, listed_members: str, listed_asked: str, listed_consumers: str) -> str:
        return f"`{self.group}` is a module-local registry dispatch family with {len(self.detail)} members ({listed_members}), queried {self.query_count} time(s) in {listed_consumers}, with {len(self.empty_key_siblings)} empty key-only sibling(s) ({', '.join((f'`{name}`' for name in self.empty_key_siblings))}); no other module names it." if len(self.empty_key_siblings) >= 2 else f'`{self.group}` is a module-local registry dispatch family with {len(self.detail)} members ({listed_members}) queried only {self.query_count} time(s) in {listed_consumers}; no other module names it.'

@dataclass(frozen=True)
class OptionalWrapperFamilySite(SingleSiteFamilySite):
    MAX_REPO_INTERFACE_READS: ClassVar[int] = 2
    def projected(self, interface: frozenset[str], uses: SingleSiteModuleUses) -> SingleSiteFamilySite | None:
        if not interface or len(interface) > 2: return None
        owners = frozenset((self.group, *self.detail))
        consumers: set[str] = set()
        for name in interface:
            if (reads := uses.reads_by_method.get(name)) is not None:
                if reads.count > self.MAX_REPO_INTERFACE_READS: return None
                consumers.update(reads.outside_consumers(owners))
        return replace(self, asked=tuple(sorted(interface)), consumers=tuple(sorted(consumers)) or (MODULE_SYMBOL,))
    def record_focused_needs(self, needed_confined: set[str], needed_attr_counts: set[str]) -> None: needed_attr_counts.update(self.asked)
    def admitted_by(self, modules_by_name: dict[str, frozenset[str]], attr_reads_by_name: dict[str, int]) -> bool: return bool(self.asked) and all((0 < attr_reads_by_name.get(method, 0) <= self.MAX_REPO_INTERFACE_READS for method in self.asked))
    def summary_sentence(self, listed_members: str, listed_asked: str, listed_consumers: str) -> str: return f'`{self.group}` is a 2-member `from_optional` wrapper ({listed_members}) whose interface ({listed_asked}) is called at most {self.MAX_REPO_INTERFACE_READS} time(s) across the scan (in {listed_consumers}).'

@dataclass(frozen=True)
class NamedElsewhereModule(ScanModule[SingleSiteFamilySite, SingleSiteModuleUses]): pass

@dataclass(frozen=True)
class _ModuleFamily:
    base: ast.ClassDef
    members: tuple[ast.ClassDef, ...]
    @property
    def declared(self) -> tuple[ast.ClassDef, ...]: return (self.base, *self.members)
    @property
    def member_names(self) -> frozenset[str]: return frozenset((member.name for member in self.members))
    @property
    def own_nodes(self) -> frozenset[int]: return frozenset((id(node) for declared in self.declared for node in ast.walk(declared)))
    @property
    def interface(self) -> frozenset[str]: return frozenset((name for name, count in Counter((statement.name for owner in self.declared for statement in owner.body if isinstance(statement, FunctionNode) and (not _is_dunder(statement.name)))).items() if count >= 2))
    @property
    def is_registry_family(self) -> bool:
        for kw in self.base.keywords:
            if kw.arg == 'metaclass' and ast.unparse(kw.value).rsplit('.', 1)[-1] == 'AutoRegisterMeta': return True
        return any((ExpressionReference.decoded(stmt.target).identifier == '__registry__' if isinstance(stmt, ast.AnnAssign) else isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and ExpressionReference.decoded(stmt.targets[0]).identifier == '__registry__' for stmt in self.base.body))
    @property
    def is_dispatch_strategy_family(self) -> bool: return any((stmt.args.args and stmt.args.args[0].arg == '_dispatch_strategy' for owner in self.declared for stmt in ast_within(owner.body, FunctionDefinition)))
    @property
    def has_empty_concrete_subclass_chain(self) -> bool:
        members_by_name = {member.name: member for member in self.members}
        for member in self.members:
            if (key_name := _sole_constant_assignment_name(member)):
                for base in base_names(member):
                    if (parent := members_by_name.get(base)) is not None and (False if not any(ast_within(parent.body, FunctionDefinition)) else any((_constant_key_assign_probe(stmt) == key_name for stmt in statements_after_docstring(parent.body)))):
                        return True
        return False
    @property
    def empty_key_siblings(self) -> tuple[str, ...]: return tuple((member.name for member in self.members if not any(ast_within(member.body, FunctionDefinition))))
    @property
    def is_two_member_optional_wrapper(self) -> bool: return False if len(self.members) != 2 or not any((stmt.name == 'from_optional' for stmt in ast_within(self.base.body, FunctionDefinition))) else sorted((_instance_field_count_probe(member.body) for member in self.members)) == [0, 1]

def _constant_key_assign_probe(node: ast.AST):
    if (node := as_ast(node, ast.Assign)) is None: return ''
    _result = ''
    if len(node.targets) != 1 or not (name := ExpressionReference.decoded(node.targets[0]).identifier): return _result
    if is_ast(node.value, ast.Constant): _result = name
    return _result

def _sole_constant_assignment_name(node: ast.ClassDef) -> str: return '' if any(ast_within(node.body, FunctionDefinition)) else '' if len((stmts := statements_after_docstring(node.body))) != 1 else _constant_key_assign_probe(stmts[0])

def _instance_field_count_probe(_roots: Iterable[ast.AST]):
    count = 0
    for _node in _roots:
        if isinstance(_node, ast.AnnAssign):
            if not ExpressionReference.decoded(_node.target).identifier: continue
            if ast.unparse(_node.annotation).split('[', 1)[0].rsplit('.', 1)[-1] != 'ClassVar': count += 1
    return count

def _is_dunder(name: str) -> bool: return name.startswith('__') and name.endswith('__')

_single_site_family_site_family_MINIMUM_MEMBERS = 2
_single_site_family_site_family_MAX_REGISTRY_SITES = 2
def _single_site_family_site_family_facts(parsed_module: ParsedModule) -> SingleSiteModuleUses:
    named: set[str] = set()
    attr_counts: Counter[str] = Counter()
    for _ast_node in iter_ast_preorder(parsed_module.module):
        match _ast_node:
            case ast.ImportFrom() as _node:
                named.update((alias.name for alias in _node.names))
            case ast.Attribute() as _node:
                named.add(_node.attr)
                if isinstance(_node.ctx, ast.Load):
                    attr_counts[_node.attr] += 1
    _collector_named, _collector_attr_counts = (named, attr_counts)
    index = parsed_module.syntax_index
    classes = frozenset((node.name for node in ast_within(parsed_module.module.body, ast.ClassDef)))
    reads: list[FamilyMethodRead] = []
    for node_index, node in index.indexed_nodes_of_type(ast.Attribute):
        if not isinstance(node.ctx, ast.Load):
            continue
        consumer = index.lexical_symbol(node_index)
        prefix = consumer.partition('.')[0]
        reads.append(FamilyMethodRead(node.attr, consumer, prefix if prefix in classes else ''))
    return SingleSiteModuleUses(named=tuple(sorted(_collector_named)), attr_read_counts=tuple(sorted(_collector_attr_counts.items())), method_reads=tuple(reads))
def _single_site_family_site_family_module_families(module: ast.Module) -> Iterator[_ModuleFamily]:
    classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    children: dict[str, list[ast.ClassDef]] = defaultdict(list)
    for node in classes.values():
        for base in local_base_names(node):
            if base in classes and base != node.name:
                children[base].append(node)
    derived = {child.name for nodes in children.values() for child in nodes}
    for name, node in classes.items():
        if name in derived or name not in children:
            continue
        members: list[ast.ClassDef] = []
        seen: set[str] = {name}
        pending = list(children[name])
        while pending:
            if (member := pending.pop()).name in seen:
                continue
            seen.add(member.name)
            members.append(member)
            pending.extend(children.get(member.name, ()))
        if len(members) >= _single_site_family_site_family_MINIMUM_MEMBERS:
            yield _ModuleFamily(node, tuple(sorted(members, key=lambda member: member.lineno)))
def _single_site_family_site_family_sites(parsed_module: ParsedModule) -> Iterator[SingleSiteFamilySite]:
    if not (families := tuple(_single_site_family_site_family_module_families(parsed_module.module))):
        return
    index = parsed_module.syntax_index
    constructions: dict[str, list[str]] = defaultdict(list)
    for node_index, call in index.indexed_nodes_of_type(ast.Call):
        match call.func:
            case ast.Name(id=name):
                constructions[name].append(index.lexical_symbol(node_index))
    name_loads: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for node_index, node in index.indexed_nodes_of_type(ast.Name):
        if isinstance(node.ctx, ast.Load):
            name_loads[node.id].append((id(node), index.lexical_symbol(node_index)))
    for family in families:
        interface = family.interface
        own_nodes = family.own_nodes
        if family.is_registry_family:
            base_refs = [symbol for node_id, symbol in name_loads.get(family.base.name, ()) if node_id not in own_nodes]
            empty_siblings = family.empty_key_siblings
            if family.has_empty_concrete_subclass_chain and len(empty_siblings) >= 1 or (family.is_dispatch_strategy_family and 1 <= len(base_refs) <= _single_site_family_site_family_MAX_REGISTRY_SITES):
                consumers = tuple(sorted(set(base_refs))) or (MODULE_SYMBOL,)
                yield RegistrySingleSiteFamilySite(file_path=parsed_module.file_path, lineno=family.base.lineno, symbol=family.base.name, group=family.base.name, detail=tuple((member.name for member in family.members)), module_name=parsed_module.module_name, selector=consumers[0], asked=tuple(sorted(interface)), consumers=consumers, query_count=len(base_refs), empty_key_siblings=empty_siblings)
                continue
        if family.is_two_member_optional_wrapper:
            yield OptionalWrapperFamilySite(file_path=parsed_module.file_path, lineno=family.base.lineno, symbol=family.base.name, group=family.base.name, detail=tuple((member.name for member in family.members)), module_name=parsed_module.module_name, selector=f'{family.base.name}.from_optional', asked=tuple(sorted(interface)), consumers=(MODULE_SYMBOL,))
            continue
        built = {name: constructions.get(name, []) for name in family.member_names}
        selectors = {symbol for symbols in built.values() for symbol in symbols}
        if any((len(symbols) != 1 for symbols in built.values())) or len(selectors) != 1:
            continue
        selector, = selectors
        yield SingleSiteFamilySite(file_path=parsed_module.file_path, lineno=family.base.lineno, symbol=family.base.name, group=family.base.name, detail=tuple((member.name for member in family.members)), module_name=parsed_module.module_name, selector=selector, asked=tuple(sorted(interface)), consumers=())
SingleSiteFamilySiteFamily = scan_site_family('SingleSiteFamilySiteFamily', _single_site_family_site_family_sites, _single_site_family_site_family_facts, item_type=NamedElsewhereModule)

# ---------------------------------------------------------------------------
# Attribute alias methods
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassMethods:
    name: str
    bases: tuple[str, ...]
    declared_otherwise: tuple[str, ...]
@dataclass(frozen=True)
class MethodDeclarationsModule(ScanModule[RestatingSite, tuple[ClassMethods, ...]]): pass

def _non_str_attribute_collector(_roots: Iterable[ast.AST]):
    names: set[str] = set()
    for _node in _roots:
        if isinstance(_node, ast.AnnAssign):
            if not (attr_name := ExpressionReference.decoded(_node.target).identifier): continue
            if ast.unparse(_node.annotation).strip() not in {'str', 'builtins.str', "'str'", '"str"'}: names.add(attr_name)
    return names

def _iter_class_defs(body: list[ast.stmt]) -> Iterator[ast.ClassDef]:
    stack: list[ast.stmt] = list(reversed(body))
    while stack:
        match (stmt := stack.pop()):
            case ast.ClassDef(body=nested):
                yield stmt
                stack.extend(reversed(nested))
            case ast.FunctionDef(body=nested) | ast.AsyncFunctionDef(body=nested) | ast.With(body=nested) | ast.AsyncWith(body=nested): stack.extend(reversed(nested))
            case ast.If(body=nested, orelse=orelse) | ast.For(body=nested, orelse=orelse) | ast.AsyncFor(body=nested, orelse=orelse) | ast.While(body=nested, orelse=orelse):
                if orelse: stack.extend(reversed(orelse))
                stack.extend(reversed(nested))
            case ast.Try(body=nested, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=nested, handlers=handlers, orelse=orelse, finalbody=finalbody):
                if finalbody: stack.extend(reversed(finalbody))
                if orelse: stack.extend(reversed(orelse))
                for handler in reversed(handlers): stack.extend(reversed(handler.body))
                stack.extend(reversed(nested))
            case ast.Match(cases=cases):
                for case in reversed(cases): stack.extend(reversed(case.body))

def _decorator_disallows_alias(decorator: ast.expr) -> bool:
    match decorator:
        case ast.Call(): return True
        case ast.Name(id=name): return name == staticmethod.__name__
        case ast.Attribute(attr=name, value=cur):
            if name == staticmethod.__name__: return True
            while True:
                match cur:
                    case ast.Attribute(value=inner): cur = inner
                    case ast.Name(): return False
                    case _: break
    return '(' in (decorator_text := ast.unparse(decorator)) or decorator_text.rsplit('.', 1)[-1] == staticmethod.__name__

_attribute_alias_site_family_TEXT_COERCION = str.__name__
_attribute_alias_site_family_PRIVATE_PREFIX = '_'
def _attribute_alias_site_family_facts(parsed_module: ParsedModule) -> tuple[ClassMethods, ...]:
    return () if 'class ' not in parsed_module.source else tuple((ClassMethods(name=owner.name, bases=base_names(owner), declared_otherwise=tuple(sorted((statement.name for statement in owner.body if isinstance(statement, FunctionNode) and _attribute_alias_site_family_aliased_attribute(statement, owner) is None)))) for owner in _iter_class_defs(parsed_module.module.body)))
def _attribute_alias_site_family_methods(parsed_module: ParsedModule) -> Iterator[tuple[ast.ClassDef, FunctionNode]]:
    if 'class ' not in parsed_module.source:
        return
    for owner in _iter_class_defs(parsed_module.module.body):
        for statement in owner.body:
            if isinstance(statement, FunctionNode):
                yield (owner, statement)
def _attribute_alias_site_family_aliased_attribute(method: FunctionNode, owner: ast.ClassDef) -> str | None:
    match (method.args.args, statements_after_docstring(method.body)):
        case [[ast.arg(arg=receiver), *_], [ast.Return(value=ast.expr() as value)]]:
            cur: ast.expr = value
            via_str = False
            while True:
                match cur:
                    case ast.Attribute(value=ast.Name(id=recv), attr=attr_name) if recv == receiver:
                        break
                    case ast.Call(func=ast.Name(id=fn), args=[inner], keywords=[]) if fn == _attribute_alias_site_family_TEXT_COERCION:
                        via_str = True
                        cur = inner
                    case _:
                        return None
            for decorator in method.decorator_list:
                if _decorator_disallows_alias(decorator):
                    return None
            return None if via_str and attr_name in frozenset(_non_str_attribute_collector(owner.body)) else attr_name
    return None
def _attribute_alias_site_family_is_public(name: str) -> bool:
    return not name.startswith(_attribute_alias_site_family_PRIVATE_PREFIX)
def _attribute_alias_site_family_renamed_attribute(method: FunctionNode, owner: ast.ClassDef) -> str | None:
    return None if (attribute := _attribute_alias_site_family_aliased_attribute(method, owner)) is None or attribute == method.name else attribute if _attribute_alias_site_family_is_public(attribute) and _attribute_alias_site_family_is_public(method.name) else None
def _attribute_alias_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for owner, method in _attribute_alias_site_family_methods(parsed_module):
        if (attribute := _attribute_alias_site_family_renamed_attribute(method, owner)) is not None:
            yield restating_site(parsed_module, method, f'{owner.name}.{method.name}', method.name, (attribute, owner.name))
AttributeAliasSiteFamily = scan_site_family('AttributeAliasSiteFamily', _attribute_alias_site_family_sites, _attribute_alias_site_family_facts, item_type=MethodDeclarationsModule)
