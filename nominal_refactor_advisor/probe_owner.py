from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactRepositoryPublicExposureIndex, PROPERTY_DECORATORS, module_import_aliases, installed_class_declarations_declaration, is_nominal_non_protocol_class
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping, ReceiverPath, ReceiverPathBuilder
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY, ScopeBindingCollector
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput

@dataclass(frozen=True)
class ScannedClasses:
    by_symbol: Mapping[str, CompactIndexedClass]
    @cached_property
    def _by_file_qualname(self) -> dict[tuple[str, str], str]: return {(indexed.file_path, indexed.qualname): symbol for symbol, indexed in self.by_symbol.items()}
    def enclosing_class_symbol(self, file_path: str, symbol: str) -> str | None:
        if (file_path, symbol) in (by_file_qualname := self._by_file_qualname): return None
        candidate = symbol.rpartition('.')[0]
        while candidate:
            if (found := by_file_qualname.get((file_path, candidate))) is not None: return found
            candidate = candidate.rpartition('.')[0]
        return None
    def is_ancestor_or_self(self, ancestor_symbol: str, descendant_symbol: str) -> bool:
        if ancestor_symbol == descendant_symbol: return True
        pending = [descendant_symbol]
        seen: set[str] = set()
        while pending:
            if (current := pending.pop()) in seen: continue
            seen.add(current)
            if (indexed := self.by_symbol.get(current)) is None: continue
            for base_symbol in indexed.resolved_base_symbols:
                if base_symbol == ancestor_symbol: return True
                if base_symbol not in seen: pending.append(base_symbol)
        return False
    def enclosing_scope(self, file_path: str, symbol: str) -> EnclosingClassScope: return _NO_ENCLOSING_CLASS_SCOPE if (enclosing := self.enclosing_class_symbol(file_path, symbol)) is None else ScannedEnclosingClassScope(self, enclosing)
    def describe_field(self, qualified_name: str, field_name: str) -> str:
        if qualified_name not in self.by_symbol: return f'owner `{qualified_name}` is not a scanned class'
        owner = self.by_symbol[qualified_name]
        where = f'`{qualified_name}` ({owner.file_path}:{owner.line})'
        for member in owner.direct_member_declarations:
            if member.name == field_name: return f'owner {where} declares `{field_name}: {member.annotation_expression}`'
        return f'owner {where} declares no `{field_name}` directly'

class EnclosingClassScope(ABC):
    @abstractmethod
    def owns(self, symbol: str) -> bool: raise NotImplementedError
NoEnclosingClassScope = declare_member('NoEnclosingClassScope', (EnclosingClassScope,), owns=lambda self, symbol: False)
ScannedEnclosingClassScope = declare_record('ScannedEnclosingClassScope', [('classes', 'ScannedClasses'), ('enclosing_symbol', 'str')], _bases=(EnclosingClassScope,), namespace={'owns': lambda self, symbol: self.classes.is_ancestor_or_self(self.enclosing_symbol, symbol)})
_NO_ENCLOSING_CLASS_SCOPE = NoEnclosingClassScope()
ProbeOwnerContext = declare_record('ProbeOwnerContext', [('classes', 'ScannedClasses'), ('typed', 'Mapping[ReceiverSpan, ProbeOwner]'), ('typing', 'DeclaredReceiverTyping')])

class ProbeOwner(ABC):
    @abstractmethod
    def describe(self, field_name: str, context: ProbeOwnerContext) -> str: raise NotImplementedError
    def type_checker_spans(self) -> tuple[ReceiverSpan, ...]: return ()
    def resolved(self, typing: DeclaredReceiverTyping) -> ProbeOwner: return self
    def resolved_in(self, context: ProbeOwnerContext) -> ProbeOwner: return self
    def class_symbols(self) -> tuple[str, ...]: return ()
    def instance_class_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]: return ()
    def is_foreign_scanned_owner(self, classes: ScannedClasses, scope: EnclosingClassScope, *, external_decoded: Callable[[str], bool]=lambda _: False) -> bool: return True
ResolvedProbeOwner = declare_record('ResolvedProbeOwner', [('qualified_name', 'str')], _bases=(ProbeOwner,), namespace={'describe': lambda self, field_name, context: context.classes.describe_field(self.qualified_name, field_name), 'class_symbols': lambda self: (self.qualified_name,), 'is_foreign_scanned_owner': lambda self, classes, scope, *, external_decoded=lambda _: False: True if self.qualified_name == 'builtins.object' else external_decoded(self.qualified_name) if self.qualified_name not in classes.by_symbol else not scope.owns(self.qualified_name)})
TypeCheckerProbeOwner = declare_record('TypeCheckerProbeOwner', [('qualified_name', 'str'), ('inferred', 'str')], _bases=(ProbeOwner,), namespace={'describe': lambda self, field_name, context: f'{context.classes.describe_field(self.qualified_name, field_name)} (the type checker infers `{self.inferred}`)', 'class_symbols': lambda self: (self.qualified_name,), 'is_foreign_scanned_owner': lambda self, classes, scope, *, external_decoded=lambda _: False: not scope.owns(self.qualified_name)})
ExternalProbeOwner = declare_record('ExternalProbeOwner', [('qualified_names', 'tuple[str, ...]'), ('inferred', 'str')], _bases=(ProbeOwner,), namespace={'describe': lambda self, field_name, context: f'owner external: the type checker infers `{self.inferred}`, which is not a scanned class', 'is_foreign_scanned_owner': lambda self, classes, scope, *, external_decoded=lambda _: False: any((external_decoded(name) for name in self.qualified_names))})
UnresolvedProbeOwner = declare_record('UnresolvedProbeOwner', [('reason', 'str')], _bases=(ProbeOwner,), namespace={'describe': lambda self, field_name, context: f'owner unresolved: {self.reason}'})

class ReceiverType(ABC):
    @abstractmethod
    def owner(self, classes: ScannedClasses) -> ProbeOwner: raise NotImplementedError
    @abstractmethod
    def require_namespace_unseen(self, read: str, sees: Callable[[str], bool]) -> None: raise NotImplementedError
    def record_single_inferred_class(self, candidate_symbols): pass
    def is_provably_non_none(self) -> bool: return False
    def untyped_detail(self) -> str: return 'the type checker gives no type for the receiver'
    def require_inferred(self, context: str) -> InferredReceiverType: raise NeedsInput(f'{context}: {self.untyped_detail()}', NeededInput.PROOF)
    def inferred_instance_classes(self) -> tuple[str, ...]: return ()
    def reaches_method_owner(self, reaching_symbols: frozenset[str], *, file_path: str, line: int, method_name: str) -> bool: raise NeedsInput(f'{file_path}:{line} accesses `.{method_name}` on an unproved receiver', NeededInput.PROOF)

@dataclass(frozen=True)
class InferredReceiverType(ReceiverType):
    spelled: str
    classes: tuple[str, ...]
    instances: bool
    families: tuple[str, ...]
    conjunctions: tuple[tuple[str, ...], ...] = ()
    def require_inferred(self, context: str) -> InferredReceiverType: return self
    def require_classes(self, read: str) -> None: NeedsInput.fail_if(not self.classes, f'{read}: the type checker types the receiver as `{self.spelled}`, which names no class; check that the annotation it comes from (on the variable, or on the attribute it reads) names a class its module imports', NeededInput.SOURCE_CHANGE)
    def branch_conjunctions(self) -> tuple[tuple[str, ...], ...]: return self.conjunctions if self.conjunctions else tuple(((symbol,) for symbol in self.classes))
    def require_namespace_unseen(self, read: str, sees: Callable[[str], bool]) -> None:
        if self.instances: return
        NeedsInput.fail_if(not self.families, f'{read}; the type checker infers `{self.spelled}`, whose values can be classes', NeededInput.PROOF)
        NeedsInput.fail_if(any((sees(family) for family in self.families)), f'{read}; the type checker infers `{self.spelled}`, whose values can be that class', NeededInput.PROOF)
    def owner(self, classes: ScannedClasses) -> ProbeOwner:
        match self.classes:
            case [symbol] if symbol in classes.by_symbol: return TypeCheckerProbeOwner(symbol, self.spelled)
            case symbols if symbols and self.instances and all((symbol != 'builtins.object' and symbol not in classes.by_symbol for symbol in symbols)): return ExternalProbeOwner(symbols, self.spelled)
            case [_]: return UnresolvedProbeOwner(f'the type checker infers `{self.spelled}`, which is not a scanned class')
        return UnresolvedProbeOwner(f'the type checker infers `{self.spelled}`, not one class')
    def record_single_inferred_class(self, candidate_symbols):
        if len(self.classes) == 1: candidate_symbols.add(self.classes[0])
    def inferred_instance_classes(self) -> tuple[str, ...]: return self.classes if self.instances else ()
    def is_provably_non_none(self) -> bool: return bool(self.spelled) and (not re.search('\\b(?:None|NoneType|Any|Unknown|object)\\b', self.spelled))
    def reaches_method_owner(self, reaching_symbols: frozenset[str], *, file_path: str, line: int, method_name: str) -> bool:
        if not (candidates := (*self.classes, *self.families)) and re.search('\\b(?:Any|Unknown|object)\\b', self.spelled):
            raise NeedsInput(f'{file_path}:{line} accesses `.{method_name}` on `{self.spelled}`', NeededInput.PROOF)
        return any((sym in reaching_symbols for sym in candidates))

@dataclass(frozen=True)
class FailedReceiverType(ReceiverType):
    reason: str
    def require_namespace_unseen(self, read: str, sees: Callable[[str], bool]) -> None: raise NeedsInput(f'{read}; type checker: {self.reason}', NeededInput.PROOF)
    def untyped_detail(self) -> str: return f'the type checker gives no type for the receiver ({self.reason})'
    def owner(self, classes: ScannedClasses) -> ProbeOwner: return UnresolvedProbeOwner(f'type checker: {self.reason}')

DeclaredFamilyProbeOwner = declare_record('DeclaredFamilyProbeOwner', [('qualified_names', 'tuple[str, ...]')], _bases=(ProbeOwner,), namespace={'describe': lambda self, field_name, context: '; '.join((context.classes.describe_field(name, field_name) for name in self.qualified_names)), 'class_symbols': lambda self: self.qualified_names, 'is_foreign_scanned_owner': lambda self, classes, scope, *, external_decoded=lambda _: False: True if not self.qualified_names or any((name == 'builtins.object' for name in self.qualified_names)) else any((external_decoded(name) for name in self.qualified_names)) if not (scanned := tuple((name for name in self.qualified_names if name in classes.by_symbol))) else not all((scope.owns(symbol) for symbol in scanned))})
UndeclaredProbeOwner = declare_record('UndeclaredProbeOwner', [('reason', 'str'), ('span', 'ReceiverSpan')], _bases=(ProbeOwner,), namespace={'describe': lambda self, field_name, context: context.typed[self.span].describe(field_name, context), 'resolved_in': lambda self, context: context.typed.get(self.span, self), 'type_checker_spans': lambda self: (self.span,)})

@dataclass(frozen=True)
class DeclaredPathProbeOwner(ProbeOwner):
    path: ReceiverPath
    span: ReceiverSpan
    def resolved(self, typing: DeclaredReceiverTyping) -> ProbeOwner:
        match (declared := self.path.declared(typing)).class_symbols():
            case ['builtins.object']: return UndeclaredProbeOwner('declared as `object`', self.span)
            case [symbol]: return ResolvedProbeOwner(symbol)
            case []: return UndeclaredProbeOwner(declared.why_no_class(), self.span)
            case symbols: return DeclaredFamilyProbeOwner(symbols)
    def describe(self, field_name: str, context: ProbeOwnerContext) -> str: return self.resolved(context.typing).describe(field_name, context)
    def resolved_in(self, context: ProbeOwnerContext) -> ProbeOwner: return self.resolved(context.typing).resolved_in(context)
    def instance_class_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]: return self.path.declared(typing).instance_symbols()
    def outside_family_symbols(self, typing: DeclaredReceiverTyping, family: frozenset[str]) -> tuple[str, ...]: return tuple((symbol for symbol in self.path.declared(typing).instance_symbols() if symbol not in family))
ProbeOwnerResolver = declare_record('ProbeOwnerResolver', [('file_path', 'str'), ('builder', 'ReceiverPathBuilder')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls(parsed_module.file_path, ReceiverPathBuilder(parsed_module.module_name, parsed_module.module, module_import_aliases(parsed_module), parsed_module.syntax_index.parent_index))), 'of': classmethod(lambda cls, parsed_module: parsed_module.fact(cls)), 'owner': lambda self, receiver: DeclaredPathProbeOwner(self.builder.path_of(receiver), ReceiverSpan.of(self.file_path, receiver))})
_EMPTY_EXPOSURE_INDEX = CompactRepositoryPublicExposureIndex(())
_PROTOCOL_BASES = frozenset(('typing.Protocol', 'typing_extensions.Protocol'))

@dataclass
class MethodOwnerReceiverProof:
    class_index: CompactClassFamilyIndex
    declared_typing: DeclaredReceiverTyping
    reaching_symbols: frozenset[str]
    _ancestors: frozenset[str] | None = None
    _scanned_modules: frozenset[str] | None = None
    _nominal_cache: dict[str, bool] | None = None
    def _collect_installed_ancestors(self, seed_names: set[str], target: set[str]) -> None:
        pending = [name for name in seed_names if name != 'builtins.object' and name not in self.class_index.classes_by_symbol]
        seen: set[str] = set(pending)
        while pending:
            if (decl := installed_class_declarations_declaration(pending.pop(), _EMPTY_EXPOSURE_INDEX)) is None: continue
            for ref in decl.base_references:
                if (base_name := ref.qualified_name) == 'builtins.object': continue
                target.add(base_name)
                if base_name not in seen and base_name not in self.class_index.classes_by_symbol:
                    seen.add(base_name)
                    pending.append(base_name)
    def _reaching_ancestors(self) -> frozenset[str]:
        if self._ancestors is None:
            ancestors: set[str] = set(self.reaching_symbols)
            authority = self.class_index.declared_mro_authority
            for symbol in self.reaching_symbols:
                if (mro := authority.resolve(symbol).mro_type) is not None:
                    for decl in mro.declarations:
                        ancestors.add(decl.symbol)
                        ancestors.update((ref.qualified_name for ref in decl.base_references))
                if (indexed := self.class_index.class_for(symbol)) is not None: ancestors.update((ref.qualified_name for ref in indexed.base_references))
            self._collect_installed_ancestors(set(ancestors), ancestors)
            self._ancestors = frozenset(ancestors)
        return self._ancestors
    def _is_nominal_class(self, qualified_name: str) -> bool:
        if self._nominal_cache is None: self._nominal_cache = {}
        if (cached := self._nominal_cache.get(qualified_name)) is not None: return cached
        if qualified_name in {'builtins.object', 'typing.Any', 'typing_extensions.Any'}: result = False
        elif qualified_name in self.class_index.classes_by_symbol:
            ancestors: set[str] = set()
            if (mro := self.class_index.declared_mro_authority.resolve(qualified_name).mro_type) is not None:
                for decl in mro.declarations:
                    ancestors.add(decl.symbol)
                    ancestors.update((ref.qualified_name for ref in decl.base_references))
            if (indexed := self.class_index.class_for(qualified_name)) is not None: ancestors.update((ref.qualified_name for ref in indexed.base_references))
            self._collect_installed_ancestors(set(ancestors), ancestors)
            result = not bool(ancestors & _PROTOCOL_BASES)
        else:
            if self._scanned_modules is None: self._scanned_modules = frozenset((decl.module_name for decl in self.class_index.classes_by_symbol.values()))
            result = False if qualified_name.rpartition('.')[0] in self._scanned_modules else is_nominal_non_protocol_class(qualified_name, _EMPTY_EXPOSURE_INDEX)
        self._nominal_cache[qualified_name] = result
        return result
    @staticmethod
    def _name_shadowed_in_enclosing_scopes(parsed_module: ParsedModule, node: ast.AST, name: str) -> bool:
        parents = parsed_module.syntax_index.parent_index
        current = parents.get(node)
        while current is not None and (not isinstance(current, ast.Module)):
            match current:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                    if name in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(current): return True
                    collector = ScopeBindingCollector()
                    for statement in current.body if isinstance(current.body, list) else [current.body]: collector.visit(statement)
                    if name in collector.binding_nodes: return True
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    collector = ScopeBindingCollector()
                    for generator in current.generators: collector.visit(generator.target)
                    if name in collector.binding_nodes: return True
                case ast.ClassDef():
                    collector = ScopeBindingCollector()
                    for statement in current.body: collector.visit(statement)
                    if name in collector.binding_nodes: return True
            current = parents.get(current)
        return False
    @classmethod
    def _is_unshadowed_imported_module(cls, parsed_module: ParsedModule, receiver_expr: ast.expr) -> bool:
        root: ast.expr = receiver_expr
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name) or (name := root.id) not in {alias.asname or alias.name.split('.', 1)[0] for statement in parsed_module.module.body if isinstance(statement, ast.Import) for alias in statement.names}:
            return False
        non_import_collector = ScopeBindingCollector()
        for statement in parsed_module.module.body:
            if not isinstance(statement, ast.Import): non_import_collector.visit(statement)
        return False if name in non_import_collector.binding_nodes else not cls._name_shadowed_in_enclosing_scopes(parsed_module, receiver_expr, name)
    def _is_disjoint_super_receiver(self, parsed_module: ParsedModule, receiver_expr: ast.expr) -> bool:
        match receiver_expr:
            case ast.Call(func=ast.Name(id='super'), args=[], keywords=[]): pass
            case _: return False
        module_collector = ScopeBindingCollector()
        for statement in parsed_module.module.body: module_collector.visit(statement)
        if 'super' in module_collector.binding_nodes or self._name_shadowed_in_enclosing_scopes(parsed_module, receiver_expr, 'super'): return False
        parents = parsed_module.syntax_index.parent_index
        class_names: list[str] = []
        current = parents.get(receiver_expr)
        while current is not None:
            if isinstance(current, ast.ClassDef): class_names.append(current.name)
            current = parents.get(current)
        if not class_names: return False
        enclosing_symbol = f"{parsed_module.module_name}.{'.'.join(reversed(class_names))}"
        return False if self.class_index.class_for(enclosing_symbol) is None else all((not (symbol in self.reaching_symbols or self.reaching_symbols.intersection(self.class_index.ancestor_symbols(symbol))) for symbol in (enclosing_symbol, *self.class_index.descendant_symbols(enclosing_symbol))))
    def _is_order_compared_non_call(self, parsed_module: ParsedModule, receiver_expr: ast.expr, method_name: str) -> bool:
        parents = parsed_module.syntax_index.parent_index
        match (parent := parents.get(receiver_expr)):
            case ast.Attribute(value=value, attr=attr) if value is receiver_expr and attr == method_name: pass
            case _: return False
        match (grandparent := parents.get(parent)):
            case ast.Compare(ops=ops) if any((isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in ops)): pass
            case _: return False
        found_method = False
        checked: set[str] = set()
        for symbol in self.reaching_symbols:
            for owner_symbol in (symbol, *self.class_index.ancestor_symbols(symbol)):
                if owner_symbol in checked: continue
                checked.add(owner_symbol)
                if (indexed := self.class_index.class_for(owner_symbol)) is None: continue
                for decl in indexed.body_declarations:
                    if decl.name != method_name: continue
                    if not decl.kind.is_method or any((qualified in PROPERTY_DECORATORS for _, qualified in decl.bindings)): return False
                    found_method = True
        return found_method
    def declared_verdict(self, parsed_module: ParsedModule, receiver_expr: ast.expr, *, method_name: str) -> bool | None:
        verdict = ProbeOwnerResolver.of(parsed_module).builder.path_of(receiver_expr).declared(self.declared_typing).reaches_method_owner(self.reaching_symbols, self._reaching_ancestors(), self._is_nominal_class)
        return verdict if verdict is not None else False if self._is_unshadowed_imported_module(parsed_module, receiver_expr) or self._is_disjoint_super_receiver(parsed_module, receiver_expr) else False if self._is_order_compared_non_call(parsed_module, receiver_expr, method_name) else None
    def reaches(self, answer: ReceiverType | None, parsed_module: ParsedModule, receiver_expr: ast.expr, *, method_name: str, line: int) -> bool:
        try:
            if answer is None: raise NeedsInput(f'{parsed_module.file_path}:{line} accesses `.{method_name}` on an unproved receiver', NeededInput.PROOF)
            return answer.reaches_method_owner(self.reaching_symbols, file_path=parsed_module.file_path, line=line, method_name=method_name)
        except NeedsInput:
            if (verdict := self.declared_verdict(parsed_module, receiver_expr, method_name=method_name)) is not None: return verdict
            raise
__all__ = ('DeclaredFamilyProbeOwner', 'DeclaredPathProbeOwner', 'EnclosingClassScope', 'ExternalProbeOwner', 'FailedReceiverType', 'InferredReceiverType', 'MethodOwnerReceiverProof', 'NoEnclosingClassScope', 'ProbeOwner', 'ProbeOwnerContext', 'ProbeOwnerResolver', 'ReceiverType', 'ResolvedProbeOwner', 'ScannedClasses', 'ScannedEnclosingClassScope', 'TypeCheckerProbeOwner', 'UndeclaredProbeOwner', 'UnresolvedProbeOwner')
