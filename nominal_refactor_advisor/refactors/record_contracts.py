from __future__ import annotations
from nominal_refactor_advisor.declared_receivers import ReceiverPath
import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, astuple, dataclass, fields
from inspect import signature
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import AstFreeCollectedFamily, ParsedModule, ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.class_identity_observations import NameBindings
from nominal_refactor_advisor.class_index import module_import_aliases, native_identity
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping, ReceiverPathBuilder
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.scan_cache import ScanCache
from dataclasses import KW_ONLY
_SCHEMA_FUNCTIONS = frozenset((native_identity(function) for function in (asdict, astuple, fields, vars, repr, type)))
_STRICT_SCHEMA_FUNCTIONS = frozenset((native_identity(function) for function in (asdict, astuple, fields, vars, type)))
_WIRE_CODEC_NAMES = frozenset({'FieldCodec', 'TypedTable', 'LockedStore'})
_SCHEMA_CALL_TAIL_NAMES = frozenset({'asdict', 'astuple', 'fields', 'vars', 'repr', 'type', 'dumps'})
_SKIP_NON_SCHEMA_BUILTINS = frozenset({
    'len', 'str', 'int', 'float', 'bool', 'bytes', 'list', 'tuple', 'dict', 'set', 'frozenset',
    'range', 'enumerate', 'zip', 'sorted', 'reversed', 'any', 'all', 'min', 'max', 'sum', 'abs',
    'round', 'print', 'isinstance', 'issubclass', 'getattr', 'hasattr', 'setattr', 'delattr',
    'super', 'next', 'iter', 'map', 'filter', 'id', 'hash', 'ord', 'chr', 'format', 'callable',
    'object', 'slice', 'property', 'staticmethod', 'classmethod', 'ValueError', 'TypeError',
    'RuntimeError', 'KeyError', 'AttributeError', 'IndexError', 'AssertionError', 'NotImplementedError',
})
_SCHEMA_ATTRIBUTES = frozenset({'__dict__', '__class__', '__dataclass_fields__', '__dataclass_params__', '__match_args__', '__slots__'})
_DATACLASS_DEFAULTS = {name: parameter.default for name, parameter in signature(dataclass).parameters.items()}
@dataclass(frozen=True)
class RecordContractObservation(ABC):
    file_path: str
    line: int
    values: tuple[ReceiverPath, ...]
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_require_boundary_preserved: object = None
    _fn_carried_symbols: object = None
    def carried_symbols(self, typing): return self._fn_carried_symbols(self, typing) if self._fn_carried_symbols is not None else frozenset((symbol for value in self.values for path in value.carried_paths() for symbol in path.declared(typing).carried_class_symbols()))
    def constructor_symbols(self, typing): return ()
    def unprojected_symbols(self, typing): return frozenset((symbol for value in self.values for branch in value.branch_paths_with() if not branch.declared(typing).declared_items() for component in branch.root.carried_parts() for path in component.carried_paths() for symbol in path.declared(typing).carried_class_symbols()))
    def require_boundary_preserved(self, typing):
        if self._fn_require_boundary_preserved is not None: return self._fn_require_boundary_preserved(self, typing)
        raise NotImplementedError
@dataclass(frozen=True)
class RecordCallable:
    path: ReceiverPath
    _: KW_ONLY
    _fn_qualified_native: object = None
    def qualified_native(self, typing): return self._fn_qualified_native(self, typing) if self._fn_qualified_native is not None else ''
def ImportedRecordCallable(*args, **kwargs) -> RecordCallable: return RecordCallable(*args, _fn_qualified_native=lambda self, typing: self.path.qualified_reference(typing), **kwargs)

@dataclass(frozen=True)
class RecordCallObservation(RecordContractObservation):
    callee: RecordCallable
    is_type_name_only: bool = False
    def constructor_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]: return self.callee.path.declared(typing).class_symbols()
    def is_schema_or_wire_call(self, typing: DeclaredReceiverTyping) -> bool:
        if (qualified := self.callee.qualified_native(typing)) == native_identity(isinstance): return False
        if qualified in _SCHEMA_FUNCTIONS or qualified in ('json.dumps', 'pickle.dumps'): return True
        return self.callee.path.reference_name() in _WIRE_CODEC_NAMES
    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
        if (qualified := self.callee.qualified_native(typing)) == native_identity(isinstance): return
        NeedsInput.fail_if(qualified in _SCHEMA_FUNCTIONS, f'`{self.file_path}:{self.line}` observes the original record through `{qualified}`; changing its representation alters layout or nominal identity.', NeededInput.SOURCE_CHANGE)
        callee_root = self.callee.path.reference_name()
        if callee_root in _WIRE_CODEC_NAMES or qualified in ('json.dumps', 'pickle.dumps'):
            raise NeedsInput(f'`{self.file_path}:{self.line}` serializes an affected record through `{qualified or callee_root}`; changing its representation alters wire format.', NeededInput.SOURCE_CHANGE)

def _recordescapeobservation_require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
    if self._state[0] == 'a formatted string':
        raise NeedsInput(f'`{self.file_path}:{self.line}` exposes an affected record through {self._state[0]}; changing its class name alters string formatting.', NeededInput.PROOF)
def RecordEscapeObservation(file_path, line, values, boundary: str) -> RecordContractObservation: return RecordContractObservation(file_path=file_path, line=line, values=values, _state=(boundary,), _fn_require_boundary_preserved=_recordescapeobservation_require_boundary_preserved)
def _recordlayoutobservation_require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None: raise NeedsInput(f'`{self.file_path}:{self.line}` reads record protocol `{self._state[0]}`; a generated tag changes the original record contract.', NeededInput.SOURCE_CHANGE)
def RecordLayoutObservation(file_path, line, values, attribute: str) -> RecordContractObservation: return RecordContractObservation(file_path=file_path, line=line, values=values, _state=(attribute,), _fn_require_boundary_preserved=_recordlayoutobservation_require_boundary_preserved)
def _recorddecoratorobservation_require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
    NeedsInput.fail_if(self._state[1].qualified_native(typing) != native_identity(dataclass), f'`{self.file_path}:{self.line}` has an uncaptured class decorator; its constructor and record protocols must be preserved before tagging.', NeededInput.PROOF)
    NeedsInput.fail_if(self._state[1].path.reference_name() != dataclass.__name__ or self._state[2], f'`{self.file_path}:{self.line}` needs normalized dataclass constructor/decorator binding before tagging.', NeededInput.PROOF)
    NeedsInput.fail_if(self._state[3], f'The owner renderer drops dataclass options {self._state[3]}; keep the variants until those declared protocols are preserved.', NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(self._state[4], f'Dataclass options {self._state[4]} need their actual declared values before tagging.', NeededInput.PROOF)
def RecordDecoratorObservation(file_path, line, values, class_symbol: str, callee: RecordCallable, positional_count: int, changed_options: tuple[str, ...], unprojected_options: tuple[str, ...]) -> RecordContractObservation: return RecordContractObservation(file_path=file_path, line=line, values=values, _state=(class_symbol, callee, positional_count, changed_options, unprojected_options), _fn_carried_symbols=lambda self, typing: frozenset({self._state[0]}), _fn_require_boundary_preserved=_recorddecoratorobservation_require_boundary_preserved)

class RecordSyntaxCollector(ReceiverPathBuilder):
    uncertain_globals: frozenset[str]
    def __init__(self, parsed: ParsedModule) -> None:
        aliases = module_import_aliases(parsed)
        NeedsInput.fail_if((parents := parsed.syntax_index.parent_index).root is not (module := parsed.module), 'Record observations need one coherent module parse.', NeededInput.PROOF)
        non_imports, imports = LEXICAL_SCOPE_BINDING_AUTHORITY.import_only_bindings(module.body)
        uncertain = frozenset(non_imports) | frozenset(aliases) - imports.keys()
        if parsed.fact(NameBindings).starred: uncertain |= frozenset(aliases) | frozenset(vars(builtins))
        super().__init__(parsed.module_name, module, aliases, parents)
        self.uncertain_globals = uncertain
        self.file_path = parsed.file_path
        self._schema_aliases = frozenset(
            alias_name for alias_name, target in aliases.items()
            if target.rsplit('.', 1)[-1] in _SCHEMA_CALL_TAIL_NAMES or target.split('.', 1)[0] in ('json', 'pickle') or target.rsplit('.', 1)[-1] in _WIRE_CODEC_NAMES
        )
        self.observations: list[RecordContractObservation] = []
    def _maybe_schema_or_wire_call(self, func: ast.expr) -> bool:
        if isinstance(func, ast.Name):
            return func.id in _SCHEMA_CALL_TAIL_NAMES or func.id in _WIRE_CODEC_NAMES or func.id in self._schema_aliases
        if isinstance(func, ast.Attribute):
            if func.attr in _SCHEMA_CALL_TAIL_NAMES or func.attr in _WIRE_CODEC_NAMES:
                return True
            root = func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            return isinstance(root, ast.Name) and (root.id in _WIRE_CODEC_NAMES or root.id in self._schema_aliases)
        return True
    def collect_all(self) -> list[RecordContractObservation]:
        type_name_call_ids = {
            id(sub.value)
            for sub in ast.walk(self.module)
            if isinstance(sub, ast.Attribute) and sub.attr == '__name__' and isinstance(sub.value, ast.Call)
        }
        for node in ast.walk(self.module):
            match node:
                case ast.ClassDef():
                    for decorator in node.decorator_list:
                        reference = ExpressionReference.decoded(decorator)
                        changed: list[str] = []
                        unprojected: list[str] = []
                        for kw in reference.keywords.entries:
                            if not kw.names or kw.names[0] not in _DATACLASS_DEFAULTS:
                                unprojected.append(kw.source()); continue
                            try: val = ast.literal_eval(kw.value)
                            except (ValueError, TypeError):
                                unprojected.append(kw.source()); continue
                            if val is not True and val is not False: unprojected.append(kw.source())
                            elif kw.names[0] not in ('frozen', 'kw_only', 'slots') and val != _DATACLASS_DEFAULTS[kw.names[0]]: changed.append(kw.source())
                        self.observations.append(RecordDecoratorObservation(self.file_path, decorator.lineno, (), f'{self.module_name}.{self.class_qualnames[id(node)]}', self.observed_callable(reference.callee.referenced), len(reference.arguments), tuple(changed), tuple(unprojected)))
                case ast.Call():
                    if isinstance(node.func, ast.Name) and node.func.id in _SKIP_NON_SCHEMA_BUILTINS and node.func.id not in self.uncertain_globals:
                        continue
                    need_args = self._maybe_schema_or_wire_call(node.func)
                    arg_paths = tuple(self.path_of(a) for a in (*node.args, *(kw.value for kw in node.keywords))) if need_args else ()
                    self.observations.append(RecordCallObservation(self.file_path, node.lineno, arg_paths, self.observed_callable(node.func), is_type_name_only=(id(node) in type_name_call_ids)))
                case ast.FormattedValue(): self.observe_escape(node, node.value, 'a formatted string')
                case ast.Attribute() if node.attr in _SCHEMA_ATTRIBUTES:
                    self.observations.append(RecordLayoutObservation(self.file_path, node.lineno, (self.path_of(node.value),), node.attr))
        return self.observations
    def observe_escape(self, node: ast.stmt | ast.expr, value: ast.expr, boundary: str) -> None: self.observations.append(RecordEscapeObservation(self.file_path, node.lineno, (self.path_of(value),), boundary))
    def observe_binding(self, node: ast.stmt | ast.expr, targets: Sequence[ast.expr], value: ast.expr) -> None:
        if not self.assignment_targets_are_local(targets): self.observe_escape(node, value, 'nonlocal storage')
    def observed_callable(self, expression: ast.expr) -> RecordCallable: return ImportedRecordCallable(path) if (path := self.path_of(expression)).reference_visible_from(self.module_name, self.uncertain_globals) else RecordCallable(path)

class RecordContractObservationFamily(AstFreeCollectedFamily[RecordContractObservation]):
    item_type = RecordContractObservation
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[RecordContractObservation]:
        return RecordSyntaxCollector(parsed_module).collect_all()

@dataclass(frozen=True)
class RecordContractIndex:
    typing: DeclaredReceiverTyping
    by_class: Mapping[str, tuple[RecordContractObservation, ...]]
    constructors_by_class: Mapping[str, tuple[RecordContractObservation, ...]]
    @classmethod
    @ScanCache.cached
    def from_modules(cls, modules: ParsedModuleSet) -> RecordContractIndex:
        typing = DeclaredReceiverTyping.from_modules(modules).scanned_instance_typing(allowed_stub_roots=frozenset({'builtins'}))
        by_class: dict[str, list[RecordContractObservation]] = defaultdict(list)
        constructors: dict[str, list[RecordContractObservation]] = defaultdict(list)
        for module in modules:
            for observation in collect_family_items(module, RecordContractObservationFamily):
                if isinstance(observation, RecordCallObservation):
                    for symbol in observation.constructor_symbols(typing): constructors[symbol].append(observation)
                    if not observation.is_schema_or_wire_call(typing): continue
                for symbol in observation.carried_symbols(typing): by_class[symbol].append(observation)
        return cls(typing, {symbol: tuple(items) for symbol, items in by_class.items()}, {symbol: tuple(items) for symbol, items in constructors.items()})
    def require_base_constructor_preserved(self, symbol: str) -> None:
        for site in self.constructors_by_class.get(symbol, ()):
            raise NeedsInput(f'`{site.file_path}:{site.line}` calls the existing base constructor; a required tag changes that public signature. Keep the base or supply the complete constructor mapping proof.', NeededInput.PROOF)
    def require_consumers_preserved(self, changed_symbols: frozenset[str], *, ignore_formatting: bool = False) -> None:
        for symbol in sorted(changed_symbols):
            for observation in self.by_class.get(symbol, ()):
                if ignore_formatting:
                    if isinstance(observation, RecordContractObservation) and observation._state == ('a formatted string',):
                        continue
                    if isinstance(observation, RecordCallObservation) and observation.callee.qualified_native(self.typing) == native_identity(repr):
                        continue
                    if isinstance(observation, RecordCallObservation) and observation.is_type_name_only and observation.callee.qualified_native(self.typing) == native_identity(type):
                        continue
                observation.require_boundary_preserved(self.typing)
