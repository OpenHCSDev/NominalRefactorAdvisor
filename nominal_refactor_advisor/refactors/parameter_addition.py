from __future__ import annotations
import ast
import builtins
import keyword as keyword_module
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.ast_field_decoders import alias_names, kwarg_parameters, vararg_parameters
from nominal_refactor_advisor.ast_projection import ATOM_EXPRESSION_NODES, CallKeywords
from nominal_refactor_advisor.ast_tools import ModuleAnnotationEvaluationMode, ParsedModule
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.declaration_dependencies import ModuleLexicalDependencyProjection
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.lexical_scopes import LexicalNameResolution, FunctionBindingProjection
from nominal_refactor_advisor.local_dataflow import FunctionNode
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ProbeOwnerResolver
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod as AnsweredMethod,
    ClassBinding as ClassBinding,
    DeclaredClass as DeclaredClass,
    FamilySuperReads,
    ImportedModule as ImportedModule,
    ImportedName as ImportedName,
    MethodCall as MethodCall,
    MethodReference as MethodReference,
    NameBinding as NameBinding,
    NamedClass as NamedClass,
    OtherClass as OtherClass,
    OtherModule as OtherModule,
    ReceiverBinding as ReceiverBinding,
    dynamic_access,
)
from nominal_refactor_advisor.refactors.function_operations import imports_only_read_by, method_deletion_offsets
from nominal_refactor_advisor.refactors.member_rename import AnnotatedRenamePayloadMixin
from nominal_refactor_advisor.refactors.omitted_optional_arg import insert_keyword_argument
from nominal_refactor_advisor.refactors.parameter_rename import as_function_node, declaring_class, geometry_for, overriding_declarations, require_free_parameter_name
from typing import ClassVar, NamedTuple
from functools import partial

@dataclass(frozen=True)
class MovedMethod(AnsweredMethod):
    destination: ResolvedClassTarget
    receiver_parameter: str | None
    destination_name: str | None
    @classmethod
    def require(cls, snapshot: CodemodSourceSnapshot, source_path: str, qualname: str, destination: SourceRewriteTarget, receiver_parameter: str | None, destination_name: str | None) -> MovedMethod:
        class_name, _, method_name = qualname.rpartition('.')
        if not class_name: raise ValueError('move_method_to_class requires a Class.method target_qualname')
        source_class = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name))
        if (method := next((statement for statement in source_class.node.body if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == method_name), None)) is None:
            raise ValueError(f'{qualname!r} is not a method declared in {source_path!r}')
        if method.body[0].lineno == method.lineno: raise ValueError(f'{qualname!r} keeps its body on the def line')
        if (moved := cls(snapshot, source_class, method, (target := ResolvedClassTarget.from_rewrite_target(snapshot, destination)), receiver_parameter, destination_name)).new_name in target.bound_names:
            raise ValueError(f'{target.qualname!r} already binds {moved.new_name!r}')
        moved.require_sole_dispatch('moving it')
        (moved.source, moved.member)
        return moved
    @property
    def new_name(self) -> str: return self.destination_name or self.method.name
    @cached_property
    def locals(self) -> frozenset[str]: return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.method.body) | frozenset((argument.arg for argument in ast.walk(self.method.args) if isinstance(argument, ast.arg)))
    def bound_class(self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...]) -> ClassBinding | None: return self.source.bound_class(receiver, file_path, enclosing, scopes)
    def admits(self, binding: ReceiverBinding, where: str) -> None: self.source.admits(binding, where)
    @cached_property
    def source(self) -> SourceShape:
        decorators = tuple((ast.unparse(decorator) for decorator in self.method.decorator_list))
        if (shape := SourceShape.__registry__.get(decorators)) is None: raise ValueError(f'{self.name!r} is decorated {decorators!r}; only a plain, static or class method moves')
        return shape(self)
    @cached_property
    def member(self) -> DestinationMember:
        destination = self.destination.name
        if len((annotated := tuple((argument for argument in self.source.call_parameters if argument.annotation is not None and ast.unparse(argument.annotation) in {destination, repr(destination)})))) > 1:
            raise ValueError(f'{self.name!r} takes several {destination} parameters {tuple((argument.arg for argument in annotated))!r}; none is clearly its self')
        if annotated: return DestinationInstanceMethod(self, annotated[0])
        if self.destination_reads: return DestinationClassMethod(self)
        raise ValueError(f"{self.name!r} neither takes a {destination} nor builds one; it is not {destination}'s")
    @cached_property
    def destination_reads(self) -> tuple[ast.Name, ...]: return self.body_reads(self.destination.name)
    def body_reads(self, name: str) -> tuple[ast.Name, ...]: return tuple((node for statement in self.method.body for node in ast.walk(statement) if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)))
    def destination_source(self) -> str:
        source = self.snapshot.sources_by_file_path[self.source_class.file_path]
        geometry = SourceTextGeometry(source)
        definition = geometry.required_node_offsets(self.method)[0]
        body_start = geometry.line_offsets[self.method.body[0].lineno - 1]
        end = method_deletion_offsets(geometry, self.method)[1]
        signature = SignatureText(geometry, self.method)
        header = _edited(source, definition, body_start, (*self.member.signature_edits(signature), *signature.renamed(self.new_name)))
        body_renames = tuple(((*geometry.required_node_offsets(node), replacement, node) for node, replacement in self.member.body_renames()))
        body = _edited(source, body_start, end, tuple((edit[:3] for edit in body_renames)))
        shifts = self.continuation_shifts(body_renames)
        source_indent = ' ' * self.method.col_offset
        destination_indent = ' ' * self.destination.node.body[0].col_offset
        dropped = self.destination_self_imports
        kept: list[str] = []
        previous_dropped = False
        for number, line in enumerate(body.splitlines(keepends=True), start=self.method.body[0].lineno):
            if number in dropped or (previous_dropped and (not line.strip())):
                previous_dropped = number in dropped
                continue
            previous_dropped = False
            kept.append(_shifted(line, shifts.get(number, 0)))
        return f"\n{self.member.decorator(destination_indent)}{''.join([destination_indent + line.removeprefix(source_indent) if line.strip() else line for line in (*header.splitlines(keepends=True), *kept)]).rstrip()}\n"
    def continuation_shifts(self, renames: tuple[tuple[int, int, str, ast.AST], ...]) -> dict[int, int]:
        shifts: dict[int, int] = {}
        calls = tuple((node for node in ast.walk(self.method) if isinstance(node, ast.Call)))
        for start, end, replacement, node in renames:
            if (delta := (len(replacement) - (end - start))):
                for call in calls:
                    if (passed := (*call.args, *call.keywords)) and call.end_lineno and (call.end_lineno > call.lineno) and (min((each.lineno for each in passed)) == call.lineno) and any((each is node for each in ast.walk(call.func))):
                        for line in range(call.lineno + 1, call.end_lineno + 1): shifts[line] = shifts.get(line, 0) + delta
        return shifts
    @cached_property
    def destination_self_imports(self) -> frozenset[int]:
        lines: set[int] = set()
        for node in ast.walk(self.method):
            if isinstance(node, ast.ImportFrom) and set(ImportBoundNameProjection(node).names()) == {self.destination.name}:
                if node.lineno != (node.end_lineno or node.lineno): raise ValueError(f"{self.name!r}'s import of the destination spans lines")
                lines.add(node.lineno)
        return frozenset(lines)
    @cached_property
    def runtime_reads(self) -> frozenset[str]:
        annotated = frozenset((id(node) for annotation in tuple((annotation for annotation in (*(argument.annotation for argument in ast.walk(self.method.args) if isinstance(argument, ast.arg)), self.method.returns) if annotation is not None)) for node in ast.walk(annotation)))
        return frozenset((node.id for node in ast.walk(self.method) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and (id(node) not in annotated)))
    def free_names(self) -> frozenset[str]: return frozenset((name for name in frozenset((node.id for node in ast.walk(self.method) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))) - self.locals - {self.destination.name} | self.source.free_names() if not hasattr(builtins, name)))
    def destination_imports(self) -> tuple[ModuleImportMutation, ...]: return carried_imports(self.snapshot, self.source_class.file_path, self.destination.file_path, self.free_names(), self.runtime_reads, self.name)
def _calls(node: ast.AST) -> bool: return any((isinstance(each, (ast.Call, ast.Await)) for each in ast.walk(node)))
@dataclass(frozen=True)
class SourceShape(metaclass=AutoRegisterMeta):
    __registry_key__ = 'decorators'
    __skip_if_no_key__ = True
    __registry__: ClassVar[Mapping[tuple[str, ...], type[SourceShape]]]
    moved: MovedMethod
    decorators: ClassVar[tuple[str, ...] | None] = None
    leading_name: ClassVar[str | None] = None
    describes: ClassVar[str] = 'a plain method'
    def __post_init__(self) -> None:
        positional = self.moved.method.args.posonlyargs + self.moved.method.args.args
        if self.leading_name is not None and (not positional or positional[0].arg != self.leading_name): raise ValueError(f'{self.moved.name!r} takes no {self.leading_name} parameter')
        self._require_receiver_parameter()
    def _require_receiver_parameter(self) -> None:
        if self.moved.receiver_parameter is not None: raise ValueError(f'{self.moved.name!r} is {self.describes}; receiver_parameter is not taken')
    def require_dropped_receiver(self, call: MethodCall) -> None:
        if _calls(call.attribute.value): raise ValueError(f'{call.where}: the receiver calls, and the moved call no longer evaluates it')
    def require_moved_argument_order(self, call: MethodCall, parameter_name: str, value: ast.expr, preceding: Sequence[ast.AST]) -> None:
        if _calls(value) and any((_calls(each) for each in preceding)): raise ValueError(f'{call.where}: {parameter_name!r} and an earlier argument both call, and moving it ahead would reorder their effects')
    def destination_argument_replacement(self, geometry: SourceTextGeometry, call: MethodCall, argument: PassedArgument, passed: Sequence[ast.AST], index: int) -> SourceTextSpanReplacement:
        argument_start, argument_end = geometry.required_node_offsets(argument.node)
        if index + 1 < len(passed): return SourceTextSpanReplacement.from_offsets(start_offset=argument_start, end_offset=geometry.required_node_offsets(passed[index + 1])[0], replacement_source='')
        if index: return SourceTextSpanReplacement.from_offsets(start_offset=geometry.required_node_offsets(passed[index - 1])[1], end_offset=argument_end, replacement_source='')
        call_end = geometry.required_node_offsets(call.call)[1]
        return SourceTextSpanReplacement.from_offsets(start_offset=(attribute_end := geometry.required_node_offsets(call.attribute)[1]) + geometry.source[attribute_end:call_end].index('(') + 1, end_offset=call_end - 1, replacement_source='')
    def append_classmethod_receiver_replacement(self, replacements: list[SourceTextSpanReplacement], geometry: SourceTextGeometry, call: MethodCall, receiver: str) -> None: return
    @property
    def positional_parameters(self) -> tuple[ast.arg, ...]: return tuple((self.moved.method.args.posonlyargs + self.moved.method.args.args)[0 if self.leading_name is None else 1:])
    @property
    def call_parameters(self) -> tuple[ast.arg, ...]: return self.positional_parameters + tuple(self.moved.method.args.kwonlyargs)
    def leading_body_rename_target(self) -> str | None: return None
    def body_renames(self) -> tuple[tuple[ast.AST, str], ...]:
        target = self.leading_body_rename_target()
        return () if self.leading_name is None or target is None else tuple(((node, target) for node in self.moved.body_reads(self.leading_name)))
    def free_names(self) -> frozenset[str]: return frozenset()
    def bound_class(self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...]) -> ClassBinding | None: return AnsweredMethod.bound_class(self.moved, receiver, file_path, enclosing, scopes)
    def admits(self, binding: ReceiverBinding, where: str) -> None: pass
@dataclass(frozen=True)
class ImplicitClass(ClassBinding):
    describes: ClassVar[str] = 'through cls or self'
@dataclass(frozen=True)
class InstanceSource(SourceShape):
    decorators: ClassVar[tuple[str, ...] | None] = ()
    leading_name: ClassVar[str | None] = 'self'
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.moved.receiver_parameter in self.moved.locals: raise ValueError(f'{self.moved.name!r} already binds {self.moved.receiver_parameter!r}')
    def _require_receiver_parameter(self) -> None:
        if self.moved.receiver_parameter is None: raise ValueError(f'{self.moved.name!r} is {self.describes}; receiver_parameter is required')
    def require_dropped_receiver(self, call: MethodCall) -> None: return
    def require_moved_argument_order(self, call: MethodCall, parameter_name: str, value: ast.expr, preceding: Sequence[ast.AST]) -> None: super().require_moved_argument_order(call, parameter_name, value, (call.attribute.value, *preceding))
    def destination_argument_replacement(self, geometry: SourceTextGeometry, call: MethodCall, argument: PassedArgument, passed: Sequence[ast.AST], index: int) -> SourceTextSpanReplacement:
        receiver_start, receiver_end = geometry.required_node_offsets(call.attribute.value)
        argument_start, argument_end = geometry.required_node_offsets(argument.node)
        return SourceTextSpanReplacement.from_offsets(start_offset=argument_start, end_offset=argument_end, replacement_source=argument.spelled(str(self.moved.receiver_parameter), geometry.source[receiver_start:receiver_end]))
    def append_classmethod_receiver_replacement(self, replacements: list[SourceTextSpanReplacement], geometry: SourceTextGeometry, call: MethodCall, receiver: str) -> None:
        end = geometry.required_node_offsets(call.call)[1]
        if '\n' in (lead := (inner := geometry.source[(opening := ((attribute_end := geometry.required_node_offsets(call.attribute)[1]) + geometry.source[attribute_end:end].index('(') + 1)):end - 1])[:len(inner) - len(inner.lstrip())]):
            inserted, span_end = (f'{lead}{receiver},', opening)
        elif inner.strip(): inserted, span_end = (f'{receiver}, ', opening + len(lead))
        else: inserted, span_end = (receiver, opening + len(lead))
        replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=opening, end_offset=span_end, replacement_source=inserted))
    def leading_body_rename_target(self) -> str: return str(self.moved.receiver_parameter)
@dataclass(frozen=True)
class ClassBoundSource(SourceShape):
    def bound_class(self, receiver: ast.expr, file_path: str, enclosing: str | None, scopes: tuple[ast.AST, ...]) -> ClassBinding | None:
        return (None if enclosing not in self.moved.family else ImplicitClass(enclosing)) if isinstance(receiver, ast.Name) and receiver.id in {'cls', 'self'} else super().bound_class(receiver, file_path, enclosing, scopes)
@dataclass(frozen=True)
class StaticSource(ClassBoundSource):
    decorators: ClassVar[tuple[str, ...] | None] = ('staticmethod',)
    describes: ClassVar[str] = 'a staticmethod'
@dataclass(frozen=True)
class ClassSource(ClassBoundSource):
    decorators: ClassVar[tuple[str, ...] | None] = ('classmethod',)
    leading_name: ClassVar[str | None] = 'cls'
    describes: ClassVar[str] = 'a classmethod'
    def admits(self, binding: ReceiverBinding, where: str) -> None:
        if self.moved.body_reads('cls') and self.moved.descendants and (not binding.names(self.moved.symbol)):
            raise ValueError(f'{where} calls {self.moved.name!r} {binding.describes}, which may bind cls to a descendant of {self.moved.source_class.name}; move that caller first or call the class')
    def leading_body_rename_target(self) -> str: return self.moved.source_class.name
    def free_names(self) -> frozenset[str]: return frozenset({self.moved.source_class.name}) if self.moved.body_reads('cls') else frozenset()
def _positional_argument_spelled(parameter: str, receiver: str) -> str: return receiver
@dataclass(frozen=True)
class PassedArgument:
    node: ast.AST
    value: ast.expr
    _fn_spelled: Callable[[str, str], str] = _positional_argument_spelled
    def spelled(self, parameter: str, receiver: str) -> str: return self._fn_spelled(parameter, receiver)
KeywordArgument = partial(PassedArgument, _fn_spelled=lambda parameter, receiver: f'{parameter}={receiver}')
@dataclass(frozen=True)
class DestinationMember:
    moved: MovedMethod
    def signature_edits(self, signature: SignatureText) -> tuple[_Edit, ...]: raise NotImplementedError
    def body_renames(self) -> tuple[tuple[ast.AST, str], ...]: return self.moved.source.body_renames()
    def decorator(self, indent: str) -> str: return ''
    def replacement(self, geometry: SourceTextGeometry, call: MethodCall) -> tuple[SourceTextSpanReplacement, ...]:
        self.moved.source.require_dropped_receiver(call)
        return self._call_replacements(geometry, call, renamed_attribute=self.renamed_attribute(geometry, call))
    def _call_replacements(self, geometry: SourceTextGeometry, call: MethodCall, *, renamed_attribute: SourceTextSpanReplacement) -> tuple[SourceTextSpanReplacement, ...]: raise NotImplementedError
    def renamed_attribute(self, geometry: SourceTextGeometry, call: MethodCall) -> SourceTextSpanReplacement: return SourceTextSpanReplacement.from_offsets(start_offset=(end := geometry.required_node_offsets(call.attribute)[1]) - len(call.attribute.attr), end_offset=end, replacement_source=self.moved.new_name)
    def add_caller_destination_import(self, snapshot, call, imports, moved, graph): pass
@dataclass(frozen=True)
class DestinationInstanceMethod(DestinationMember):
    parameter: ast.arg
    def __post_init__(self) -> None:
        if self.parameter in (method := self.moved.method).args.kwonlyargs: has_default = dict(zip(method.args.kwonlyargs, method.args.kw_defaults))[self.parameter] is not None
        else:
            positional = method.args.posonlyargs + method.args.args
            has_default = positional.index(self.parameter) >= len(positional) - len(method.args.defaults)
        if has_default: raise ValueError(f"{self.moved.name!r}'s {self.parameter.arg!r} has a default; calls may omit it")
    def signature_edits(self, signature: SignatureText) -> tuple[_Edit, ...]:
        if (receiver := self.moved.receiver_parameter) is not None: return (signature.replaced(self.parameter, receiver),)
        leading = signature.leading(self.moved.source.leading_name)
        return (signature.removed(self.parameter), signature.replaced(leading, 'self') if leading is not None else signature.prepended('self', without=self.parameter))
    def body_renames(self) -> tuple[tuple[ast.AST, str], ...]: return super().body_renames() + tuple(((node, 'self') for node in self.moved.body_reads(self.parameter.arg)))
    def argument(self, call: MethodCall) -> PassedArgument:
        if any((isinstance(each, ast.Starred) for each in call.call.args)) or CallKeywords.of(call.call.keywords).splats: raise ValueError(f'{call.where} unpacks arguments into {self.moved.name!r}')
        if (keyword := next((each for each in call.call.keywords if each.arg == self.parameter.arg), None)) is not None: return KeywordArgument(keyword, keyword.value)
        if self.parameter in (positional := self.moved.source.positional_parameters) and positional.index(self.parameter) < len(call.call.args):
            return PassedArgument((passed := call.call.args[positional.index(self.parameter)]), passed)
        raise ValueError(f'{call.where} passes no {self.parameter.arg!r} to {self.moved.name!r}')
    @cached_property
    def _destination_typing(self) -> tuple[DeclaredReceiverTyping, frozenset[str]]:
        snapshot = self.moved.snapshot
        index = snapshot.compact_class_index
        dest_symbol = self.moved.destination.required_symbol(snapshot)
        return (DeclaredReceiverTyping.from_projections(snapshot.compact_class_projections, index), frozenset((dest_symbol, *index.descendant_symbols(dest_symbol))))
    def _call_replacements(self, geometry: SourceTextGeometry, call: MethodCall, *, renamed_attribute: SourceTextSpanReplacement) -> tuple[SourceTextSpanReplacement, ...]:
        receiver = call.attribute.value
        argument = self.argument(call)
        value = argument.value
        typing, dest_family = self._destination_typing
        if (outside := ProbeOwnerResolver.of(self.moved.snapshot.parsed_module_for_source_path(call.file_path)).owner(value).outside_family_symbols(typing, dest_family)):
            raise ValueError(f"{call.where} passes `{ast.unparse(value)}` of type `{outside[0]}`, outside destination `{self.moved.destination.qualname}`'s hierarchy")
        passed: list[ast.AST] = sorted((*call.call.args, *call.call.keywords), key=lambda each: geometry.required_node_offsets(each)[0])
        index = passed.index(argument.node)
        self.moved.source.require_moved_argument_order(call, self.parameter.arg, value, passed[:index])
        value_text = geometry.source[slice(*geometry.required_node_offsets(value))]
        receiver_start, receiver_end = geometry.required_node_offsets(receiver)
        return (SourceTextSpanReplacement.from_offsets(start_offset=receiver_start, end_offset=receiver_end, replacement_source=value_text if isinstance(value, ATOM_EXPRESSION_NODES) else f'({value_text})'), renamed_attribute, self.moved.source.destination_argument_replacement(geometry, call, argument, passed, index))
@dataclass(frozen=True)
class DestinationClassMethod(DestinationMember):
    def __post_init__(self) -> None:
        if 'cls' in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.moved.method.body): raise ValueError(f"{self.moved.name!r} already binds 'cls'")
    def signature_edits(self, signature: SignatureText) -> tuple[_Edit, ...]:
        receiver = self.moved.receiver_parameter
        leading = signature.leading(self.moved.source.leading_name)
        return (signature.replaced(leading, f'cls, {receiver}'),) if receiver is not None and leading is not None else () if leading is not None else (signature.prepended('cls'),)
    def body_renames(self) -> tuple[tuple[ast.AST, str], ...]: return super().body_renames() + tuple(((node, 'cls') for node in self.moved.destination_reads))
    def decorator(self, indent: str) -> str: return f'{indent}@classmethod\n'
    def _call_replacements(self, geometry: SourceTextGeometry, call: MethodCall, *, renamed_attribute: SourceTextSpanReplacement) -> tuple[SourceTextSpanReplacement, ...]:
        receiver_start, receiver_end = geometry.required_node_offsets(call.attribute.value)
        replacements = [SourceTextSpanReplacement.from_offsets(start_offset=receiver_start, end_offset=receiver_end, replacement_source=self.moved.destination.name), renamed_attribute]
        self.moved.source.append_classmethod_receiver_replacement(replacements, geometry, call, geometry.source[receiver_start:receiver_end])
        return tuple(replacements)
    def add_caller_destination_import(self, snapshot, call, imports, moved, graph):
        if call.file_path != moved.destination.file_path and moved.destination.name not in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(snapshot.module_nodes_by_file_path[call.file_path].body):
            imports.append(ModuleImportMutation.from_source(file_path=call.file_path, import_source=graph.required_import_source(importing_file_path=call.file_path, imported_file_path=moved.destination.file_path, imported_name=moved.destination.name), rationale=f'{call.where} calls {moved.name!r} on its new class.'))
type _Edit = tuple[int, int, str]
def _edited(source: str, start: int, end: int, edits: tuple[_Edit, ...]) -> str:
    text = source[start:end]
    for edit_start, edit_end, replacement in sorted(edits, reverse=True): text = text[:edit_start - start] + replacement + text[edit_end - start:]
    return text
def _shifted(line: str, shift: int) -> str: return (' ' * shift + line if line.strip() else line) if shift >= 0 else line[min(-shift, len(line) - len(line.lstrip(' '))):]
@dataclass(frozen=True)
class SignatureText:
    geometry: SourceTextGeometry
    method: ast.FunctionDef | ast.AsyncFunctionDef
    source = AliasProperty[str]('geometry.source')
    @cached_property
    def name_span(self) -> tuple[int, int]: return ((start := self.source.index(self.method.name, self.geometry.required_node_offsets(self.method)[0])), start + len(self.method.name))
    @cached_property
    def opening(self) -> int: return self.source.index('(', self.name_span[1]) + 1
    @cached_property
    def parameters(self) -> tuple[ast.arg, ...]:
        arguments = self.method.args
        return tuple((argument for argument in (*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg) if argument is not None))
    def leading(self, name: str | None) -> ast.arg | None: return None if name is None else self.parameters[0]
    def renamed(self, name: str) -> tuple[_Edit, ...]: return () if name == self.method.name else ((*self.name_span, name),)
    def replaced(self, parameter: ast.arg, text: str) -> _Edit: return (*self.geometry.required_node_offsets(parameter), text)
    def removed(self, parameter: ast.arg) -> _Edit:
        start, end = self.geometry.required_node_offsets(parameter)
        line_start = self.source.rfind('\n', 0, start) + 1
        rest = re.match('[ \\t]*,?[ \\t]*\\n', self.source[end:])
        if not self.source[line_start:start].strip() and rest is not None: return (line_start, end + rest.end(), '')
        if (following := re.match('\\s*,\\s*', self.source[end:])) is not None and self.source[end + following.end()] != ')': return (start, end + following.end(), '')
        return (comma if (comma := self.source.rfind(',', self.opening, start)) >= 0 else start, end, '')
    def prepended(self, text: str, without: ast.arg | None=None) -> _Edit:
        if not (remaining := tuple((parameter for parameter in self.parameters if parameter is not without))): return (self.opening, self.opening, text)
        first = remaining[0]
        first_start = self.geometry.required_node_offsets(first)[0]
        return (first_start, first_start, f"{text},\n{' ' * first.col_offset}") if '\n' in self.source[self.opening:first_start] else (first_start, first_start, f'{text}, ')
    def appended_keyword(self, text: str) -> _Edit:
        arguments = self.method.args
        entries = (text,) if vararg_parameters(arguments) or arguments.kwonlyargs else ('*', text)
        inline = ', '.join(entries)
        for kwarg in kwarg_parameters(arguments):
            stars = self.source.rindex('**', self.opening, self.geometry.required_node_offsets(kwarg)[0])
            line_start = self.source.rfind('\n', self.opening, stars) + 1
            indent = self.source[line_start:stars]
            return (stars, stars, ''.join((f'{entry},\n{indent}' for entry in entries))) if line_start and (not indent.strip()) else (stars, stars, f'{inline}, ')
        if not (ends := [self.geometry.required_node_offsets(node)[1] for node in (*self.parameters, *arguments.defaults, *arguments.kw_defaults) if node is not None]): return (self.opening, self.opening, inline)
        end = max(ends)
        last_start = max((self.geometry.required_node_offsets(node)[0] for node in self.parameters))
        line_start = self.source.rfind('\n', 0, last_start) + 1
        indent = self.source[line_start:last_start]
        stands_alone = line_start > self.opening and (not indent.strip()) and (re.match('[ \\t]*,?[ \\t]*(#[^\\n]*)?\\n', self.source[end:]) is not None)
        comma = re.match('[ \\t]*,', self.source[end:])
        after = end if comma is None else end + comma.end()
        if stands_alone:
            lines = ''.join((f'\n{indent}{entry},' for entry in entries))
            return (after, after, lines if comma is not None else f',{lines[:-1]}')
        return (after, after, f' {inline}' if comma is not None else f', {inline}')
def carried_imports(snapshot: CodemodSourceSnapshot, source_path: str, destination_path: str, names: frozenset[str], runtime_reads: frozenset[str], reader: str) -> tuple[ModuleImportMutation, ...]:
    source_module = snapshot.module_nodes_by_file_path[source_path]
    destination_names = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(snapshot.module_nodes_by_file_path[destination_path].body)
    graph = snapshot.module_import_graph
    postponed = not ModuleAnnotationEvaluationMode.from_module(snapshot.module_nodes_by_file_path[destination_path]).annotations_execute_at_declaration
    imports: list[ModuleImportMutation] = []
    for name in sorted(names):
        needed = ModuleImportScope.TYPE_CHECKING if postponed and name not in runtime_reads else ModuleImportScope.RUNTIME
        source = _binding(snapshot, source_path, name)
        if name in destination_names:
            if (destination := _binding(snapshot, destination_path, name)).declaration != source.declaration: raise ValueError(f'{reader!r} reads {name!r}, which {destination_path} binds to something else')
            if destination.scope.canonical_rank > needed.canonical_rank: raise ValueError(f'{reader!r} reads {name!r} when it runs, which {destination_path} binds only under TYPE_CHECKING')
            continue
        if source.scope.canonical_rank > needed.canonical_rank: raise ValueError(f'{reader!r} reads {name!r} when it runs, which {source_path} binds only under TYPE_CHECKING; moving it would promote that import')
        statement = next((statement for statement in source.scope.import_statements(source_module) if isinstance(statement, ast.ImportFrom) and name in ImportBoundNameProjection(statement).names()), None)
        if source.declaration is not None and source.declaration[1] == '':
            module_name = source.declaration[0]
            import_source = f'import {module_name}\n' if module_name.split('.')[0] == name else f'import {module_name} as {name}\n'
        elif statement is not None and (not statement.level):
            alias = next((alias for alias in statement.names if ImportBoundNameProjection(statement).alias_bound_name(alias) == name))
            import_source = f"from {statement.module} import {next((f'{alias.name} as {import_alias}' for import_alias in alias_names(alias)), alias.name)}\n"
        else:
            import_source = graph.required_import_source(importing_file_path=destination_path, imported_file_path=source_path if statement is None else _imported_file(snapshot, source_path, statement), imported_name=name)
        imports.append(ModuleImportMutation.from_source(file_path=destination_path, import_source=import_source, scope=source.scope, rationale=f'{reader!r} reads {name!r} in its new class.'))
    return tuple(imports)
def _imported_file(snapshot: CodemodSourceSnapshot, file_path: str, statement: ast.ImportFrom) -> str:
    graph = snapshot.module_import_graph
    source_file = graph.source_file_for_path(file_path)
    module = None if source_file is None else source_file.module_path_identity.resolve_import_from_module(imported_module=statement.module, level=statement.level)
    if (provider := (None if module is None else graph.unique_source_file_for_module_name(module))) is None: raise ValueError(f'{file_path}:{statement.lineno} imports from a module outside the scan')
    return provider.file_path
class ModuleBinding(NamedTuple):
    declaration: tuple[str, str] | None
    scope: ModuleImportScope
def _binding(snapshot: CodemodSourceSnapshot, file_path: str, name: str) -> ModuleBinding:
    if (source_file := snapshot.module_import_graph.source_file_for_path(file_path)) is None: raise ValueError(f'{file_path} is outside the scan')
    identity = source_file.module_path_identity
    module = snapshot.module_nodes_by_file_path[file_path]
    def imported(statement: ast.ImportFrom) -> tuple[str, str] | None: return next(((str(identity.resolve_import_from_module(imported_module=statement.module, level=statement.level)), alias.name) for alias in statement.names if ImportBoundNameProjection(statement).alias_bound_name(alias) == name), None)
    def module_imported(statement: ast.Import) -> tuple[str, str] | None: return next(((alias.name, '') for alias in statement.names if ImportBoundNameProjection(statement).alias_bound_name(alias) == name), None)
    for statement in module.body:
        if isinstance(statement, ast.ImportFrom) and (declaration := imported(statement)) or (isinstance(statement, ast.Import) and (declaration := module_imported(statement))):
            return ModuleBinding(declaration, ModuleImportScope.RUNTIME)
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == name:
            return ModuleBinding((str(snapshot.module_import_graph.module_name_for_file_path(file_path)), name), ModuleImportScope.RUNTIME)
    for statement in ModuleImportScope.TYPE_CHECKING.import_statements(module):
        if isinstance(statement, ast.ImportFrom) and (declaration := imported(statement)): return ModuleBinding(declaration, ModuleImportScope.TYPE_CHECKING)
    return ModuleBinding(None, ModuleImportScope.RUNTIME)
@dataclass(frozen=True, kw_only=True)
class MoveMethodToClassOperation(RepositorySourceReprovedOperation):
    destination: SourceRewriteTarget
    receiver_parameter: str | None = None
    destination_name: str | None = None
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        if self.target.qualname is None: raise ValueError('move_method_to_class requires a Class.method target_qualname')
        moved = MovedMethod.require(snapshot, source_path, self.target.qualname, self.destination, self.receiver_parameter, self.destination_name)
        rewritten = moved.answering_calls()
        replacements: dict[str, list[SourceTextSpanReplacement]] = {}
        imports: list[ModuleImportMutation] = list(moved.destination_imports())
        graph = snapshot.module_import_graph
        for call in rewritten:
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[call.file_path])
            replacements.setdefault(call.file_path, []).extend(moved.member.replacement(geometry, call))
            moved.member.add_caller_destination_import(snapshot, call, imports, moved, graph)
        start, end = method_deletion_offsets(SourceTextGeometry(snapshot.sources_by_file_path[source_path]), moved.method)
        replacements.setdefault(source_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=''))
        offset = sum((len(line) for line in SourceTextGeometry(snapshot.sources_by_file_path[moved.destination.file_path]).source.splitlines(keepends=True)[:moved.destination.node.end_lineno or moved.destination.node.lineno]))
        replacements.setdefault(moved.destination.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=offset, end_offset=offset, replacement_source=moved.destination_source()))
        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in replacements.items():
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            edits.extend(geometry.physical_edits(file_path=file_path, replacements=sorted(file_replacements, key=lambda each: each.start_offset), rationale=self.rationale or f'Move {moved.name!r} onto {moved.destination.qualname!r}.'))
        edits.extend(imports)
        edits.extend(imports_only_read_by(snapshot.module_nodes_by_file_path[source_path], source_path, moved.method))
        return tuple(edits)
_BUILTIN_NAMES: frozenset[str] = frozenset(builtins.__dict__)
type ResolvedCall = tuple[str, ast.Call]
'A call a proof resolves to the extended function, with the file it is in.'
@dataclass(frozen=True)
class ExtendedMethod(FamilySuperReads):
    covered: bool = False
    unseen: list[str] = field(default_factory=list)
    def reached_by_string(self, where: str) -> None: self.unseen.append(f'{where} reaches {self.name!r} by a string')
    def answers(self, symbols: tuple[str, ...], where: str, *, non_nominal: bool=False, member_name: str | None=None) -> bool:
        try: return super().answers(symbols, where, non_nominal=non_nominal, member_name=member_name)
        except NeedsInput as missing:
            if not self.covered: raise
            self.unseen.append(str(missing))
            return False
    def calls(self) -> tuple[ResolvedCall, ...]:
        reached = self.reaching(self.references())
        self.unseen.extend((f'a lookup by a name that is not a constant may reach {self.name!r}: {lookup}' for lookup in self.lookups_reaching_family()))
        found: list[ResolvedCall] = []
        for receiver, binding in reached:
            if (site := receiver.site) is None: continue
            try: answered = site.answer(self, binding)
            except ValueError as uncalled:
                self.unseen.append(str(uncalled))
                continue
            found.append((answered.file_path, answered.call))
        return tuple(found)
@dataclass(frozen=True)
class ExtendedFunction:
    snapshot: CodemodSourceSnapshot
    symbol: str
    name: str
    unseen: list[str] = field(default_factory=list)
    def calls(self) -> tuple[ResolvedCall, ...]:
        found: list[ResolvedCall] = []
        for parsed in self.snapshot.parsed_modules:
            if self.name not in parsed.source: continue
            index = parsed.fact(ModuleNodeIndex)
            authority = ModuleNominalBindingAuthority(parsed)
            self.unseen.extend((f'{parsed.file_path}:{call.lineno} reaches {self.name!r} by a string' for call in index.calls if dynamic_access(call, self.name)))
            for node in (*index.names(self.name), *index.attributes_by_attr.get(self.name, ())):
                if authority.qualified_name_at(node, line=node.lineno) == self.symbol:
                    if isinstance((parent := index.parents.get(node)), ast.Call) and parent.func is node: found.append((parsed.file_path, parent))
                    else: self.unseen.append(f'{parsed.file_path}:{node.lineno} uses `{self.name}` other than by calling it')
        return tuple(found)
def caller_scope_index(parsed: ParsedModule) -> ModuleNodeIndex: return parsed.fact(ModuleNodeIndex)
def caller_scope_enclosing_function(parsed: ParsedModule, call: ast.Call) -> ast.AST | None:
    scope = caller_scope_index(parsed).scope_of(call)
    while scope is not None and next(ast_within((scope,), FunctionDefinition), None) is None:
        scope = caller_scope_index(parsed).scope_of(scope)
    return scope
def caller_scope_binds(parsed: ParsedModule, call: ast.Call, name: str) -> bool:
    index = caller_scope_index(parsed)
    scope = index.scope_of(call)
    innermost = True
    while scope is not None:
        if name in (declarations := index.scope_declarations[scope]).global_names: break
        if (innermost or next(ast_within((scope,), ast.ClassDef), None) is None) and name in declarations.local_names | declarations.nonlocal_names: return True
        innermost = False
        scope = index.scope_of(scope)
    return name in FunctionBindingProjection.from_nodes((module := parsed.module).body, node=module).local_names or name in _BUILTIN_NAMES
def _expression(source: str, flag: str) -> tuple[str, frozenset[str]]:
    stripped = source.strip()
    try:
        tree = ast.parse(stripped, mode='exec')
        ast.parse(stripped, mode='eval')
    except SyntaxError as error: raise NeedsInput(f'{flag} {source!r} is not a Python expression: {error}', NeededInput.SOURCE_CHANGE) from error
    return (stripped, frozenset((surface.reference.id for surface in ModuleLexicalDependencyProjection.from_module(tree).name_bindings if surface.resolution is LexicalNameResolution.EXTERNAL)))
@dataclass(frozen=True, kw_only=True)
class AddParameterOperation(AnnotatedRenamePayloadMixin, RepositorySourceReprovedOperation):
    parameter_name: str
    caller_source: str
    default_source: str | None = None
    def declared_entry(self) -> str:
        name = self.parameter_name
        annotation = self.validated_annotation()
        default = None if self.default_source is None else _expression(self.default_source, '--default')[0]
        return (name if default is None else f'{name}={default}') if annotation is None else f'{name}: {annotation}' if default is None else f'{name}: {annotation} = {default}'
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if(not (name := self.parameter_name).isidentifier() or keyword_module.iskeyword(name), f'adding a parameter needs a Python identifier, not {name!r}', NeededInput.SOURCE_CHANGE)
        entry = self.declared_entry()
        passed, passed_names = _expression(self.caller_source, '--at-callers')
        _target_id, target, target_node = self.target_node_from_context(snapshot)
        if (fn_node := as_function_node(target_node)) is None: raise NeedsInput(f'{self.operation_key()} requires a function or method target, got {type(target_node).__name__}', NeededInput.SOURCE_CHANGE)
        change = f'adding parameter {name!r} to `{target.qualname}`'
        declarations: list[tuple[str, FunctionNode]] = [(target.file_path, fn_node)]
        reach: ExtendedMethod | ExtendedFunction
        if '.' in target.qualname:
            source_class, method_name = declaring_class(snapshot, target.file_path, target.qualname)
            if (method := ExtendedMethod(snapshot, source_class, fn_node, covered=self.default_source is not None)).overridden:
                raise NeedsInput(f'{change} needs to start where dispatch starts: it overrides {method.overridden!r}, whose callers would not pass it', NeededInput.SOURCE_CHANGE)
            declarations.extend(overriding_declarations(method, method_name))
            reach = method
        else: reach = ExtendedFunction(snapshot, f'{snapshot.parsed_module_for_source_path(target.file_path).module_name}.{fn_node.name}', fn_node.name)
        for decl_path, decl_fn in declarations: require_free_parameter_name(decl_fn, decl_path, name, change)
        try: calls = reach.calls()
        except ValueError as error: raise NeedsInput(f'{change} needs {error}', NeededInput.SOURCE_CHANGE) from error
        geometries: dict[str, SourceTextGeometry] = {}
        replacements: dict[str, list[SourceTextSpanReplacement]] = {}
        for decl_path, decl_fn in declarations:
            start, end, text = SignatureText(geometry_for(snapshot, geometries, decl_path), decl_fn).appended_keyword(entry)
            replacements.setdefault(decl_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text))
        extended = frozenset((decl_fn for _decl_path, decl_fn in declarations))
        takes_kwargs = any((kwarg_parameters(decl_fn.args) for _decl_path, decl_fn in declarations))
        refusals: list[str] = []
        for file_path, call in calls:
            where = f'{file_path}:{call.lineno}'
            if name in (keywords := CallKeywords.of(call.keywords)).names:
                refusals.append(f'{where} already passes {name!r}')
                continue
            if keywords.splats and takes_kwargs:
                refusals.append(f'{where} passes `**`, which may already hold {name!r}')
                continue
            if caller_scope_enclosing_function((_caller_parsed := snapshot.parsed_module_for_source_path(file_path)), call) in extended: source = name
            else:
                if (unbound := sorted((read for read in passed_names if not caller_scope_binds(_caller_parsed, call, read)))):
                    refusals.append(f"{where} does not bind {', '.join(map(repr, unbound))} for `{passed}`")
                    continue
                source = passed
            replacements.setdefault(file_path, []).append(insert_keyword_argument(geometry_for(snapshot, geometries, file_path), call, name, source))
        if reach.unseen and self.default_source is None: refusals.append(f"--default for the uses no proof resolves to it: {'; '.join(reach.unseen)}")
        if refusals: raise NeedsInput(f"{change} needs {'; '.join(refusals)}", NeededInput.SOURCE_CHANGE)
        rationale = self.rationale or f'Add keyword-only parameter {name!r} to `{target.qualname}` and its callers.'
        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in sorted(replacements.items()):
            ordered = sorted(file_replacements, key=lambda item: (item.start_offset, item.end_offset))
            edits.extend(geometry_for(snapshot, geometries, file_path).physical_edits(file_path=file_path, replacements=ordered, rationale=rationale))
        edits.extend(self.import_mutations((path for path, _fn in declarations), rationale=rationale))
        return tuple(edits)
