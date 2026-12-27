from __future__ import annotations
from nominal_refactor_advisor.ast_tools import rewrite_ast, rewrite_ast
from nominal_refactor_advisor.ast_projection import visit_children, CallKeywords, ExpressionReference, SpelledReference, ast_line_span
import ast
from nominal_refactor_advisor.foreign_family import StatementBlock, ast_within
import builtins
import copy
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.refactors.parameter_rename import as_function_node
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod, AnsweredProperty, AnsweredUse
from nominal_refactor_advisor.refactors.declaration_operations import DeclarationMutationOperationABC
from nominal_refactor_advisor.codemod_call_source import DeclaredCallArgumentsRewrite, DeclaredCallExpressionRewrite, DeclaredCallRewriteABC, DeclaredCallTargetRewrite
from nominal_refactor_advisor.codemod_declaration_source import AuthoredExpressionReadProjection, FunctionReadProjectionABC, ParameterAccessReadProjection, FunctionAliasSourceAuthority, FunctionBindingProjectionSourceAuthority, FunctionBodyPrefixSourceAuthority, FunctionBodySourceAuthority, FunctionDecoratorsSourceAuthority, FunctionSignatureSourceAuthority
from nominal_refactor_advisor.codemod_foreign_adapter_source import AdapterBindChainAuthority
from nominal_refactor_advisor.codemod_foreign_family_source import ForeignFamilyFilterAuthority, ImportedClassReference
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation, SourceReprovedOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.refactors.parameter_object import _collect_symbol_references, _has_imported_target_name
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, PhysicalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_static_projection_source import StaticProjection, StaticProjectionAuthority
from nominal_refactor_advisor.declaration_dependencies import FunctionBindingABC, FunctionLocalBinding, FunctionParameterBinding
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.product_flow import BareCallTargetReference
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.semantic_match import as_ast, is_ast, iter_ast_nodes
from nominal_refactor_advisor.codemod_payload import EmptyDefaultStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation, SelectionCountPayloadValueCodec
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind


@dataclass(frozen=True, kw_only=True)
class AliasFunctionOperation(RepositorySourceReprovedOperation):
    implementation: SourceRewriteTarget
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        implementation_id = self.implementation.required_target_id(snapshot.source_index)
        implementation = snapshot.source_index.target_by_id[implementation_id]
        implementation_node = snapshot.ast_target_nodes_by_id[implementation_id]
        authority = FunctionAliasSourceAuthority(node=node, source=snapshot.sources_by_file_path[target.file_path])
        if not isinstance(implementation_node, ast.FunctionDef | ast.AsyncFunctionDef): raise ValueError('Alias implementation must be a function declaration')
        if (target.file_path, target.qualname.rpartition('.')[0]) != (implementation.file_path, implementation.qualname.rpartition('.')[0]): raise ValueError('Function alias declarations must share a lexical scope')
        if (context := (repository := snapshot.product_flow_repository).flow_contexts_by_owner_symbol.get(snapshot.source_index.symbol_for_target(target).rpartition('.')[0])) is None:
            raise ValueError('Function alias has no unique enclosing flow authority')
        if len((target_mutations := tuple((mutation for mutation in context.flow.mutations_by_root_name.get(node.name, ()) if mutation.line == node.lineno and mutation.kind.is_definition_binding)))) != 1:
            raise ValueError('Function alias target has no unique definition binding')
        if not repository.resolve_function_target(context, BareCallTargetReference(implementation_node.name), target_mutations[0].position).declares_symbol(snapshot.source_index.symbol_for_target(implementation)):
            raise ValueError('Alias implementation is not the selected preceding definition')
        return authority.geometry.physical_edits(file_path=target.file_path, replacements=(authority.replacement(implementation_node.name),), rationale=self.rationale or f'Alias {target.qualname!r} to {implementation.qualname!r}.')
@dataclass(frozen=True, kw_only=True)
class ReplaceFunctionDecoratorsOperation(DeclarationMutationOperationABC):
    decorators_source: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default='')
    replacement_source = AliasProperty[str]('decorators_source')
    source_authority = FunctionDecoratorsSourceAuthority
@dataclass(frozen=True, kw_only=True)
class ReplaceFunctionSignatureOperation(DeclarationMutationOperationABC):
    signature_suffix: str
    source_authority = FunctionSignatureSourceAuthority
    replacement_source = AliasProperty[str]('signature_suffix')
@dataclass(frozen=True, kw_only=True)
class ReplaceFunctionBodyOperation(DeclarationMutationOperationABC):
    body_source: str
    replacement_source = AliasProperty[str]('body_source')
    source_authority = FunctionBodySourceAuthority
@dataclass(frozen=True, kw_only=True)
class PrependFunctionBodyOperation(DeclarationMutationOperationABC):
    body_source: str
    replacement_source = AliasProperty[str]('body_source')
    source_authority = FunctionBodyPrefixSourceAuthority

@dataclass(frozen=True, kw_only=True)
class DeclaredCallMutationOperationABC(RepositorySourceReprovedOperation):
    callee: SourceRewriteTarget = codemod_payload_field(SinglePayloadRecordValueCodecABC(
        kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC,
        record_type=SourceRewriteTarget,
    ))
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)
    source_authority: ClassVar[type[DeclaredCallRewriteABC]]
    @property
    @abstractmethod
    def replacement_source(self) -> str: raise NotImplementedError
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        _identifier, caller = self.target_digest(snapshot)
        callee_id = self.callee.required_target_id(snapshot.source_index)
        return (authority := type(self).source_authority(snapshot, caller, snapshot.source_index.target_by_id[callee_id], self.replacement_source, self.selection_count)).geometry.physical_edits(file_path=caller.file_path, replacements=authority.replacements(), rationale=self.rationale or f'{self.operation_key()} in {caller.qualname!r}.')
@dataclass(frozen=True, kw_only=True)
class ReplaceDeclaredCallArgumentsOperation(DeclaredCallMutationOperationABC):
    arguments_source: str = ''
    source_authority = DeclaredCallArgumentsRewrite
    replacement_source = AliasProperty[str]('arguments_source')
@dataclass(frozen=True, kw_only=True)
class ReplaceDeclaredCallOperation(DeclaredCallMutationOperationABC):
    expression_source: str
    replacement_source = AliasProperty[str]('expression_source')
    source_authority = DeclaredCallExpressionRewrite
@dataclass(frozen=True, kw_only=True)
class ReplaceDeclaredCallTargetOperation(DeclaredCallMutationOperationABC):
    expression_source: str
    replacement_source = AliasProperty[str]('expression_source')
    source_authority = DeclaredCallTargetRewrite

@dataclass(frozen=True, kw_only=True)
class FunctionBindingProjectionOperationABC(SourceReprovedOperation):
    projection_source: str
    binding_type: ClassVar[type[FunctionBindingABC]]
    read_projection_type: ClassVar[type[FunctionReadProjectionABC]] = ParameterAccessReadProjection
    attribute_path: tuple[str, ...] = ()
    @property
    @abstractmethod
    def binding_name(self) -> str: raise NotImplementedError
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        _identifier, target, node = self.target_node_from_context(snapshot)
        return (authority := FunctionBindingProjectionSourceAuthority(node=node, source=snapshot.sources_by_file_path[target.file_path])).geometry.physical_edits(file_path=target.file_path, replacements=authority.replacements_for_projections((self.read_projection(node),)), rationale=self.rationale or f'Project binding {self.binding_name!r} in {target.qualname!r}.')
    def read_projection(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> FunctionReadProjectionABC: return type(self).read_projection_type(type(self).binding_type(node, self.binding_name), ast.parse(self.projection_source, mode='eval').body, self.attribute_path)
@dataclass(frozen=True, kw_only=True)
class ProjectFunctionParameterOperation(FunctionBindingProjectionOperationABC):
    parameter_name: str
    binding_type = FunctionParameterBinding
    binding_name = AliasProperty[str]('parameter_name')
@dataclass(frozen=True, kw_only=True)
class ProjectFunctionLocalOperation(FunctionBindingProjectionOperationABC):
    local_name: str
    binding_type = FunctionLocalBinding
    binding_name = AliasProperty[str]('local_name')
@dataclass(frozen=True, kw_only=True)
class ProjectFunctionLocalExpressionOperation(ProjectFunctionLocalOperation):
    read_projection_type = AuthoredExpressionReadProjection

@dataclass(frozen=True, kw_only=True)
class RouteForeignFamilyFilterOperation(SourceReprovedOperation):
    family: str
    accept_widening: bool = False
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        parsed_module = snapshot.parsed_module_for_source_path(target.file_path)
        reference = ImportedClassReference(self.family)
        reference.require_declared_in_modules(snapshot.module_import_graph.known_module_names)
        authority = ForeignFamilyFilterAuthority(parsed_module=parsed_module, geometry=SourceTextGeometry(snapshot.sources_by_file_path[target.file_path]), line_length=DeclaredRoot.line_length_for(Path(target.file_path)), declaration=node, reference=reference, accept_widening=self.accept_widening)
        return (*authority.geometry.physical_edits(file_path=target.file_path, replacements=authority.replacements(), rationale=self.rationale or f'Route foreign-class filters in {target.qualname!r} through {reference.class_name}.'), *self.required_import_mutations(target.file_path, import_source=reference.import_source, default_rationale=f'Import {reference.class_name}.'))

@dataclass(frozen=True, kw_only=True)
class FoldAdapterBindChainOperation(SourceReprovedOperation):
    family: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        parsed_module = snapshot.parsed_module_for_source_path(target.file_path)
        reference = ImportedClassReference(self.family)
        reference.require_declared_in_modules(snapshot.module_import_graph.known_module_names)
        authority = AdapterBindChainAuthority(parsed_module=parsed_module, geometry=SourceTextGeometry(snapshot.sources_by_file_path[target.file_path]), line_length=DeclaredRoot.line_length_for(Path(target.file_path)), declaration=node, reference=reference)
        return (*authority.geometry.physical_edits(file_path=target.file_path, replacements=authority.replacements(), rationale=self.rationale or f'Fold bind chains in {target.qualname!r} into {reference.class_name} property reads.'), *self.required_import_mutations(target.file_path, import_source=reference.import_source, default_rationale=f'Import {reference.class_name}.'))

@dataclass(frozen=True, kw_only=True)
class ProjectStaticCallsToAdapterOperation(SourceReprovedOperation):
    projector: str
    family: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _, target = self.target_digest(snapshot)
        target.require_kind(AstTargetNodeKind.MODULE, 'Static projection rewriting requires a module target')
        projection = StaticProjection.declared_for(self.projector)
        reference = ImportedClassReference(self.family)
        reference.require_declared_in_modules(snapshot.module_import_graph.known_module_names)
        if projection is None or projection.family is not reference.family: raise ValueError(f'{self.projector} is not a loaded static projection of {self.family}')
        parsed_module = snapshot.parsed_module_for_source_path(target.file_path)
        authority = StaticProjectionAuthority(parsed_module=parsed_module, geometry=SourceTextGeometry(snapshot.sources_by_file_path[target.file_path]), line_length=DeclaredRoot.line_length_for(Path(target.file_path)), projection=projection, family=reference, other_modules=tuple((snapshot.parsed_module_for_source_path(file_path) for file_path in sorted(snapshot.sources_by_file_path) if file_path != target.file_path)))
        if not (replacements := authority.replacements()) and (not authority.retired_names): raise ValueError(f'No use of {self.projector} in {target.file_path!r} can move to {self.family}')
        imports = () if not replacements or parsed_module.module_name == reference.module_name else self.required_import_mutations(target.file_path, import_source=reference.import_source, default_rationale=f'Import {reference.class_name}.')
        retired = (ModuleImportMutation.remove_bound_names(file_path=target.file_path, names=authority.retired_names, rationale=self.rationale_text(f'Drop the unused {self.projector} import.')),)
        return (*authority.geometry.physical_edits(file_path=target.file_path, replacements=replacements, rationale=self.rationale or f'Read {reference.class_name} properties in place of {self.projector} calls.'), *imports, *(retired if authority.retired_names else ()))

def _forwards_to_classmethod(snapshot: CodemodSourceSnapshot, source_class: ResolvedClassTarget, call: ast.Call, cls_param: str) -> bool:
    if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and (call.func.value.id == cls_param)): return False
    target_attr = call.func.attr
    compact_index = snapshot.compact_class_index
    if not (module_name := snapshot.module_import_graph.module_name_for_file_path(source_class.file_path)): return False
    class_symbol = f'{module_name}.{source_class.qualname}'
    for sym in (class_symbol, *compact_index.ancestor_symbols(class_symbol)):
        if not ((indexed := compact_index.class_for(sym)) is None or (class_node := next((node for node in ast.walk(snapshot.parsed_module_for_source_path(indexed.file_path).module) if isinstance(node, ast.ClassDef) and node.name == indexed.simple_name and (node.lineno == indexed.line)), None)) is None):
            for stmt in class_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == target_attr: return any((isinstance(dec, ast.Name) and dec.id == 'classmethod' for dec in stmt.decorator_list))
    return False

def _forwarder_read_accepts(expression: ast.expr) -> bool:
    match expression:
        case ast.Constant() | ast.Name():
            return True
        case ast.Attribute(value=v):
            return _forwarder_read_accepts(v)
        case ast.Subscript(value=v, slice=s):
            return _forwarder_read_accepts(v) and _forwarder_read_accepts(s)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            return all(_forwarder_read_accepts(e) for e in elts)
        case ast.UnaryOp(operand=op):
            return _forwarder_read_accepts(op)
        case ast.BinOp(left=l, right=r):
            return _forwarder_read_accepts(l) and _forwarder_read_accepts(r)
    return False


def _forwarder_pure_default_accepts(expression: ast.expr) -> bool:
    match expression:
        case ast.Constant() | ast.Name():
            return True
        case ast.Tuple(elts=elts):
            return all(_forwarder_pure_default_accepts(e) for e in elts)
        case ast.UnaryOp(op=(ast.UAdd() | ast.USub() | ast.Not()), operand=ast.Constant()):
            return True
        case ast.Attribute(value=v):
            return _forwarder_pure_default_accepts(v)
    return False


def _attr_chain_root_name(expr: ast.expr) -> str | None:
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _expr_has_unsafe_inline_effect(expr: ast.expr) -> bool:
    return any(isinstance(n, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(expr))


def _nested_name_collector(_root, names: set[str]): names.update(n.id for n in ast.walk(_root) if isinstance(n, ast.Name))

def at_call(call_site: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> frozenset[str]:
    node = parents.get(call_site)
    while node is not None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): return _of_function(node)
        if isinstance(node, (ast.ClassDef, ast.Module)): return frozenset()
        node = parents.get(node)
    return frozenset()

def _of_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    local_names: set[str] = set()
    non_locals: set[str] = set()
    captured: set[str] = set()
    def walk(node: ast.AST) -> None:
        match node:
            case ast.arg(arg=a): local_names.add(a)
            case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n): local_names.add(n); _nested_name_collector(node, captured)
            case ast.Lambda(): _nested_name_collector(node, captured)
            case ast.Global(names=ns) | ast.Nonlocal(names=ns): non_locals.update(ns)
            case ast.Name(id=n) if is_ast(node.ctx, ast.Store): local_names.add(n)
            case ast.ExceptHandler(name=n):
                if n: local_names.add(n)
                for ch in ast.iter_child_nodes(node): walk(ch)
            case _:
                for ch in ast.iter_child_nodes(node): walk(ch)
    walk(fn.args)
    for stmt in fn.body: walk(stmt)
    return frozenset(local_names - non_locals - captured)

def _require_awaited_call(fn: ast.FunctionDef | ast.AsyncFunctionDef, call: ast.expr, parents: Mapping[ast.AST, ast.AST], file_path: str) -> None:
    if isinstance(fn, ast.AsyncFunctionDef) and (not isinstance(parents.get(call), ast.Await)): raise NeedsInput(f'{file_path}:{call.lineno} does not immediately await {fn.name!r}', NeededInput.PROOF)

def _extract_forwarder_body(fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> tuple[ast.Call, bool, tuple[ast.Import | ast.ImportFrom, ...]]:
    body = tuple(fn.body[1:]) if fn.body and ast.get_docstring(fn, clean=False) is not None else tuple(fn.body)
    imports = tuple(s for s in body[:-1] if isinstance(s, (ast.Import, ast.ImportFrom)))
    NeedsInput.fail_if(not body or len(body) != len(imports) + 1, f'{qualname!r} is not a plain one-call forwarder', NeededInput.OPERATION)
    last = body[-1]
    returns = isinstance(last, ast.Return)
    expr = last.value if isinstance(last, ast.Return) else last.value if isinstance(last, ast.Expr) else None
    awaited = isinstance(expr, ast.Await)
    if awaited:
        expr = expr.value
        NeedsInput.fail_if(isinstance(expr, ast.Await), 'Nested awaits need a suspension proof', NeededInput.PROOF)
    call = expr if isinstance(expr, ast.Call) else None
    NeedsInput.fail_if(call is None or isinstance(fn, ast.AsyncFunctionDef) != awaited, f'{qualname!r} is not a plain one-call forwarder', NeededInput.OPERATION)
    for sub in ast.walk(call):
        if isinstance(sub, ast.Yield): raise NeedsInput('Forwarded call yields a value', NeededInput.PROOF)
        if isinstance(sub, ast.YieldFrom): raise NeedsInput('Forwarded call delegates a generator', NeededInput.PROOF)
        if isinstance(sub, ast.Await): raise NeedsInput('Forwarded call suspends an argument', NeededInput.PROOF)
    NeedsInput.fail_if(not isinstance(ExpressionReference.decoded(call.func), SpelledReference), f'{qualname!r} needs callee-expression scope and effect proof', NeededInput.PROOF)
    defaults = (*fn.args.defaults, *(item for item in fn.args.kw_defaults if item is not None))
    NeedsInput.fail_if(imports or any((not _forwarder_read_accepts(item) for item in defaults)), f'{qualname!r} needs proof for import or default evaluation before its declaration is deleted', NeededInput.PROOF)
    NeedsInput.fail_if(any((bool(any(isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.IfExp, ast.BoolOp)) for n in ast.walk(argument))) for argument in (*call.args, *(keyword.value for keyword in call.keywords)))), f'{qualname!r} needs proof for effects or deferred bindings inside its forwarded arguments', NeededInput.PROOF)
    return (call, returns, imports)


def _forwarder_read_names(node: ast.AST) -> tuple[str, ...]: return tuple(n.id for n in iter_ast_nodes(node, ast.Name) if isinstance(n.ctx, ast.Load))
def _forwarder_free_names(node: ast.AST, parameter_names: Sequence[str]) -> frozenset[str]: return frozenset(_forwarder_read_names(node)) - frozenset(parameter_names)

class _FixedForwarderBindings:
    call: ast.Call
    def _inline_arguments(self, arguments: ast.arguments, call_site: ast.Call, file_path: str, leading: tuple[tuple[str, ast.expr], ...]=(), *, pure_local_names: frozenset[str]=frozenset()) -> str:
        if (keywords := CallKeywords.of(call_site.keywords)).splats or any((isinstance(arg, ast.Starred) for arg in call_site.args)):
            raise NeedsInput(f'{file_path}:{call_site.lineno} needs unpacked binding proof', NeededInput.PROOF)
        if len(call_site.args) > len((positional := (parameters := (*arguments.posonlyargs, *arguments.args))[len(leading):])):
            raise NeedsInput(f'{file_path}:{call_site.lineno} passes too many positional arguments', NeededInput.PROOF)
        bound = dict(leading)
        bound.update(((parameter.arg, argument) for parameter, argument in zip(positional, call_site.args)))
        leading_names = frozenset((name for name, _value in leading))
        keyword_names = frozenset((parameter.arg for parameter in (*arguments.args, *arguments.kwonlyargs))) - leading_names
        for keyword in keywords.named:
            if keyword.name not in keyword_names or keyword.name in bound: raise NeedsInput(f'{file_path}:{call_site.lineno} cannot bind keyword {keyword.name!r} exactly once', NeededInput.PROOF)
            bound[keyword.name] = keyword.value
        default_map: dict[str, ast.expr] = {}
        if arguments.defaults:
            for p, d in zip(parameters[-len(arguments.defaults):], arguments.defaults):
                default_map[p.arg] = d
        for p, d in zip(arguments.kwonlyargs, arguments.kw_defaults):
            if d is not None:
                default_map[p.arg] = d
        from_default: set[str] = set()
        still_missing: list[str] = []
        for parameter in (*parameters, *arguments.kwonlyargs):
            if parameter.arg not in bound:
                d_expr = default_map.get(parameter.arg)
                if d_expr is not None and _forwarder_pure_default_accepts(d_expr):
                    bound[parameter.arg] = d_expr
                    from_default.add(parameter.arg)
                else:
                    still_missing.append(parameter.arg)
        NeedsInput.fail_if(tuple(still_missing), f'{file_path}:{call_site.lineno} needs original parameter/default bindings for {tuple(still_missing)!r}', NeededInput.PROOF)
        uses = dict.fromkeys(bound, 0)
        order: list[str] = []
        reads = _forwarder_read_names(self.call)
        for name in reads:
            if name in uses:
                uses[name] += 1
                order.append(name)
        lead_name = leading[0][0] if leading else None
        unused_pure_lead = lead_name is not None and uses[lead_name] == 0 and isinstance(leading[0][1], ast.Name)
        if unused_pure_lead:
            NeedsInput.fail_if(any((count != 1 for k, count in uses.items() if k != lead_name)), f'{file_path}:{call_site.lineno} does not evaluate each bound argument exactly once', NeededInput.PROOF)
        else:
            NeedsInput.fail_if(any((count != 1 for count in uses.values())), f'{file_path}:{call_site.lineno} does not evaluate each bound argument exactly once', NeededInput.PROOF)
        explicit_reads = tuple(n for n in order if n not in from_default)
        expected_explicit = tuple(n for n in bound if n not in from_default and uses[n] > 0)
        if leading and not unused_pure_lead:
            callee_root = _attr_chain_root_name(self.call.func)
            callee_is_global = callee_root is not None and callee_root not in bound
            if reads[0] != lead_name:
                NeedsInput.fail_if(not (callee_is_global and explicit_reads and explicit_reads[0] == lead_name and _forwarder_read_accepts(leading[0][1])), f'{file_path}:{call_site.lineno} needs receiver capture proof before callee lookup', NeededInput.PROOF)
        order_matches = explicit_reads == expected_explicit
        if not order_matches:
            NeedsInput.fail_if(any(not isinstance(bound[n], (ast.Constant, ast.Name)) for n in expected_explicit), f'{file_path}:{call_site.lineno} changes bound argument evaluation order', NeededInput.PROOF)
        callee_is_simple = isinstance(self.call.func, ast.Name) or (lead_name is not None and isinstance(self.call.func, ast.Attribute) and isinstance(self.call.func.value, ast.Name) and self.call.func.value.id == lead_name)
        for k, argument in bound.items():
            if k in from_default:
                continue
            if _expr_has_unsafe_inline_effect(argument):
                raise NeedsInput(f'{file_path}:{call_site.lineno} needs argument-effect proof across the forwarded callee lookup', NeededInput.PROOF)
            if not _forwarder_read_accepts(argument):
                if not (order_matches and callee_is_simple and all(_forwarder_read_accepts(a) or (isinstance(a, ast.Name) and a.id in bound) for a in (*self.call.args, *(kw.value for kw in self.call.keywords)))):
                    raise NeedsInput(f'{file_path}:{call_site.lineno} needs argument-effect proof across the forwarded callee lookup', NeededInput.PROOF)
        return ast.unparse(rewrite_ast(copy.deepcopy(self.call), lambda n: copy.deepcopy(r) if isinstance(n, ast.Name) and (r := bound.get(n.id)) is not None else None))

def _direct_param_name_probe(node: ast.AST, param_names: frozenset[str]) -> str | None:
    if (node := as_ast(node, ast.Name)) is None: return None
    _result: str | None = None
    if node.id in param_names: _result = node.id
    return _result

def _forwarded_call_collector(root: ast.AST, param_names: frozenset[str]) -> list[tuple[str, tuple[str, ...]]]:
    _result: list[tuple[str, tuple[str, ...]]] = []
    for node in iter_ast_nodes(root, ast.Call):
        forwarded: list[str] = []
        for expr in (*node.args, *(kw.value for kw in node.keywords)):
            if (name := _direct_param_name_probe(expr, param_names)) is not None and name not in forwarded: forwarded.append(name)
        if len(forwarded) >= 2: _result.append((ast.unparse(node.func), tuple(forwarded)))
    return _result

def _named_class_finder(module: ast.Module, qualname: str) -> ast.ClassDef | None:
    _target_qualname = qualname
    (_stack): list[str] = []
    (found): ast.ClassDef | None = None
    def _visit(_node):
        nonlocal found
        match _node:
            case ast.ClassDef() as node:
                _stack.append(node.name)
                if '.'.join(_stack) == _target_qualname: found = node
                else: visit_children(node, _visit)
                _stack.pop()
            case _: visit_children(_node, _visit)
    _visit(module)
    return found

@dataclass(frozen=True)
class _ForwarderBody(ABC, _FixedForwarderBindings):
    answered_type: ClassVar[type[AnsweredMethod]] = AnsweredMethod
    method: ast.FunctionDef | ast.AsyncFunctionDef
    call: ast.Call
    returns: bool
    imports: tuple[ast.Import | ast.ImportFrom, ...] = ()
    is_classmethod: bool = False
    is_staticmethod: bool = False
    forwards_to_classmethod: bool = False
    @classmethod
    def of(cls, method: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str, *, snapshot: CodemodSourceSnapshot | None=None, source_class: ResolvedClassTarget | None=None) -> _ForwarderBody:
        arguments = method.args
        is_classmethod = len(method.decorator_list) == 1 and isinstance(method.decorator_list[0], ast.Name) and (method.decorator_list[0].id == 'classmethod')
        is_staticmethod = len(method.decorator_list) == 1 and isinstance(method.decorator_list[0], ast.Name) and (method.decorator_list[0].id == 'staticmethod')
        NeedsInput.fail_if(method.decorator_list and (not is_classmethod) and (not is_staticmethod) or arguments.vararg or arguments.kwarg or arguments.posonlyargs or (not is_staticmethod and not arguments.args), f'{qualname!r} is not a plain one-call forwarder', NeededInput.OPERATION)
        value, returns_value, imports = _extract_forwarder_body(method, qualname)
        fwd_cm = False
        if is_classmethod:
            if snapshot is not None and source_class is not None and _forwards_to_classmethod(snapshot, source_class, value, arguments.args[0].arg):
                fwd_cm = True
            elif isinstance(value.func, ast.Name) or (isinstance(value.func, ast.Attribute) and _attr_chain_root_name(value.func) not in {a.arg for a in (*arguments.args, *arguments.kwonlyargs)}):
                # Allow @classmethod forwarding to a module-level function only when cls is unused (pure alias)
                if arguments.args[0].arg not in _forwarder_read_names(value):
                    fwd_cm = True
        return cls(method, value, returns_value, imports, is_classmethod=is_classmethod, is_staticmethod=is_staticmethod, forwards_to_classmethod=fwd_cm)
    @property
    def free_names(self) -> frozenset[str]: return _forwarder_free_names(self.call, self.parameter_names)
    def value_used(self, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool:
        outer = parents.get(call)
        if isinstance(self.method, ast.AsyncFunctionDef) and isinstance(outer, ast.Await): outer = parents.get(outer)
        return not isinstance(outer, ast.Expr)
    @property
    def parameter_names(self) -> tuple[str, ...]: return tuple((argument.arg for argument in (*self.method.args.args, *self.method.args.kwonlyargs)))
    def inlined(self, call_site: ast.Call, receiver: ast.expr, file_path: str, *, pure_local_names: frozenset[str]=frozenset()) -> str:
        if self.is_staticmethod:
            NeedsInput.fail_if(not isinstance(receiver, ast.Name), f'{file_path}:{call_site.lineno} calls @staticmethod {self.method.name!r} through non-name receiver', NeededInput.PROOF)
            return self._inline_arguments(self.method.args, call_site, file_path, (), pure_local_names=pure_local_names)
        return self._inline_arguments(self.method.args, call_site, file_path, ((self.method.args.args[0].arg, receiver),), pure_local_names=pure_local_names)
    def _forwarded_arg_shape(self, param_names: frozenset[str]) -> tuple[str, ...]:
        parts: list[str] = []
        for arg in self.call.args:
            matched = _direct_param_name_probe(arg, param_names)
            parts.append(matched if matched is not None else '<bound>')
        for kw in self.call.keywords:
            matched = _direct_param_name_probe(kw.value, param_names)
            parts.append(f"{kw.arg or '**'}={(matched if matched is not None else '<bound>')}")
        return tuple(parts)
    def enrich_bound_method_refusal(self, reason: str, snapshot: CodemodSourceSnapshot, source_class: ResolvedClassTarget) -> str:
        if 'other than by calling it' not in reason: return reason
        target_callee = ast.unparse(self.call.func)
        groups: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = {}
        for raw_stmt in source_class.node.body:
            if (stmt := as_function_node(raw_stmt)) is None: continue
            try: sibling = _ForwarderBody.of(stmt, f'{source_class.qualname}.{stmt.name}', snapshot=snapshot, source_class=source_class)
            except NeedsInput: continue
            if ast.unparse(sibling.call.func) != target_callee: continue
            params = tuple((a.arg for a in stmt.args.args[1:])) + tuple((a.arg for a in stmt.args.kwonlyargs))
            groups.setdefault((params, sibling._forwarded_arg_shape(frozenset(params))), []).append(stmt.name)
        return reason if (total := sum((len(names) for names in groups.values()))) < 2 else f"""{reason}; {total} sibling forwarders on {source_class.qualname} targeting {target_callee} are candidates for functools.partialmethod / a shared typed method factory instead of inlining at callers (preserving callable signatures and bound-method reads) — {'; '.join((f"({', '.join(params)}) [shape: ({', '.join(shape)})]: {', '.join(names)}" for (params, shape), names in groups.items()))}"""

class _StandaloneForwarderBody(_FixedForwarderBindings):
    max_call_sites: int | None = None
    def __init__(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, call: ast.Call, returns: bool, imports: tuple[ast.Import | ast.ImportFrom, ...]) -> None:
        self.fn = fn
        self.call = call
        self.returns = returns
        self.imports = imports
        self._pos_params = tuple(fn.args.posonlyargs) + tuple(fn.args.args)
        self._kwonly_params = tuple(fn.args.kwonlyargs)
    @classmethod
    def of(cls, fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> _StandaloneForwarderBody:
        NeedsInput.fail_if(fn.decorator_list, f'{qualname!r} carries decorators and cannot be inlined as a plain forwarder', NeededInput.OPERATION)
        NeedsInput.fail_if(fn.args.vararg or fn.args.kwarg, f'{qualname!r} needs variadic argument binding and evaluation proof', NeededInput.PROOF)
        value, returns_value, imports = _extract_forwarder_body(fn, qualname)
        pnames = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
        first_pos = (fn.args.posonlyargs[0].arg if fn.args.posonlyargs else fn.args.args[0].arg if fn.args.args else '')
        if not isinstance(value.func, ast.Name):
            root = _attr_chain_root_name(value.func)
            NeedsInput.fail_if(not isinstance(value.func, ast.Attribute) or root is None or (root in pnames and root != first_pos), f'{qualname!r} needs forwarded callee lookup-effect proof', NeededInput.PROOF)
        return cls(fn, value, returns_value, imports)
    @property
    def parameter_names(self) -> tuple[str, ...]: return (*(a.arg for a in self._pos_params), *(a.arg for a in self._kwonly_params))
    @property
    def free_names(self) -> frozenset[str]: return _forwarder_free_names(self.call, self.parameter_names)
    def value_used(self, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool:
        if isinstance((outer := parents.get(call)), ast.Await): outer = parents.get(outer)
        return not isinstance(outer, ast.Expr)
    def inline_call(self, call_site: ast.Call, file_path: str, *, pure_local_names: frozenset[str]=frozenset()) -> str: return self._inline_arguments(self.fn.args, call_site, file_path, pure_local_names=pure_local_names)


class _SingleExprStandaloneBody:
    """Single-caller 1-return-expression standalone private function body."""
    max_call_sites: int | None = 1
    def __init__(self, fn: ast.FunctionDef, expr: ast.expr) -> None:
        self.fn = fn
        self.expr = expr
        self.returns = True
        self.imports: tuple[ast.Import | ast.ImportFrom, ...] = ()
        self._pos_params = tuple(fn.args.posonlyargs) + tuple(fn.args.args)
        self._kwonly_params = tuple(fn.args.kwonlyargs)
    @classmethod
    def try_of(cls, fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> _SingleExprStandaloneBody | None:
        if not isinstance(fn, ast.FunctionDef) or not (qualname.startswith('_') and not qualname.startswith('__')): return None
        if fn.decorator_list or fn.args.vararg or fn.args.kwarg: return None
        body = tuple(fn.body[1:]) if fn.body and ast.get_docstring(fn, clean=False) is not None else tuple(fn.body)
        if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None: return None
        expr = body[0].value
        if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr, ast.Lambda)) for n in ast.walk(expr)): return None
        defaults = (*fn.args.defaults, *(d for d in fn.args.kw_defaults if d is not None))
        if any(not _forwarder_pure_default_accepts(d) for d in defaults): return None
        return cls(fn, expr)
    @property
    def parameter_names(self) -> tuple[str, ...]: return (*(a.arg for a in self._pos_params), *(a.arg for a in self._kwonly_params))
    @property
    def free_names(self) -> frozenset[str]: return _forwarder_free_names(self.expr, self.parameter_names)
    def value_used(self, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool: return True
    def inline_call(self, call_site: ast.Call, file_path: str, *, pure_local_names: frozenset[str]=frozenset()) -> str:
        arguments = self.fn.args
        if (keywords := CallKeywords.of(call_site.keywords)).splats or any(isinstance(a, ast.Starred) for a in call_site.args):
            raise NeedsInput(f'{file_path}:{call_site.lineno} needs unpacked binding proof', NeededInput.PROOF)
        parameters = (*arguments.posonlyargs, *arguments.args)
        if len(call_site.args) > len(parameters):
            raise NeedsInput(f'{file_path}:{call_site.lineno} passes too many positional arguments', NeededInput.PROOF)
        bound = {p.arg: a for p, a in zip(parameters, call_site.args)}
        kw_names = frozenset(p.arg for p in (*arguments.args, *arguments.kwonlyargs))
        for kw in keywords.named:
            if kw.name not in kw_names or kw.name in bound: raise NeedsInput(f'{file_path}:{call_site.lineno} cannot bind keyword {kw.name!r} exactly once', NeededInput.PROOF)
            bound[kw.name] = kw.value
        default_map: dict[str, ast.expr] = {}
        if arguments.defaults:
            for p, d in zip(parameters[-len(arguments.defaults):], arguments.defaults): default_map[p.arg] = d
        for p, d in zip(arguments.kwonlyargs, arguments.kw_defaults):
            if d is not None: default_map[p.arg] = d
        from_default: set[str] = set()
        for p in (*parameters, *arguments.kwonlyargs):
            if p.arg not in bound:
                d_expr = default_map.get(p.arg)
                if d_expr is None or not _forwarder_pure_default_accepts(d_expr):
                    raise NeedsInput(f'{file_path}:{call_site.lineno} needs original parameter/default binding for {p.arg!r}', NeededInput.PROOF)
                bound[p.arg] = d_expr; from_default.add(p.arg)
        uses = dict.fromkeys(bound, 0)
        order: list[str] = []
        for n in _forwarder_read_names(self.expr):
            if n in uses: uses[n] += 1; order.append(n)
        for k, cnt in uses.items():
            if k in from_default: continue
            if cnt == 0:
                NeedsInput.fail_if(not _forwarder_read_accepts(bound[k]), f'{file_path}:{call_site.lineno} drops unused non-pure argument {k!r}', NeededInput.PROOF)
            elif cnt > 1:
                NeedsInput.fail_if(not isinstance(bound[k], (ast.Constant, ast.Name)), f'{file_path}:{call_site.lineno} duplicates non-atomic argument {k!r}', NeededInput.PROOF)
        explicit_reads = tuple(n for n in order if n not in from_default)
        expected_explicit = tuple(n for n in bound if n not in from_default and uses[n] > 0)
        if explicit_reads != expected_explicit and any(not isinstance(bound[n], (ast.Constant, ast.Name)) for n in expected_explicit):
            raise NeedsInput(f'{file_path}:{call_site.lineno} changes bound argument evaluation order', NeededInput.PROOF)
        if any(_expr_has_unsafe_inline_effect(v) for k, v in bound.items() if k not in from_default):
            raise NeedsInput(f'{file_path}:{call_site.lineno} has unsafe argument expression', NeededInput.PROOF)
        rendered = ast.unparse(rewrite_ast(copy.deepcopy(self.expr), lambda n: copy.deepcopy(r) if isinstance(n, ast.Name) and (r := bound.get(n.id)) is not None else None))
        if isinstance(self.expr, (ast.Call, ast.Name, ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set, ast.Subscript, ast.Attribute, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.JoinedStr)):
            return rendered
        return f'({rendered})'

def _single_return_value_probe(node: ast.AST) -> ast.expr | None: return None if (node := as_ast(node, ast.Return)) is None else node.value

def _call_argument_presence_probe(node: ast.AST) -> bool: return False if (node := as_ast(node, ast.Call)) is None else bool(node.args or node.keywords)

def _match_self_attr_expr(node: ast.expr, self_name: str, *, allow_str_coercion: bool=False) -> tuple[ast.expr, frozenset[str]] | None:
    if isinstance(node, ast.Attribute) and _SelfExpressionForwarder.chain_root(node) == self_name: return (node, frozenset())
    if allow_str_coercion and isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1 and _name_id_probe(node.func) == str.__name__ and isinstance(node.args[0], ast.Attribute) and _SelfExpressionForwarder.chain_root(node.args[0]) == self_name:
        return (node, frozenset((str.__name__,)))
    return None

def _name_id_probe(_root):
    _s_identifier = None
    match _root:
        case ast.Name() as node: _s_identifier = node.id
    return _s_identifier

class _SelfExpressionForwarder(ABC):
    answered_type: ClassVar[type[AnsweredMethod]] = AnsweredMethod
    method: ast.FunctionDef
    value: ast.expr
    imports: tuple[ast.Import | ast.ImportFrom, ...] = ()
    returns: bool = True
    @staticmethod
    def _body_without_docstring(method: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]: return list(method.body[1 if ast.get_docstring(method) is not None else 0:])
    @staticmethod
    def chain_root(value: ast.expr) -> str | None:
        while isinstance(value, ast.Attribute):
            value = value.value
        return _name_id_probe(value)
    @staticmethod
    def _single_returned_expr(method: ast.FunctionDef) -> ast.expr | None: return None if len((body := _SelfExpressionForwarder._body_without_docstring(method))) != 1 else _single_return_value_probe(body[0])
    def value_used(self, use: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> bool: return True
    def _substitute_self(self, receiver: ast.expr) -> str:
        self_name = self.method.args.args[0].arg
        return ast.unparse(rewrite_ast(copy.deepcopy(self.value), lambda n: receiver if isinstance(n, ast.Name) and n.id == self_name else None))

    @property
    @abstractmethod
    def free_names(self): return None

    @abstractmethod
    def inlined(self, use, receiver, file_path, *, pure_local_names=frozenset()): return None

    def enrich_bound_method_refusal(self, reason, snapshot, source_class): return reason

@dataclass(frozen=True)
class _PropertyForwarderBody(_SelfExpressionForwarder):
    answered_type: ClassVar[type[AnsweredMethod]] = AnsweredProperty
    method: ast.FunctionDef
    value: ast.expr
    _free_names: frozenset[str] = frozenset()
    free_names = AliasProperty[frozenset[str]]('_free_names')
    @classmethod
    def of(cls, method: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> _PropertyForwarderBody | None:
        if len(method.decorator_list) != 1: return None
        if _name_id_probe(method.decorator_list[0]) != 'property': return None
        sync_method = as_ast(method, ast.FunctionDef)
        self_name = method.args.args[0].arg if method.args.args else None
        if sync_method is not None and self_name is not None and ((returned := cls._single_returned_expr(sync_method)) is not None) and ((matched := _match_self_attr_expr(returned, self_name, allow_str_coercion=True)) is not None):
            expr, free_names = matched
            return cls(sync_method, expr, free_names)
        raise NeedsInput(f'{qualname!r} is not a property returning an attribute of self', NeededInput.OPERATION)
    def inlined(self, use: ast.expr, receiver: ast.expr, file_path: str, *, pure_local_names: frozenset[str]=frozenset()) -> str: return self._substitute_self(receiver)

@dataclass(frozen=True)
class _MethodAttributeAliasBody(_SelfExpressionForwarder):
    method: ast.FunctionDef
    value: ast.Attribute
    @property
    def free_names(self) -> frozenset[str]: return frozenset()
    @classmethod
    def of(cls, method: ast.FunctionDef | ast.AsyncFunctionDef) -> _MethodAttributeAliasBody | None:
        return None if (sync_method := as_ast(method, ast.FunctionDef)) is None or sync_method.decorator_list or (not (len(sync_method.args.args) == 1 and (not any((sync_method.args.posonlyargs, sync_method.args.kwonlyargs, sync_method.args.vararg, sync_method.args.kwarg))))) or ((returned := cls._single_returned_expr(sync_method)) is None) else cls(sync_method, returned) if isinstance(returned, ast.Attribute) and _SelfExpressionForwarder.chain_root(returned) == sync_method.args.args[0].arg else None
    def inlined(self, use: ast.expr, receiver: ast.expr, file_path: str, *, pure_local_names: frozenset[str]=frozenset()) -> str:
        if _call_argument_presence_probe(use): raise NeedsInput(f'{file_path!r}:{use.lineno} passes arguments to attribute alias {self.method.name!r}', NeededInput.PROOF)
        return self._substitute_self(receiver)

@dataclass(frozen=True, kw_only=True)
class InlineForwarderOperation(DynamicTargetLoweringOperation):
    preflight_passed_message = 'Every use of the forwarder is a call that inlines'
    def dynamic_base_target(self) -> SourceRewriteTarget | None:
        qualname = self.target.qualname or ''
        if '.' not in qualname or not self.target.file_path:
            return None
        return SourceRewriteTarget.for_symbol(self.target.file_path, qualname.rsplit('.', 1)[0])
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        NeedsInput.fail_if((qualname := self.target.qualname) is None or not qualname, 'inline_forwarder requires a Class.method or top-level function target_qualname', NeededInput.OPERATION)
        if '.' not in qualname:
            decl_module = snapshot.parsed_module_for_source_path(source_path)
            fn = NeedsInput.require_some(next((s for s in decl_module.module.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == qualname), None), f'{qualname!r} is not declared at top level in {source_path!r}', NeededInput.PROOF)
            try:
                _forwarder: _StandaloneForwarderBody | _SingleExprStandaloneBody = _StandaloneForwarderBody.of(fn, qualname)
            except NeedsInput:
                if (single_expr := _SingleExprStandaloneBody.try_of(fn, qualname)) is None:
                    raise
                _forwarder = single_expr
            fn_start_offset, fn_end_offset = SourceTextGeometry(snapshot.sources_by_file_path[source_path]).required_node_offsets(fn)
            target_symbol = f'{decl_module.module_name}.{qualname}'
            _replacements: dict[str, list[tuple[ast.AST, str]]] = {source_path: [(fn, '')]}
            imported_func_files: set[str] = set()
            total_calls = 0
            for parsed in snapshot.parsed_modules:
                if qualname not in parsed.source:
                    continue
                if parsed.file_path != source_path and _has_imported_target_name(parsed.module, decl_module.module_name, qualname): imported_func_files.add(parsed.file_path)
                name_refs, attr_refs = _collect_symbol_references(parsed.module, ModuleNominalBindingAuthority(parsed), target_symbol)
                _geometry = SourceTextGeometry(snapshot.sources_by_file_path[parsed.file_path])
                _parents = parsed.fact(ModuleNodeIndex).parents
                for ref_node in (*name_refs, *attr_refs):
                    ref_start, _ = _geometry.required_node_offsets(ref_node)
                    if parsed.file_path == source_path and fn_start_offset <= ref_start < fn_end_offset:
                        raise NeedsInput(f'{parsed.file_path}:{ref_node.lineno} recursively references `{qualname}` inside its own body', NeededInput.SOURCE_CHANGE)
                    if not isinstance((parent := _parents.get(ref_node)), ast.Call) or parent.func is not ref_node:
                        raise NeedsInput(f'{parsed.file_path}:{ref_node.lineno} references `{qualname}` outside a direct call', NeededInput.PROOF)
                    call_node = parent
                    _require_awaited_call(fn, call_node, _parents, parsed.file_path)
                    if not _forwarder.returns and _forwarder.value_used(call_node, _parents):
                        raise NeedsInput(f'{parsed.file_path}:{call_node.lineno} uses the value of {qualname!r}, which returns None', NeededInput.PROOF)
                    total_calls += 1
                    if _forwarder.max_call_sites is not None and total_calls > _forwarder.max_call_sites:
                        raise NeedsInput(f'{qualname!r} has >{_forwarder.max_call_sites} call sites; single-expression inlining requires a single caller', NeededInput.PROOF)
                    _replacements.setdefault(parsed.file_path, []).append((call_node, _forwarder.inline_call(call_node, parsed.file_path, pure_local_names=at_call(call_node, _parents))))
            _edits: list[NominalSourceEdit] = []
            rationale = self.rationale or f'Inline the forwarder {qualname!r}.'
            for _file_path, _file_replacements in _replacements.items():
                _geometry = SourceTextGeometry(snapshot.sources_by_file_path[_file_path])
                _edits.append(_geometry.nominal_edit(file_path=_file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=_start, end_offset=_end, replacement_source=_replacement_2) for _node, _replacement_2 in _file_replacements for _start, _end in (method_deletion_offsets(_geometry, _node) if _node is fn else _geometry.required_node_offsets(_node),))), rationale=rationale))
                if any((_node is not fn for _node, __replacement in _file_replacements)): _edits.extend(_forwarded_names_imports_into(snapshot, source_path, _forwarder, _file_path))
            _edits.extend((ModuleImportMutation.remove_names(file_path=ext_path, module_name=decl_module.module_name, names=(qualname,), rationale=rationale) for ext_path in sorted(imported_func_files)))
            _edits.extend(imports_only_read_by(snapshot.module_nodes_by_file_path[source_path], source_path, fn, keep_names=_forwarder.free_names if any((_node is not fn for _node, __replacement in _replacements.get(source_path, ()))) else frozenset()))
            return tuple(_edits)
        class_name, method_name = qualname.rsplit('.', 1)
        source_class = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, class_name))
        method = NeedsInput.require_some(next((node for node in source_class.node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name), None), f'{qualname!r} is not declared in {source_path!r}', NeededInput.PROOF)
        NeedsInput.fail_if(isinstance((forwarder := (_PropertyForwarderBody.of(method, qualname) or _MethodAttributeAliasBody.of(method) or _ForwarderBody.of(method, qualname, snapshot=snapshot, source_class=source_class))), _ForwarderBody) and forwarder.is_classmethod and (not forwarder.forwards_to_classmethod), f'{qualname!r} is a @classmethod forwarder whose target is not a proved @classmethod on the family', NeededInput.OPERATION)
        answered = forwarder.answered_type(snapshot, source_class, method)
        try: answered.require_sole_dispatch('inlining it')
        except ValueError as exc: raise ValueError(self._enrich_override_refusal(snapshot, answered, str(exc))) from exc
        def _inlined_use_source(call: AnsweredUse) -> str:
            parents = snapshot.parsed_module_for_source_path(call.file_path).fact(ModuleNodeIndex).parents
            _require_awaited_call(method, call.node, parents, call.file_path)
            if not forwarder.returns and forwarder.value_used(call.node, parents): raise NeedsInput(f'{call.where} uses the value of {method_name!r}, which returns None', NeededInput.PROOF)
            return forwarder.inlined(call.node, call.attribute.value, call.file_path, pure_local_names=at_call(call.node, parents))
        try: calls = tuple(answered.answering_calls(prevalidate_use=_inlined_use_source))
        except ValueError as exc: raise ValueError(forwarder.enrich_bound_method_refusal(str(exc), snapshot, source_class)) from exc
        replacements: dict[str, list[tuple[ast.AST, str]]] = {source_path: [(method, '')]}
        for call in calls: replacements.setdefault(call.file_path, []).append((call.node, _inlined_use_source(call)))
        require_none(answered)
        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in replacements.items():
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            edits.append(geometry.nominal_edit(file_path=file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement) for node, replacement in file_replacements for start, end in (method_deletion_offsets(geometry, node) if node is method else geometry.required_node_offsets(node),))), rationale=self.rationale or f'Inline the forwarder {qualname!r}.'))
            if any((node is not method for node, _replacement in file_replacements)): edits.extend(_forwarded_names_imports_into(snapshot, source_path, forwarder, file_path))
        edits.extend(imports_only_read_by(snapshot.module_nodes_by_file_path[source_path], source_path, method))
        return tuple(edits)
    def _enrich_override_refusal(self, snapshot: CodemodSourceSnapshot, answered: AnsweredMethod, reason: str) -> str:
        if len((family_symbols := tuple(dict.fromkeys((*(compact := snapshot.overlap_class_index).ancestor_symbols(answered.symbol), answered.symbol, *compact.descendant_symbols(answered.symbol)))))) < 2: return reason
        family_params: list[tuple[str, tuple[str, ...], list[tuple[str, tuple[str, ...]]]]] = []
        for sym in family_symbols:
            if (decl := compact.classes_by_symbol.get(sym)) is None or decl.file_path not in snapshot.sources_by_file_path or (class_node := _named_class_finder(snapshot.parsed_module_for_source_path(decl.file_path).module, decl.qualname)) is None:
                continue
            method_node = next((fn for raw_stmt in class_node.body if (fn := as_function_node(raw_stmt)) is not None and fn.name == answered.name), None)
            if method_node is None: continue
            params = tuple((a.arg for a in method_node.args.args[1:])) + tuple((a.arg for a in method_node.args.kwonlyargs))
            family_params.append((decl.qualname, params, _forwarded_call_collector(method_node, frozenset(params))))
        if len(family_params) < 2: return reason
        common = set.intersection(*(set(params) for _, params, _ in family_params))
        if len((shared_ordered := tuple((p for p in family_params[0][1] if p in common)))) < 2: return reason
        callee_groups: dict[tuple[str, ...], list[str]] = {}
        for _cls_name, _params, calls in family_params:
            for callee, forwarded in calls:
                if len((subset := tuple((p for p in shared_ordered if p in forwarded)))) >= 2 and callee not in (callees := callee_groups.setdefault(subset, [])): callees.append(callee)
        if not callee_groups: return reason
        best_group = max(callee_groups, key=lambda grp: (len(grp), len(callee_groups[grp])))
        return f"{reason}; override-threaded parameter group ({', '.join(best_group)}) across [{', '.join((cls_name for cls_name, _, _ in family_params))}] forwards back to {', '.join(callee_groups[best_group])} — bind that state on the owner or thread one parameter object instead of passing it through overrides"

def require_none(answered: AnsweredMethod, *, allow_mypy: bool = True) -> None:
    name = answered.name
    def _build_exact_strings() -> dict[str, tuple[tuple[str, int], ...]]:
        buckets: dict[str, list[tuple[str, int]]] = {}
        for parsed in answered.snapshot.parsed_modules:
            index = parsed.fact(ModuleNodeIndex)
            fp = parsed.file_path
            for node in index.string_constants:
                val = node.value
                if isinstance(val, str) and not docstring(node, index.parents):
                    buckets.setdefault(val, []).append((fp, node.lineno))
        return {k: tuple(v) for k, v in buckets.items()}
    hits = answered.snapshot.retained_operation_derivation(('inline_forwarder_exact_string_index',), _build_exact_strings).get(name, ())
    if not hits:
        return
    if not (lookups := answered.lookups_reaching_family(allow_mypy=allow_mypy)):
        return
    joined = '; '.join(lookups)
    NeedsInput.refuse_all([NeedsInput(f"{fp!r}:{ln} names {name!r} in a string, and {joined} look attributes up on the family by a name", NeededInput.PROOF) for fp, ln in hits])

def docstring(node: ast.Constant, parents: Mapping[ast.AST, ast.AST]) -> bool:
    statement = parents.get(node)
    return any((first is statement for block in ast_within((parents.get(statement) if isinstance(statement, ast.Expr) else None,), StatementBlock) for first in block.body[:1]))

def _forwarded_names_tables(snapshot: CodemodSourceSnapshot, source_path: str, forwarder: _ForwarderBody | _SelfExpressionForwarder | _StandaloneForwarderBody | _SingleExprStandaloneBody) -> tuple[ModuleSymbolTable, ...]:
    source = snapshot.sources_by_file_path[source_path]
    return (ModuleSymbolTable(file_path=source_path, source=source, module=ast.Module(body=list(forwarder.imports), type_ignores=[])), ModuleSymbolTable(file_path=source_path, source=source, module=snapshot.module_nodes_by_file_path[source_path]))

def _forwarded_names_imports_into(snapshot: CodemodSourceSnapshot, source_path: str, forwarder: _ForwarderBody | _SelfExpressionForwarder | _StandaloneForwarderBody | _SingleExprStandaloneBody, file_path: str) -> tuple[ModuleImportMutation, ...]:
    graph = snapshot.module_import_graph
    unshadowed = frozenset(dir(builtins)) - LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(snapshot.module_nodes_by_file_path[source_path].body)
    consumer = ModuleSymbolTable.indexed(snapshot, file_path)
    return tuple((ModuleImportMutation.from_source(file_path=file_path, import_source=import_source, rationale=f'The inlined call reads {name!r}.') for name in sorted(forwarder.free_names - unshadowed) for import_source in _forwarded_names_imports_for(snapshot, source_path, forwarder, graph, consumer, name)))

def _forwarded_names_imports_for(snapshot: CodemodSourceSnapshot, source_path: str, forwarder: _ForwarderBody | _SelfExpressionForwarder | _StandaloneForwarderBody | _SingleExprStandaloneBody, graph: SourceModuleImportGraph, consumer: ModuleSymbolTable, name: str) -> Iterator[str]:
    for table in _forwarded_names_tables(snapshot, source_path, forwarder):
        if (resolved := table.import_binding_for_dependency(name, import_graph=graph, permits_guarded_import=False)) is None: continue
        binding, identity = resolved
        if identity.is_destination_declaration(graph, destination_path=consumer.file_path, bound_name=name) or consumer.satisfies_import_binding(name, identity, binding.request.scope, import_graph=graph): return
        NeedsInput.fail_if(consumer.conflicts_with_import_binding(name, identity, import_graph=graph), f'{consumer.file_path!r} binds {name!r}, which the inlined call reads, to another object', NeededInput.SOURCE_CHANGE)
        yield identity.source_for(graph, importing_file_path=consumer.file_path, scope=binding.request.scope, bound_name=name)
        return
    NeedsInput.fail_if(name not in _forwarded_names_tables(snapshot, source_path, forwarder)[1].declared_names, f'The forwarded call reads {name!r}, which {source_path!r} does not bind', NeededInput.PROOF)
    if consumer.file_path == source_path: return
    NeedsInput.fail_if(name in consumer.top_level_names, f'{consumer.file_path!r} binds {name!r}, which the inlined call reads, to another object', NeededInput.SOURCE_CHANGE)
    yield graph.required_import_source(importing_file_path=consumer.file_path, imported_file_path=source_path, imported_name=name)

def method_deletion_offsets(geometry: SourceTextGeometry, method: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    lines = geometry.source.splitlines(keepends=True)
    start = sum((len(line) for line in lines[:statement_start_line(method) - 1]))
    if (end_line := (method.end_lineno or method.lineno)) < len(lines) and (not lines[end_line].strip()): end_line += 1
    return (start, sum((len(line) for line in lines[:end_line])))

def imports_only_read_by(module: ast.Module, source_path: str, node: ast.AST, *, keep_names: frozenset[str]=frozenset()) -> Iterator[ModuleImportMutation]:
    for scope, names in ModuleImportScope.bound_in(module, {name.id for name in ast.walk(node) if isinstance(name, ast.Name)} - {name.id for name in ast.walk(module) if isinstance(name, ast.Name) and (not _within(name, node))} - keep_names):
        yield ModuleImportMutation.remove_bound_names(file_path=source_path, names=names, scope=scope)

def _within(node: ast.AST, container: ast.AST) -> bool:
    node_span = ast_line_span(node)
    container_span = ast_line_span(container)
    return node_span is not None and container_span is not None and (container_span[0] <= node_span[0] <= container_span[1])
