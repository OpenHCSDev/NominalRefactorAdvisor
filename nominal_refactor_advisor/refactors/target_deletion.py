from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children, LoadContextProbe
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import re
from pathlib import Path
from abc import abstractmethod
from dataclasses import dataclass
from collections.abc import Sequence, Iterable
from typing import ClassVar
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardRule, ForbiddenAttributeArchitectureGuardConstraint, ForbiddenCallArchitectureGuardConstraint
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_payload import StringArrayPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation, SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation, SelectionCountPayloadValueCodec, SourceRewriteTarget
from nominal_refactor_advisor.codemod_semantics import CodemodSourceDependencyScope
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, PhysicalSourceEdit, SourceSpanDeletion
from nominal_refactor_advisor.codemod_statement_source import AssignmentDeletionSource
from nominal_refactor_advisor.codemod_target_selectors import CodemodTargetSelector
from nominal_refactor_advisor.refactors.import_pruning import prune_imports_for_removed_statements
from nominal_refactor_advisor.registry_identity import INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.semantic_match import iter_ast_nodes

@dataclass(frozen=True, kw_only=True)
class AssignmentDeletionOperationABC(SourceReprovedOperation):
    assignment_names: tuple[str, ...]
    def __post_init__(self) -> None:
        operation_key = self.operation_key()
        if not self.assignment_names: raise ValueError(f'{operation_key} requires assignment_names')
        if any((not name or not name.isidentifier() for name in self.assignment_names)): raise ValueError(f'{operation_key} requires Python identifier names')
        if len(set(self.assignment_names)) != len(self.assignment_names): raise ValueError(f'{operation_key} requires unique assignment_names')
    @abstractmethod
    def source_authority(self, snapshot: CodemodSourceSnapshot) -> AssignmentDeletionSource: raise NotImplementedError
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        return (authority := self.source_authority(snapshot)).physical_edits(file_path=authority.file_path, replacements=authority.replacements(self.assignment_names), rationale=self.rationale or f'Remove assignments {self.assignment_names!r} and their evaluations.')

@dataclass(frozen=True, kw_only=True)
class NamedScopeAssignmentDeletionOperationABC(AssignmentDeletionOperationABC):
    @property
    @abstractmethod
    def scope_kind(self) -> AstTargetNodeKind: raise NotImplementedError
    def source_authority(self, snapshot: CodemodSourceSnapshot) -> AssignmentDeletionSource:
        _identifier, target, node = self.target_node_from_context(snapshot)
        if not self.scope_kind.accepts(node): raise ValueError(f'Target {target.qualname!r} is not a {self.scope_kind.value} definition')
        return AssignmentDeletionSource(source=snapshot.sources_by_file_path[target.file_path], node=node, file_path=target.file_path)
DeleteClassAssignmentsOperation = declare_record('DeleteClassAssignmentsOperation', _bases=(NamedScopeAssignmentDeletionOperationABC,), kw_only=True, namespace={'scope_kind': AstTargetNodeKind.CLASS})
DeleteFunctionAssignmentsOperation = declare_record('DeleteFunctionAssignmentsOperation', _bases=(NamedScopeAssignmentDeletionOperationABC,), kw_only=True, namespace={'scope_kind': AstTargetNodeKind.FUNCTION})

@dataclass(frozen=True, kw_only=True)
class DeleteInheritedAutoRegisterConfigurationOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        _target_id, target, node = self.target_node_from_context(snapshot)
        if not isinstance(node, ast.ClassDef): raise ValueError('Inherited AutoRegister configuration requires a class')
        class_index = CompactClassFamilyIndex.from_modules(snapshot.parsed_modules)
        if (indexed_class := (None if (class_symbol := class_index.symbol_for(file_path=target.file_path, qualname=target.qualname)) is None else class_index.class_for(class_symbol))) is None or not indexed_class.declares_autoregister_meta:
            raise ValueError('Target no longer declares an AutoRegisterMeta family authority')
        if not (repeated_names := class_index.assignments_repeated_from_ancestors(indexed_class.symbol, INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES)):
            raise ValueError('Target has no AutoRegister configuration repeated from an ancestor')
        return DeleteClassAssignmentsOperation(target=SourceRewriteTarget(target_id=target.target_id), assignment_names=repeated_names, rationale=self.rationale).source_edits(snapshot)
DeleteModuleAssignmentsOperation = declare_record('DeleteModuleAssignmentsOperation', _bases=(AssignmentDeletionOperationABC,), kw_only=True, namespace={'source_authority': lambda self, snapshot: AssignmentDeletionSource(source=snapshot.sources_by_file_path[(source_path := self.required_source_path(snapshot, 'delete_module_assignments'))], node=snapshot.module_nodes_by_file_path[source_path], file_path=source_path)})

def deleted_targets_with_their_imports(context: CodemodSelectorContext, target_ids: Sequence[str], *, rationale: str) -> tuple[NominalSourceEdit, ...]:
    deletions: list[NominalSourceEdit] = []
    removed: list[tuple[str, ast.AST]] = []
    for target_id in target_ids:
        digest = context.source_index.target_by_id[target_id]
        deletions.append(SourceSpanDeletion.for_statement(context, digest, rationale=rationale or f'Delete target {digest.qualname!r}.'))
        removed.append((digest.file_path, context.ast_target_nodes_by_id[target_id]))
    return (*deletions, *prune_imports_for_removed_statements(context.execution_snapshot(), removed, rationale_for_name=lambda bound_name: f'Remove import {bound_name!r} whose only reader was deleted.'))

@dataclass(frozen=True, kw_only=True)
class TargetDeletionOperationABC(RefactorRecipeOperation):
    def source_edits(self, context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]: return deleted_targets_with_their_imports(context, (self.target.required_target_id(context.source_index),), rationale=self.rationale)
    def declared_architecture_guard_rules(self, context: CodemodSelectorContext) -> tuple[ArchitectureGuardRule, ...]: return self.deletion_guard_rules(context)
    @abstractmethod
    def deletion_guard_rules(self, context: CodemodSelectorContext) -> tuple[ArchitectureGuardRule, ...]: raise NotImplementedError
DeleteTargetOperation = declare_record('DeleteTargetOperation', _bases=(TargetDeletionOperationABC,), kw_only=True, namespace={'deletion_guard_rules': lambda self, context: ()})
_SAFE_DECLARATION_DECORATORS = frozenset({'dataclass', 'final', 'runtime_checkable', 'total_ordering', 'unique', 'verify', 'lru_cache', 'cache', 'overload', 'deprecated', 'override'})
_SAFE_CLASS_METACLASSES = frozenset({'ABCMeta', 'type'})
_UNSAFE_REGISTRATION_METACLASSES = frozenset({'AutoRegisterMeta'})

def _simple_expr_tail_visitor(_root):
    (tail): str = ''
    def _visit(_node):
        nonlocal tail
        match _node:
            case ast.Name() as node: tail = node.id
            case ast.Attribute() as node: tail = node.attr
            case ast.Call() as node: _visit(node.func)
            case ast.Subscript() as node: _visit(node.value)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return tail

def _expr_tail_name(expr: ast.expr) -> str: return _simple_expr_tail_visitor(expr)

class _SameModuleSymbolRefVisitor(ast.NodeVisitor):
    def __init__(self, symbol_name: str, excluded_node: ast.AST) -> None:
        self._symbol_name = symbol_name
        self._excluded_node = excluded_node
        self.lines: list[int] = []
    def visit(self, node: ast.AST) -> None:
        if node is self._excluded_node: return
        super().visit(node)
    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._symbol_name: self.lines.append(node.lineno)
    def visit_Assign(self, node: ast.Assign) -> None:
        if any((_expr_tail_name(target) == '__all__' for target in node.targets)) and _dunder_all_export_collector(node.value, self._symbol_name): self.lines.append(node.lineno)
        self.generic_visit(node)

def _dunder_all_export_collector(root: ast.AST, symbol_name: str):
    _result = False
    for node in iter_ast_nodes(root, ast.Constant):
        if node.value == symbol_name: _result = True
    return _result

def _cross_module_symbol_ref_visitor(_root: ast.AST, target_module: str, symbol_name: str):
    _target_module = target_module
    _target_tail = target_module.rsplit('.', maxsplit=1)[-1]
    _symbol_name = symbol_name
    _module_aliases: set[str] = set()
    lines: list[int] = []
    def _visit(_node: ast.AST) -> None:
        match _node:
            case ast.ImportFrom():
                if (mod := (_node.module or '')) == _target_module or mod.endswith(f'.{_target_tail}') or (_node.level > 0 and (not mod or mod == _target_tail)):
                    lines.extend((_node.lineno for alias in _node.names if alias.name == _symbol_name or alias.name == '*'))
            case ast.Import(): _module_aliases.update((alias.asname or alias.name.split('.', maxsplit=1)[0] for alias in _node.names if alias.name == _target_module))
            case ast.Attribute():
                if _node.attr == _symbol_name and _expr_tail_name(_node.value) in _module_aliases | {_target_tail}: lines.append(_node.lineno)
                visit_children(_node, _visit)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return lines

def _declaration_header_inspector(_root):
    (unsafe_decorators): list[str] = []
    (unsafe_metaclasses): list[str] = []
    def _record_decorators(decorators: Sequence[ast.expr]) -> None: unsafe_decorators.extend((dec_name or ast.unparse(dec) for dec in decorators if (dec_name := _expr_tail_name(dec)) not in _SAFE_DECLARATION_DECORATORS))
    def _visit(_node):
        match _node:
            case ast.ClassDef() as node:
                _record_decorators(node.decorator_list)
                unsafe_metaclasses.extend((meta_name or ast.unparse(kw.value) for kw in node.keywords if kw.arg == 'metaclass' and (meta_name := _expr_tail_name(kw.value)) not in _SAFE_CLASS_METACLASSES))
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node: _record_decorators(node.decorator_list)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (unsafe_decorators, unsafe_metaclasses)

def _check_declaration_registration_effects(target_node: ast.AST, target_qualname: str, target_symbol: str, snapshot: CodemodSourceSnapshot) -> None:
    _inspector_unsafe_decorators, _inspector_unsafe_metaclasses = _declaration_header_inspector(target_node)
    unsafe_decorators = _inspector_unsafe_decorators
    unsafe_metaclasses = _inspector_unsafe_metaclasses
    if unsafe_decorators:
        raise NeedsInput(f"`{target_qualname}` has decorator(s) {', '.join((f'@{name}' for name in dict.fromkeys(unsafe_decorators)))} that may have registration or runtime side effects; verify no registry depends on it or use `DeleteTargetOperation` explicitly", NeededInput.PROOF)
    if unsafe_metaclasses: raise NeedsInput(f"`{target_qualname}` declares custom metaclass `{', '.join(dict.fromkeys(unsafe_metaclasses))}` which may have registration side effects", NeededInput.PROOF)
    if (target_indexed := (overlap_index := snapshot.overlap_class_index).classes_by_symbol.get(target_symbol)) is None: return
    visited: set[str] = set()
    frontier = list(target_indexed.resolved_base_symbols)
    while frontier:
        if (base_sym := frontier.pop()) in visited: continue
        visited.add(base_sym)
        NeedsInput.fail_if(base_sym.rsplit('.', maxsplit=1)[-1] in _UNSAFE_REGISTRATION_METACLASSES, f'`{target_qualname}` inherits registration base `{base_sym}` which may register subclasses at class-creation time', NeededInput.PROOF)
        if (base_cls := overlap_index.classes_by_symbol.get(base_sym)) is None: continue
        NeedsInput.fail_if(base_cls.declares_autoregister_meta or base_cls.is_registration_authority, f'`{target_qualname}` inherits registration authority `{base_sym}` (potential class-creation registration side effect)', NeededInput.PROOF)
        NeedsInput.fail_if('__init_subclass__' in base_cls.method_names, f'`{target_qualname}` inherits `{base_sym}` which defines `__init_subclass__` (potential class-creation registration side effect)', NeededInput.PROOF)
        frontier.extend(base_cls.resolved_base_symbols)

def _find_declaration_references(target_node: ast.AST, target_file: str, target_module: str, target_qualname: str, target_symbol: str, snapshot: CodemodSourceSnapshot) -> tuple[str, ...]:
    refs: list[str] = []
    if (target_parsed := (parsed_by_path := {mod.file_path: mod for mod in snapshot.parsed_modules}).get(target_file)) is not None:
        same_visitor = _SameModuleSymbolRefVisitor(target_qualname, target_node)
        same_visitor.visit(target_parsed.module)
        refs.extend((f'{target_file}:{line}' for line in sorted(set(same_visitor.lines))))
    refs.extend((f'{candidate_cls.file_path}:{candidate_cls.line} (subclass {candidate_cls.qualname})' for candidate_symbol, candidate_cls in snapshot.overlap_class_index.classes_by_symbol.items() if not candidate_symbol == target_symbol if target_symbol in candidate_cls.resolved_base_symbols))
    for file_path in sorted(parsed_by_path):
        if not (file_path == target_file or target_qualname not in (other_mod := parsed_by_path[file_path]).source):
            refs.extend((f'{file_path}:{line}' for line in sorted(set(_cross_module_symbol_ref_visitor(other_mod.module, target_module, target_qualname)))))
    return tuple(dict.fromkeys(refs))
_SAFE_PURE_BINDING_CALLS = frozenset({'frozenset', 'tuple', 'set', 'list', 'dict', 'slice', 'complex', 'bytes', 'range', 'TypeVar', 'ParamSpec', 'TypeVarTuple', 'NewType', 're.compile'})

def _call_dotted_name(func: ast.expr) -> str: return dotted if (dotted := ast.unparse(func)) and all((part.isidentifier() for part in dotted.split('.'))) else ''

class _ModuleBindingPurityVisitor(ast.NodeVisitor):
    def __init__(self, qualname: str) -> None: self._qualname = qualname
    def _reject_effect(self, node: ast.AST) -> None: raise NeedsInput(f'`{self._qualname}` initializer contains `{type(node).__name__}` with potential side effects', NeededInput.PROOF)
    def visit_Await(self, node: ast.Await) -> None: self._reject_effect(node)
    def visit_Yield(self, node: ast.Yield) -> None: self._reject_effect(node)
    def visit_YieldFrom(self, node: ast.YieldFrom) -> None: self._reject_effect(node)
    def visit_NamedExpr(self, node: ast.NamedExpr) -> None: self._reject_effect(node)
    def visit_Call(self, node: ast.Call) -> None:
        if (callee := _call_dotted_name(node.func)) not in _SAFE_PURE_BINDING_CALLS:
            raise NeedsInput(f'`{self._qualname}` initializer calls `{callee or ast.unparse(node.func)}(...)` which may have import-time side effects', NeededInput.PROOF)
        self.generic_visit(node)

def _top_level_binding_collector(_roots: Iterable[ast.AST], target_file: str, qualname: str):
    _target_file = target_file
    _qualname = qualname
    matches: list[tuple[ast.stmt, ast.expr | None]] = []
    for _node in _roots:
        match _node:
            case ast.Assign():
                if not any((_qualname in re.findall('\\b[A-Za-z_]\\w*\\b', ast.unparse(target)) for target in _node.targets)): continue
                if len(_node.targets) != 1 or ast.unparse(_node.targets[0]) != _qualname:
                    raise NeedsInput(f'`{_qualname}` is bound in a multi-target assignment at {_target_file}:{_node.lineno}; split or edit it directly', NeededInput.PROOF)
                matches.append((_node, _node.value))
            case ast.AnnAssign():
                if ast.unparse(_node.target) == _qualname: matches.append((_node, _node.value))
            case ast.TypeAlias():
                if _node.name.id == _qualname: matches.append((_node, _node.value))
    return matches

def _find_module_binding_statement(module_body: Sequence[ast.stmt], target_file: str, qualname: str) -> tuple[ast.stmt, ast.expr | None] | None:
    if not (collector := _top_level_binding_collector(module_body, target_file, qualname)): return None
    if len(collector) > 1: raise NeedsInput(f'`{qualname}` has {len(collector)} top-level bindings in {target_file}; delete_unused_declaration requires a single unambiguous binding', NeededInput.PROOF)
    return collector[0]

@dataclass(frozen=True, kw_only=True)
class DeleteUnusedDeclarationOperation(DeleteTargetOperation):
    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = CodemodSourceDependencyScope.REPOSITORY
    def _delete_module_level_binding(self, context: CodemodSelectorContext, target_file: str, qualname: str) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if('.' in qualname, f'delete_unused_declaration requires a module-level declaration; got {qualname!r} (use `delete-member` for class members)', NeededInput.PROOF)
        snapshot = context.execution_snapshot()
        parsed_by_path = {mod.file_path: mod for mod in snapshot.parsed_modules}
        if (target_parsed := (parsed_by_path.get(target_file) or parsed_by_path.get(str(Path(target_file).resolve())))) is None:
            raise ValueError(f'Source rewrite target {qualname!r} in {target_file!r} did not resolve to a parsed module in snapshot')
        if (binding := _find_module_binding_statement(target_parsed.module.body, target_parsed.file_path, qualname)) is None:
            raise ValueError(f'Source rewrite target {qualname!r} in {target_parsed.file_path!r} did not resolve to a top-level class, function, constant, or type alias')
        stmt, value_expr = binding
        if value_expr is not None: _ModuleBindingPurityVisitor(qualname).visit(value_expr)
        if (references := _find_declaration_references(stmt, target_parsed.file_path, target_parsed.module_name, qualname, f'{target_parsed.module_name}.{qualname}', snapshot)):
            raise NeedsInput(f"`{qualname}` still has {len(references)} indexed reference(s): {', '.join(references[:5])}{(f' (+{len(references) - 5} more)' if len(references) > 5 else '')}", NeededInput.PROOF)
        return (SourceSpanDeletion.for_statement_node(file_path=target_parsed.file_path, source=context.sources_by_file_path[target_parsed.file_path], statement=stmt, rationale=self.rationale or f'Delete unused module-level declaration {qualname!r}.'), *prune_imports_for_removed_statements(snapshot, ((target_parsed.file_path, stmt),), rationale_for_name=lambda bound_name: f'Remove import {bound_name!r} whose only reader was deleted.'))
    def source_edits(self, context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        if (target_identifier := self.target.optional_target_id(context.source_index)) is None:
            target_file = self.target.file_path
            qualname = self.target.qualname
            if target_file is not None and qualname is not None: return self._delete_module_level_binding(context, target_file, qualname)
        target_identifier, digest = self.target_digest(context)
        if '.' in digest.qualname: raise NeedsInput(f'delete_unused_declaration requires a module-level declaration; got {digest.qualname!r} (use `delete-member` for class members)', NeededInput.PROOF)
        target_node = context.ast_target_nodes_by_id[target_identifier]
        snapshot = context.execution_snapshot()
        target_parsed = {mod.file_path: mod for mod in snapshot.parsed_modules}.get(digest.file_path)
        target_module = target_parsed.module_name if target_parsed is not None else digest.file_path
        target_symbol = f'{target_module}.{digest.qualname}'
        _check_declaration_registration_effects(target_node, digest.qualname, target_symbol, snapshot)
        if (references := _find_declaration_references(target_node, digest.file_path, target_module, digest.qualname, target_symbol, snapshot)):
            raise NeedsInput(f"`{digest.qualname}` still has {len(references)} indexed reference(s): {', '.join(references[:5])}{(f' (+{len(references) - 5} more)' if len(references) > 5 else '')}", NeededInput.PROOF)
        return super().source_edits(context)

@dataclass(frozen=True, kw_only=True)
class EraseDeadCompatibilityOperation(TargetDeletionOperationABC):
    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = CodemodSourceDependencyScope.REPOSITORY
    forbidden_attribute_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    forbidden_call_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    def deletion_guard_rules(self, context: CodemodSelectorContext) -> tuple[ArchitectureGuardRule, ...]:
        _target_identifier, target = self.target_digest(context)
        call_names = self.forbidden_call_names or (target.qualname.rsplit('.', maxsplit=1)[-1],)
        return (ArchitectureGuardRule(rule_id=f'{target.qualname}-no-residual-compatibility-uses', constraints=tuple((constraint for constraint in (ForbiddenAttributeArchitectureGuardConstraint(self.forbidden_attribute_names), ForbiddenCallArchitectureGuardConstraint(call_names)) if constraint.names)), reason=self.rationale or 'Erase the dead compatibility path and reject residual uses.'),)

@dataclass(frozen=True, kw_only=True)
class SelectedTargetsOperation(RefactorRecipeOperation):
    selector: CodemodTargetSelector
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)
    def selected_target_ids(self, context: CodemodSelectorContext) -> tuple[str, ...]:
        target_ids = self.selector.target_ids(context)
        self.selection_count.require_actual_count(len(target_ids))
        return target_ids
DeleteSelectedTargetsOperation = declare_record('DeleteSelectedTargetsOperation', _bases=(SelectedTargetsOperation,), kw_only=True, namespace={'source_edits': lambda self, context: deleted_targets_with_their_imports(context, self.selected_target_ids(context), rationale=self.rationale)})

class _PrivateHelperReferenceProbe(ast.NodeVisitor):
    def __init__(self, target_names: frozenset[str]) -> None:
        self._target_names = target_names
        self.referenced: set[str] = set()
    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._target_names and LoadContextProbe.is_load_context(node.ctx): self.referenced.add(node.id)
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._target_names: self.referenced.add(node.attr)
        self.generic_visit(node)
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None: self.referenced.update((alias.name for alias in node.names if alias.name in self._target_names))
    def visit_Constant(self, node: ast.Constant) -> None:
        if (text := CompactValueExpression.project(node).constant_string) is not None and text in self._target_names: self.referenced.add(text)
