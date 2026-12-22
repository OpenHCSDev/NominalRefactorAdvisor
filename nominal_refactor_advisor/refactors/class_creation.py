"""What a class's creation reads when a new plain owner joins its bases.

Composing a new owner `M` adds it to a class's bases and moves the owner's
declarations out of the class body. Class keywords never change type's C3 order;
what such a move can change is what the class's creation code reads: its
metaclass chain (`__new__`, `__init__`, `__prepare__`, and the hooks a modelled
metaclass calls) and every `__init_subclass__` in its ancestry. The difference
those functions could see is exactly three facts: `bases` gains `M`; the
namespace loses the moved names; and lookups on the new class can reach the
attributes `M` binds itself.

A metaclass NRA's own dependencies define is modelled (`type`, `ABCMeta`,
`metaclass_registry.AbstractHooksMeta`, `metaclass_registry.AutoRegisterMeta`):
it reads registry names and abstract methods, so the move is invisible to it
when no moved name is a registry name and no moved statement is abstract. Scanned creation code is read: the namespace only
by constant keys that are not moved names; `bases` only by truthiness, by passing
it to `super()`, or by dispatching each base on its metaclass where a plain class
gets a constant; the new class never introspected. Anything else names the exact
expression it could not prove.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
from nominal_refactor_advisor.refactors.class_attribute_reads import ClassAttributeReaders, GlobalTypeVariableSources, _AstReadShapeVisitor
import inspect
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from abc import ABC, abstractmethod
from typing import ClassVar, Final, NoReturn
from importlib import import_module
from metaclass_registry.core import AutoRegisterMeta
from nominal_refactor_advisor.foreign_family import AssignmentStatement, AttributeAccess, ClassDefinition, FunctionDefinition, IfStatement, NameExpression, NameRead, NestedScope
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import CONDITIONAL_BRANCH_NODES, SCOPE_DECLARATION_NODES, ExpressionReference, ast_line_span
from nominal_refactor_advisor.ast_tools import AstParentIndex, ParsedModule, ParsedModuleFact, ParsedModuleSet, ParsedModuleSetFact
from nominal_refactor_advisor.class_index import CompactCallableMemberDeclaration, CompactClassMemberDeclaration, CompactIndexedClass, DefinedMemberAnswers
from nominal_refactor_advisor.class_creation_store import ABC_META, AUTO_REGISTER_PROTOCOL_NAMES, MODELLED_METACLASSES, REGISTRY_NAMES, module_callees, unwrap_cast
from nominal_refactor_advisor.class_mro import NativeMroBase, native_root_type
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.lexical_bindings import ScopeBindingCollector
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
_ITERATING_LOOP_NODES: Final = (ast.For, ast.comprehension)
_METACLASS_CREATION_HOOKS: Final = ('__new__', '__prepare__')
_PYDANTIC_COMPLETION_HOOKS: Final = ('__pydantic_init_subclass__', '__pydantic_on_complete__')
_UNSLOTTED_INSTANCE_KEYS: Final = ('__dict__', '__weakref__')

@dataclass(frozen=True)
class _ModuleAnnotationNames(ParsedModuleFact):
    names: frozenset[str]
    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleAnnotationNames:
        index = module.syntax_index
        names: set[str] = {_item for _idx, ann_assign in index.indexed_nodes_of_type(ast.AnnAssign) if ann_assign.annotation is not None for _item in AnnotationNames.spelled(ann_assign.annotation)}
        for _idx, arg_node in index.indexed_nodes_of_type(ast.arg):
            if arg_node.annotation is not None: names.update(AnnotationNames.spelled(arg_node.annotation))
        for _idx, func_node in index.indexed_nodes_of_type(ast.FunctionDef):
            if func_node.returns is not None: names.update(AnnotationNames.spelled(func_node.returns))
        for _idx, async_func_node in index.indexed_nodes_of_type(ast.AsyncFunctionDef):
            if async_func_node.returns is not None: names.update(AnnotationNames.spelled(async_func_node.returns))
        return cls(frozenset(names))

@dataclass(frozen=True)
class DirectSubclassAttributeReads(ParsedModuleSetFact):
    reads: tuple[tuple[ParsedModule, ast.Attribute], ...]
    truth_sites: frozenset[tuple[str, int, int]] = frozenset()
    custom_owners: frozenset[str] = frozenset()
    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> DirectSubclassAttributeReads:
        found: list[tuple[ParsedModule, ast.Attribute]] = []
        truth_sites: set[tuple[str, int, int]] = set()
        custom_owners: set[str] = set()
        for parsed_module in modules:
            if '__subclasses__' not in parsed_module.source: continue
            index = parsed_module.syntax_index
            bindings = parsed_module.fact(GlobalTypeVariableSources).scope_bindings
            custom_owners.update(('.'.join((parsed_module.module_name, *index.scopes[index.scope_ids[node_index]].names, declaration.name)) for node_index, declaration in index.indexed_nodes_of_type(ast.ClassDef) if '__subclasses__' in bindings[declaration]))
            for node_index, attr in index.indexed_nodes_of_type(ast.Attribute):
                if attr.attr != '__subclasses__': continue
                found.append((parsed_module, attr))
                truth_sites.update(((parsed_module.file_path, attr.lineno, attr.col_offset) for call in ExpressionReference.decoded(index.parent_node(node_index)).argumentless_calls if call.func is attr if isinstance((parent := index.parent_node(index.parent_indices[node_index])), CONDITIONAL_BRANCH_NODES) and parent.test is call))
        return cls(tuple(found), frozenset(truth_sites), frozenset(custom_owners))

@dataclass(frozen=True)
class AnnotationNames(ParsedModuleSetFact):
    names: frozenset[str]
    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> AnnotationNames: return cls(frozenset({_item for module in modules for _item in module.fact(_ModuleAnnotationNames).names}))
    @classmethod
    def spelled(cls, annotation: ast.expr, *, allow_string_ref: bool=True) -> Iterator[str]:
        match annotation:
            case ast.Name(id=name): yield name
            case ast.Constant(value=str() as text) if allow_string_ref:
                try: parsed = ast.parse(text, mode='eval').body
                except SyntaxError: return
                else:
                    yield from cls.spelled(parsed, allow_string_ref=True)
            case ast.Subscript(value=value, slice=slice_expr):
                yield from cls.spelled(value, allow_string_ref=False)
                if isinstance(value, ast.Name) and value.id == 'Literal' or (isinstance(value, ast.Attribute) and value.attr == 'Literal'): return
                if (isinstance(value, ast.Name) and value.id == 'Annotated' or (isinstance(value, ast.Attribute) and value.attr == 'Annotated')) and isinstance(slice_expr, ast.Tuple) and slice_expr.elts:
                    yield from cls.spelled(slice_expr.elts[0], allow_string_ref=True)
                    for meta in slice_expr.elts[1:]: yield from cls.spelled(meta, allow_string_ref=False)
                    return
                yield from cls.spelled(slice_expr, allow_string_ref=True)
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                yield from cls.spelled(left, allow_string_ref=allow_string_ref)
                yield from cls.spelled(right, allow_string_ref=allow_string_ref)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts: yield from cls.spelled(elt, allow_string_ref=allow_string_ref)
            case _:
                for child in ast.iter_child_nodes(annotation):
                    if isinstance(child, ast.expr): yield from cls.spelled(child, allow_string_ref=False)
                    elif isinstance(child, ast.keyword) and isinstance(child.value, ast.expr): yield from cls.spelled(child.value, allow_string_ref=False)

def namespace_feeds_get_type_hints_localns(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    current: ast.AST = node
    while True:
        match (parent := parents.get(current)):
            case ast.Call(func=ast.Name(id='dict'), args=[only], keywords=[]) if only is current: current = parent
            case ast.BinOp(op=ast.BitOr()): current = parent
            case ast.keyword(arg='localns'):
                match (call := parents.get(parent)):
                    case ast.Call(func=ast.Name(id='get_type_hints') | ast.Attribute(attr='get_type_hints')): return True
                return False
            case _: return False

@dataclass(frozen=True)
class _ModuleSingleBindingsFact(ParsedModuleFact):
    assigned_exprs: Mapping[str, ast.expr]
    imported_from: Mapping[str, tuple[str, str]]
    @classmethod
    def derive(cls, parsed: ParsedModule) -> _ModuleSingleBindingsFact:
        global_names: set[str] = {_item for node in ast.walk(parsed.module) if isinstance(node, ast.Global) for _item in node.names}
        assign_counts: dict[str, int] = {}
        assign_exprs: dict[str, ast.expr] = {}
        import_from_counts: dict[str, int] = {}
        import_from_targets: dict[str, tuple[str, str]] = {}
        assign_blocked: set[str] = set(global_names)
        import_blocked: set[str] = set()
        for statement in parsed.module.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=target)], value=value):
                    assign_counts[target] = assign_counts.get(target, 0) + 1
                    assign_exprs[target] = value
                    import_blocked.add(target)
                case ast.AnnAssign(target=ast.Name(id=target), value=value) if value is not None:
                    assign_counts[target] = assign_counts.get(target, 0) + 1
                    assign_exprs[target] = value
                    import_blocked.add(target)
                case ast.ImportFrom(module=str() as mod_name, names=aliases, level=0):
                    for alias in aliases:
                        bound = alias.asname or alias.name
                        import_from_counts[bound] = import_from_counts.get(bound, 0) + 1
                        import_from_targets[bound] = (mod_name, alias.name)
                        assign_blocked.add(alias.asname or alias.name.partition('.')[0])
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                    assign_blocked.add(name)
                    import_blocked.add(name)
                case _:
                    for child in ast.walk(statement):
                        match child:
                            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                                assign_blocked.add(name)
                                import_blocked.add(name)
                            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                                assign_blocked.add(name)
                                import_blocked.add(name)
                            case ast.alias(name=imported, asname=renamed): assign_blocked.add(renamed or imported.partition('.')[0])
        return cls(assigned_exprs={name: expr for name, expr in assign_exprs.items() if assign_counts[name] == 1 and name not in assign_blocked}, imported_from={name: target for name, target in import_from_targets.items() if import_from_counts[name] == 1 and name not in import_blocked})

def single_assigned_module_expr(parsed: ParsedModule, attr_name: str) -> ast.expr | None: return parsed.fact(_ModuleSingleBindingsFact).assigned_exprs.get(attr_name)

def single_assigned_module_constant_str(parsed: ParsedModule, attr_name: str) -> str | None: return expr.value if isinstance((expr := single_assigned_module_expr(parsed, attr_name)), ast.Constant) and isinstance(expr.value, str) else None

def resolve_module_expr(snapshot: CodemodSourceSnapshot, module: ParsedModule, name: str) -> tuple[ast.expr, ParsedModule] | None:
    if (direct := (bindings_fact := module.fact(_ModuleSingleBindingsFact)).assigned_exprs.get(name)) is not None: return (direct, module)
    if (imported_from := bindings_fact.imported_from.get(name)) is None: return None
    target_mod, target_attr = imported_from
    return None if (parsed := (snapshot.parsed_module_for_source_path(source_file.file_path) if (source_file := snapshot.module_import_graph.unique_source_file_for_module_name(target_mod)) is not None else InstalledModule.parsed(target_mod))) is None else None if (resolved := single_assigned_module_expr(parsed, target_attr)) is None else (resolved, parsed)

def resolve_module_constant_str(snapshot: CodemodSourceSnapshot, module: ParsedModule, name: str) -> str | None:
    if (resolved := resolve_module_expr(snapshot, module, name)) is None: return None
    expr, _ = resolved
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None

def resolve_module_call_expr(snapshot: CodemodSourceSnapshot, module: ParsedModule, expr: ast.expr) -> tuple[ast.Call, ParsedModule] | None:
    return (expr, module) if isinstance(expr, ast.Call) else (resolved[0], resolved[1]) if isinstance(expr, ast.Name) and (resolved := resolve_module_expr(snapshot, module, expr.id)) is not None and isinstance(resolved[0], ast.Call) else None

def _find_class_def_by_qualname(module: ast.Module, qualname: str) -> ast.ClassDef | None:
    parts = qualname.split('.')
    scope: Sequence[ast.stmt] = module.body
    found: ast.ClassDef | None = None
    for part in parts:
        found = None
        for stmt in scope:
            if isinstance(stmt, ast.ClassDef) and stmt.name == part:
                found = stmt
                scope = stmt.body
                break
        if found is None: return None
    return found

def single_assigned_class_constant_str(parsed: ParsedModule, class_qualname: str, attr_name: str) -> str | None:
    if (class_node := _find_class_def_by_qualname(parsed.module, class_qualname)) is None: return None
    found: str | None = None
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=target)], value=ast.Constant(value=str() as text)) if target == attr_name:
                if found is not None: return None
                found = text
            case ast.AnnAssign(target=ast.Name(id=target), value=ast.Constant(value=str() as text)) if target == attr_name:
                if found is not None: return None
                found = text
            case _:
                for child in ast.walk(stmt):
                    match child:
                        case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == attr_name:
                            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): break
                            return None
                        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) if name == attr_name: return None
    if found is None: return None
    simple_name = class_qualname.rpartition('.')[2]
    for node in ast.walk(parsed.module):
        match node:
            case ast.Attribute(value=ast.Name(id=owner), attr=attr, ctx=ast.Store() | ast.Del()) if owner == simple_name and attr == attr_name: return None
            case ast.Call(func=ast.Name(id='setattr' | 'delattr'), args=[ast.Name(id=owner), *_]) if owner == simple_name: return None
    return found

def _class_has_enum_base(class_node: ast.ClassDef) -> bool:
    for base in class_node.bases:
        match base:
            case ast.Name(id=name) if name.endswith('Enum'): return True
            case ast.Attribute(attr=name) if name.endswith('Enum'): return True
    return False

def resolve_class_constant_str(snapshot: CodemodSourceSnapshot, module: ParsedModule, expr: ast.Attribute) -> str | None:
    require_enum = False
    target_expr = expr
    if expr.attr == 'value' and isinstance(expr.value, ast.Attribute):
        target_expr = expr.value
        require_enum = True
    if (witness := snapshot.module_binding_proof.reference_or_builtin_witness_at(module, target_expr.value, line=target_expr.lineno)) is not None: qualified = witness.qualified_name
    elif isinstance(target_expr.value, ast.Name): qualified = f'{module.module_name}.{target_expr.value.id}'
    else: return None
    scanned_roots = frozenset((mod_name.split('.', 1)[0] for mod_name in snapshot.module_import_graph.known_module_names))
    def _lookup(qname: str) -> str | None:
        parts = qname.split('.')
        for split_at in range(len(parts) - 1, 0, -1):
            mod_name = '.'.join(parts[:split_at])
            cls_qual = '.'.join(parts[split_at:])
            if (target_parsed := (next((scanned for scanned in snapshot.parsed_modules if scanned.module_name == mod_name), None) or InstalledModule.parsed(mod_name))) is None or (require_enum and ((class_node := _find_class_def_by_qualname(target_parsed.module, cls_qual)) is None or not _class_has_enum_base(class_node))):
                continue
            if (found := single_assigned_class_constant_str(target_parsed, cls_qual, target_expr.attr)) is not None: return found
        return None
    if (found := _lookup(qualified)) is not None: return found
    mod_name, _, attr = qualified.rpartition('.')
    if mod_name and mod_name.split('.', 1)[0] not in scanned_roots:
        try:
            obj = getattr(import_module(mod_name), attr)
            canonical = f'{obj.__module__}.{obj.__qualname__}'
        except (ImportError, AttributeError): canonical = ''
        if canonical and canonical != qualified: return _lookup(canonical)
    return None

def constant_loop_key_avoids(parents: Mapping[ast.AST, ast.AST], node: ast.Name, avoided: frozenset[str]) -> bool:
    def _literal_avoided_strings(expr: ast.expr) -> bool:
        match expr:
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts) if elts: return all((isinstance(elt, ast.Constant) and isinstance(elt.value, str) and (elt.value not in avoided) for elt in elts))
        return False
    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in reversed(current.generators):
                if isinstance(generator.target, ast.Name) and generator.target.id == node.id: return _literal_avoided_strings(generator.iter)
        elif isinstance(current, ast.For):
            if isinstance(current.target, ast.Name) and current.target.id == node.id:
                return not any((isinstance(other, ast.Name) and other.id == node.id and isinstance(other.ctx, (ast.Store, ast.Del)) and (other is not current.target) for other in ast.walk(current))) and _literal_avoided_strings(current.iter)
        elif isinstance(current, NestedScope.members): return False
        current = parents.get(current)
    return False

def resolve_constant_str_expr(snapshot: CodemodSourceSnapshot, module: ParsedModule, expr: ast.expr) -> str | None:
    match expr:
        case ast.Constant(value=str() as text): return text
        case ast.Name(id=name): return resolve_module_constant_str(snapshot, module, name)
        case ast.Attribute(): return resolve_class_constant_str(snapshot, module, expr)
    return None

HEADER_BASES = '__orig_bases__'

"""The one name under which a class's own namespace holds its header's bases:
creation sets it when a base is subscripted."""

ORDER_READERS = frozenset(('dataclasses.dataclass', 'dataclasses.fields', 'builtins.dir', 'inspect.get_annotations', 'annotationlib.get_annotations', '_abc._abc_init', 'abc._abc_init'))

"""Functions of a class that read the classes of its order and their own bodies,
never the bases its header lists."""

PYDANTIC_MODEL_METACLASS = 'pydantic._internal._model_construction.ModelMetaclass'
PYDANTIC_BASE_MODEL = 'pydantic.main.BaseModel'
PYDANTIC_RESERVED_NAMES = frozenset(('model_config', 'Config', 'model_post_init', '__hash__', '__init__', '__new__', '__annotations__', '__annotate__', '__class_vars__', '__private_attributes__', '__pydantic_fields__', '__pydantic_decorators__', '__pydantic_computed_fields__', '__pydantic_generic_metadata__', '__pydantic_parent_namespace__', '__pydantic_complete__', '__pydantic_custom_init__', '__pydantic_post_init__', '__pydantic_setattr_handlers__', '__pydantic_init_subclass__', '__pydantic_on_complete__', 'model_fields', 'model_computed_fields', '__slots__'))
INTROSPECTION = frozenset(('__mro__', '__bases__', '__orig_bases__', '__dict__', '__annotations__', '__annotate__', 'mro'))
"""Attributes that show a class's bases or own body, which the move changes."""
CONSTRUCTION_NAMES = frozenset(('__init__', '__new__', '__signature__', '__annotations__', '__annotate__', '__dataclass_fields__', '__dataclass_params__'))
"""What decides the parameters a call to a class binds, once its declarations are read."""
SUPER_CREATION = frozenset(('__new__', '__init__', '__init_subclass__', '__prepare__'))
CREATION_METHODS = frozenset(('__new__', '__init__', '__prepare__'))
DEPTH = 6
REFERENCE_STORES: dict[type, frozenset[str]] = {list: frozenset(('append', 'insert')), set: frozenset(('add',)), dict: frozenset(('setdefault',))}

"""The builtin container methods that keep an argument by reference and run
nothing of it but its type's `__hash__` and `__eq__`: storing a class there
changes nothing a call to it binds. The builtins' surface does not say which
methods call their arguments, so this table declares it."""

BUILTIN_CONTAINERS = {f'builtins.{kind.__name__}': kind for kind in REFERENCE_STORES}
FunctionDecorator = declare_record('FunctionDecorator', [('returns', 'type | None'), ('stores', 'frozenset[str]', frozenset())])
FUNCTION_DECORATORS = {'abc.abstractmethod': FunctionDecorator(None, frozenset(('__isabstractmethod__',))), 'builtins.classmethod': FunctionDecorator(classmethod), 'builtins.staticmethod': FunctionDecorator(staticmethod), 'builtins.property': FunctionDecorator(property), 'functools.cached_property': FunctionDecorator(cached_property), 'typing.final': FunctionDecorator(None, frozenset(('__final__',))), 'typing.override': FunctionDecorator(None, frozenset(('__override__',)))}

"""The decorators whose result NRA knows: the attributes a value they build
from a plain function has are its type's and the ones they store."""

@dataclass(frozen=True)
class FunctionReference:
    node: ast.AST
    parents: AstParentIndex
    def decorates(self) -> bool:
        match self.parents.get(self.node):
            case ast.FunctionDef(decorator_list=decorators) | ast.AsyncFunctionDef(decorator_list=decorators) | ast.ClassDef(decorator_list=decorators): return any((decorator is self.node for decorator in decorators))
        return False
    def called_to_decorate(self) -> bool:
        match self.parents.get(self.node):
            case ast.Call(func=func) as call if func is self.node: return FunctionReference(call, self.parents).decorates()
        return False
    def returned_by(self, factory: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        match self.parents.get(self.node):
            case ast.Return(value=value) as statement if value is self.node: return any((own is statement for own in factory.body))
        return False
    def exported(self) -> bool:
        sequence = self.parents.get(self.node)
        match (sequence, self.parents.get(sequence) if sequence is not None else None):
            case [ast.List() | ast.Tuple(), ast.Assign(targets=[ast.Name(id='__all__')], value=value) | ast.AugAssign(target=ast.Name(id='__all__'), value=value) | ast.AnnAssign(target=ast.Name(id='__all__'), value=value)]:
                return value is sequence
        return False

def declared_names(statement: ast.stmt) -> frozenset[str]:
    return frozenset((statement.name,)) if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) else frozenset((statement.target.id,)) if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) else frozenset((target.id for target in statement.targets if isinstance(target, ast.Name))) if isinstance(statement, ast.Assign) else frozenset()

def installed_class_node(indexed: CompactIndexedClass, *, repo_root: Path | None=None) -> ast.ClassDef:
    if (parsed := InstalledModule.parsed(indexed.module_name, repo_root=repo_root)) is None and repo_root is None and ((inferred_root := DeclaredRoot.enclosing_repo_root(Path(indexed.file_path))) is not None):
        parsed = InstalledModule.parsed(indexed.module_name, repo_root=inferred_root)
    body: list[ast.stmt] = [] if parsed is None else parsed.module.body
    node: ast.ClassDef | None = None
    for name in indexed.qualname.split('.'):
        if (node := next((statement for statement in body if isinstance(statement, ast.ClassDef) and statement.name == name), None)) is None:
            raise NeedsInput(f'{indexed.file_path}:{indexed.line} `{indexed.qualname}` has no declaration NRA can read', NeededInput.PROOF)
        body = node.body
    assert node is not None
    return node

class Role(ABC):
    iteration: ClassVar[str]
    'What iterating a value in this role reads, when the role yields nothing.'
    parameter_names: ClassVar[tuple[str, ...]] = ()
    'Modelled metaclass-hook parameter names bound to this role.'
    @abstractmethod
    def require(self, reads: CreationReads, node: ast.Name, parent: ast.AST | None) -> None: raise NotImplementedError
    def element(self, reads: CreationReads, loop: ast.For | ast.comprehension) -> Role | None: return reads.iterated(loop, self)

NamespaceRole = declare_member('NamespaceRole', (Role,), iteration='iterates the class namespace, moved names included', parameter_names=('attrs', 'namespace'), require=lambda self, reads, node, parent: (reads.require_namespace(node, parent), None)[1])
BasesRole = declare_member('BasesRole', (Role,), iteration="iterates the class's bases", parameter_names=('bases',), require=lambda self, reads, node, parent: (reads.require_bases(node, parent), None)[1], element=lambda self, reads, loop: BASE)
BaseRole = declare_member('BaseRole', (Role,), iteration='iterates a base of the class', require=lambda self, reads, node, parent: (reads.require_base(node, parent), None)[1])
NewClassRole = declare_member('NewClassRole', (Role,), iteration='iterates the new class', parameter_names=('cls', 'new_class'), require=lambda self, reads, node, parent: (reads.require_new_class(node, parent), None)[1])
NAMESPACE = NamespaceRole()
BASES = BasesRole()
BASE = BaseRole()
NEW_CLASS = NewClassRole()
_IMPLICIT_VALUES = (str, int, tuple, dict, frozenset, type(None), types.FunctionType, types.GetSetDescriptorType, types.MemberDescriptorType, types.BuiltinFunctionType, types.WrapperDescriptorType, types.MethodDescriptorType, types.ClassMethodDescriptorType)

"""The types of what class creation binds by itself (`__module__`, `__doc__`,
`__dict__`, slot descriptors, a dataclass's generated methods) and of what a
native base's namespace holds."""

MroWalk = declare_record('MroWalk', [('before', 'tuple[str, ...]'), ('after', 'tuple[str, ...]'), ('composer', 'str'), ('deleted', 'frozenset[str]')], namespace={'unmoved': classmethod(lambda cls, ancestry: cls((order := tuple((indexed.symbol for indexed in ancestry))), order, order[0] if order else '', frozenset()))})
CreationCode = declare_record('CreationCode', [('node', 'ast.FunctionDef | ast.AsyncFunctionDef'), ('location', 'str'), ('owner', 'CompactIndexedClass | None'), ('is_method', 'bool', True), ('parsed_module', 'ParsedModule | None', None)])
BuiltinContainer = declare_record('BuiltinContainer', [('kind', 'type'), ('arguments', 'tuple[ast.expr, ...]'), ('owner', 'CompactIndexedClass'), ('line', 'int')])

DirectSubclassEffect = declare_member('DirectSubclassEffect', (ABC,), preserves_truth=abstractmethod(lambda self, proof: None))

UnknownDirectSubclassEffect = declare_member('UnknownDirectSubclassEffect', (DirectSubclassEffect,), preserves_truth=lambda self, proof: False)

@dataclass(frozen=True)
class ReplacementDirectSubclassEffect(DirectSubclassEffect):
    replacement: CompactIndexedClass
    def preserves_truth(self, proof: ClassCreationProof) -> bool:
        changed = proof.changed_direct_bases_for_membership()
        return False if changed is None or self.replacement.symbol == proof.composer.symbol or proof.class_index.class_for(self.replacement.symbol) is None else False if self.replacement.file_path == proof.composer.file_path and proof.class_node(self.replacement).lineno > proof.class_node(proof.composer).lineno else changed <= frozenset(self.replacement.resolved_base_symbols)

@dataclass(frozen=True)
class ClassCreationProof:
    snapshot: CodemodSourceSnapshot
    composer: CompactIndexedClass
    ancestry: tuple[CompactIndexedClass, ...]
    owner_name: str
    moved: frozenset[str]
    abstract_moved: frozenset[str]
    walk: MroWalk
    direct_subclass_effect: DirectSubclassEffect = field(default_factory=UnknownDirectSubclassEffect, kw_only=True)
    @classmethod
    def composing(cls, snapshot: CodemodSourceSnapshot, composer: CompactIndexedClass, ancestry: tuple[CompactIndexedClass, ...], owners: tuple[tuple[str, ast.ClassDef], ...], walk: MroWalk) -> ClassCreationProof:
        statements = tuple((statement for _name, node in owners for statement in node.body))
        return cls(snapshot, composer, ancestry, ' + '.join((name for name, _node in owners)), frozenset((name for statement in statements for name in declared_names(statement))), frozenset((statement.name for statement in statements if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and any((ast.unparse(decorator).endswith('abstractmethod') for decorator in statement.decorator_list)))), walk)
    def require_unchanged(self) -> None:
        reserved = sorted(self.moved & REGISTRY_NAMES)
        autoregister_protocol_only = any((indexed.declares_autoregister_meta for indexed in (self.composer, *self.ancestry))) and '__registry__' not in self.moved and (frozenset(reserved) <= AUTO_REGISTER_PROTOCOL_NAMES)
        if reserved and (not autoregister_protocol_only): raise NeedsInput(f"`{self.owner_name}` would take {reserved}, which `{self.composer.qualname}`'s creation reads to register it", NeededInput.PROOF)
        if self.abstract_moved: raise NeedsInput(f"`{self.owner_name}` would take abstract {sorted(self.abstract_moved)}, which `{self.composer.qualname}`'s creation reads", NeededInput.PROOF)
        if not self.bases_unchanged(): self.require_no_ancestor_direct_subclass_reads()
        for code, roles in self.creation_code():
            if code.owner is not None and code.owner.symbol == PYDANTIC_MODEL_METACLASS: self.require_pydantic_model_metaclass_unchanged(code)
            else:
                if code.owner is not None and code.owner.symbol == 'metaclass_registry.declared_family.FamilyMeta' and False: continue
                self.reads(code, roles).require()
    def require_no_ancestor_direct_subclass_reads(self) -> None:
        family_symbols = frozenset((self.composer.symbol, *(indexed.symbol for indexed in self.ancestry)))
        changed = self.changed_direct_bases_for_membership()
        affected_ancestors = changed if changed is not None else frozenset((indexed.symbol for indexed in self.ancestry))
        proof = self.snapshot.module_binding_proof
        for indexed in self.ancestry: self._require_ancestor_body_no_subclasses_reads(indexed, family_symbols)
        for parsed_module, attr in self.snapshot.module_set.fact(DirectSubclassAttributeReads).reads:
            if (witness := proof.reference_or_builtin_witness_at(parsed_module, attr.value, line=attr.lineno)) is not None and witness.qualified_name in affected_ancestors:
                if self._subclass_read_unchanged(parsed_module, attr): continue
                raise NeedsInput(f"{parsed_module.file_path}:{attr.lineno} `{ast.unparse(attr)}` reads direct subclasses of `{witness.qualified_name.rpartition('.')[2]}`, and changing `{self.composer.qualname}`'s direct bases ({self.owner_name}) changes direct-subclass enumeration", NeededInput.PROOF)
    def require_unmodified_metaclass_lookup(self, attributes: frozenset[str]) -> None:
        watched = attributes | {'__getattribute__'}
        verdicts = self.snapshot.class_overlap_verdicts
        pending = list(self.metaclasses())
        seen: set[str] = set()
        while pending:
            if (meta := pending.pop()) in seen or meta in ('builtins.type', ABC_META): continue
            seen.add(meta)
            if (declaration := verdicts.ancestor(meta)) is None: raise NeedsInput(f'Metaclass `{meta}` has no source proving attribute lookup', NeededInput.PROOF)
            node = self.class_node(declaration)
            if watched.intersection(declaration.member_binding_names) or any((keyword.arg == 'metaclass' for keyword in node.keywords)):
                raise NeedsInput(f'Metaclass `{meta}` may intercept {sorted(attributes)!r}', NeededInput.PROOF)
            pending.extend(('.'.join(reference.resolved_parts) for reference in declaration.base_references))
    def _subclass_read_unchanged(self, module: ParsedModule, read: ast.Attribute) -> bool:
        readers = ClassAttributeReaders(self.snapshot)
        if (family := (readers.classmethod_receiver_family(module, read, read.value) or readers.annotated_family(module, read, read.value) or readers.subclass_family(module, read, read.value) or readers.annotated_iterable_family(module, read, read.value) or readers.popped_list_family(module, read, read.value) or readers.named(module, read.value))) is None or self.class_index.class_for(family) is None:
            return False
        self.require_unmodified_metaclass_lookup(frozenset({'__subclasses__'}))
        verdicts = self.snapshot.class_overlap_verdicts
        for symbol in verdicts.linearized(family):
            if NativeMroBase.for_qualified_name(symbol) is not None: continue
            if (declaration := verdicts.ancestor(symbol)) is None or '__subclasses__' in declaration.member_binding_names: return False
        reads = self.snapshot.module_set.fact(DirectSubclassAttributeReads)
        for symbol in reads.custom_owners:
            if self.class_index.class_for(symbol) is None or family in verdicts.linearized(symbol): return False
        changed = self.changed_direct_bases_for_membership()
        return True if changed is not None and all((family not in verdicts.linearized(symbol) for symbol in changed)) else False if not self.direct_subclass_effect.preserves_truth(self) else (module.file_path, read.lineno, read.col_offset) in reads.truth_sites
    def _require_ancestor_body_no_subclasses_reads(self, indexed: CompactIndexedClass, family_symbols: frozenset[str]) -> None:
        if (parsed := (self.snapshot.parsed_module_for_source_path(indexed.file_path) if (is_scanned := (self.class_index.class_for(indexed.symbol) is not None)) else InstalledModule.parsed(indexed.module_name))) is None or '__subclasses__' not in parsed.source:
            return
        class_node = self.class_node(indexed)
        proof = self.snapshot.module_binding_proof
        start_line = class_node.lineno
        end_line = class_node.end_lineno or class_node.lineno
        watched = family_symbols | {'builtins.type'}
        for _idx, attr in parsed.syntax_index.indexed_nodes_of_type(ast.Attribute):
            if attr.attr != '__subclasses__' or not start_line <= attr.lineno <= end_line or (is_scanned and (witness := proof.reference_or_builtin_witness_at(parsed, attr.value, line=attr.lineno)) is not None and (witness.qualified_name not in watched)) or self._subclass_read_unchanged(parsed, attr):
                continue
            raise NeedsInput(f"{indexed.file_path}:{attr.lineno} ancestor `{indexed.qualname}` reads `{ast.unparse(attr)}`, and changing `{self.composer.qualname}`'s direct bases ({self.owner_name}) changes direct-subclass enumeration", NeededInput.PROOF)
    def require_pydantic_model_metaclass_unchanged(self, code: CreationCode) -> None:
        if code.node.name not in _METACLASS_CREATION_HOOKS:
            self.reads(code, self.metaclass_roles(code.node)).require()
            return
        if code.node.name == '__prepare__': return
        if any((isinstance(base, ast.Subscript) for base in self.class_node(self.composer).bases)):
            raise NeedsInput(f'{code.location} `{self.composer.qualname}` subscripts a base under `ModelMetaclass`: NRA needs a proof that generic metadata stays unchanged', NeededInput.PROOF)
        for indexed in self.ancestry:
            if indexed.symbol == PYDANTIC_BASE_MODEL: continue
            for hook_name in _PYDANTIC_COMPLETION_HOOKS:
                if (hook := self.method(indexed, hook_name)) is not None: self.reads(hook, {self.first_parameter(hook.node): NEW_CLASS}).require()
        if not self.moved: raise NeedsInput(f'{code.location} `ModelMetaclass.__new__` runs on `{self.composer.qualname}`: NRA needs a proof that `{self.owner_name}` leaves it unchanged', NeededInput.PROOF)
        if (bad_moved := sorted((name for name in self.moved if name in PYDANTIC_RESERVED_NAMES or name.startswith('_')))):
            raise NeedsInput(f'{code.location} moving {bad_moved} from `{self.composer.qualname}` may affect `ModelMetaclass` fields, config, or private attributes', NeededInput.PROOF)
        for name, statement in self.own_bindings(self.composer.symbol, composed=False):
            if name not in self.moved: continue
            if not self._statement_is_plain_callable(self.composer, statement):
                raise NeedsInput(f'{code.location} moving non-callable or custom-decorated `{name}` from `{self.composer.qualname}` may change `ModelMetaclass` schema or decorators', NeededInput.PROOF)
        for statement in self.runtime_body(self.composer, self.class_node(self.composer).body):
            if isinstance(statement, ast.AnnAssign) and declared_names(statement) & self.moved:
                raise NeedsInput(f'{code.location} moving annotated field `{sorted(declared_names(statement) & self.moved)}` from `{self.composer.qualname}` may change `ModelMetaclass` fields', NeededInput.PROOF)
        if not (before_set := frozenset(self.walk.before)).issubset(frozenset(self.walk.after)):
            raise NeedsInput(f'{code.location} `{self.composer.qualname}` drops bases from MRO under `ModelMetaclass`', NeededInput.PROOF)
        for symbol in self.walk.after:
            if symbol in before_set: continue
            if symbol == 'typing.Generic' or native_root_type(symbol) is not None:
                raise NeedsInput(f'{code.location} gaining `{symbol}` on `{self.composer.qualname}` may change `ModelMetaclass` metadata', NeededInput.PROOF)
            if (gained_node := self.class_node((gained := self.walked(symbol)))).decorator_list:
                raise NeedsInput(f'{code.location} gained base `{gained.qualname}` has decorators under `ModelMetaclass`', NeededInput.PROOF)
            for keyword in gained_node.keywords:
                if keyword.arg not in ('declared_name', 'affix', 'discovery_package'):
                    raise NeedsInput(f'{code.location} gained base `{gained.qualname}` passes `{keyword.arg}` keyword to `ModelMetaclass`', NeededInput.PROOF)
            if not gained.base_references_are_complete: raise NeedsInput(f'{code.location} gained base `{gained.qualname}` has unresolved bases under `ModelMetaclass`', NeededInput.PROOF)
            for ref in gained.base_references:
                if (ref_sym := ref.qualified_name) in before_set or ((native := native_root_type(ref_sym)) is not None and ref_sym != 'typing.Generic' and ('model_config' not in vars(native)) and ('Config' not in vars(native))):
                    continue
                raise NeedsInput(f'{code.location} gained base `{gained.qualname}` adds base `{ref_sym}` outside existing MRO under `ModelMetaclass`', NeededInput.PROOF)
            for statement in self.runtime_body(gained, gained_node.body):
                if isinstance(statement, ast.AnnAssign): raise NeedsInput(f'{code.location} gained base `{gained.qualname}` declares annotated field under `ModelMetaclass`', NeededInput.PROOF)
                if isinstance(statement, ast.Pass) or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)): continue
                if not self._statement_is_plain_callable(gained, statement): raise NeedsInput(f'{code.location} gained base `{gained.qualname}` binds non-callable member under `ModelMetaclass`', NeededInput.PROOF)
                bound_names = declared_names(statement)
                if any((n in PYDANTIC_RESERVED_NAMES or n.startswith('_') for n in bound_names)):
                    raise NeedsInput(f'{code.location} gained base `{gained.qualname}` binds reserved/private {sorted(bound_names)} under `ModelMetaclass`', NeededInput.PROOF)
    def reads(self, code: CreationCode, roles: dict[str, Role]) -> CreationReads: return CreationReads(self, code, roles)
    def bases_unchanged(self) -> bool: return False
    def changed_direct_bases_for_membership(self) -> frozenset[str] | None: return None
    @classmethod
    def dropping(cls, snapshot: CodemodSourceSnapshot, composer: CompactIndexedClass, ancestry: tuple[CompactIndexedClass, ...], dropped: tuple[str, ...]) -> ClassCreationProof:
        return BaseDropCreationProof(snapshot, composer, ancestry, ' + '.join((f"`{symbol.rpartition('.')[2]}`" for symbol in dropped)), frozenset(), frozenset(), MroWalk.unmoved(ancestry), dropped)
    @classmethod
    def rebasing(cls, snapshot: CodemodSourceSnapshot, composer: CompactIndexedClass, ancestry: tuple[CompactIndexedClass, ...], dropped: tuple[str, ...], replacement: CompactIndexedClass) -> ClassCreationProof:
        return replace(cls.dropping(snapshot, composer, ancestry, dropped), direct_subclass_effect=ReplacementDirectSubclassEffect(replacement))
    @classmethod
    def constructing(cls, snapshot: CodemodSourceSnapshot, composer: CompactIndexedClass, ancestry: tuple[CompactIndexedClass, ...]) -> ClassCreationProof: return cls(snapshot, composer, ancestry, composer.qualname, CONSTRUCTION_NAMES, frozenset(), MroWalk.unmoved(ancestry))
    def require_construction_kept(self) -> None:
        for indexed in self.ancestry:
            if not indexed.class_decorators_are_promotion_safe:
                raise NeedsInput(f'{indexed.file_path}:{indexed.line} `{indexed.qualname}` is decorated by code that may replace what a call binds: NRA needs a proof of its parameters', NeededInput.PROOF)
        for metaclass in self.metaclasses():
            for indexed in self.metaclass_ancestry(metaclass):
                if (call := self.method(indexed, '__call__')) is not None:
                    raise NeedsInput(f'{call.location} metaclass `{indexed.qualname}` defines `__call__`, which decides what a call to `{self.composer.qualname}` binds', NeededInput.PROOF)
        for code, roles in self.creation_code(): ConstructionReads(self, code, roles).require()
    def creation_code(self) -> Iterator[tuple[CreationCode, dict[str, Role]]]:
        for indexed in self.ancestry:
            if (hook := self.method(indexed, '__init_subclass__')) is not None: yield (hook, {self.first_parameter(hook.node): NEW_CLASS})
        for metaclass in self.metaclasses():
            for code in self.metaclass_code(metaclass): yield (code, self.metaclass_roles(code.node))
    class_index = AliasProperty('snapshot.class_overlap_verdicts.class_index')
    def carriers(self, order: tuple[str, ...], composed: bool, attributes: frozenset[str], stored: frozenset[str]) -> tuple[str, ...]:
        found: dict[str, bool] = {}
        for symbol in order:
            if native_root_type(symbol) is not None: continue
            indexed = self.walked(symbol)
            for name, statement in self.own_bindings(symbol, composed): found.setdefault(name, self.may_carry(indexed, statement, attributes, stored))
        return tuple((name for name, carries in found.items() if carries))
    def walked(self, symbol: str) -> CompactIndexedClass:
        if (indexed := self.snapshot.class_overlap_verdicts.ancestor(symbol)) is None:
            raise NeedsInput(f"`{symbol}` has no declaration NRA can read, and the walk of `{self.composer.qualname}`'s MRO reads its names", NeededInput.PROOF)
        return indexed
    def own_bindings(self, symbol: str, composed: bool) -> Iterator[tuple[str, ast.stmt]]:
        indexed = self.walked(symbol)
        for statement in self.runtime_body(indexed, self.class_node(indexed).body):
            if not (names := declared_names(statement)) and (not (isinstance(statement, (ast.Pass, ast.ClassDef)) or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)))):
                raise NeedsInput(f"{indexed.file_path}:{statement.lineno} `{indexed.qualname}` binds names a statement decides, which the walk of `{self.composer.qualname}`'s MRO reads: NRA needs a proof of the order it binds them", NeededInput.PROOF)
            if isinstance(statement, ast.ClassDef): names = frozenset((statement.name,))
            if isinstance(statement, ast.AnnAssign) and (not optional_values(statement)): continue
            for name in names:
                if not (composed and symbol == self.walk.composer and (name in self.walk.deleted)): yield (name, statement)
    def runtime_body(self, indexed: CompactIndexedClass, body: list[ast.stmt]) -> Iterator[ast.stmt]:
        for statement in body:
            if isinstance(statement, ast.If) and self.resolved(indexed, statement.test, statement.lineno) in ('typing.TYPE_CHECKING', 'typing_extensions.TYPE_CHECKING'):
                yield from self.runtime_body(indexed, statement.orelse)
            else: yield statement
    def binders(self, order: tuple[str, ...], composed: bool, name: str) -> tuple[str, ...]: return tuple((symbol for symbol in order if (name in vars(native) if (native := native_root_type(symbol)) is not None else any((bound == name for bound, _ in self.own_bindings(symbol, composed))))))
    def is_subclass_of(self, symbol: str, target_symbol: str) -> bool:
        if symbol == target_symbol: return True
        target_native = native_root_type(target_symbol)
        if (native := native_root_type(symbol)) is not None: return target_native is not None and issubclass(native, target_native)
        pending = [symbol]
        visited: set[str] = set()
        while pending:
            if (current_sym := pending.pop()) in visited: continue
            visited.add(current_sym)
            if current_sym == target_symbol: return True
            if (current_native := native_root_type(current_sym)) is not None:
                if target_native is not None and issubclass(current_native, target_native): return True
                continue
            if not (indexed := self.walked(current_sym)).base_references_are_complete:
                raise NeedsInput(f'`{indexed.qualname}` has unresolved bases, so NRA cannot prove whether it subclasses `{target_symbol}`', NeededInput.PROOF)
            for reference in indexed.base_references:
                if (base_sym := reference.qualified_name) == target_symbol: return True
                if (base_native := native_root_type(base_sym)) is not None:
                    if target_native is not None and issubclass(base_native, target_native): return True
                    continue
                if base_sym not in visited: pending.append(base_sym)
        return False
    def require_subclass_walk_kept(self, filter_symbol: str, read_attrs: frozenset[str], node: ast.AST, reads: CreationReads) -> None:
        if (moved_read := sorted(read_attrs & self.moved)): reads.refuse(node, f'reads moved attribute(s) {moved_read} off MRO subclasses')
        if (before := tuple((s for s in self.walk.before if self.is_subclass_of(s, filter_symbol)))) != (after := tuple((s for s in self.walk.after if self.is_subclass_of(s, filter_symbol)))):
            reads.refuse(node, f'visits `{filter_symbol}` subclasses {list(before)}, and {list(after)} once composed,')
    def _statement_is_plain_callable(self, indexed: CompactIndexedClass, statement: ast.stmt) -> bool: return False if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef) else all((self.resolved(indexed, decorator, decorator.lineno) in FUNCTION_DECORATORS for decorator in statement.decorator_list))
    def _binding_may_match_type(self, indexed: CompactIndexedClass, statement: ast.stmt, filter_symbol: str) -> bool:
        if not filter_symbol.startswith('builtins.'):
            if self._statement_is_plain_callable(indexed, statement): return False
            value: ast.expr | None = None
            match statement:
                case ast.Assign(value=assigned) | ast.AnnAssign(value=assigned): value = assigned
            if value is not None:
                if isinstance(value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set)): return False
                if isinstance(value, (ast.Name, ast.Attribute)) and (resolved := self.resolved(indexed, value, statement.lineno)) is not None and ((target := self.snapshot.class_overlap_verdicts.ancestor(resolved)) is not None):
                    if not target.metaclass_names: return False
                    try:
                        if all((not self.is_subclass_of(meta, filter_symbol) for meta in target.metaclass_names)): return False
                    except NeedsInput: pass
        return True
    def _type_filtered_bindings(self, order: tuple[str, ...], composed: bool, filter_symbol: str) -> tuple[tuple[str, str], ...]:
        matches: list[tuple[str, str]] = []
        for symbol in order:
            if native_root_type(symbol) is not None: continue
            indexed = self.walked(symbol)
            matches.extend(((symbol, name) for name, statement in self.own_bindings(symbol, composed) if self._binding_may_match_type(indexed, statement, filter_symbol)))
        return tuple(matches)
    def type_filtered_bindings_unchanged(self, filter_symbol: str) -> bool:
        if self.walk.before == self.walk.after:
            if not self.walk.deleted or native_root_type((composer := self.walk.composer)) is not None: return True
            indexed = self.walked(composer)
            return not any((name in self.walk.deleted and self._binding_may_match_type(indexed, statement, filter_symbol) for name, statement in self.own_bindings(composer, False)))
        return self._type_filtered_bindings(self.walk.before, False, filter_symbol) == self._type_filtered_bindings(self.walk.after, True, filter_symbol)
    def require_type_filtered_dict_walk_kept(self, filter_symbol: str, node: ast.AST, reads: CreationReads) -> None:
        if self.type_filtered_bindings_unchanged(filter_symbol) or (before := self._type_filtered_bindings(tuple(reversed(self.walk.before)), False, filter_symbol)) == (after := self._type_filtered_bindings(tuple(reversed(self.walk.after)), True, filter_symbol)):
            return
        before_winners: dict[str, str] = {name: symbol for symbol, name in before}
        after_winners: dict[str, str] = {name: symbol for symbol, name in after}
        before_set = frozenset(self.walk.before)
        if list(before_winners.keys()) == list(after_winners.keys()) and all((after_winners[name] == b_owner or (b_owner == self.walk.composer and name in self.walk.deleted and (after_winners[name] not in before_set)) for name, b_owner in before_winners.items())):
            return
        reads.refuse(node, f'collects `{filter_symbol}` bindings {list(before)}, and {list(after)} once composed,')
    def require_prefixed_dict_member_walk_kept(self, prefix: str, node: ast.AST, reads: CreationReads) -> None:
        if any((auto.startswith(prefix) for auto in AUTO_CLASS_NAMESPACE_KEYS)): reads.refuse(node, f'checks `{prefix}*` in base namespaces, overlapping auto class keys')
        if (matching_moved := sorted((name for name in self.moved if name.startswith(prefix)))): reads.refuse(node, f'checks `{prefix}*` in base namespaces while moving {matching_moved}')
        def _prefixed_binders(order: tuple[str, ...], composed: bool) -> tuple[str, ...]: return tuple([symbol for symbol in order if native_root_type(symbol) is None if any((name.startswith(prefix) for name, _stmt in self.own_bindings(symbol, composed)))])
        if (before := _prefixed_binders(self.walk.before, False)) != (after := _prefixed_binders(self.walk.after, True)):
            reads.refuse(node, f'checks `{prefix}*` in base namespaces: {list(before)} before, {list(after)} once composed')
    def require_generic_origin_bases_walk_kept(self, target_symbol: str, node: ast.AST, reads: CreationReads) -> None:
        changed = self.changed_direct_bases_for_membership()
        for base in self.class_node(self.composer).bases:
            if not isinstance(base, ast.Subscript): continue
            if (origin := self.resolved(self.composer, base.value, base.lineno)) is None: reads.refuse(node, 'iterates `get_original_bases(cls)` with an unresolved subscripted base')
            if self.is_subclass_of(origin, target_symbol) and (changed is not None and origin in changed or origin not in self.walk.after): reads.refuse(node, f'drops subscripted `{target_symbol}` base `{origin}`')
    def _class_dir_keys(self, symbol: str, composed: bool) -> frozenset[str]:
        indexed = self.walked(symbol)
        class_def = self.class_node(indexed)
        keys: set[str] = {'__module__', '__doc__', '__firstlineno__', '__static_attributes__'}
        keys.update((name for name, _ in self.own_bindings(symbol, composed)))
        has_annotation = any((isinstance(statement, ast.AnnAssign) and (not (composed and symbol == self.walk.composer and declared_names(statement).issubset(self.walk.deleted))) for statement in self.runtime_body(indexed, class_def.body)))
        if '__slots__' not in keys: keys.update(_UNSLOTTED_INSTANCE_KEYS)
        if has_annotation: keys.update(('__annotations__', '__annotate_func__'))
        if any((isinstance(base, ast.Subscript) for base in class_def.bases)): keys.add('__orig_bases__')
        return frozenset(keys)
    def require_dir_kept(self, node: ast.AST, reads: CreationReads, prefixes: tuple[str, ...] | None=None) -> None:
        for symbol in self.metaclasses():
            for indexed in self.metaclass_ancestry(symbol):
                if self.method(indexed, '__dir__'): reads.refuse(node, f"lists attributes through `{indexed.qualname}`'s own `__dir__`")
        if prefixes is not None and (matching_moved := sorted((name for name in self.moved if name.startswith(prefixes)))): reads.refuse(node, f'`dir()` changes attribute set by {matching_moved}')
        if not (before_set := frozenset(self.walk.before)).issubset(frozenset(self.walk.after)): reads.refuse(node, 'drops classes from the MRO that `dir()` reads')
        gained = tuple((symbol for symbol in self.walk.after if symbol not in before_set))
        for symbol in gained:
            if (class_def := self.class_node((indexed := self.walked(symbol)))).decorator_list or class_def.keywords:
                reads.refuse(node, f'gained base `{indexed.qualname}` has decorators or class keywords affecting `dir()`')
            if not indexed.base_references_are_complete or any((NativeMroBase.for_qualified_name(ref.qualified_name) is None and ref.qualified_name != 'typing.Generic' for ref in indexed.base_references)):
                reads.refuse(node, f'gained base `{indexed.qualname}` has non-native bases affecting `dir()`')
            for name, statement in self.own_bindings(symbol, composed=True):
                if name in self.moved or self._statement_is_plain_callable(indexed, statement): continue
                match statement:
                    case ast.Assign(value=ast.Constant()) | ast.AnnAssign(value=ast.Constant()): continue
                reads.refuse(node, f'gained base `{indexed.qualname}` binds non-trivial `{name}` affecting `dir()`')
        diff = self._class_dir_keys(self.walk.composer, composed=False) ^ (self._class_dir_keys(self.walk.composer, composed=True) | frozenset().union(*(self._class_dir_keys(symbol, composed=True) for symbol in gained)))
        if prefixes is not None: diff = frozenset((key for key in diff if key.startswith(prefixes)))
        if not diff: return
        unchanged = tuple((symbol for symbol in self.walk.before if symbol != self.walk.composer))
        unresolved: list[str] = []
        for key in sorted(diff):
            if key in _UNSLOTTED_INSTANCE_KEYS:
                if any((native_root_type(symbol) is None and '__slots__' not in {name for name, _ in self.own_bindings(symbol, composed=False)} for symbol in unchanged)): continue
            elif any((key in vars(native) if (native := native_root_type(symbol)) is not None else any((bound == key for bound, _ in self.own_bindings(symbol, composed=False))) for symbol in unchanged)): continue
            unresolved.append(key)
        if unresolved: reads.refuse(node, f'`dir()` changes attribute set by {unresolved}')
    def require_isabstract_kept(self, node: ast.AST, reads: CreationReads) -> None:
        if self.abstract_moved or self.moved & frozenset(('__abstractmethods__', '__isabstractmethod__')): reads.refuse(node, 'changes abstract methods read by `inspect.isabstract()`')
        before_set = frozenset(self.walk.before)
        after_set = frozenset(self.walk.after)
        for symbol in self.walk.after:
            if symbol in before_set: continue
            if (indexed := self.walked(symbol)).abstract_method_names:
                reads.refuse(node, f'gained base `{indexed.qualname}` declares abstract methods {sorted(indexed.abstract_method_names)} read by `inspect.isabstract()`')
            if not indexed.base_references_are_complete: reads.refuse(node, f'gained base `{indexed.qualname}` has unresolved bases that may add abstract methods read by `inspect.isabstract()`')
        for symbol in self.walk.before:
            if symbol in after_set: continue
            if (indexed := self.walked(symbol)).abstract_method_names:
                reads.refuse(node, f'dropped base `{indexed.qualname}` declares abstract methods {sorted(indexed.abstract_method_names)} read by `inspect.isabstract()`')
    def require_selection_kept(self, name: str, node: ast.AST, reads: CreationReads) -> None:
        if name.startswith('__') and name.endswith('__'): reads.refuse(node, 'selects classes by a name class creation binds by itself')
        if (before := self.binders(self.walk.before, False, name)) != (after := self.binders(self.walk.after, True, name)): reads.refuse(node, f'selects {list(before)} for `{name}`, and {list(after)} once composed,')
    def may_carry(self, indexed: CompactIndexedClass, statement: ast.stmt, attributes: frozenset[str], stored: frozenset[str]) -> bool:
        match statement:
            case ast.FunctionDef(decorator_list=decorators) | ast.AsyncFunctionDef(decorator_list=decorators):
                kind: type = types.FunctionType
                carried = set(stored)
                for decorator in reversed(decorators):
                    if (modelled := self.function_decorator(indexed, decorator)) is None: return True
                    kind = modelled.returns or kind
                    carried |= modelled.stores
                return any((hasattr(kind, attribute) or attribute in carried for attribute in attributes))
            case ast.Assign(value=value) | ast.AnnAssign(value=value) if value is not None:
                try: literal = ast.literal_eval(value)
                except ValueError: return True
                return any((hasattr(literal, attribute) for attribute in attributes))
        return True
    def function_decorator(self, indexed: CompactIndexedClass, decorator: ast.expr) -> FunctionDecorator | None:
        if self.class_index.class_for(indexed.symbol) is None: return None
        match decorator:
            case ast.Name() | ast.Attribute():
                return None if (qualified := self.resolved(indexed, decorator, decorator.lineno, frozenset((name for statement in self.class_node(indexed).body for name in declared_names(statement))))) is None else FUNCTION_DECORATORS.get(qualified)
        return None
    def stored_on_functions(self, attributes: frozenset[str]) -> frozenset[str]:
        stored: set[str] = set()
        for module in self.snapshot.parsed_modules:
            if not any((attribute in module.source for attribute in attributes)): continue
            parents = module.syntax_index.parent_index
            for node in ast.walk(module.module):
                match node:
                    case ast.Attribute(value=subject, attr=str(attribute), ctx=ast.Store()) | ast.Call(func=ast.Name(id='setattr'), args=[subject, ast.Constant(value=str(attribute)), *_]) | ast.Subscript(value=ast.Attribute(value=subject, attr='__dict__') | ast.Call(func=ast.Name(id='vars'), args=[subject]), slice=ast.Constant(value=str(attribute)), ctx=ast.Store()) if attribute in attributes and (not self.decorated_parameter(subject, parents)):
                        stored.add(attribute)
        return frozenset(stored)
    def decorated_parameter(self, subject: ast.expr, parents: AstParentIndex) -> bool:
        if (function := parents.enclosing_function(subject)) is None: return False
        ancestors = parents.ancestors(subject)
        within = (subject, *ancestors[:ancestors.index(function)])
        if any((isinstance(node, ast.Lambda) for node in within)) or not any((statement is within[-1] for statement in function.body)): return False
        match (subject, function):
            case [ast.Name(id=parameter), ast.FunctionDef(decorator_list=[]) | ast.AsyncFunctionDef(decorator_list=[])] if parameter == self.first_parameter(function): pass
            case _: return False
        for node in ast.walk(function):
            match node:
                case ast.Name(id=name, ctx=ast.Store() | ast.Del()) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) | ast.ExceptHandler(name=str(name)) | ast.MatchAs(name=str(name)) | ast.MatchStar(name=str(name)) | ast.MatchMapping(rest=str(name)) if name == parameter and node is not function:
                    return False
                case ast.alias(name=imported, asname=renamed) if (renamed or imported.partition('.')[0]) == parameter: return False
                case ast.Global(names=names) | ast.Nonlocal(names=names) if parameter in names: return False
        uses = tuple(self.uses(function.name))
        if all((use.decorates() for use in uses)): return True
        match parents.get(function):
            case ast.FunctionDef(decorator_list=[]) | ast.AsyncFunctionDef(decorator_list=[]) as factory:
                return all((use.returned_by(factory) for use in uses)) and all((use.called_to_decorate() for use in self.uses(factory.name)))
        return False
    def uses(self, name: str) -> Iterator[FunctionReference]:
        for module in self.snapshot.parsed_modules:
            if name not in module.source: continue
            parents = module.syntax_index.parent_index
            for node in ast.walk(module.module):
                reference = FunctionReference(node, parents)
                match node:
                    case ast.Name(id=found) | ast.Attribute(attr=found) if found == name: yield reference
                    case ast.alias(name=found, asname=str(renamed)) if found.rpartition('.')[2] == name and renamed != name: yield reference
                    case ast.Constant(value=str(found)) if found == name and (not reference.exported()): yield reference
    def require_walk_kept(self, attributes: frozenset[str], node: ast.AST, reads: CreationReads) -> None:
        if any((hasattr(kind, attribute) for kind in _IMPLICIT_VALUES for attribute in attributes)): reads.refuse(node, 'reads an attribute what class creation binds by itself may have')
        stored = self.stored_on_functions(attributes)
        if (before := self.carriers(self.walk.before, False, attributes, stored)) != (after := self.carriers(self.walk.after, True, attributes, stored)):
            reads.refuse(node, f'meets {list(before)} in that order, and {list(after)} once composed,')
    def method(self, indexed: CompactIndexedClass, name: str) -> CreationCode | None: return next(self.methods(indexed, frozenset((name,))), None)
    def methods(self, indexed: CompactIndexedClass, names: frozenset[str]) -> Iterator[CreationCode]:
        for statement in self.class_node(indexed).body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name in names: yield CreationCode(statement, f"{indexed.file_path}:{statement.lineno}", indexed)
    def class_node(self, indexed: CompactIndexedClass) -> ast.ClassDef: return installed_class_node(indexed) if self.class_index.class_for(indexed.symbol) is None else ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)).node
    def module(self, indexed: CompactIndexedClass) -> ParsedModule:
        if self.class_index.class_for(indexed.symbol) is not None: return self.snapshot.parsed_module_for_source_path(indexed.file_path)
        if (parsed := InstalledModule.parsed(indexed.module_name)) is None: raise NeedsInput(f"{indexed.file_path}:{indexed.line} `{indexed.qualname}`'s module has no source NRA can read", NeededInput.PROOF)
        return parsed
    def module_by_name(self, module_name: str) -> ParsedModule | None:
        for parsed in self.snapshot.parsed_modules:
            if parsed.module_name == module_name: return parsed
        return InstalledModule.parsed(module_name)
    def module_constant_str(self, owner: CompactIndexedClass, expr: ast.Name) -> str | None:
        if (qualified := self.resolved(owner, expr, self.module_end(owner))) is None or '.' not in qualified: return None
        module_name, _, attr_name = qualified.rpartition('.')
        if (parsed := self.module_by_name(module_name)) is None or any((isinstance(node, ast.Global) and attr_name in node.names for node in ast.walk(parsed.module))): return None
        found: str | None = None
        for statement in parsed.module.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=target)], value=ast.Constant(value=str() as text)) if target == attr_name:
                    if found is not None: return None
                    found = text
                case ast.AnnAssign(target=ast.Name(id=target), value=ast.Constant(value=str() as text)) if target == attr_name:
                    if found is not None: return None
                    found = text
                case _:
                    for child in ast.walk(statement):
                        match child:
                            case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == attr_name:
                                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): break
                                return None
                            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) if name == attr_name and child is statement: return None
                            case ast.alias(name=imported, asname=renamed) if (renamed or imported.partition('.')[0]) == attr_name and isinstance(statement, (ast.Import, ast.ImportFrom)): return None
        return found
    def installed_packages(self) -> frozenset[str]:
        classes = [*self.ancestry]
        for metaclass in self.metaclasses(): classes.extend(self.metaclass_ancestry(metaclass))
        return frozenset((indexed.module_name.partition('.')[0] for indexed in classes if self.class_index.class_for(indexed.symbol) is None))
    @staticmethod
    def first_parameter(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str: return arguments[0].arg if (arguments := (*node.args.posonlyargs, *node.args.args)) else ''
    def metaclasses(self) -> Iterator[str]:
        for indexed in self.ancestry:
            node = self.class_node(indexed)
            for keyword in node.keywords:
                if keyword.arg == 'metaclass': yield self.qualified(indexed, keyword.value, node.lineno)
    def module_end(self, indexed: CompactIndexedClass) -> int: return len(self.module(indexed).source.splitlines()) + 1
    def qualified(self, indexed: CompactIndexedClass, reference: ast.expr, line: int) -> str:
        if (qualified := self.resolved(indexed, reference, line)) is None: raise NeedsInput(f'{indexed.file_path}:{line} `{ast.unparse(reference)}` is unbound at class creation', NeededInput.PROOF)
        return qualified
    def resolved(self, indexed: CompactIndexedClass, reference: ast.expr, line: int, class_bound: frozenset[str]=frozenset()) -> str | None:
        return None if (witness := self.snapshot.module_binding_proof.reference_or_builtin_witness_at(self.module(indexed), reference, line=line, preceding_class_bound_names=class_bound)) is None else self.canonical(witness.qualified_name)
    @cached_property
    def _scanned_root_packages(self) -> frozenset[str]: return frozenset((module_name.split('.', 1)[0] for module_name in self.snapshot.module_import_graph.known_module_names))
    def canonical(self, qualified_name: str) -> str:
        if self.class_index.class_for(qualified_name) is not None: return qualified_name
        module_name, _, attribute = qualified_name.rpartition(".")
        if module_name and module_name.split(".", 1)[0] in self._scanned_root_packages: return qualified_name
        try:
            value = getattr(import_module(module_name or "builtins"), attribute)
            return f"{value.__module__}.{value.__qualname__}"
        except (ImportError, AttributeError):
            # Not importable, or a plain value (`typing.TYPE_CHECKING`): the name as spelled.
            return qualified_name
    def metaclass_code(self, symbol: str) -> Iterator[CreationCode]:
        hooks = CREATION_METHODS | self.modelled_hooks()
        for indexed in self.metaclass_ancestry(symbol): yield from self.methods(indexed, hooks)
    def _walk_metaclasses(self, roots: Iterable[str]) -> tuple[tuple[CompactIndexedClass, ...], frozenset[str]]:
        classes: list[CompactIndexedClass] = []
        models: set[str] = set()
        pending: list[tuple[str, str | None]] = [(root, None) for root in roots]
        seen: set[str] = set()
        while pending:
            raw_current, origin_module = pending.pop()
            if (current := self.canonical(raw_current)) in seen: continue
            seen.add(current)
            if current in MODELLED_METACLASSES:
                models.add(current)
                continue
            if (indexed := self.snapshot.class_overlap_verdicts.ancestor(current)) is None:
                alias_mod = origin_module or (current.rpartition('.')[0] or None)
                if alias_mod is not None and InstalledModule.is_stub_c_extension_metaclass_alias(current.rpartition('.')[2], alias_mod): continue
                raise NeedsInput(f"`{self.composer.qualname}`'s metaclass `{current}` has no source NRA can read and is none of its creation models: NRA needs a proof of what it reads", NeededInput.PROOF)
            classes.append(indexed)
            pending.extend((('.'.join(reference.resolved_parts), indexed.module_name) for reference in indexed.base_references))
        return (tuple(classes), frozenset(models))
    def metaclass_ancestry(self, symbol: str) -> Iterator[CompactIndexedClass]: yield from self._walk_metaclasses((symbol,))[0]
    def preserves_plain_abstract_methods(self) -> bool:
        _, models = self._walk_metaclasses(self.metaclasses())
        return ABC_META not in models
    @staticmethod
    def modelled_hooks() -> frozenset[str]: return frozenset((name for name, value in vars(AutoRegisterMeta).items() if callable(getattr(value, '__func__', value)) and (not name.startswith('__'))))
    def metaclass_roles(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Role]:
        names = [argument.arg for argument in (*node.args.posonlyargs, *node.args.args)]
        if node.name in _METACLASS_CREATION_HOOKS: return dict(zip(names[2:4], (BASES, NAMESPACE)))
        if node.name == '__init__': return dict(zip((names[0], *names[2:4]), (NEW_CLASS, BASES, NAMESPACE)))
        by_name = {param_name: role for role in (NEW_CLASS, NAMESPACE, BASES) for param_name in role.parameter_names}
        return {name: by_name[name] for name in names[0 if any((isinstance(decorator, ast.Name) and decorator.id == 'staticmethod' for decorator in node.decorator_list)) else 1:] if name in by_name}

AUTO_CLASS_NAMESPACE_KEYS = frozenset({'__module__', '__qualname__', '__doc__', '__firstlineno__', '__static_attributes__', '__annotations__', '__annotate_func__', '__orig_bases__', '__type_params__', '__classcell__'})

@dataclass
class CreationReads:
    proof: ClassCreationProof
    code: CreationCode
    roles: dict[str, Role]
    depth: int = 0
    texts: dict[str, str] = field(default_factory=dict)
    'The parameters every followed call hands one constant text.'
    def require(self) -> None:
        if self.depth > DEPTH: self.refuse(self.code.node, 'calls too deep to follow')
        self.parents = {child: parent for parent in ast.walk(self.code.node) for child in ast.iter_child_nodes(parent)}
        skipped = self.unmatched_prefix_namespace_nodes() | self._dead_init_subclass_branch_nodes()
        for node in ast.walk(self.code.node):
            if node not in skipped:
                match node:
                    case ast.For(iter=ast.Name(id=source)) | ast.comprehension(iter=ast.Name(id=source)) if source in self.roles:
                        element = self.roles[source].element(self, node)
                        match node.target:
                            case _ if element is None: pass
                            case ast.Name(id=target): self.roles[target] = element
                            case target: self.refuse(target, 'unpacks what it iterates')
                    case ast.For(iter=iterated, target=ast.Name(id=target)) | ast.comprehension(iter=iterated, target=ast.Name(id=target)) if (element := self.walked(iterated)) is not None: self.roles[target] = element
                    case ast.Assign(targets=[ast.Name(id=target)], value=value) | ast.AnnAssign(target=ast.Name(id=target), value=value) if value is not None and self.is_super_call(unwrap_cast(value), '__new__'):
                        self.roles[target] = NEW_CLASS
        for node in ast.walk(self.code.node):
            if node not in skipped and isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and (node.id in self.roles): self.require_use(node, self.roles[node.id])
    def unmatched_prefix_namespace_nodes(self) -> frozenset[ast.AST]: return frozenset((_item for node in ast.walk(self.code.node) if isinstance(node, ast.For) and self._is_unmatched_prefix_namespace_loop(node) for _item in ast.walk(node)))
    def _constant_kwarg_entry(self, expr: ast.expr, module: ParsedModule) -> tuple[str | None, bool, bool] | None:
        if (text := resolve_constant_str_expr(self.proof.snapshot, module, expr)) is not None: return (text, False, bool(text))
        try: value = ast.literal_eval(expr)
        except (ValueError, TypeError, SyntaxError): return None
        return (None, True, False) if value is None else (None, False, True) if value is True else (None, False, False) if value is False else None
    def _init_subclass_kwarg_constants(self) -> dict[str, tuple[str | None, bool, bool]]:
        if (self.depth != 0 or not self.code.is_method) or (self.code.owner is None or self.code.node.name != '__init_subclass__'): return {}
        composer_node = self.proof.class_node(self.proof.composer)
        explicit_keywords: dict[str, ast.expr] = {}
        for keyword in composer_node.keywords:
            match keyword.arg:
                case None: return {}
                case kw_name if kw_name != 'metaclass': explicit_keywords[kw_name] = keyword.value
        earlier_hooks: list[CreationCode] = []
        for ancestor in self.proof.ancestry:
            if ancestor.symbol == self.code.owner.symbol: break
            if (hook := self.proof.method(ancestor, '__init_subclass__')) is not None: earlier_hooks.append(hook)
        if earlier_hooks: return {}
        reassigned: set[str] = {name_node.id for ast_node in ast.walk(self.code.node) for name_node in NameExpression.within((ast_node,)) if self._in_own_function_scope(ast_node) and (not any(NameRead.within(ast.iter_child_nodes(ast_node))))}
        composer_mod = self.proof.module(self.proof.composer)
        owner_mod = self.proof.module(self.code.owner)
        args = self.code.node.args
        bound: dict[str, tuple[str | None, bool, bool]] = {name: entry for kwarg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True) if (name := kwarg.arg) not in reassigned if (entry := (self._constant_kwarg_entry(explicit_keywords[name], composer_mod) if name in explicit_keywords else self._constant_kwarg_entry(kw_default, owner_mod) if kw_default is not None else None)) is not None}
        positional = (*args.posonlyargs, *args.args)
        first_default_idx = len(positional) - len(args.defaults)
        for idx, pos_arg in enumerate(positional[1:], start=1):
            if not ((name := pos_arg.arg) in reassigned or name in bound) and (entry := (self._constant_kwarg_entry(explicit_keywords[name], composer_mod) if name in explicit_keywords else self._constant_kwarg_entry(args.defaults[idx - first_default_idx], owner_mod) if idx >= first_default_idx else None)) is not None:
                bound[name] = entry
        return bound
    def _dead_init_subclass_branch_nodes(self) -> frozenset[ast.AST]:
        if not (constants := self._init_subclass_kwarg_constants()): return frozenset()
        dead: set[ast.AST] = set()
        for node in IfStatement.within(ast.walk(self.code.node)):
            test_src = ast.unparse(node.test)
            taken: bool | None = None
            for name, (_str_val, is_none, truthy) in constants.items():
                if test_src in (f'{name} is not None', f'None is not {name}'):
                    taken = not is_none
                    break
                if test_src in (f'{name} is None', f'None is {name}'):
                    taken = is_none
                    break
                if test_src == name:
                    taken = truthy
                    break
                if test_src == f'not {name}':
                    taken = not truthy
                    break
            if taken is None: continue
            for stmt in node.orelse if taken else node.body: dead.update(ast.walk(stmt))
        return frozenset(dead)
    def _ancestry_class_constant_str(self, attr: str) -> str | None:
        if attr in self.proof.moved: return None
        for indexed in (self.proof.composer, *self.proof.ancestry):
            if (found := single_assigned_class_constant_str(self.proof.module(indexed), indexed.qualname, attr)) is not None: return found
            class_node = self.proof.class_node(indexed)
            for stmt in class_node.body:
                if (assignment := AssignmentStatement.decoded(stmt)) is not None and assignment.values and any((t.id == attr for t in NameExpression.within(assignment.targets))): return None
            if any((defn.name == attr for defn in FunctionDefinition.within(class_node.body))) or any((defn.name == attr for defn in ClassDefinition.within(class_node.body))): return None
        return None
    def _in_own_function_scope(self, node: ast.AST) -> bool:
        current = self.parents.get(node)
        while current is not None and current is not self.code.node:
            if isinstance(current, NestedScope.members) or (isinstance(current, ast.comprehension) and any((bound is node for bound in ast.walk(current.target)))): return False
            current = self.parents.get(current)
        return current is self.code.node
    def single_local_value(self, name: str) -> ast.expr | None:
        arguments = self.code.node.args
        if any((argument.arg == name for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None)))) or any((isinstance(node, SCOPE_DECLARATION_NODES) and name in node.names for node in ast.walk(self.code.node))) or len((stores := [node for node in ast.walk(self.code.node) if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)) and self._in_own_function_scope(node)])) != 1:
            return None
        match self.parents.get(stores[0]):
            case ast.Assign(targets=[target], value=value) | ast.AnnAssign(target=target, value=value) if target is stores[0] and value is not None: return value
        return None
    @staticmethod
    def joined_str_avoids(value: ast.expr, names: Iterable[str]) -> bool:
        if not isinstance(value, ast.JoinedStr) or not value.values: return False
        first, last = (value.values[0], value.values[-1])
        prefix = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ''
        suffix = last.value if isinstance(last, ast.Constant) and isinstance(last.value, str) else ''
        return bool(prefix or suffix) and (not any((name.startswith(prefix) and name.endswith(suffix) for name in names)))
    def _resolved_constant_str(self, expr: ast.expr) -> str | None:
        if (text := self.text(expr)) is not None: return text
        for access in AttributeAccess.within((expr,)):
            for receiver in NameExpression.within((access.value,)):
                if self.roles.get(receiver.id) is NEW_CLASS and (found := self._ancestry_class_constant_str(access.attr)) is not None: return found
        match expr:
            case ast.Attribute(value=ast.Name(id=param), attr=attr) if self.code.is_method and param == ClassCreationProof.first_parameter(self.code.node):
                if self.code.owner is not None:
                    if (found := single_assigned_class_constant_str(self.proof.module(self.code.owner), self.code.owner.qualname, attr)) is not None: return found
                elif self.code.parsed_module is not None and isinstance((enclosing_cls := self.code.parsed_module.syntax_index.parent_index.get(self.code.node)), ast.ClassDef) and ((found := single_assigned_class_constant_str(self.code.parsed_module, enclosing_cls.name, attr)) is not None):
                    return found
        if not isinstance(expr, ast.Name): return None
        if (kwarg_entry := self._init_subclass_kwarg_constants().get(expr.id)) is not None and kwarg_entry[0] is not None: return kwarg_entry[0]
        if isinstance((bound := self.single_local_value(expr.id)), ast.Constant) and isinstance(bound.value, str): return bound.value
        if self.code.owner is None: return None
        params = {arg.arg for arg in (*self.code.node.args.posonlyargs, *self.code.node.args.args, *self.code.node.args.kwonlyargs)}
        if self.code.node.args.vararg is not None: params.add(self.code.node.args.vararg.arg)
        if self.code.node.args.kwarg is not None: params.add(self.code.node.args.kwarg.arg)
        return None if expr.id in params or any((isinstance(node, ast.Name) and node.id == expr.id and isinstance(node.ctx, (ast.Store, ast.Del)) for node in ast.walk(self.code.node))) else self.proof.module_constant_str(self.code.owner, expr)
    def _namespace_mutated_outside(self, ns_name: str, inside: frozenset[ast.AST]) -> bool:
        for node in ast.walk(self.code.node):
            if node in inside or not (isinstance(node, ast.Name) and node.id == ns_name): continue
            if isinstance(node.ctx, (ast.Store, ast.Del)): return True
            match (parent := self.parents.get(node)):
                case ast.Subscript(value=value, ctx=ast.Store() | ast.Del()) if value is node: return True
                case ast.Attribute(value=value, attr='update' | 'setdefault' | 'pop' | 'popitem' | 'clear') if value is node: return True
                case ast.Call() if node in parent.args and (not self.is_super_call(parent)): return True
        return False
    def _is_unmatched_prefix_namespace_loop(self, loop: ast.For) -> bool:
        if loop.orelse: return False
        match loop.iter:
            case ast.Name(id=ns) if self.roles.get(ns) is NAMESPACE: view = 'keys'
            case ast.Call(func=ast.Attribute(value=ast.Name(id=ns), attr='items' | 'keys' as view), args=[], keywords=[]) if self.roles.get(ns) is NAMESPACE: pass
            case _: return False
        match (view, loop.target):
            case ['items', ast.Tuple(elts=[ast.Name(id=key), ast.Name(id=value)])]: bound_vars = (key, value)
            case ['keys', ast.Name(id=key)]: bound_vars = (key,)
            case _: return False
        match loop.body:
            case [ast.If(test=guard, orelse=[])]: pass
            case _: return False
        inside = frozenset(ast.walk(loop))
        if any((isinstance(node, ast.Name) and node.id in bound_vars and (node not in inside) for node in ast.walk(self.code.node))): return False
        match (first := (guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard)):
            case ast.Call(func=ast.Attribute(value=ast.Name(id=tested), attr='startswith'), args=[prefix_expr], keywords=[]) if tested == key: prefix = self._resolved_constant_str(prefix_expr)
            case _: return False
        if not prefix or any((auto.startswith(prefix) for auto in AUTO_CLASS_NAMESPACE_KEYS)) or self._namespace_mutated_outside(ns, inside) or any((name.startswith(prefix) for name in self.proof.moved)): return False
        composer = self.proof.composer.symbol
        return not (any((name.startswith(prefix) for name, _ in self.proof.own_bindings(composer, False))) or any((name.startswith(prefix) for name, _ in self.proof.own_bindings(composer, True))))
    def refuse(self, node: ast.AST, what: str) -> NoReturn:
        span = ast_line_span(node)
        line = (span[0] if span is not None else self.code.node.lineno) - self.code.node.lineno
        file_path, _, start = self.code.location.rpartition(':')
        raise NeedsInput(f"{(f'{file_path}:{int(start) + line}' if start.isdigit() else self.code.location)} `{ast.unparse(node)}` {what} while `{self.proof.composer.qualname}` is created: {self.unproved}", NeededInput.PROOF)
    @property
    def unproved(self) -> str: return f'NRA needs a proof that the new base `{self.proof.owner_name}` leaves it unchanged'
    @staticmethod
    def is_super_call(node: ast.AST | None, *names: str) -> bool:
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr=attr)): return attr in (names or SUPER_CREATION)
        return False
    def require_use(self, node: ast.Name, role: Role) -> None:
        if isinstance((parent := self.parents.get(node)), ast.Call) and node in parent.args and self.is_super_call(parent): return
        match parent:
            case ast.Call(func=ast.Name(id='super'), args=args) if node in args:
                if isinstance((grandparent := self.parents.get(parent)), ast.Attribute) and self.is_super_call(self.parents.get(grandparent)): return
        if isinstance(parent, _ITERATING_LOOP_NODES) and parent.iter is node: return
        role.require(self, node, parent)
    def iterated(self, loop: ast.For | ast.comprehension, role: Role) -> Role | None: self.refuse(loop.iter, role.iteration)
    def walked(self, iterable: ast.expr) -> Role | None: return None
    def constant_key(self, node: ast.AST | None) -> bool:
        return True if isinstance(node, ast.expr) and (resolved := self._resolved_constant_str(node)) is not None and (resolved not in self.proof.moved) or (isinstance(node, ast.Name) and (self.constant_loop_key(node) or (not self.comprehension_binds(node) and (bound := self.single_local_value(node.id)) is not None and self.joined_str_avoids(bound, self.proof.moved)))) else False
    def constant_loop_key(self, node: ast.Name) -> bool: return constant_loop_key_avoids(self.parents, node, self.proof.moved)
    def plain_class(self, kind: ast.expr) -> bool:
        if (owner := self.code.owner) is None: return False
        qualified = self.proof.resolved(owner, kind, self.proof.module_end(owner))
        verdicts = self.proof.snapshot.class_overlap_verdicts
        if (found := (None if qualified is None else verdicts.ancestor(qualified))) is None: return False
        pending, seen = ([found], set())
        while pending:
            if (current := pending.pop()).symbol in seen: continue
            seen.add(current.symbol)
            if any((keyword.arg == 'metaclass' for keyword in self.proof.class_node(current).keywords)): return False
            for reference in current.base_references:
                if native_root_type((qualified_name := '.'.join(reference.resolved_parts))) is not None: continue
                if (base := verdicts.ancestor(qualified_name)) is None: return False
                pending.append(base)
        return True
    def _is_type_filtered_namespace_loop(self, loop: ast.For | ast.comprehension, view: str) -> bool:
        match (view, loop.target):
            case ['items', ast.Tuple(elts=[ast.Name(id=key), ast.Name(id=value)])]:
                bound_vars: tuple[str, ...] = (key, value)
            case ['values', ast.Name(id=value)]: bound_vars = (value,)
            case _: return False
        if isinstance(loop, ast.comprehension):
            if not loop.ifs: return False
            guard = loop.ifs[0]
        else:
            match loop.body:
                case [ast.If(test=guard, orelse=[])] if not loop.orelse: pass
                case _: return False
            if self._leaked_loop_read(loop, bound_vars) is not None: return False
        if (owner := self.code.owner) is None: return False
        match guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard:
            case ast.Call(func=ast.Name() as inst_fn, args=[ast.Name(id=tested), filter_expr], keywords=[]) if tested == value and self.is_builtin(inst_fn, 'builtins.isinstance') and self.plain_class(filter_expr):
                return False if (filter_symbol := self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))) is None else self.proof.type_filtered_bindings_unchanged(filter_symbol)
        return False
    def require_namespace(self, node: ast.AST, parent: ast.AST | None) -> None:
        if not self.proof.moved and (not self.proof.abstract_moved) or (namespace_feeds_get_type_hints_localns(node, self.parents) and self.proof.moved.isdisjoint(self.proof.snapshot.module_set.fact(AnnotationNames).names)):
            return
        match parent:
            case ast.Subscript(value=value, slice=key) if value is node and self.constant_key(key): return
            case ast.Compare(left=key, ops=[ast.In() | ast.NotIn()], comparators=[value]) if value is node and self.constant_key(key): return
            case ast.Attribute(attr='get' | 'pop' | 'setdefault'):
                if isinstance((call := self.parents.get(parent)), ast.Call) and call.args and self.constant_key(call.args[0]): return
            case ast.Attribute(value=value, attr='values' | 'items' as view) if value is node:
                call = self.parents.get(parent)
                loop = self.parents.get(call) if call is not None else None
                if isinstance(call, ast.Call) and call.func is parent and (not call.args) and (not call.keywords) and isinstance(loop, _ITERATING_LOOP_NODES) and (loop.iter is call) and self._is_type_filtered_namespace_loop(loop, view):
                    return
        if isinstance(parent, ast.Call) and node in parent.args:
            self.follow(parent, node, NAMESPACE)
            return
        self.refuse(parent or node, 'reads the class namespace')
    def require_bases(self, node: ast.Name, parent: ast.AST | None) -> None:
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not): return
        if isinstance(parent, (ast.If, ast.While, ast.BoolOp, ast.IfExp)):
            if not self.proof.composer.base_references: self.refuse(parent, 'tests whether the class has bases')
            return
        if isinstance(parent, ast.Call) and node in parent.args:
            self.follow(parent, node, BASES)
            return
        self.refuse(parent or node, "reads the class's bases")
    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None:
        dispatch = parent
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and (parent.func.id == 'type'):
            handler = self.parents.get(parent)
            dispatch = self.parents.get(handler) if handler is not None else None
        if isinstance(dispatch, ast.Call) and self.constant_plain_dispatch(dispatch, node.id): return
        self.refuse(parent or node, 'reads a base of the class')
    def dispatch_table(self, call: ast.Call, base: str) -> ast.ClassDef | None:
        match call:
            case ast.Call(func=ast.Call(func=ast.Attribute(value=ast.Name(id=table), attr='handler_for'), args=[ast.Call(func=ast.Name(id='type'), args=[ast.Name(id=dispatched)])]), args=[ast.Name(id=passed)]) if dispatched == passed == base:
                return None if (owner := (self.code.owner if table in ('cls', 'self') else None)) is None else self.proof.class_node(owner)
        return None
    @staticmethod
    def handlers(table: ast.ClassDef) -> Iterator[tuple[tuple[str, ...], ast.FunctionDef]]:
        for statement in table.body:
            if isinstance(statement, ast.FunctionDef):
                for decorator in statement.decorator_list:
                    if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and (decorator.func.id == 'handles'): yield (tuple((ast.unparse(argument) for argument in decorator.args)), statement)
    def answer(self, handler: ast.FunctionDef) -> ast.expr | None:
        if len((body := [item for item in handler.body if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))])) == 1 and isinstance(body[0], ast.Return):
            if (value := body[0].value) is None: return ast.Constant(None)
            if self.is_literal(value): return value
        return None
    def plain_answer(self, table: ast.ClassDef) -> ast.expr | None: return next((self.answer(handler) for names, handler in self.handlers(table) if names == ('type',)), None)
    def constant_plain_dispatch(self, call: ast.Call, base: str) -> bool: return (table := self.dispatch_table(call, base)) is not None and self.plain_answer(table) is not None
    @staticmethod
    def is_literal(node: ast.expr) -> bool:
        try: ast.literal_eval(node)
        except ValueError: return False
        return True
    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        match parent:
            case ast.Attribute(attr=attr, ctx=ast.Store()): return
            case ast.Attribute(attr='__mro__') if self.first_found_walk(parent) or self.binding_walk(parent) or self.subclass_filtered_walk(parent) or self.reversed_type_filtered_dict_walk(parent) or self.prefixed_dict_member_walk(parent) or self.mro_membership_unchanged(parent) or self.mro_original_bases_walk(parent):
                return
            case ast.Attribute(attr='__dict__', ctx=ast.Load()):
                self.require_namespace(parent, self.parents.get(parent))
                return
            case ast.Attribute(attr='__bases__', ctx=ast.Load()) if self.proof.bases_unchanged() or self.bases_membership_unchanged(parent): return
            case ast.Attribute(attr=attr) if attr in INTROSPECTION: self.refuse(parent, 'introspects the new class')
            case ast.Attribute(attr=attr):
                if isinstance((call := self.parents.get(parent)), ast.Call) and call.func is parent:
                    for code in self.called(call, attr):
                        if any((isinstance(decorator, ast.Name) and decorator.id == 'staticmethod' for decorator in code.node.decorator_list)): self.descend(code, {}, call, 0)
                        else: self.descend(code, {ClassCreationProof.first_parameter(code.node): NEW_CLASS}, call, 1)
                return
            case ast.Return() | ast.Assign() | ast.Compare() | ast.AnnAssign(): return
            case ast.Subscript(value=target, slice=slice_expr, ctx=ast.Store()) if slice_expr is node and self.plain_class_identity() and self.is_plain_module_dict(target): return
            case ast.arguments() if self._is_deferred_lambda_default(node, parent): return
            case ast.Call(func=ast.Name(id='cast' | 'issubclass' | 'isinstance')): return
            case ast.Call(func=ast.Name() as func, args=[value, _, _], keywords=[]) if value is node and self.is_builtin(func, 'builtins.setattr') and self.plain_class_setattr(): return
            case ast.Call(func=ast.Name(id='getattr' | 'hasattr' | 'setattr'), args=[value, key, *_]) if value is node and isinstance(key, ast.Constant) and (key.value not in INTROSPECTION): return
            case ast.Call(func=ast.Name() as func, args=[value], keywords=[]) if value is node and self.is_builtin(func, 'builtins.vars'):
                self.require_namespace(parent, self.parents.get(parent))
                return
            case ast.Call(func=ast.Name() | ast.Attribute() as func, args=[value], keywords=[]) if value is node and self.is_builtin(func, 'types.get_original_bases') and self.generic_origin_bases_walk(parent): return
            case ast.Call() if node in parent.args:
                self.follow(parent, node, NEW_CLASS)
                return
        self.refuse(parent or node, 'uses the new class')
    def plain_class_setattr(self) -> bool: return not any((self.proof.method(indexed, '__setattr__') is not None for metaclass in self.proof.metaclasses() for indexed in self.proof.metaclass_ancestry(metaclass)))
    def plain_class_identity(self) -> bool: return not any((self.proof.method(indexed, name) is not None for metaclass in self.proof.metaclasses() for indexed in self.proof.metaclass_ancestry(metaclass) for name in ('__hash__', '__eq__')))
    def _is_plain_dict_value(self, value: ast.expr | None) -> bool:
        match value:
            case ast.Dict(): return True
            case ast.Call(func=ast.Name() | ast.Attribute() as func): return self.is_builtin(func, 'builtins.dict')
            case _: return False
    def is_plain_module_dict(self, expr: ast.expr) -> bool:
        match expr:
            case ast.Name(id=name): pass
            case _: return False
        if self.code.owner is None: return False
        arguments = self.code.node.args
        if any((arg.arg == name for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None)))) or any((isinstance(inner, ast.Name) and inner.id == name and isinstance(inner.ctx, (ast.Store, ast.Del)) and self._in_own_function_scope(inner) for inner in ast.walk(self.code.node))):
            return False
        parsed = self.proof.module(self.code.owner)
        if any((isinstance(node, ast.Global) and name in node.names for node in ast.walk(parsed.module))): return False
        found_dict_binding = False
        for stmt in parsed.module.body:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=target_name)], value=value) if target_name == name:
                    if not self._is_plain_dict_value(value): return False
                    found_dict_binding = True
                case ast.AnnAssign(target=ast.Name(id=target_name), value=value) if target_name == name:
                    if value is not None:
                        if not self._is_plain_dict_value(value): return False
                        found_dict_binding = True
                case _:
                    collector = ScopeBindingCollector()
                    collector.visit(stmt)
                    if name in collector.binding_nodes or any((isinstance(target, ast.Name) and target.id == name for inner in ast.walk(stmt) if isinstance(inner, ast.Delete) for target in inner.targets)): return False
        return found_dict_binding
    def _is_deferred_lambda_default(self, node: ast.Name, arguments: ast.arguments) -> bool:
        if not (any((default is node for default in arguments.defaults)) or any((default is node for default in arguments.kw_defaults))): return False
        match self.parents.get(arguments):
            case ast.Lambda() as lam: pass
            case _: return False
        return isinstance(self.parents.get(lam), (ast.Assign, ast.AnnAssign, ast.Return, ast.Dict, ast.Tuple, ast.List, ast.Set))
    def called(self, call: ast.Call, attr: str) -> tuple[CreationCode, ...]:
        try: return (self.proof.class_index.declared_member(self.proof.composer.symbol, attr).answer(NewClassCall(self, call)),)
        except NeedsInput:
            if attr in self.proof.moved: raise
            defined = [code for indexed in self.proof.ancestry if (code := self.proof.method(indexed, attr)) is not None]
            for metaclass in self.proof.metaclasses(): defined.extend((code for indexed in self.proof.metaclass_ancestry(metaclass) if (code := self.proof.method(indexed, attr)) is not None))
            if not defined: raise
            return tuple(defined)
    def is_builtin(self, func: ast.Name | ast.Attribute, qualified_name: str) -> bool: return (owner := self.code.owner) is not None and self.proof.resolved(owner, func, self.proof.module_end(owner)) == qualified_name
    def mro_membership_unchanged(self, target: ast.expr) -> bool:
        if not isinstance(self.proof, BaseDropCreationProof): return False
        match self.parents.get(target):
            case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[comparator]) if comparator is target: return True
        return False
    def bases_membership_unchanged(self, target: ast.expr) -> bool:
        if (changed := self.proof.changed_direct_bases_for_membership()) is None or (owner := self.code.owner) is None: return False
        match self.parents.get(target):
            case ast.Compare(left=tested, ops=[ast.In() | ast.NotIn()], comparators=[comparator]) if comparator is target:
                return (root := self.proof.resolved(owner, tested, self.proof.module_end(owner))) is not None and root not in changed
        return False
    def first_found_walk(self, attribute: ast.Attribute) -> bool:
        match (walk := self.parents.get(attribute)):
            case ast.For(target=ast.Name(id=visited), iter=walked, body=[ast.For(target=ast.Tuple(elts=[ast.Name(id=name), ast.Name(id=value)]), iter=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='vars'), args=[ast.Name(id=owner)]), attr='items'), args=[]), body=[ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=found), attr='setdefault'), args=[ast.Name(id=key), ast.Name(id=kept)]))], orelse=[]) as inner], orelse=[]) if walked is attribute and owner == visited and (key == name) and (kept == value):
                pass
            case _: return False
        assert isinstance(walk, ast.For)
        walked_nodes = frozenset(ast.walk(walk))
        for node in ast.walk(self.code.node):
            if isinstance(node, ast.Name) and node.id in (visited, name, value) and (node not in walked_nodes) and (not self.comprehension_binds(node)): self.refuse(node, 'reads what the walk of the MRO left behind')
        attributes = self.found_reads(found, walk)
        self.proof.require_walk_kept(attributes, walk, self)
        del inner
        return True
    def binding_walk(self, attribute: ast.Attribute) -> bool:
        generator = self.parents.get(attribute)
        match (generator, self.parents.get(generator) if generator is not None else None):
            case [ast.comprehension(target=ast.Name(id=visited), iter=walked, ifs=[ast.Compare(left=key_expr, ops=[ast.In()], comparators=[ast.Call(func=ast.Name(id='vars'), args=[ast.Name(id=owner)], keywords=[]) | ast.Attribute(value=ast.Name(id=owner), attr='__dict__')])], is_async=0), ast.GeneratorExp(elt=ast.Name(id=kept), generators=[_]) | ast.ListComp(elt=ast.Name(id=kept), generators=[_]) | ast.SetComp(elt=ast.Name(id=kept), generators=[_])] if walked is attribute and owner == visited and (kept == visited) and ((name := self.text(key_expr)) is not None):
                self.proof.require_selection_kept(name, attribute, self)
                return True
        if isinstance((walk := generator), ast.IfExp) and walk.body is attribute: walk = self.parents.get(walk)
        match walk:
            case ast.For(target=ast.Name(id=visited), body=[ast.If(test=ast.Compare(left=key_expr, ops=[ast.In()], comparators=[ast.Attribute(value=ast.Name(id=owner), attr='__dict__') | ast.Call(func=ast.Name(id='vars'), args=[ast.Name(id=owner)], keywords=[])]), body=if_body, orelse=[])], orelse=[]) if owner == visited and (name := self.text(key_expr)) is not None:
                if (leaked := self._leaked_loop_read(walk, (visited,))) is not None: self.refuse(leaked, 'reads what the binding walk of the MRO left behind')
                for stmt in if_body:
                    for node in ast.walk(stmt):
                        if isinstance(node, ast.Name) and node.id == visited:
                            match (node_parent := self.parents.get(node)):
                                case ast.Attribute(value=v, attr='__dict__') if v is node:
                                    match (sub := self.parents.get(node_parent)):
                                        case ast.Subscript(value=d, slice=slice_expr) if d is node_parent and self.text(slice_expr) == name: continue
                                        case _: return False
                                case ast.Attribute(value=v, attr=attr) if v is node and attr in INTROSPECTION: return False
                                case ast.Call(func=ast.Name() as fn, args=[v], keywords=[]) if v is node and self.is_builtin(fn, 'builtins.vars'): return False
                self.proof.require_selection_kept(name, attribute, self)
                return True
        return False
    def subclass_filtered_walk(self, attribute: ast.Attribute) -> bool:
        match (walk := self.parents.get(attribute)):
            case ast.Call(func=ast.Name() as rev_fn, args=[arg], keywords=[]) if arg is attribute and self.is_builtin(rev_fn, 'builtins.reversed'): walk = self.parents.get(walk)
        if isinstance(walk, ast.comprehension):
            match (walk, self.parents.get(walk)):
                case [ast.comprehension(target=ast.Name(id=visited), ifs=ifs, is_async=0), ast.GeneratorExp(elt=elt, generators=[_]) | ast.ListComp(elt=elt, generators=[_]) | ast.SetComp(elt=elt, generators=[_])] if ifs:
                    filter_expr, extra_guards = self._extract_subclass_filter_exprs(ifs, visited)
                    if filter_expr is None or (elt_attrs := self._collect_visited_attrs((elt, *extra_guards), visited)) is None or (owner := self.code.owner) is None or ((filter_symbol := self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))) is None):
                        return False
                    self.proof.require_subclass_walk_kept(filter_symbol, elt_attrs, attribute, self)
                    return True
            return False
        if walk is None or (for_walk := _AstReadShapeVisitor.for_of(walk)) is None or for_walk.orelse or ((loop_var := _AstReadShapeVisitor.name_of(for_walk.target)) is None) or ((extracted := self._extract_subclass_loop_body(for_walk.body, loop_var)) is None):
            return False
        filter_expr, extra_guards, if_body = extracted
        if filter_expr is None or (owner := self.code.owner) is None or (filter_symbol := self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))) is None: return False
        if (leaked := self._leaked_loop_read(for_walk, (loop_var,))) is not None: self.refuse(leaked, 'reads what the subclass-filtered MRO walk left behind')
        if (read_attrs := self._collect_visited_attrs((*extra_guards, *if_body), loop_var)) is None: return False
        self.proof.require_subclass_walk_kept(filter_symbol, read_attrs, attribute, self)
        return True
    def _issubclass_target_expr(self, conjunct: ast.expr, visited: str) -> ast.expr | None:
        if (call_parts := _AstReadShapeVisitor.call_of(conjunct)) is None: return None
        check_fn, args, keywords = call_parts
        return None if keywords or len(args) != 2 else None if (fn_name := _AstReadShapeVisitor.name_node_of(check_fn)) is None or _AstReadShapeVisitor.name_of(args[0]) != visited else args[1] if self.is_builtin(fn_name, 'builtins.issubclass') else None
    def _extract_subclass_filter_exprs(self, exprs: Sequence[ast.expr], visited: str) -> tuple[ast.expr | None, tuple[ast.expr, ...]]:
        conjuncts: list[ast.expr] = []
        for expr in exprs:
            if (and_vals := _AstReadShapeVisitor.boolop_and_of(expr)) is not None: conjuncts.extend(and_vals)
            else: conjuncts.append(expr)
        filter_expr: ast.expr | None = None
        extra: list[ast.expr] = []
        for conjunct in conjuncts:
            if filter_expr is None and (found_target := self._issubclass_target_expr(conjunct, visited)) is not None:
                filter_expr = found_target
                continue
            extra.append(conjunct)
        return (filter_expr, tuple(extra))
    def _extract_subclass_loop_body(self, body: Sequence[ast.stmt], visited: str) -> tuple[ast.expr | None, tuple[ast.expr, ...], Sequence[ast.stmt]] | None:
        extra_guards: list[ast.expr] = []
        filter_expr: ast.expr | None = None
        for index, stmt in enumerate(body):
            if (if_parts := _AstReadShapeVisitor.if_of(stmt)) is None: break
            test, if_body, orelse = if_parts
            if orelse: break
            if _AstReadShapeVisitor.is_single_continue(if_body):
                if (negated := _AstReadShapeVisitor.unary_not_of(test)) is not None:
                    found, more = self._extract_subclass_filter_exprs((negated,), visited)
                    if found is not None and filter_expr is None:
                        filter_expr = found
                        extra_guards.extend(more)
                        continue
                extra_guards.append(test)
                continue
            if index == len(body) - 1:
                found, more = self._extract_subclass_filter_exprs((test,), visited)
                if found is not None and filter_expr is None:
                    filter_expr = found
                    extra_guards.extend(more)
                    return (filter_expr, tuple(extra_guards), if_body)
                if filter_expr is not None:
                    extra_guards.append(test)
                    return (filter_expr, tuple(extra_guards), if_body)
            break
        return (filter_expr, tuple(extra_guards), body) if filter_expr is not None else None
    def _is_vars_call_on(self, node_parent: ast.AST, target_node: ast.AST) -> bool:
        if (call_parts := _AstReadShapeVisitor.call_of(node_parent)) is None: return False
        fn, args, kw = call_parts
        return False if kw or len(args) != 1 or args[0] is not target_node else (fn_name := _AstReadShapeVisitor.name_node_of(fn)) is not None and self.is_builtin(fn_name, 'builtins.vars')
    def _collect_visited_attrs(self, nodes: Sequence[ast.AST], visited: str) -> frozenset[str] | None:
        read_attrs: set[str] = set()
        for root in nodes:
            for node in ast.walk(root):
                if _AstReadShapeVisitor.name_of(node) != visited or (node_parent := self.parents.get(node)) is None: continue
                if (attr_pair := _AstReadShapeVisitor.attr_of(node_parent)) is not None and attr_pair[0] is node:
                    if (attr := attr_pair[1]) == '__dict__':
                        if (checked := (_AstReadShapeVisitor.dict_membership_attr(grand, node_parent) if (grand := self.parents.get(node_parent)) is not None else None)) is not None:
                            read_attrs.add(checked)
                            continue
                        return None
                    if attr in INTROSPECTION: return None
                    read_attrs.add(attr)
                    continue
                if self._is_vars_call_on(node_parent, node): return None
        return frozenset(read_attrs)
    def reversed_type_filtered_dict_walk(self, attribute: ast.Attribute) -> bool:
        match (rev_call := self.parents.get(attribute)):
            case ast.Call(func=ast.Name() as rev_fn, args=[arg], keywords=[]) if arg is attribute and self.is_builtin(rev_fn, 'builtins.reversed'): pass
            case _: return False
        match (walk := self.parents.get(rev_call)):
            case ast.For(target=ast.Name(id=visited), iter=walked, body=[ast.Expr(value=ast.Call(func=ast.Attribute(attr='update'), args=[ast.DictComp(key=ast.Name(id=k_out), value=ast.Name(id=v_out), generators=[ast.comprehension(target=ast.Tuple(elts=[ast.Name(id=k_in), ast.Name(id=v_in)]), iter=ast.Call(func=ast.Attribute(value=ast.Attribute(value=ast.Name(id=owner_name), attr='__dict__') | ast.Call(func=ast.Name(id='vars'), args=[ast.Name(id=owner_name)], keywords=[]), attr='items'), args=[], keywords=[]), ifs=[ast.Call(func=ast.Name() as inst_fn, args=[ast.Name(id=v_test), filter_expr], keywords=[])], is_async=0)])], keywords=[]))], orelse=[]) if walked is rev_call and owner_name == visited and (k_out == k_in) and (v_out == v_in == v_test) and self.is_builtin(inst_fn, 'builtins.isinstance'):
                pass
            case _: return False
        assert isinstance(walk, ast.For)
        if (owner := self.code.owner) is None or (filter_symbol := self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))) is None: return False
        if (leaked := self._leaked_loop_read(walk, (visited,))) is not None: self.refuse(leaked, 'reads what the reversed MRO walk left behind')
        self.proof.require_type_filtered_dict_walk_kept(filter_symbol, attribute, self)
        return True
    def prefixed_dict_member_walk(self, attribute: ast.Attribute) -> bool:
        match (comp := self.parents.get(attribute)):
            case ast.comprehension(target=ast.Name(id=visited), iter=iterated, ifs=[guard, *_], is_async=0) if iterated is attribute: pass
            case _: return False
        match (enclosing := self.parents.get(comp)):
            case ast.GeneratorExp(elt=ast.Name(id=out), generators=[only]) | ast.ListComp(elt=ast.Name(id=out), generators=[only]) | ast.SetComp(elt=ast.Name(id=out), generators=[only]) if only is comp and out == visited:
                pass
            case _: return False
        match (first := (guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard)):
            case ast.Compare(left=ast.Name(id=key_name), ops=[ast.In()], comparators=[ast.Attribute(value=ast.Name(id=dict_owner), attr='__dict__', ctx=ast.Load()) | ast.Call(func=ast.Name(id='vars'), args=[ast.Name(id=dict_owner)], keywords=[])]) if dict_owner == visited:
                pass
            case _: return False
        if not isinstance((bound := self.single_local_value(key_name)), ast.JoinedStr) or not bound.values or (not (isinstance((first_part := bound.values[0]), ast.Constant) and isinstance(first_part.value, str) and first_part.value)):
            return False
        self.proof.require_prefixed_dict_member_walk_kept(first_part.value, attribute, self)
        return True
    def generic_origin_bases_walk(self, call: ast.Call) -> bool:
        match (walk := self.parents.get(call)):
            case ast.For(target=ast.Name(id=base_var), iter=iterated, body=[ast.Assign(targets=[ast.Name(id=origin_var)], value=ast.Call(func=ast.Name() | ast.Attribute() as origin_fn, args=[ast.Name(id=base_arg)], keywords=[])), ast.If(test=ast.BoolOp(op=ast.Or(), values=[ast.Compare(left=ast.Name(id=none_lhs), ops=[ast.Is()], comparators=[ast.Constant(value=None)]), ast.UnaryOp(op=ast.Not(), operand=ast.Call(func=ast.Name() as issub_fn, args=[ast.Name(id=sub_lhs), target_expr], keywords=[]))]), body=[ast.Continue()], orelse=[]), *_], orelse=[]) if iterated is call and base_arg == base_var and (none_lhs == origin_var) and (sub_lhs == origin_var) and self.is_builtin(origin_fn, 'typing.get_origin') and self.is_builtin(issub_fn, 'builtins.issubclass'):
                pass
            case _: return False
        assert isinstance(walk, ast.For)
        if (owner := self.code.owner) is None or (target_symbol := self.proof.resolved(owner, target_expr, self.proof.module_end(owner))) is None: return False
        if (leaked := self._leaked_loop_read(walk, (base_var, origin_var))) is not None: self.refuse(leaked, 'reads what the `get_original_bases` walk left behind')
        self.proof.require_generic_origin_bases_walk_kept(target_symbol, call, self)
        return True
    def mro_original_bases_walk(self, attribute: ast.Attribute) -> bool:
        first_gen = self.parents.get(attribute)
        match (first_gen, self.parents.get(first_gen) if first_gen is not None else None):
            case [ast.comprehension(target=ast.Name(id=owner_var), iter=iterated, ifs=[], is_async=0), ast.GeneratorExp(elt=elt, generators=[gen0, gen1]) | ast.ListComp(elt=elt, generators=[gen0, gen1]) | ast.SetComp(elt=elt, generators=[gen0, gen1])] if iterated is attribute and gen0 is first_gen:
                pass
            case _: return False
        match gen1:
            case ast.comprehension(target=ast.Name(id=base_var), iter=ast.Call(func=ast.Name() | ast.Attribute() as orig_bases_fn, args=[ast.Name(id=owner_arg)], keywords=[]), ifs=[filter_test], is_async=0) if owner_arg == owner_var and self.is_builtin(orig_bases_fn, 'types.get_original_bases'):
                pass
            case _: return False
        target_expr: ast.expr | None = None
        match filter_test:
            case ast.Compare(left=ast.Call(func=ast.Name() | ast.Attribute() as origin_fn, args=[ast.Name(id=tested_base)], keywords=[]), ops=[ast.Is() | ast.Eq()], comparators=[rhs]) if tested_base == base_var and self.is_builtin(origin_fn, 'typing.get_origin'):
                target_expr = rhs
            case ast.Call(func=ast.Name() as issub_fn, args=[ast.Call(func=ast.Name() | ast.Attribute() as origin_fn, args=[ast.Name(id=tested_base)], keywords=[]), rhs], keywords=[]) if tested_base == base_var and self.is_builtin(issub_fn, 'builtins.issubclass') and self.is_builtin(origin_fn, 'typing.get_origin'):
                target_expr = rhs
        if target_expr is None or any((isinstance(node, ast.Name) and node.id == owner_var and isinstance(node.ctx, ast.Load) for node in ast.walk(elt))) or (owner := self.code.owner) is None or ((target_symbol := self.proof.resolved(owner, target_expr, self.proof.module_end(owner))) is None):
            return False
        before_set = frozenset(self.proof.walk.before)
        if tuple((sym for sym in self.proof.walk.after if sym in before_set)) != self.proof.walk.before: return False
        for sym in frozenset(self.proof.walk.after) - before_set:
            indexed = self.proof.walked(sym)
            if any((isinstance(b, ast.Subscript) for b in self.proof.class_node(indexed).bases)): return False
        self.proof.require_generic_origin_bases_walk_kept(target_symbol, attribute, self)
        return True
    def _leaked_loop_read(self, walk: ast.For, names: tuple[str, ...]) -> ast.Name | None:
        walked_nodes = frozenset(ast.walk(walk))
        for node in ast.walk(self.code.node):
            match node:
                case ast.Name(id=name, ctx=ast.Load()) if name in names and node not in walked_nodes:
                    if not self.comprehension_binds(node) and (not self._enclosing_for_body_binds(node, walk)): return node
        return None
    def _enclosing_for_body_binds(self, node: ast.Name, ignored_walk: ast.For) -> bool:
        child: ast.AST = node
        current = self.parents.get(node)
        while current is not None:
            if isinstance(current, ast.For) and current is not ignored_walk and (child in current.body) and any((isinstance(bound, ast.Name) and bound.id == node.id for bound in ast.walk(current.target))): return True
            child = current
            current = self.parents.get(current)
        return False
    def comprehension_binds(self, node: ast.Name) -> bool:
        current = self.parents.get(node)
        while current is not None:
            if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any((isinstance(bound, ast.Name) and bound.id == node.id for generator in current.generators for bound in ast.walk(generator.target))):
                return True
            current = self.parents.get(current)
        return False
    def found_reads(self, found: str, walk: ast.For) -> frozenset[str]:
        walked_nodes = frozenset(ast.walk(walk))
        attributes: set[str] = set()
        for node in ast.walk(self.code.node):
            if not (isinstance(node, ast.Name) and node.id == found) or node in walked_nodes: continue
            parent = self.parents.get(node)
            if isinstance(node.ctx, ast.Store):
                match parent:
                    case ast.Assign(value=ast.Dict(keys=[])) | ast.AnnAssign(value=ast.Dict(keys=[])): continue
                    case ast.Assign(value=ast.Call(func=ast.Name(id='dict'), args=[], keywords=[])): continue
                self.refuse(parent or node, 'fills what the walk of the MRO found')
            call = self.parents.get(parent) if parent is not None else None
            loop = self.parents.get(call) if call is not None else None
            match (parent, call, loop):
                case [ast.Attribute(attr='items'), ast.Call(args=[], keywords=[]), ast.comprehension(target=ast.Tuple(elts=[ast.Name(), ast.Name(id=value)])) | ast.For(target=ast.Tuple(elts=[ast.Name(), ast.Name(id=value)]))] if loop.iter is call:
                    attributes |= self.value_reads(value, self.parents.get(loop) if isinstance(loop, ast.comprehension) else loop)
                    continue
            self.refuse(parent or node, 'uses what the walk of the MRO found')
        return frozenset(attributes)
    def value_reads(self, value: str, scope: ast.AST | None) -> set[str]:
        attributes: set[str] = set()
        for node in ast.walk(scope) if scope is not None else ():
            if isinstance(node, ast.Name) and node.id == value and isinstance(node.ctx, ast.Load):
                match self.parents.get(node):
                    case ast.Call(func=ast.Name(id='getattr'), args=[subject, ast.Constant(value=str(attribute)), *_]) if subject is node and attribute not in INTROSPECTION: attributes.add(attribute)
                    case other: self.refuse(other or node, 'reads a lookup winner the MRO walk found')
        return attributes
    def _constant_str_prefixes(self, expr: ast.expr) -> tuple[str, ...] | None:
        if (single := self._resolved_constant_str(expr)) is not None: return (single,) if single else None
        match expr:
            case ast.Tuple(elts=elts) if elts:
                values = [self._resolved_constant_str(elt) for elt in elts]
                if all((value for value in values)): return tuple((value for value in values if value is not None))
        return None
    def _dir_filter_prefixes(self, call: ast.Call) -> tuple[str, ...] | None:
        match (loop := self.parents.get(call)):
            case ast.comprehension(target=ast.Name(id=key), iter=iterated, ifs=[guard, *_], is_async=0) if iterated is call: pass
            case ast.For(target=ast.Name(id=key), iter=iterated, body=[ast.If(test=guard, orelse=[])], orelse=[]) if iterated is call and self._leaked_loop_read(loop, (key,)) is None: pass
            case _: return None
        match (first := (guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard)):
            case ast.Call(func=ast.Attribute(value=ast.Name(id=tested), attr='startswith'), args=[prefix_expr], keywords=[]) if tested == key: return self._constant_str_prefixes(prefix_expr)
        return None
    def follow(self, call: ast.Call, node: ast.Name, role: Role) -> None:
        if self.stored_by_reference(call, node): return
        match call:
            case ast.Call(args=[arg], keywords=[]) if role is NEW_CLASS and arg is node and (self.code.owner is not None) and self.is_builtin(call.func, 'builtins.dir'):
                self.proof.require_dir_kept(call, self, prefixes=self._dir_filter_prefixes(call))
                return
            case ast.Call(args=[arg], keywords=[]) if role is NEW_CLASS and arg is node and (self.code.owner is not None) and (self.proof.resolved(self.code.owner, call.func, call.lineno) == 'inspect.isabstract'):
                self.proof.require_isabstract_kept(call, self)
                return
        if (target := self.callee(call.func)) is True: return
        if target is None: self.refuse(call, 'passes it to a function NRA cannot read')
        assert isinstance(target, CreationCode)
        static = any((isinstance(decorator, ast.Name) and decorator.id == 'staticmethod' for decorator in target.node.decorator_list))
        passed_pos: dict[int, Role] = {idx: role for idx, arg in enumerate(call.args) if arg is node}
        passed_kw: dict[str, Role] = {kw.arg: role for kw in call.keywords if kw.arg is not None and kw.value is node}
        self.descend(target, {}, call, 0 if not target.is_method or static else 1, passed=passed_pos, passed_kw=passed_kw)
    def descend(self, code: CreationCode, roles: dict[str, Role], call: ast.Call, skip: int, passed: dict[int, Role] | None=None, passed_kw: dict[str, Role] | None=None) -> None:
        names = [argument.arg for argument in (*code.node.args.posonlyargs, *code.node.args.args)][skip:]
        kwonly = {argument.arg for argument in code.node.args.kwonlyargs}
        mapped = dict(roles)
        for index, argument in enumerate(call.args):
            if (role := ((passed or {}).get(index) or (self.roles.get(argument.id) if isinstance(argument, ast.Name) else None))) is not None and index < len(names): mapped[names[index]] = role
        for keyword in call.keywords:
            if not (keyword.arg is None or (keyword.arg not in names and keyword.arg not in kwonly)) and (role := ((passed_kw or {}).get(keyword.arg) or (self.roles.get(keyword.value.id) if isinstance(keyword.value, ast.Name) else None))) is not None:
                mapped[keyword.arg] = role
        handed = [(names[index], argument) for index, argument in enumerate(call.args) if index < len(names)]
        handed.extend(((keyword.arg, keyword.value) for keyword in call.keywords if keyword.arg in names or keyword.arg in kwonly))
        texts = {name: text for name, argument in handed if (text := self.text(argument)) is not None}
        type(self)(self.proof, code, mapped, self.depth + 1, texts).require()
    def text(self, node: ast.AST | None) -> str | None:
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else self.texts[node.id] if isinstance(node, ast.Name) and node.id in self.texts and (not any((isinstance(other, ast.Name) and other.id == node.id and isinstance(other.ctx, (ast.Store, ast.Del)) for other in ast.walk(self.code.node)))) else None
    def stored_by_reference(self, call: ast.Call, node: ast.Name) -> bool:
        match call.func:
            case ast.Attribute(value=receiver, attr=attr) if node in call.args and self.code.owner is not None:
                if (container := self.builtin_container(receiver, (owner := self.code.owner), self.proof.module_end(owner))) is None or attr not in REFERENCE_STORES[container.kind]: return False
                if container.kind is not list: self.require_plain_hash(call)
                return True
        return False
    def require_plain_hash(self, call: ast.Call) -> None:
        for symbol in self.proof.metaclasses():
            for indexed in self.proof.metaclass_ancestry(symbol):
                if self.proof.method(indexed, '__hash__') or self.proof.method(indexed, '__eq__'): self.refuse(call, f"hashes the class with `{indexed.qualname}`'s own `__hash__` or `__eq__`")
    def builtin_container(self, expr: ast.expr, owner: CompactIndexedClass, line: int) -> BuiltinContainer | None:
        match expr:
            case ast.Name(id=local) if (stored := self.local_container(local)) is not None: return self.builtin_container(stored, owner, line)
            case ast.Dict(keys=[]): return BuiltinContainer(dict, (), owner, line)
            case ast.List(elts=[]): return BuiltinContainer(list, (), owner, line)
            case ast.Call(func=ast.Name() as name, args=[], keywords=[]): return BuiltinContainer(kind, (), owner, line) if (kind := BUILTIN_CONTAINERS.get(self.proof.qualified(owner, name, line))) is not None else None
            case ast.Attribute(value=ast.Name() as holder, attr=attr):
                return self.declared_container(indexed, attr) if (indexed := self.proof.snapshot.class_overlap_verdicts.ancestor(self.proof.qualified(owner, holder, line))) is not None else None
            case ast.Call(func=ast.Attribute(value=receiver, attr='setdefault'), args=[_, default], keywords=[]):
                if (mapping := self.builtin_container(receiver, owner, line)) is None or mapping.kind is not dict or len(mapping.arguments) != 2: return None
                value = self.annotated_container(mapping.arguments[1], mapping.owner, mapping.line)
                stored = self.builtin_container(default, owner, line)
                return None if value is None or stored is None or stored.kind is not value.kind else value
        return None
    def local_container(self, name: str) -> ast.expr | None: return None
    def declared_container(self, indexed: CompactIndexedClass, attr: str) -> BuiltinContainer | None:
        for statement in self.proof.class_node(indexed).body:
            match statement:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=value) if name == attr and value is not None:
                    declared = self.annotated_container(annotation, indexed, statement.lineno)
                    stored = self.builtin_container(value, indexed, statement.lineno)
                    return None if declared is None or stored is None or stored.kind is not declared.kind else declared
        return None
    def annotated_container(self, annotation: ast.expr, owner: CompactIndexedClass, line: int) -> BuiltinContainer | None:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str): annotation = ast.parse(annotation.value, mode='eval').body
        head, arguments = (annotation.value, annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]) if isinstance(annotation, ast.Subscript) else (annotation, [])
        return None if not isinstance(head, (ast.Name, ast.Attribute)) else self.annotated_container(arguments[0], owner, line) if (qualified := self.proof.qualified(owner, head, line)) == 'typing.ClassVar' and len(arguments) == 1 else BuiltinContainer(kind, tuple(arguments), owner, line) if (kind := BUILTIN_CONTAINERS.get(qualified)) is not None else None
    @staticmethod
    def _single_module_function(parsed: ParsedModule, func_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        found: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        for stmt in parsed.module.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == func_name:
                if found is not None: return None
                found = stmt
            else:
                if isinstance(stmt, ast.ClassDef) and stmt.name == func_name: return None
                for child in ast.walk(stmt):
                    match child:
                        case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == func_name:
                            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): break
                            return None
        return found
    @staticmethod
    def _creation_code(node: ast.FunctionDef | ast.AsyncFunctionDef, parsed: ParsedModule, owner: CompactIndexedClass | None, *, is_method: bool) -> CreationCode: return CreationCode(node, f'{parsed.file_path}:{node.lineno}', owner, is_method=is_method, parsed_module=parsed)
    def callee(self, func: ast.expr) -> CreationCode | bool | None:
        match func:
            case ast.Name(id=func_name):
                if (parsed := (self.code.parsed_module or (self.proof.module(self.code.owner) if self.code.owner is not None else None))) is None: return None
                local_bound = {arg.arg for arg in (*self.code.node.args.posonlyargs, *self.code.node.args.args, *self.code.node.args.kwonlyargs)}
                if self.code.node.args.vararg is not None: local_bound.add(self.code.node.args.vararg.arg)
                if self.code.node.args.kwarg is not None: local_bound.add(self.code.node.args.kwarg.arg)
                if func_name in local_bound or any((isinstance(child, ast.Name) and child.id == func_name and isinstance(child.ctx, (ast.Store, ast.Del)) for child in ast.walk(self.code.node))): return None
                if (same_mod_fn := self._single_module_function(parsed, func_name)) is not None: return self._creation_code(same_mod_fn, parsed, self.code.owner, is_method=False)
                if (same_mod_ctor := module_callees(parsed.module.body).get(func_name)) is not None and same_mod_ctor.binds_receiver:
                    return self._creation_code(same_mod_ctor.function, parsed, self.code.owner, is_method=True)
                if (witness := self.proof.snapshot.module_binding_proof.reference_or_builtin_witness_at(parsed, func, line=parsed.module.body[-1].end_lineno or parsed.module.body[-1].lineno if parsed.module.body else func.lineno)) is None:
                    return None
                mod_name, _, attr = witness.qualified_name.rpartition('.')
                return None if not mod_name or not attr or (target_parsed := (next((scanned for scanned in self.proof.snapshot.parsed_modules if scanned.module_name == mod_name), None) or InstalledModule.parsed(mod_name))) is None else None if (target_fn := self._single_module_function(target_parsed, attr)) is None else self._creation_code(target_fn, target_parsed, self.code.owner if target_parsed.file_path == parsed.file_path else None, is_method=False)
            case ast.Attribute(value=ast.Name(id=receiver), attr=attr):
                if receiver in ('cls', 'mcs', 'self') and self.code.is_method and (self.code.owner is not None): return self.proof.method(self.code.owner, attr)
                if (owner := self.code.owner) is None or (qualified := self.proof.resolved(owner, func.value, self.proof.module_end(owner))) is None: return None
                if qualified in MODELLED_METACLASSES: return True
                if (indexed := self.proof.snapshot.class_overlap_verdicts.ancestor(qualified)) is None: return None
                verdicts = self.proof.snapshot.class_overlap_verdicts
                try: order = verdicts.linearized(indexed.symbol)
                except NeedsInput: order = (indexed.symbol,)
                for symbol in order:
                    if (anc := verdicts.ancestor(symbol)) is not None and (found := self.proof.method(anc, attr)) is not None: return found
                return None
        return None

@dataclass(frozen=True)
class BaseDropCreationProof(ClassCreationProof):
    dropped: tuple[str, ...] = ()
    'The symbols of the bases the drop removes.'
    @cached_property
    def header_is_subscripted(self) -> bool: return any((isinstance(base, ast.Subscript) for base in self.class_node(self.composer).bases))
    def reads(self, code: CreationCode, roles: dict[str, Role]) -> CreationReads: return BaseDropReads(self, code, roles)
    def require_pydantic_model_metaclass_unchanged(self, code: CreationCode) -> None:
        if code.node.name not in _METACLASS_CREATION_HOOKS:
            self.reads(code, self.metaclass_roles(code.node)).require()
            return
        if code.node.name == '__prepare__': return
        if self.header_is_subscripted:
            raise NeedsInput(f'{code.location} `{self.composer.qualname}` subscripts a base under `ModelMetaclass`: NRA needs a proof that dropping {self.owner_name} leaves generic metadata unchanged', NeededInput.PROOF)
        for indexed in self.ancestry:
            if indexed.symbol != PYDANTIC_BASE_MODEL:
                for hook_name in _PYDANTIC_COMPLETION_HOOKS:
                    if (hook := self.method(indexed, hook_name)) is not None: self.reads(hook, {self.first_parameter(hook.node): NEW_CLASS}).require()
        verdicts = self.snapshot.class_overlap_verdicts
        for dropped_symbol in self.dropped:
            if dropped_symbol == 'typing.Generic': raise NeedsInput(f'{code.location} dropping `typing.Generic` from `{self.composer.qualname}` changes `ModelMetaclass` generic checks', NeededInput.PROOF)
            if self.is_subclass_of(dropped_symbol, PYDANTIC_BASE_MODEL):
                raise NeedsInput(f'{code.location} dropping `BaseModel` subclass `{dropped_symbol}` from `{self.composer.qualname}` may change `_collect_bases_data`', NeededInput.PROOF)
            if (native := native_root_type(dropped_symbol)) is not None:
                if any(('model_config' in vars(anc) or 'Config' in vars(anc) for anc in inspect.getmro(native))):
                    raise NeedsInput(f'{code.location} dropped base `{dropped_symbol}` carries `model_config`', NeededInput.PROOF)
                continue
            for sym in verdicts.linearized(dropped_symbol):
                if (anc_native := native_root_type(sym)) is not None:
                    if 'model_config' in vars(anc_native) or 'Config' in vars(anc_native): raise NeedsInput(f'{code.location} dropped base `{dropped_symbol}` inherits `model_config`', NeededInput.PROOF)
                    continue
                if any((name in ('model_config', 'Config') for name, _ in self.own_bindings(sym, composed=False))):
                    raise NeedsInput(f'{code.location} dropped base `{dropped_symbol}` carries `model_config` or `Config`', NeededInput.PROOF)
    def changed_direct_bases_for_membership(self) -> frozenset[str] | None: return frozenset(self.dropped)

@dataclass
class OrderPreservingReads(CreationReads):
    def _is_specialized_mro_walk(self, attribute: ast.Attribute) -> bool: return self.first_found_walk(attribute) or self.binding_walk(attribute) or self.subclass_filtered_walk(attribute) or self.reversed_type_filtered_dict_walk(attribute) or self.prefixed_dict_member_walk(attribute) or self.mro_original_bases_walk(attribute)
    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        match parent:
            case ast.Attribute(attr="__mro__", ctx=ast.Load()) if (
                self._is_specialized_mro_walk(parent) or self.walked_by(parent) is not None
            ):
                return
            case ast.Yield() | ast.Tuple(ctx=ast.Load()) if isinstance(
                parent if isinstance(parent, ast.Yield) else self.parents.get(parent), ast.Yield | ast.Return
            ):
                # Handed back to the caller, alone or in a tuple, as a `return` hands it back.
                return
            case ast.GeneratorExp(elt=kept) | ast.ListComp(elt=kept) | ast.SetComp(elt=kept) if kept is node:
                # Kept in what the comprehension builds: the classes of the order it selects.
                return
            case ast.keyword(value=value) if value is node and isinstance(
                call := self.parents.get(parent), ast.Call
            ) and self.only_stores(call):
                return
            case ast.Call() if node in parent.args and self.only_stores(parent): return
        super().require_new_class(node, parent)
    def only_stores(self, call: ast.Call) -> bool:
        if (owner := self.code.owner) is None or not isinstance(call.func, ast.Name): return False
        constructed: CompactIndexedClass | None
        if call.func.id == ClassCreationProof.first_parameter(self.code.node) and any((isinstance(decorator, ast.Name) and decorator.id == 'classmethod' for decorator in self.code.node.decorator_list)):
            constructed = owner
        else:
            qualified = self.proof.resolved(owner, call.func, self.proof.module_end(owner))
            constructed = None if qualified is None else self.proof.snapshot.class_overlap_verdicts.ancestor(qualified)
        if constructed is None: return False
        pending, seen = ([constructed], set())
        while pending:
            if (current := pending.pop()).symbol in seen: continue
            seen.add(current.symbol)
            if (node := self.proof.class_node(current)).keywords or any((isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name in ('__new__', '__init__', '__post_init__') for statement in node.body)):
                return False
            for reference in current.base_references:
                if native_root_type((qualified_name := '.'.join(reference.resolved_parts))) is not None: continue
                if (base := self.proof.snapshot.class_overlap_verdicts.ancestor(qualified_name)) is None: return False
                pending.append(base)
        return True
    def walked_by(self, order: ast.Attribute) -> ast.For | ast.comprehension | None:
        if self.proof.walk.before != self.proof.walk.after: return None
        walked: ast.AST = order
        around = self.parents.get(walked)
        while True:
            match around:
                case ast.Call(func=ast.Name(id='reversed'), args=[only], keywords=[]) if only is walked: pass
                case ast.IfExp(body=body, orelse=orelse) if walked is body or walked is orelse: pass
                case _: break
            walked, around = (around, self.parents.get(around))
        return around if isinstance(around, _ITERATING_LOOP_NODES) and around.iter is walked and isinstance(around.target, ast.Name) else None
    def walked(self, iterable: ast.expr) -> Role | None:
        if self.proof.walk.before != self.proof.walk.after: return None
        match iterable:
            case ast.Call(func=ast.Name(id='reversed'), args=[inner], keywords=[]): return self.walked(inner)
            case ast.IfExp(body=body, orelse=orelse): return self.walked(body) or self.walked(orelse)
            case ast.Attribute(value=ast.Name(id=name), attr='__mro__') if self.roles.get(name) is NEW_CLASS: return None if self._is_specialized_mro_walk(iterable) else NEW_CLASS
        return None

@dataclass
class BaseDropReads(OrderPreservingReads):
    proof: BaseDropCreationProof
    @property
    def unproved(self) -> str: return f'NRA needs a proof that dropping {self.proof.owner_name} leaves it unchanged'
    def require_bases(self, node: ast.Name, parent: ast.AST | None) -> None:
        if self.bases_membership_unchanged(node): return
        match parent:
            case ast.Subscript(value=value, slice=ast.Constant(value=index), ctx=ast.Load()) if value is node and index.__class__ is int and self._dropped_preserves_base_index(index): return
        super().require_bases(node, parent)
    def _dropped_preserves_base_index(self, index: int) -> bool:
        dropped = frozenset(self.proof.dropped)
        before = tuple(('.'.join(ref.resolved_parts) for ref in self.proof.composer.base_references))
        after = tuple((sym for sym in before if sym not in dropped))
        try: return before[index] == after[index]
        except IndexError: return False
    def _dropped_base_has_own_binding(self, attr: str) -> bool | None:
        verdicts = self.proof.snapshot.class_overlap_verdicts
        for symbol in self.proof.dropped:
            if (native := native_root_type(symbol)) is not None:
                if attr in vars(native): return True
                continue
            if verdicts.ancestor(symbol) is None: return None
            if any((name == attr for name, _ in self.proof.own_bindings(symbol, composed=False))): return True
        return False
    def _dropped_base_has_mro_binding(self, attr: str) -> bool | None:
        verdicts = self.proof.snapshot.class_overlap_verdicts
        for symbol in self.proof.dropped:
            if (native := native_root_type(symbol)) is not None:
                if hasattr(native, attr): return True
                continue
            try: order = verdicts.linearized(symbol)
            except NeedsInput: return None
            for anc_sym in order:
                if (anc_native := native_root_type(anc_sym)) is not None:
                    if attr in vars(anc_native): return True
                    continue
                if verdicts.ancestor(anc_sym) is None: return None
                if any((name == attr for name, _ in self.proof.own_bindings(anc_sym, composed=False))): return True
        return False
    def _is_absent_dropped_base_read(self, node: ast.Name, parent: ast.AST | None) -> bool:
        match parent:
            case ast.Attribute(value=value, attr='__dict__', ctx=ast.Load()) if value is node:
                get_attr = self.parents.get(parent)
                if not (isinstance((get_call := (self.parents.get(get_attr) if isinstance(get_attr, ast.Attribute) and get_attr.attr == 'get' else None)), ast.Call) and get_call.func is get_attr and (1 <= len(get_call.args) <= 2) and (not get_call.keywords)) or (key_name := self._resolved_constant_str(get_call.args[0])) is None or self._dropped_base_has_own_binding(key_name) is not False:
                    return False
                if len(get_call.args) == 2:
                    if not isinstance(get_call.args[1], ast.Constant): return False
                    default_value = get_call.args[1].value
                else: default_value = None
                expr: ast.AST = get_call
                match (expr_parent := self.parents.get(expr)):
                    case ast.Compare(left=lhs, ops=[ast.Is() | ast.Eq()], comparators=[ast.Constant(value=expected)]) if lhs is get_call and expected != default_value: expr = expr_parent
                    case _ if bool(default_value): return False
                return False if not (isinstance((comp := self.parents.get(expr)), ast.GeneratorExp) and comp.elt is expr and (len(comp.generators) == 1) and isinstance(comp.generators[0].target, ast.Name) and (comp.generators[0].target.id == node.id) and isinstance(comp.generators[0].iter, ast.Name) and (self.roles.get(comp.generators[0].iter.id) is BASES)) else isinstance((any_call := self.parents.get(comp)), ast.Call) and isinstance(any_call.func, ast.Name) and self.is_builtin(any_call.func, 'builtins.any') and (any_call.args == [comp]) and (not any_call.keywords)
            case ast.Call(func=ast.Name() as fn, args=[value, key_expr, ast.Constant(value=None)], keywords=[]) if value is node and self.is_builtin(fn, 'builtins.getattr'):
                if (attr_name := self._resolved_constant_str(key_expr)) is None or self._dropped_base_has_mro_binding(attr_name) is not False: return False
                cursor: ast.AST | None = parent
                while cursor is not None and (not self._is_sequence_comprehension(cursor)):
                    cursor = self.parents.get(cursor)
                match cursor:
                    case ast.GeneratorExp(generators=[gen]) | ast.ListComp(generators=[gen]) | ast.SetComp(generators=[gen]) if isinstance(gen.target, ast.Name) and gen.target.id == node.id and isinstance(gen.iter, ast.Name) and (self.roles.get(gen.iter.id) is BASES):
                        return any((self._guard_excludes_none_getattr(guard, node.id, attr_name) for guard in gen.ifs))
                return False
        return False
    @staticmethod
    def _is_sequence_comprehension(node: ast.AST) -> bool:
        match node:
            case ast.GeneratorExp() | ast.ListComp() | ast.SetComp(): return True
        return False
    def _guard_excludes_none_getattr(self, guard: ast.expr, base_var: str, attr_name: str) -> bool:
        for conjunct in guard.values if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else [guard]:
            match conjunct:
                case ast.Compare(left=ast.Call(func=ast.Name() as fn, args=[ast.Name(id=tested), key_expr, ast.Constant(value=None)], keywords=[]), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]) if tested == base_var and self.is_builtin(fn, 'builtins.getattr') and (self._resolved_constant_str(key_expr) == attr_name):
                    return True
                case ast.Call(func=ast.Name() as fn, args=[ast.Name(id=tested), key_expr, ast.Constant(value=None)], keywords=[]) if tested == base_var and self.is_builtin(fn, 'builtins.getattr') and (self._resolved_constant_str(key_expr) == attr_name):
                    return True
        return False
    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None:
        if self._is_absent_dropped_base_read(node, parent): return
        dispatch = parent
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and (parent.func.id == 'type'):
            handler = self.parents.get(parent)
            dispatch = self.parents.get(handler) if handler is not None else None
        flattened = isinstance(dispatch, ast.Call) and (isinstance((loop := self.parents.get(dispatch)), ast.comprehension) and loop.iter is dispatch)
        table = self.dispatch_table(dispatch, node.id) if isinstance(dispatch, ast.Call) else None
        if flattened and table is not None and self.dropped_reach_empty_plain_answer(table): return
        self.refuse(parent or node, 'reads a base of the class, which may be a dropped one')
    def follow(self, call: ast.Call, node: ast.Name, role: Role) -> None:
        owner = self.code.owner
        if role is NEW_CLASS and owner is not None and (call.args[:1] == [node]) and (self.proof.resolved(owner, call.func, self.proof.module_end(owner)) in ORDER_READERS) or (role is BASES and call.args == [node] and (not call.keywords) and self._reduced_metaclass_filter_kept(call)):
            return
        super().follow(call, node, role)
    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        match parent:
            case ast.Attribute(attr='__annotations__' | '__annotate__', ctx=ast.Load()): return
            case ast.Attribute(attr='__dict__', ctx=ast.Load()) if not self.proof.header_is_subscripted or self.asks_no_header_bases(parent): return
            case ast.Call(func=ast.Name(id='getattr' | 'hasattr'), args=[value, ast.Name(id=key), *_]) if value is node and self.namespace_key(key): return
            case ast.Call(func=ast.Name() as func, args=[value], keywords=[]) if value is node and self.is_builtin(func, 'builtins.vars') and (not self.proof.header_is_subscripted or self.asks_no_header_bases(parent)):
                return
        super().require_new_class(node, parent)
    def namespace_key(self, name: str) -> bool:
        if len((stores := [node for node in ast.walk(self.code.node) if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)])) != 1: return False
        target: ast.AST = stores[0]
        if isinstance((loop := self.parents.get(target)), ast.Tuple) and loop.elts and (loop.elts[0] is target) and (len(loop.elts) == 2): target, loop, items = (loop, self.parents.get(loop), True)
        else: items = False
        if not isinstance(loop, _ITERATING_LOOP_NODES) or loop.target is not target: return False
        match (walked := loop.iter):
            case ast.Call(func=ast.Attribute(value=namespace, attr='items'), args=[], keywords=[]) if items: pass
            case ast.Call(func=ast.Attribute(value=namespace, attr='keys'), args=[], keywords=[]) if not items: pass
            case namespace if not items: pass
            case _: return False
        match namespace:
            case ast.Call(func=ast.Name(id='vars'), args=[ast.Name(id=owner)], keywords=[]): pass
            case ast.Attribute(value=ast.Name(id=owner), attr='__dict__'): pass
            case _: return False
        return False if self.roles.get(owner) is not NEW_CLASS else not self.proof.header_is_subscripted or self.skips_header_bases(loop, 'items' if items else 'keys')
    def local_container(self, name: str) -> ast.expr | None: return self.single_local_value(name)
    def require_namespace(self, node: ast.AST, parent: ast.AST | None) -> None:
        if not self.proof.header_is_subscripted or self.asks_no_header_bases(node): return
        super().require_namespace(node, parent)
    def iterated(self, loop: ast.For | ast.comprehension, role: Role) -> Role | None: return None if role is NAMESPACE and (not self.proof.header_is_subscripted or self.skips_header_bases(loop, 'keys')) else super().iterated(loop, role)
    def asks_no_header_bases(self, namespace: ast.AST) -> bool:
        match (parent := self.parents.get(namespace)):
            case ast.Subscript(value=value, slice=key) if value is namespace: return self.other_key(key) or self.only_tested(parent)
            case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[value]) if value is namespace: return True
            case ast.Attribute(attr='get'): return isinstance((call := self.parents.get(parent)), ast.Call) and call.func is parent and bool(call.args) and self.other_key(call.args[0])
            case ast.Attribute(attr='items' | 'values' | 'keys' as view):
                call = self.parents.get(parent)
                loop = self.parents.get(call) if call is not None else None
                return isinstance(call, ast.Call) and call.func is parent and (not call.args) and (not call.keywords) and isinstance(loop, _ITERATING_LOOP_NODES) and (loop.iter is call) and (self.skips_header_bases(loop, view) or self.finds_no_header_bases(loop))
            case ast.For() | ast.comprehension() if parent.iter is namespace: return self.skips_header_bases(parent, 'keys')
        return False
    def finds_no_header_bases(self, inner: ast.For | ast.comprehension) -> bool:
        outer = self.parents.get(inner)
        if not isinstance(inner, ast.For) or not isinstance(outer, ast.For) or outer.body != [inner] or (not (isinstance((walked := outer.iter), ast.Attribute) and walked.attr == '__mro__')) or (not self.first_found_walk(walked)):
            return False
        match inner.body:
            case [ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=found), attr='setdefault')))]: return all((not hasattr((), attribute) for attribute in self.found_reads(found, outer)))
        return False
    def only_tested(self, read: ast.AST) -> bool:
        match self.parents.get(read):
            case ast.Call(func=ast.Name(id='isinstance'), args=[tested, kind], keywords=[]) if tested is read: return self.plain_class(kind)
        return False
    def other_key(self, key: ast.AST | None) -> bool:
        if (text := (self._resolved_constant_str(key) if isinstance(key, ast.expr) else None)) is not None: return text != HEADER_BASES
        if not isinstance(key, ast.Name): return False
        if (bound := self.single_local_value(key.id)) is not None and self.joined_str_avoids(bound, (HEADER_BASES,)): return True
        if len((stores := [node for node in ast.walk(self.code.node) if isinstance(node, ast.Name) and node.id == key.id and isinstance(node.ctx, ast.Store)])) != 1: return False
        match self.parents.get(stores[0]):
            case ast.For(target=target, iter=ast.Tuple(elts=texts) | ast.List(elts=texts) | ast.Set(elts=texts)) | ast.comprehension(target=target, iter=ast.Tuple(elts=texts) | ast.List(elts=texts) | ast.Set(elts=texts)) if target is stores[0]:
                return all((isinstance(item, ast.Constant) and isinstance(item.value, str) and (item.value != HEADER_BASES) for item in texts))
        return False
    def skips_header_bases(self, loop: ast.For | ast.comprehension, view: str) -> bool:
        match (view, loop.target):
            case ['items', ast.Tuple(elts=[ast.Name(id=key), ast.Name(id=value)])]: pass
            case ['values', ast.Name(id=value)]: key = None
            case ['keys', ast.Name(id=key)]: value = None
            case _: return False
        if isinstance(loop, ast.comprehension): guard = loop.ifs[0] if loop.ifs else None
        else:
            match loop.body:
                case [ast.If(test=guard, orelse=[])] if not loop.orelse: pass
                case _: return False
            inside = frozenset(ast.walk(loop))
            if any((isinstance(node, ast.Name) and node.id in (key, value) and (node not in inside) for node in ast.walk(self.code.node))): return False
        if guard is None: return False
        owner = self.code.owner
        match guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard:
            case ast.Call(func=ast.Name(id='isinstance'), args=[ast.Name(id=tested), kind], keywords=[]) if tested == value: return self.plain_class(kind)
            case ast.Call(func=ast.Name(id='getattr'), args=[ast.Name(id=tested), ast.Constant(value=str() as attribute), ast.Constant(value=absent)], keywords=[]) if tested == value:
                return not absent and (not hasattr((), attribute))
            case ast.Call(func=ast.Name(id='callable'), args=[ast.Name(id=tested)], keywords=[]) if tested == value: return True
            case ast.Call(func=ast.Attribute(value=ast.Name(id=tested), attr='startswith'), args=[prefix], keywords=[]) if tested == key and owner is not None:
                return (text := self._resolved_constant_str(prefix)) is not None and (not HEADER_BASES.startswith(text))
        return False
    def metaclass_ancestors_of(self, symbol: str) -> frozenset[str] | None:
        if (native := native_root_type(symbol)) is not None: return frozenset((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(type(native)) if ancestor not in (type, object)))
        verdicts = self.proof.snapshot.class_overlap_verdicts
        try: order = verdicts.linearized(symbol)
        except NeedsInput: return None
        ancestors: set[str] = set()
        for current_symbol in order:
            if (native := native_root_type(current_symbol)) is not None:
                ancestors.update((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(type(native)) if ancestor not in (type, object)))
                continue
            if (indexed := verdicts.ancestor(current_symbol)) is None: return None
            node = self.proof.class_node(indexed)
            for keyword in node.keywords:
                if keyword.arg != 'metaclass': continue
                if (native_meta := native_root_type((meta_symbol := self.proof.qualified(indexed, keyword.value, node.lineno)))) is not None:
                    ancestors.update((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(native_meta) if ancestor not in (type, object)))
                    continue
                try: chain, _ = self.proof._walk_metaclasses((meta_symbol,))
                except NeedsInput: return None
                ancestors.add(meta_symbol)
                for meta_cls in chain:
                    ancestors.add(meta_cls.symbol)
                    for base_ref in meta_cls.base_references:
                        if (native_base := native_root_type('.'.join(base_ref.resolved_parts))) is not None:
                            ancestors.update((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(native_base) if ancestor not in (type, object)))
        return frozenset(ancestors)
    def metaclass_mro_of(self, symbol: str) -> tuple[str, ...] | None:
        if (native := native_root_type(symbol)) is not None: return tuple((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(type(native)) if ancestor is not object))
        verdicts = self.proof.snapshot.class_overlap_verdicts
        try: order = verdicts.linearized(symbol)
        except NeedsInput: return None
        meta_mros: list[tuple[str, ...]] = []
        for current_symbol in order:
            if (native := native_root_type(current_symbol)) is not None:
                if (mro := tuple((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(type(native)) if ancestor is not object))) != ('builtins.type',): meta_mros.append(mro)
                continue
            if (indexed := verdicts.ancestor(current_symbol)) is None: return None
            for ref in indexed.registry_facts.metaclass_references:
                if (native_meta := native_root_type((meta_symbol := self.proof.canonical('.'.join(ref.resolved_parts))))) is not None:
                    meta_mros.append(tuple((f'{ancestor.__module__}.{ancestor.__qualname__}' for ancestor in inspect.getmro(native_meta) if ancestor is not object)))
                    continue
                try: mro = verdicts.linearized(meta_symbol)
                except NeedsInput:
                    try: chain, _ = self.proof._walk_metaclasses((meta_symbol,))
                    except NeedsInput: return None
                    ordered: list[str] = [meta_symbol]
                    for meta_cls in chain:
                        if meta_cls.symbol not in ordered: ordered.append(meta_cls.symbol)
                        for base_ref in meta_cls.base_references:
                            if (native_base := native_root_type((base_sym := '.'.join(base_ref.resolved_parts)))) is not None:
                                for anc in inspect.getmro(native_base):
                                    if anc is not object and (name := f'{anc.__module__}.{anc.__qualname__}') not in ordered: ordered.append(name)
                            elif base_sym not in ordered: ordered.append(base_sym)
                    if 'builtins.type' not in ordered: ordered.append('builtins.type')
                    mro = tuple(ordered)
                else:
                    if 'builtins.type' not in mro: mro = (*mro, 'builtins.type')
                meta_mros.append(mro)
        if not meta_mros: return ('builtins.type',)
        most_derived = max(meta_mros, key=len)
        most_derived_set = frozenset(most_derived)
        return None if not all((mro[0] in most_derived_set for mro in meta_mros)) else most_derived
    def dropped_reach_empty_plain_answer(self, table: ast.ClassDef) -> bool:
        if (plain := self.plain_answer(table)) is None or ast.literal_eval(plain) not in (empty_values := ((), [], None, frozenset(), set())): return False
        handler_by_symbol: dict[str, ast.FunctionDef] = {self.handled_symbol(name, handler): handler for names, handler in self.handlers(table) for name in names}
        for symbol in self.proof.dropped:
            if (meta_mro := self.metaclass_mro_of(symbol)) is None or (winning_handler := next((handler_by_symbol[meta_sym] for meta_sym in meta_mro if meta_sym in handler_by_symbol), None)) is None: return False
            if (answer := self.answer(winning_handler)) is not None and ast.literal_eval(answer) in empty_values or self._handler_returns_empty_for_unregistered_family_member(winning_handler, symbol, empty_values):
                continue
            return False
        return True
    def _handler_returns_empty_for_unregistered_family_member(self, handler: ast.FunctionDef, symbol: str, empty_values: tuple[object, ...]) -> bool:
        if len((body := [stmt for stmt in handler.body if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))])) != 1 or not (params := [arg.arg for arg in (*handler.args.posonlyargs, *handler.args.args)]):
            return False
        base_param = params[-1]
        match body[0]:
            case ast.Return(value=ast.IfExp(test=ast.Compare(left=ast.Name(id=tested), ops=[ast.In()], comparators=[ast.Call(func=ast.Attribute(value=ast.Name(id='dict'), attr='values'), args=[ast.Attribute(value=ast.Attribute(value=ast.Name(id=cfg_owner), attr='__registry_config__'), attr='registry_dict')], keywords=[])]), orelse=orelse_expr)) if tested == base_param and cfg_owner == base_param:
                pass
            case _: return False
        try:
            if ast.literal_eval(orelse_expr) not in empty_values: return False
        except (ValueError, TypeError, SyntaxError): return False
        if (indexed := self.proof.snapshot.class_overlap_verdicts.ancestor(symbol)) is None: return False
        for kw in self.proof.class_node(indexed).keywords:
            match kw:
                case ast.keyword(arg='declared_name', value=ast.Constant(value=None)): return True
        return False
    def handled_symbol(self, name: str, handler: ast.FunctionDef) -> str: return self._handled_symbol_in(self.code.owner, name, handler)
    def _handled_symbol_in(self, owner: CompactIndexedClass | None, name: str, handler: ast.FunctionDef) -> str:
        if owner is None: return name
        return name if (witness := self.proof.snapshot.module_binding_proof.reference_or_builtin_witness_at(self.proof.module(owner), ast.parse(name, mode='eval').body, line=handler.lineno)) is None else witness.qualified_name
    def _metaclass_filter_kept_metas(self, callee: CreationCode) -> frozenset[str] | None:
        if callee.owner is None or len((body := [item for item in callee.node.body if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))])) != 1 or len((params := [arg.arg for arg in (*callee.node.args.posonlyargs, *callee.node.args.args)])) < 2:
            return None
        bases_param = params[1]
        match body[0]:
            case ast.Return(value=ast.Call(func=ast.Name(id='tuple' | 'list' | 'set' | 'frozenset'), args=[ast.GeneratorExp(elt=ast.Name(id=elem), generators=[ast.comprehension(target=ast.Name(id=base_var), iter=ast.Name(id=iter_name), ifs=[], is_async=0), ast.comprehension(target=ast.Name(id=inner_var), iter=ast.Call(func=ast.Call(func=ast.Attribute(value=ast.Name(id='cls' | 'self'), attr='handler_for'), args=[ast.Call(func=ast.Name(id='type'), args=[ast.Name(id=typed_var)], keywords=[])], keywords=[]), args=[ast.Name(id=passed_var)], keywords=[]), ifs=[], is_async=0)])], keywords=[])) if iter_name == bases_param and typed_var == passed_var == base_var and (elem == inner_var):
                pass
            case _: return None
        if (plain := self.plain_answer((table := self.proof.class_node(callee.owner)))) is None or ast.literal_eval(plain) not in ((), [], None, frozenset(), set()): return None
        kept: set[str] = set()
        for names, handler in self.handlers(table):
            if names == ('type',) or ((literal := self.answer(handler)) is not None and ast.literal_eval(literal) in ((), [], None, frozenset(), set())): continue
            handler_body = [item for item in handler.body if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))]
            if len((handler_params := [arg.arg for arg in (*handler.args.posonlyargs, *handler.args.args)])) != 1 or len(handler_body) != 1: return None
            match handler_body[0]:
                case ast.Return(value=ast.Tuple(elts=[ast.Name(id=ret)]) | ast.List(elts=[ast.Name(id=ret)])) if ret == handler_params[0]:
                    kept.update((self._handled_symbol_in(callee.owner, name, handler) for name in names))
                case _: return None
        return frozenset(kept) if kept else None
    def _reduced_metaclass_filter_kept(self, call: ast.Call) -> bool:
        if (owner := self.code.owner) is None: return False
        match (parent := self.parents.get(call)):
            case ast.Assign(targets=[ast.Name(id=result_name)], value=assigned) if assigned is call: pass
            case ast.AnnAssign(target=ast.Name(id=result_name), value=assigned) if assigned is call: pass
            case _: return False
        if len([node for node in ast.walk(self.code.node) if isinstance(node, ast.Name) and node.id == result_name and isinstance(node.ctx, ast.Store)]) != 1 or not isinstance((target := self.callee(call.func)), CreationCode) or (kept_metas := self._metaclass_filter_kept_metas(target)) is None:
            return False
        reductions: list[tuple[str, str, str | None]] = []
        for node in ast.walk(self.code.node):
            if isinstance(node, ast.Name) and node.id == result_name and isinstance(node.ctx, ast.Load):
                match (use := self.parents.get(node)):
                    case ast.Call(func=ast.Name() as fn, args=[arg], keywords=[]) if arg is node and self.is_builtin(fn, 'builtins.bool'): continue
                    case ast.UnaryOp(op=ast.Not()) | ast.If() | ast.IfExp() | ast.BoolOp(): continue
                    case ast.comprehension(target=ast.Name(id=elem_var), iter=iter_node, ifs=ifs, is_async=0) if iter_node is node:
                        if not isinstance((comp := self.parents.get(use)), ast.SetComp) or len(comp.generators) != 1: return False
                        match comp.elt:
                            case ast.Attribute(value=ast.Name(id=attr_base), attr=attr_name, ctx=ast.Load()) if attr_base == elem_var: pass
                            case _: return False
                        sentinel_symbol: str | None = None
                        if ifs:
                            if len(ifs) != 1: return False
                            match ifs[0]:
                                case ast.Compare(left=ast.Name(id=tested), ops=[ast.IsNot()], comparators=[sentinel_expr]) if tested == elem_var:
                                    if (sentinel_symbol := self.proof.resolved(owner, sentinel_expr, self.proof.module_end(owner))) is None: return False
                                case _: return False
                        match (comp_parent := self.parents.get(comp)):
                            case ast.Assign(targets=[ast.Name(id=roots_name)], value=v) if v is comp: pass
                            case ast.AnnAssign(target=ast.Name(id=roots_name), value=v) if v is comp: pass
                            case _: return False
                        reductions.append((roots_name, attr_name, sentinel_symbol))
                    case _: return False
        verdicts = self.proof.snapshot.class_overlap_verdicts
        dropped_set = frozenset(self.proof.dropped)
        retained_direct = tuple(('.'.join(ref.resolved_parts) for ref in self.proof.composer.base_references if '.'.join(ref.resolved_parts) not in dropped_set))
        for dropped_symbol in self.proof.dropped:
            if (d_metas := self.metaclass_ancestors_of(dropped_symbol)) is None: return False
            if d_metas.isdisjoint(kept_metas): continue
            covered = False
            for retained in retained_direct:
                try: retained_order = verdicts.linearized(retained)
                except NeedsInput: continue
                if dropped_symbol not in retained_order or (r_metas := self.metaclass_ancestors_of(retained)) is None or r_metas.isdisjoint(kept_metas): continue
                if all((sentinel is not None and dropped_symbol == sentinel or (dropped_symbol != sentinel and retained != sentinel and self._unique_root_attr_inherited(roots_name, attr_name, result_name, retained, dropped_symbol)) for roots_name, attr_name, sentinel in reductions)):
                    covered = True
                    break
            if not covered: return False
        return True
    def _unique_root_attr_inherited(self, roots_name: str, attr_name: str, result_name: str, retained: str, dropped: str) -> bool:
        has_uniqueness_guard = False
        for stmt in ast.walk(self.code.node):
            match stmt:
                case ast.If(test=ast.Compare(left=ast.Call(func=ast.Name(id='len'), args=[ast.Name(id=checked)], keywords=[]), ops=[ast.Gt()], comparators=[ast.Constant(value=1)]), body=[ast.Raise()]) if checked == roots_name:
                    has_uniqueness_guard = True
                    break
        if not has_uniqueness_guard: return False
        new_class_names = frozenset((name for name, role in self.roles.items() if role is NEW_CLASS))
        namespace_names = frozenset((name for name, role in self.roles.items() if role is NAMESPACE))
        if not new_class_names or len([stmt for stmt in ast.walk(self.code.node) if isinstance(stmt, ast.Assign) and any((isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and (t.value.id in new_class_names) and (t.attr == attr_name) for t in stmt.targets))]) != 2:
            return False
        root_expr: ast.expr | None = None
        for stmt in ast.walk(self.code.node):
            match stmt:
                case ast.If(test=test_expr, body=[ast.Assign(targets=[ast.Attribute(value=ast.Name(id=lhs1), attr=a1)], value=ast.Name(id=rhs1))], orelse=[ast.For(target=ast.Name(id=loop_var), iter=ast.Name(id=iter_name), body=[ast.Assign(targets=[ast.Attribute(value=ast.Name(id=lhs2), attr=a2)], value=ast.Name(id=rhs2))], orelse=[])]) if lhs1 in new_class_names and rhs1 == lhs1 and (lhs2 in new_class_names) and (a1 == a2 == attr_name) and (iter_name == roots_name) and (rhs2 == loop_var):
                    root_expr = test_expr
                    break
        if root_expr is None: return False
        if isinstance(root_expr, ast.Name):
            if (resolved := self.single_local_value(root_expr.id)) is None: return False
            root_expr = resolved
        kwonly_params = frozenset((arg.arg for arg in self.code.node.args.kwonlyargs))
        root_keywords: set[str] = set()
        root_namespace_keys: set[str] = set()
        for term in list(root_expr.values) if isinstance(root_expr, ast.BoolOp) and isinstance(root_expr.op, ast.Or) else [root_expr]:
            match term:
                case ast.Compare(left=ast.Name(id=kw), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]) if kw in kwonly_params: root_keywords.add(kw)
                case ast.Name(id=kw) if kw in kwonly_params: root_keywords.add(kw)
                case ast.Compare(left=ast.Constant(value=str() as key), ops=[ast.In()], comparators=[ast.Name(id=ns)]) if ns in namespace_names: root_namespace_keys.add(key)
                case ast.BoolOp(op=ast.And(), values=[ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=empty_roots)), ast.Call(func=ast.Name(id='bool'), args=[ast.Name(id=nonempty)], keywords=[])]) if empty_roots == roots_name and nonempty == result_name:
                    continue
                case ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=empty_roots)) if empty_roots == roots_name: continue
                case _: return False
        forbidden_body_names = root_namespace_keys | {attr_name}
        verdicts = self.proof.snapshot.class_overlap_verdicts
        try: retained_order = verdicts.linearized(retained)
        except NeedsInput: return False
        for current in retained_order:
            if current == dropped: continue
            try: current_order = verdicts.linearized(current)
            except NeedsInput: return False
            if dropped not in current_order: continue
            if (indexed := verdicts.ancestor(current)) is None: return False
            node = self.proof.class_node(indexed)
            if any((keyword.arg in root_keywords for keyword in node.keywords)): return False
            for stmt in node.body:
                match stmt:
                    case ast.Assign(targets=targets):
                        for target in targets:
                            if any((isinstance(bound, ast.Name) and bound.id in forbidden_body_names for bound in ast.walk(target))): return False
                    case ast.AnnAssign(target=ast.Name(id=bound)) if bound in forbidden_body_names: return False
                    case ast.FunctionDef(name=bound) | ast.AsyncFunctionDef(name=bound) | ast.ClassDef(name=bound) if bound in forbidden_body_names: return False
        return True

@dataclass
class ConstructionReads(CreationReads):
    unproved = ConstantProperty[str]('NRA needs a proof that its creation keeps the parameters a call binds')
    def require_bases(self, node: ast.Name, parent: ast.AST | None) -> None: return
    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None: return
    def iterated(self, loop: ast.For | ast.comprehension, role: Role) -> Role | None: return None
    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        match parent:
            case ast.Attribute(attr=attr, ctx=ast.Store()) if attr in self.proof.moved: self.refuse(parent, 'sets what a call binds')
            case ast.Attribute(attr=attr, ctx=ast.Load()) if attr in INTROSPECTION: return
            case ast.Call(func=ast.Name(id='setattr'), args=[value, ast.Constant(value=key), *_]) if value is node and key in self.proof.moved: self.refuse(parent, 'sets what a call binds')
        super().require_new_class(node, parent)

@dataclass(frozen=True)
class NewClassCall(DefinedMemberAnswers[CreationCode]):
    reads: CreationReads
    call: ast.Call
    def assigned(self, owner: CompactIndexedClass, declaration: CompactClassMemberDeclaration) -> CreationCode: self.reads.refuse(self.call, f'calls a value `{owner.qualname}` assigns, not a method it defines')
    def defined(self, owner: CompactIndexedClass, declaration: CompactCallableMemberDeclaration) -> CreationCode:
        if (code := self.reads.proof.method(owner, declaration.name)) is None: self.reads.refuse(self.call, f'calls `{declaration.name}`, which `{owner.qualname}` binds without a def')
        return code
    def missing(self) -> CreationCode: self.reads.refuse(self.call, 'calls a method no class in its MRO declares')
    def ambiguous(self) -> CreationCode: self.reads.refuse(self.call, 'calls a method its first declaring class binds twice')
    def open(self) -> CreationCode:
        authority = self.reads.proof.class_index.declared_mro_authority
        mro = authority.resolve(self.reads.proof.composer.symbol).mro_type
        outside = [entry.__name__ for entry in mro.__mro__ if authority.bases.is_opaque(entry)] if mro is not None else []
        self.reads.refuse(self.call, f"calls a method no scanned class declares; the MRO reaches {outside or 'an unresolved base'} outside the scan")
