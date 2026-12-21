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

from nominal_refactor_advisor.foreign_family import (
    AssignmentStatement,
    AttributeAccess,
    ClassDefinition,
    FunctionDefinition,
    IfStatement,
    NameExpression,
    NameRead,
    NestedScope,
)
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import (
    CONDITIONAL_BRANCH_NODES,
    SCOPE_DECLARATION_NODES,
    ExpressionReference,
    ast_line_span,
)
from nominal_refactor_advisor.ast_tools import (
    AstParentIndex,
    ParsedModule,
    ParsedModuleFact,
    ParsedModuleSet,
    ParsedModuleSetFact,
)
from nominal_refactor_advisor.class_index import (
    CompactCallableMemberDeclaration,
    CompactClassMemberDeclaration,
    CompactIndexedClass,
    DefinedMemberAnswers,
)
from nominal_refactor_advisor.class_creation_store import (
    ABC_META,
    AUTO_REGISTER_PROTOCOL_NAMES,
    MODELLED_METACLASSES,
    REGISTRY_NAMES,
    module_callees,
    unwrap_cast,
)
from nominal_refactor_advisor.class_mro import NativeMroBase, native_root_type
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.lexical_bindings import ScopeBindingCollector
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty



_ITERATING_LOOP_NODES: Final = (ast.For, ast.comprehension)
_METACLASS_CREATION_HOOKS: Final = ("__new__", "__prepare__")
_PYDANTIC_COMPLETION_HOOKS: Final = ("__pydantic_init_subclass__", "__pydantic_on_complete__")
_UNSLOTTED_INSTANCE_KEYS: Final = ("__dict__", "__weakref__")


@dataclass(frozen=True)
class _ModuleAnnotationNames(ParsedModuleFact):
    """Every name an annotation in one parsed module spells, string annotations included."""

    names: frozenset[str]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleAnnotationNames:
        names: set[str] = set()
        index = module.syntax_index
        for _idx, ann_assign in index.indexed_nodes_of_type(ast.AnnAssign):
            if ann_assign.annotation is not None:
                names.update(AnnotationNames.spelled(ann_assign.annotation))
        for _idx, arg_node in index.indexed_nodes_of_type(ast.arg):
            if arg_node.annotation is not None:
                names.update(AnnotationNames.spelled(arg_node.annotation))
        for _idx, func_node in index.indexed_nodes_of_type(ast.FunctionDef):
            if func_node.returns is not None:
                names.update(AnnotationNames.spelled(func_node.returns))
        for _idx, async_func_node in index.indexed_nodes_of_type(ast.AsyncFunctionDef):
            if async_func_node.returns is not None:
                names.update(AnnotationNames.spelled(async_func_node.returns))
        return cls(frozenset(names))


@dataclass(frozen=True)
class DirectSubclassAttributeReads(ParsedModuleSetFact):
    """Every `.__subclasses__` attribute read across the scanned module set."""

    reads: tuple[tuple[ParsedModule, ast.Attribute], ...]
    truth_sites: frozenset[tuple[str, int, int]] = frozenset()
    custom_owners: frozenset[str] = frozenset()

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> DirectSubclassAttributeReads:
        found: list[tuple[ParsedModule, ast.Attribute]] = []
        truth_sites: set[tuple[str, int, int]] = set()
        custom_owners: set[str] = set()
        for parsed_module in modules:
            if "__subclasses__" not in parsed_module.source:
                continue
            index = parsed_module.syntax_index
            bindings = parsed_module.fact(GlobalTypeVariableSources).scope_bindings
            for node_index, declaration in index.indexed_nodes_of_type(ast.ClassDef):
                if "__subclasses__" in bindings[declaration]:
                    enclosing = index.scopes[index.scope_ids[node_index]].names
                    custom_owners.add(".".join((parsed_module.module_name, *enclosing, declaration.name)))
            for node_index, attr in index.indexed_nodes_of_type(ast.Attribute):
                if attr.attr != "__subclasses__":
                    continue
                found.append((parsed_module, attr))
                for call in ExpressionReference.decoded(index.parent_node(node_index)).argumentless_calls:
                    if call.func is not attr:
                        continue
                    call_index = index.parent_indices[node_index]
                    parent = index.parent_node(call_index)
                    if isinstance(parent, CONDITIONAL_BRANCH_NODES) and parent.test is call:
                        truth_sites.add((parsed_module.file_path, attr.lineno, attr.col_offset))
        return cls(tuple(found), frozenset(truth_sites), frozenset(custom_owners))


@dataclass(frozen=True)
class AnnotationNames(ParsedModuleSetFact):
    """Every name an annotation in one state's modules spells, string annotations
    included: the only names a namespace passed as `localns` to `get_type_hints`
    can answer."""

    names: frozenset[str]

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> AnnotationNames:
        names: set[str] = set()
        for module in modules:
            names.update(module.fact(_ModuleAnnotationNames).names)
        return cls(frozenset(names))

    @classmethod
    def spelled(cls, annotation: ast.expr, *, allow_string_ref: bool = True) -> Iterator[str]:
        match annotation:
            case ast.Name(id=name):
                yield name
            case ast.Constant(value=str() as text) if allow_string_ref:
                try:
                    parsed = ast.parse(text, mode="eval").body
                except SyntaxError:
                    return
                else:
                    yield from cls.spelled(parsed, allow_string_ref=True)
            case ast.Subscript(value=value, slice=slice_expr):
                yield from cls.spelled(value, allow_string_ref=False)
                is_literal = (
                    (isinstance(value, ast.Name) and value.id == "Literal")
                    or (isinstance(value, ast.Attribute) and value.attr == "Literal")
                )
                if is_literal:
                    return
                is_annotated = (
                    (isinstance(value, ast.Name) and value.id == "Annotated")
                    or (isinstance(value, ast.Attribute) and value.attr == "Annotated")
                )
                if is_annotated and isinstance(slice_expr, ast.Tuple) and slice_expr.elts:
                    yield from cls.spelled(slice_expr.elts[0], allow_string_ref=True)
                    for meta in slice_expr.elts[1:]:
                        yield from cls.spelled(meta, allow_string_ref=False)
                    return
                yield from cls.spelled(slice_expr, allow_string_ref=True)
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                yield from cls.spelled(left, allow_string_ref=allow_string_ref)
                yield from cls.spelled(right, allow_string_ref=allow_string_ref)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts:
                    yield from cls.spelled(elt, allow_string_ref=allow_string_ref)
            case _:
                for child in ast.iter_child_nodes(annotation):
                    if isinstance(child, ast.expr):
                        yield from cls.spelled(child, allow_string_ref=False)
                    elif isinstance(child, ast.keyword) and isinstance(child.value, ast.expr):
                        yield from cls.spelled(child.value, allow_string_ref=False)


def namespace_feeds_get_type_hints_localns(
    node: ast.AST, parents: dict[ast.AST, ast.AST]
) -> bool:
    """Whether a class namespace expression only becomes `localns` of `get_type_hints`,
    directly or merged through `dict(...)` and `|`."""

    current: ast.AST = node
    while True:
        parent = parents.get(current)
        match parent:
            case ast.Call(func=ast.Name(id="dict"), args=[only], keywords=[]) if only is current:
                current = parent
            case ast.BinOp(op=ast.BitOr()):
                current = parent
            case ast.keyword(arg="localns"):
                call = parents.get(parent)
                match call:
                    case ast.Call(func=ast.Name(id="get_type_hints") | ast.Attribute(attr="get_type_hints")):
                        return True
                return False
            case _:
                return False


@dataclass(frozen=True)
class _ModuleSingleBindingsFact(ParsedModuleFact):
    """Per-module top-level single-assigned expressions and single `from ... import` bindings."""

    assigned_exprs: Mapping[str, ast.expr]
    imported_from: Mapping[str, tuple[str, str]]

    @classmethod
    def derive(cls, parsed: ParsedModule) -> _ModuleSingleBindingsFact:
        global_names: set[str] = set()
        for node in ast.walk(parsed.module):
            if isinstance(node, ast.Global):
                global_names.update(node.names)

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
                        assign_blocked.add(alias.asname or alias.name.partition(".")[0])
                case (
                    ast.FunctionDef(name=name)
                    | ast.AsyncFunctionDef(name=name)
                    | ast.ClassDef(name=name)
                ):
                    assign_blocked.add(name)
                    import_blocked.add(name)
                case _:
                    for child in ast.walk(statement):
                        match child:
                            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                                assign_blocked.add(name)
                                import_blocked.add(name)
                            case (
                                ast.FunctionDef(name=name)
                                | ast.AsyncFunctionDef(name=name)
                                | ast.ClassDef(name=name)
                            ):
                                assign_blocked.add(name)
                                import_blocked.add(name)
                            case ast.alias(name=imported, asname=renamed):
                                assign_blocked.add(renamed or imported.partition(".")[0])

        return cls(
            assigned_exprs={
                name: expr
                for name, expr in assign_exprs.items()
                if assign_counts[name] == 1 and name not in assign_blocked
            },
            imported_from={
                name: target
                for name, target in import_from_targets.items()
                if import_from_counts[name] == 1 and name not in import_blocked
            },
        )


def single_assigned_module_expr(parsed: ParsedModule, attr_name: str) -> ast.expr | None:
    """The RHS expression `attr_name` holds in `parsed` when bound once at module top
    level and never rebound, deleted, or declared global."""

    return parsed.fact(_ModuleSingleBindingsFact).assigned_exprs.get(attr_name)


def single_assigned_module_constant_str(parsed: ParsedModule, attr_name: str) -> str | None:
    """The string literal `attr_name` holds in `parsed` when bound once at module top
    level and never rebound, deleted, or declared global."""

    expr = single_assigned_module_expr(parsed, attr_name)
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None


def resolve_module_expr(
    snapshot: CodemodSourceSnapshot, module: ParsedModule, name: str
) -> tuple[ast.expr, ParsedModule] | None:
    """Resolve a module-level or top-level imported single-assigned expression in `module`."""

    bindings_fact = module.fact(_ModuleSingleBindingsFact)
    direct = bindings_fact.assigned_exprs.get(name)
    if direct is not None:
        return (direct, module)
    imported_from = bindings_fact.imported_from.get(name)
    if imported_from is None:
        return None
    target_mod, target_attr = imported_from
    source_file = snapshot.module_import_graph.unique_source_file_for_module_name(target_mod)
    parsed = (
        snapshot.parsed_module_for_source_path(source_file.file_path)
        if source_file is not None
        else InstalledModule.parsed(target_mod)
    )
    if parsed is None:
        return None
    resolved = single_assigned_module_expr(parsed, target_attr)
    if resolved is None:
        return None
    return (resolved, parsed)


def resolve_module_constant_str(
    snapshot: CodemodSourceSnapshot, module: ParsedModule, name: str
) -> str | None:
    """Resolve a module-level or top-level imported string constant in `module`."""

    resolved = resolve_module_expr(snapshot, module, name)
    if resolved is None:
        return None
    expr, _ = resolved
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None


def resolve_module_call_expr(
    snapshot: CodemodSourceSnapshot, module: ParsedModule, expr: ast.expr
) -> tuple[ast.Call, ParsedModule] | None:
    """Resolve `expr` to a call node (directly, or through a single-assigned module global)."""

    if isinstance(expr, ast.Call):
        return (expr, module)
    if isinstance(expr, ast.Name):
        resolved = resolve_module_expr(snapshot, module, expr.id)
        if resolved is not None and isinstance(resolved[0], ast.Call):
            return (resolved[0], resolved[1])
    return None


def _find_class_def_by_qualname(
    module: ast.Module, qualname: str
) -> ast.ClassDef | None:
    parts = qualname.split(".")
    scope: Sequence[ast.stmt] = module.body
    found: ast.ClassDef | None = None
    for part in parts:
        found = None
        for stmt in scope:
            if isinstance(stmt, ast.ClassDef) and stmt.name == part:
                found = stmt
                scope = stmt.body
                break
        if found is None:
            return None
    return found


def single_assigned_class_constant_str(
    parsed: ParsedModule, class_qualname: str, attr_name: str
) -> str | None:
    """The string literal `class_qualname.attr_name` holds in `parsed` when bound
    once in the class body and never rebound or deleted in the class or module."""

    class_node = _find_class_def_by_qualname(parsed.module, class_qualname)
    if class_node is None:
        return None
    found: str | None = None
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(
                targets=[ast.Name(id=target)], value=ast.Constant(value=str() as text)
            ) if target == attr_name:
                if found is not None:
                    return None
                found = text
            case ast.AnnAssign(
                target=ast.Name(id=target), value=ast.Constant(value=str() as text)
            ) if target == attr_name:
                if found is not None:
                    return None
                found = text
            case _:
                for child in ast.walk(stmt):
                    match child:
                        case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == attr_name:
                            if isinstance(
                                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                            ):
                                break
                            return None
                        case (
                            ast.FunctionDef(name=name)
                            | ast.AsyncFunctionDef(name=name)
                            | ast.ClassDef(name=name)
                        ) if name == attr_name:
                            return None
    if found is None:
        return None
    simple_name = class_qualname.rpartition(".")[2]
    for node in ast.walk(parsed.module):
        match node:
            case ast.Attribute(
                value=ast.Name(id=owner), attr=attr, ctx=ast.Store() | ast.Del()
            ) if owner == simple_name and attr == attr_name:
                return None
            case ast.Call(
                func=ast.Name(id="setattr" | "delattr"),
                args=[ast.Name(id=owner), *_],
            ) if owner == simple_name:
                return None
    return found


def _class_has_enum_base(class_node: ast.ClassDef) -> bool:
    for base in class_node.bases:
        match base:
            case ast.Name(id=name) if name.endswith("Enum"):
                return True
            case ast.Attribute(attr=name) if name.endswith("Enum"):
                return True
    return False


def resolve_class_constant_str(
    snapshot: CodemodSourceSnapshot, module: ParsedModule, expr: ast.Attribute
) -> str | None:
    """Resolve `ClassName.ATTR` or `EnumClass.MEMBER.value` to its constant string literal."""

    require_enum = False
    target_expr = expr
    if expr.attr == "value" and isinstance(expr.value, ast.Attribute):
        target_expr = expr.value
        require_enum = True

    witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
        module, target_expr.value, line=target_expr.lineno
    )
    if witness is not None:
        qualified = witness.qualified_name
    elif isinstance(target_expr.value, ast.Name):
        qualified = f"{module.module_name}.{target_expr.value.id}"
    else:
        return None
    scanned_roots = frozenset(
        mod_name.split(".", 1)[0]
        for mod_name in snapshot.module_import_graph.known_module_names
    )

    def _lookup(qname: str) -> str | None:
        parts = qname.split(".")
        for split_at in range(len(parts) - 1, 0, -1):
            mod_name = ".".join(parts[:split_at])
            cls_qual = ".".join(parts[split_at:])
            target_parsed = next(
                (scanned for scanned in snapshot.parsed_modules if scanned.module_name == mod_name),
                None,
            ) or InstalledModule.parsed(mod_name)
            if target_parsed is None:
                continue
            if require_enum:
                class_node = _find_class_def_by_qualname(target_parsed.module, cls_qual)
                if class_node is None or not _class_has_enum_base(class_node):
                    continue
            found = single_assigned_class_constant_str(target_parsed, cls_qual, target_expr.attr)
            if found is not None:
                return found
        return None

    found = _lookup(qualified)
    if found is not None:
        return found
    # Follow installed package re-exports (e.g. `metaclass_registry.RegistryKeyAttribute`
    # -> `metaclass_registry.core.RegistryKeyAttribute`) without importing scanned repo code.
    mod_name, _, attr = qualified.rpartition(".")
    if mod_name and mod_name.split(".", 1)[0] not in scanned_roots:
        try:
            obj = getattr(import_module(mod_name), attr)
            canonical = f"{obj.__module__}.{obj.__qualname__}"
        except (ImportError, AttributeError):
            canonical = ""
        if canonical and canonical != qualified:
            return _lookup(canonical)
    return None


def constant_loop_key_avoids(
    parents: Mapping[ast.AST, ast.AST],
    node: ast.Name,
    avoided: frozenset[str],
) -> bool:
    """Whether `node` is a comprehension or non-rebound `for`-loop variable ranging
    strictly over literal string keys none of which is in `avoided`."""

    def _literal_avoided_strings(expr: ast.expr) -> bool:
        match expr:
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts) if elts:
                return all(
                    isinstance(elt, ast.Constant)
                    and isinstance(elt.value, str)
                    and elt.value not in avoided
                    for elt in elts
                )
        return False

    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in reversed(current.generators):
                if isinstance(generator.target, ast.Name) and generator.target.id == node.id:
                    return _literal_avoided_strings(generator.iter)
        elif isinstance(current, ast.For):
            if isinstance(current.target, ast.Name) and current.target.id == node.id:
                rebound = any(
                    isinstance(other, ast.Name)
                    and other.id == node.id
                    and isinstance(other.ctx, (ast.Store, ast.Del))
                    and other is not current.target
                    for other in ast.walk(current)
                )
                return not rebound and _literal_avoided_strings(current.iter)
        elif isinstance(current, NestedScope.members):
            return False
        current = parents.get(current)
    return False


def resolve_constant_str_expr(
    snapshot: CodemodSourceSnapshot, module: ParsedModule, expr: ast.expr
) -> str | None:
    """Resolve a literal string, module constant string, or class constant string."""

    match expr:
        case ast.Constant(value=str() as text):
            return text
        case ast.Name(id=name):
            return resolve_module_constant_str(snapshot, module, name)
        case ast.Attribute():
            return resolve_class_constant_str(snapshot, module, expr)
    return None


HEADER_BASES = "__orig_bases__"
"""The one name under which a class's own namespace holds its header's bases:
creation sets it when a base is subscripted."""

ORDER_READERS = frozenset(
    (
        "dataclasses.dataclass",
        "dataclasses.fields",
        "builtins.dir",
        "inspect.get_annotations",
        "annotationlib.get_annotations",
        "_abc._abc_init",
        "abc._abc_init",
    )
)
"""Functions of a class that read the classes of its order and their own bodies,
never the bases its header lists."""

PYDANTIC_MODEL_METACLASS = "pydantic._internal._model_construction.ModelMetaclass"
PYDANTIC_BASE_MODEL = "pydantic.main.BaseModel"
PYDANTIC_RESERVED_NAMES = frozenset(
    (
        "model_config",
        "Config",
        "model_post_init",
        "__hash__",
        "__init__",
        "__new__",
        "__annotations__",
        "__annotate__",
        "__class_vars__",
        "__private_attributes__",
        "__pydantic_fields__",
        "__pydantic_decorators__",
        "__pydantic_computed_fields__",
        "__pydantic_generic_metadata__",
        "__pydantic_parent_namespace__",
        "__pydantic_complete__",
        "__pydantic_custom_init__",
        "__pydantic_post_init__",
        "__pydantic_setattr_handlers__",
        "__pydantic_init_subclass__",
        "__pydantic_on_complete__",
        "model_fields",
        "model_computed_fields",
        "__slots__",
    )
)

INTROSPECTION = frozenset(
    ("__mro__", "__bases__", "__orig_bases__", "__dict__", "__annotations__", "__annotate__", "mro")
)
"""Attributes that show a class's bases or own body, which the move changes."""

CONSTRUCTION_NAMES = frozenset(
    (
        "__init__",
        "__new__",
        "__signature__",
        "__annotations__",
        "__annotate__",
        "__dataclass_fields__",
        "__dataclass_params__",
    )
)
"""What decides the parameters a call to a class binds, once its declarations are read."""

SUPER_CREATION = frozenset(("__new__", "__init__", "__init_subclass__", "__prepare__"))
CREATION_METHODS = frozenset(("__new__", "__init__", "__prepare__"))
DEPTH = 6

REFERENCE_STORES: dict[type, frozenset[str]] = {
    list: frozenset(("append", "insert")),
    set: frozenset(("add",)),
    dict: frozenset(("setdefault",)),
}
"""The builtin container methods that keep an argument by reference and run
nothing of it but its type's `__hash__` and `__eq__`: storing a class there
changes nothing a call to it binds. The builtins' surface does not say which
methods call their arguments, so this table declares it."""

BUILTIN_CONTAINERS = {f"builtins.{kind.__name__}": kind for kind in REFERENCE_STORES}


@dataclass(frozen=True)
class FunctionDecorator:
    """What a modelled decorator makes of the value it decorates: a value of
    `returns` (None: the same value), with `stores` set on it."""

    returns: type | None
    stores: frozenset[str] = frozenset()


FUNCTION_DECORATORS = {
    "abc.abstractmethod": FunctionDecorator(None, frozenset(("__isabstractmethod__",))),
    "builtins.classmethod": FunctionDecorator(classmethod),
    "builtins.staticmethod": FunctionDecorator(staticmethod),
    "builtins.property": FunctionDecorator(property),
    "functools.cached_property": FunctionDecorator(cached_property),
    "typing.final": FunctionDecorator(None, frozenset(("__final__",))),
    "typing.override": FunctionDecorator(None, frozenset(("__override__",))),
}
"""The decorators whose result NRA knows: the attributes a value they build
from a plain function has are its type's and the ones they store."""


@dataclass(frozen=True)
class FunctionReference:
    """One place a module may refer to a function by its name."""

    node: ast.AST
    parents: AstParentIndex

    def decorates(self) -> bool:
        """`@function`: the decorated value is the call's only argument."""

        match self.parents.get(self.node):
            case ast.FunctionDef(decorator_list=decorators) | ast.AsyncFunctionDef(
                decorator_list=decorators
            ) | ast.ClassDef(decorator_list=decorators):
                return any(decorator is self.node for decorator in decorators)
        return False

    def called_to_decorate(self) -> bool:
        """`@factory(...)`: what the call returns receives the decorated value."""

        match self.parents.get(self.node):
            case ast.Call(func=func) as call if func is self.node:
                return FunctionReference(call, self.parents).decorates()
        return False

    def returned_by(self, factory: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """`return function`, a statement of `factory`'s own body."""

        match self.parents.get(self.node):
            case ast.Return(value=value) as statement if value is self.node:
                return any(own is statement for own in factory.body)
        return False

    def exported(self) -> bool:
        """Whether a constant is an element of the module's `__all__`."""

        sequence = self.parents.get(self.node)
        match sequence, self.parents.get(sequence) if sequence is not None else None:
            case (
                ast.List() | ast.Tuple(),
                ast.Assign(targets=[ast.Name(id="__all__")], value=value)
                | ast.AugAssign(target=ast.Name(id="__all__"), value=value)
                | ast.AnnAssign(target=ast.Name(id="__all__"), value=value),
            ):
                return value is sequence
        return False


def declared_names(statement: ast.stmt) -> frozenset[str]:
    """The class-scope names one declaration statement binds."""

    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return frozenset((statement.name,))
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
        return frozenset((statement.target.id,))
    if isinstance(statement, ast.Assign):
        return frozenset(
            target.id for target in statement.targets if isinstance(target, ast.Name)
        )
    return frozenset()


def installed_class_node(
    indexed: CompactIndexedClass,
    *,
    repo_root: Path | None = None,
) -> ast.ClassDef:
    """A class an installed or sibling-repo module declares, from its parsed source."""

    parsed = InstalledModule.parsed(indexed.module_name, repo_root=repo_root)
    if parsed is None and repo_root is None:
        inferred_root = DeclaredRoot.enclosing_repo_root(Path(indexed.file_path))
        if inferred_root is not None:
            parsed = InstalledModule.parsed(
                indexed.module_name, repo_root=inferred_root
            )
    body: list[ast.stmt] = [] if parsed is None else parsed.module.body
    node: ast.ClassDef | None = None
    for name in indexed.qualname.split("."):
        node = next(
            (statement for statement in body if isinstance(statement, ast.ClassDef) and statement.name == name),
            None,
        )
        if node is None:
            raise NeedsInput(
                f"{indexed.file_path}:{indexed.line} `{indexed.qualname}` has no declaration NRA can read",
                NeededInput.PROOF,
            )
        body = node.body
    assert node is not None
    return node


class Role(ABC):
    """What a name in creation code holds, as far as the move is concerned.

    The role and the proof cross: a creation proof and a construction proof
    read the same role differently, so each role answers through its own
    method on the reads that meet it.
    """

    iteration: ClassVar[str]
    """What iterating a value in this role reads, when the role yields nothing."""

    parameter_names: ClassVar[tuple[str, ...]] = ()
    """Modelled metaclass-hook parameter names bound to this role."""

    @abstractmethod
    def require(self, reads: CreationReads, node: ast.Name, parent: ast.AST | None) -> None:
        """One read of a name holding this role is one the move leaves unchanged."""

        raise NotImplementedError

    def element(self, reads: CreationReads, loop: ast.For | ast.comprehension) -> Role | None:
        """What iterating a value in this role yields, for the loop's target."""

        return reads.iterated(loop, self)


class NamespaceRole(Role):
    """The namespace the class body filled, without the moved names once composed."""

    iteration = "iterates the class namespace, moved names included"
    parameter_names = ("attrs", "namespace")

    def require(self, reads: CreationReads, node: ast.Name, parent: ast.AST | None) -> None:
        reads.require_namespace(node, parent)


class BasesRole(Role):
    """The bases the class statement names; the move adds the owner."""

    iteration = "iterates the class's bases"
    parameter_names = ("bases",)

    def require(self, reads: CreationReads, node: ast.Name, parent: ast.AST | None) -> None:
        reads.require_bases(node, parent)

    def element(self, reads: CreationReads, loop: ast.For | ast.comprehension) -> Role | None:
        return BASE


class BaseRole(Role):
    """One base of the class."""

    iteration = "iterates a base of the class"

    def require(self, reads: CreationReads, node: ast.Name, parent: ast.AST | None) -> None:
        reads.require_base(node, parent)


class NewClassRole(Role):
    """The class being created, whose lookups can reach what the owner binds."""

    iteration = "iterates the new class"
    parameter_names = ("cls", "new_class")

    def require(self, reads: CreationReads, node: ast.Name, parent: ast.AST | None) -> None:
        reads.require_new_class(node, parent)


NAMESPACE = NamespaceRole()
BASES = BasesRole()
BASE = BaseRole()
NEW_CLASS = NewClassRole()


_IMPLICIT_VALUES = (
    str, int, tuple, dict, frozenset, type(None), types.FunctionType,
    types.GetSetDescriptorType, types.MemberDescriptorType, types.BuiltinFunctionType,
    types.WrapperDescriptorType, types.MethodDescriptorType, types.ClassMethodDescriptorType,
)
"""The types of what class creation binds by itself (`__module__`, `__doc__`,
`__dict__`, slot descriptors, a dataclass's generated methods) and of what a
native base's namespace holds."""


@dataclass(frozen=True)
class MroWalk:
    """What a walk of the new class's `__mro__` visits before and after the move.

    `vars()` of each class lists the names its own body binds, in the order it
    binds them; a walk keeping the first binding of each name finds every
    name's lookup winner, in the order the walk first meets the name.
    """

    before: tuple[str, ...]
    after: tuple[str, ...]
    """The class symbols the walk visits, in C3 order."""
    composer: str
    deleted: frozenset[str]
    """The names the composer's own body stops binding."""

    @classmethod
    def unmoved(cls, ancestry: tuple[CompactIndexedClass, ...]) -> MroWalk:
        order = tuple(indexed.symbol for indexed in ancestry)
        return cls(order, order, order[0] if order else "", frozenset())


@dataclass(frozen=True)
class CreationCode:
    """One function that runs while a class is created, with its source."""

    node: ast.FunctionDef | ast.AsyncFunctionDef
    location: str
    owner: CompactIndexedClass | None
    """The scanned class declaring it, for resolving `cls.` and `mcs.` calls."""
    is_method: bool = True
    parsed_module: ParsedModule | None = None


@dataclass(frozen=True)
class BuiltinContainer:
    """A value proved to be a builtin container, with the type arguments its
    declaration names, read where `owner`'s module binds names at `line`."""

    kind: type
    arguments: tuple[ast.expr, ...]
    owner: CompactIndexedClass
    line: int


class DirectSubclassEffect(ABC):
    """What the proved base change preserves about direct-child queries."""

    @abstractmethod
    def preserves_truth(self, proof: ClassCreationProof) -> bool: ...


class UnknownDirectSubclassEffect(DirectSubclassEffect):
    def preserves_truth(self, proof: ClassCreationProof) -> bool:
        return False


@dataclass(frozen=True)
class ReplacementDirectSubclassEffect(DirectSubclassEffect):
    """An already-declared replacement remains a direct child of every dropped base."""

    replacement: CompactIndexedClass

    def preserves_truth(self, proof: ClassCreationProof) -> bool:
        changed = proof.changed_direct_bases_for_membership()
        if changed is None or self.replacement.symbol == proof.composer.symbol:
            return False
        if proof.class_index.class_for(self.replacement.symbol) is None:
            return False
        if (
            self.replacement.file_path == proof.composer.file_path
            and proof.class_node(self.replacement).lineno > proof.class_node(proof.composer).lineno
        ):
            return False
        return changed <= frozenset(self.replacement.resolved_base_symbols)


@dataclass(frozen=True)
class ClassCreationProof:
    """Composing new owners leaves the composer's creation unchanged."""

    snapshot: CodemodSourceSnapshot
    composer: CompactIndexedClass
    ancestry: tuple[CompactIndexedClass, ...]
    owner_name: str
    moved: frozenset[str]
    abstract_moved: frozenset[str]
    walk: MroWalk
    direct_subclass_effect: DirectSubclassEffect = field(
        default_factory=UnknownDirectSubclassEffect, kw_only=True
    )

    @classmethod
    def composing(
        cls,
        snapshot: CodemodSourceSnapshot,
        composer: CompactIndexedClass,
        ancestry: tuple[CompactIndexedClass, ...],
        owners: tuple[tuple[str, ast.ClassDef], ...],
        walk: MroWalk,
    ) -> ClassCreationProof:
        """The proof for composing these owners: each owner's body leaves the
        composer, and its abstract members with it."""

        statements = tuple(
            statement for _name, node in owners for statement in node.body
        )
        return cls(
            snapshot,
            composer,
            ancestry,
            " + ".join(name for name, _node in owners),
            frozenset(name for statement in statements for name in declared_names(statement)),
            frozenset(
                statement.name
                for statement in statements
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(ast.unparse(decorator).endswith("abstractmethod") for decorator in statement.decorator_list)
            ),
            walk,
        )

    def require_unchanged(self) -> None:
        reserved = sorted(self.moved & REGISTRY_NAMES)
        autoregister_protocol_only = (
            any(
                indexed.declares_autoregister_meta
                for indexed in (self.composer, *self.ancestry)
            )
            and "__registry__" not in self.moved
            and frozenset(reserved) <= AUTO_REGISTER_PROTOCOL_NAMES
        )
        if reserved and not autoregister_protocol_only:
            raise NeedsInput(
                f"`{self.owner_name}` would take {reserved}, which `{self.composer.qualname}`'s "
                "creation reads to register it",
                NeededInput.PROOF,
            )
        if self.abstract_moved:
            raise NeedsInput(
                f"`{self.owner_name}` would take abstract {sorted(self.abstract_moved)}, which "
                f"`{self.composer.qualname}`'s creation reads",
                NeededInput.PROOF,
            )
        if not self.bases_unchanged():
            self.require_no_ancestor_direct_subclass_reads()
        for code, roles in self.creation_code():
            if code.owner is not None and code.owner.symbol == PYDANTIC_MODEL_METACLASS:
                self.require_pydantic_model_metaclass_unchanged(code)
            elif (
                code.owner is not None
                and code.owner.symbol == "metaclass_registry.declared_family.FamilyMeta"
                and self._family_meta_drop_unchanged(code)
            ):
                continue
            else:
                self.reads(code, roles).require()

    def _family_meta_drop_unchanged(self, code: CreationCode) -> bool:
        return False

    def require_no_ancestor_direct_subclass_reads(self) -> None:
        """Changing a class's direct bases changes `Base.__subclasses__()`; prove
        no ancestor's code and no scanned read on an affected ancestor enumerates
        direct subclasses via `__subclasses__()`."""

        family_symbols = frozenset(
            (self.composer.symbol, *(indexed.symbol for indexed in self.ancestry))
        )
        changed = self.changed_direct_bases_for_membership()
        affected_ancestors = (
            changed
            if changed is not None
            else frozenset(indexed.symbol for indexed in self.ancestry)
        )
        proof = self.snapshot.module_binding_proof
        for indexed in self.ancestry:
            self._require_ancestor_body_no_subclasses_reads(
                indexed,
                family_symbols,
            )
        for parsed_module, attr in self.snapshot.module_set.fact(
            DirectSubclassAttributeReads
        ).reads:
            witness = proof.reference_or_builtin_witness_at(
                parsed_module,
                attr.value,
                line=attr.lineno,
            )
            if witness is not None and witness.qualified_name in affected_ancestors:
                if self._subclass_read_unchanged(parsed_module, attr):
                    continue
                target_name = witness.qualified_name.rpartition(".")[2]
                raise NeedsInput(
                    f"{parsed_module.file_path}:{attr.lineno} `{ast.unparse(attr)}` "
                    f"reads direct subclasses of `{target_name}`, and changing "
                    f"`{self.composer.qualname}`'s direct bases ({self.owner_name}) "
                    "changes direct-subclass enumeration",
                    NeededInput.PROOF,
                )

    def require_unmodified_metaclass_lookup(self, attributes: frozenset[str]) -> None:
        """Prove named class attributes are not intercepted by a metaclass."""
        watched = attributes | {"__getattribute__"}
        verdicts = self.snapshot.class_overlap_verdicts
        pending = list(self.metaclasses())
        seen: set[str] = set()
        while pending:
            meta = pending.pop()
            if meta in seen or meta in ("builtins.type", ABC_META):
                continue
            seen.add(meta)
            declaration = verdicts.ancestor(meta)
            if declaration is None:
                raise NeedsInput(
                    f"Metaclass `{meta}` has no source proving attribute lookup",
                    NeededInput.PROOF,
                )
            node = self.class_node(declaration)
            if watched.intersection(declaration.member_binding_names) or any(
                keyword.arg == "metaclass" for keyword in node.keywords
            ):
                raise NeedsInput(
                    f"Metaclass `{meta}` may intercept {sorted(attributes)!r}",
                    NeededInput.PROOF,
                )
            pending.extend(".".join(reference.resolved_parts) for reference in declaration.base_references)

    def _subclass_read_unchanged(
        self, module: ParsedModule, read: ast.Attribute
    ) -> bool:
        readers = ClassAttributeReaders(self.snapshot)
        family = (
            readers.classmethod_receiver_family(module, read, read.value)
            or readers.annotated_family(module, read, read.value)
            or readers.subclass_family(module, read, read.value)
            or readers.annotated_iterable_family(module, read, read.value)
            or readers.popped_list_family(module, read, read.value)
            or readers.named(module, read.value)
        )
        if family is None or self.class_index.class_for(family) is None:
            return False
        self.require_unmodified_metaclass_lookup(frozenset({"__subclasses__"}))
        verdicts = self.snapshot.class_overlap_verdicts
        for symbol in verdicts.linearized(family):
            if NativeMroBase.for_qualified_name(symbol) is not None:
                continue
            declaration = verdicts.ancestor(symbol)
            if declaration is None or "__subclasses__" in declaration.member_binding_names:
                return False
        reads = self.snapshot.module_set.fact(DirectSubclassAttributeReads)
        for symbol in reads.custom_owners:
            if self.class_index.class_for(symbol) is None or family in verdicts.linearized(symbol):
                return False
        changed = self.changed_direct_bases_for_membership()
        if changed is not None and all(
            family not in verdicts.linearized(symbol) for symbol in changed
        ):
            return True
        if not self.direct_subclass_effect.preserves_truth(self):
            return False
        return (module.file_path, read.lineno, read.col_offset) in reads.truth_sites

    def _require_ancestor_body_no_subclasses_reads(
        self,
        indexed: CompactIndexedClass,
        family_symbols: frozenset[str],
    ) -> None:
        is_scanned = self.class_index.class_for(indexed.symbol) is not None
        parsed = (
            self.snapshot.parsed_module_for_source_path(indexed.file_path)
            if is_scanned
            else InstalledModule.parsed(indexed.module_name)
        )
        if parsed is None or "__subclasses__" not in parsed.source:
            return
        class_node = self.class_node(indexed)
        proof = self.snapshot.module_binding_proof
        start_line = class_node.lineno
        end_line = class_node.end_lineno or class_node.lineno
        watched = family_symbols | {"builtins.type"}
        for _idx, attr in parsed.syntax_index.indexed_nodes_of_type(ast.Attribute):
            if attr.attr != "__subclasses__":
                continue
            if not (start_line <= attr.lineno <= end_line):
                continue
            if is_scanned:
                witness = proof.reference_or_builtin_witness_at(
                    parsed,
                    attr.value,
                    line=attr.lineno,
                )
                if witness is not None and witness.qualified_name not in watched:
                    continue
            if self._subclass_read_unchanged(parsed, attr):
                continue
            raise NeedsInput(
                f"{indexed.file_path}:{attr.lineno} ancestor "
                f"`{indexed.qualname}` reads `{ast.unparse(attr)}`, and "
                f"changing `{self.composer.qualname}`'s direct bases "
                f"({self.owner_name}) changes direct-subclass enumeration",
                NeededInput.PROOF,
            )


    def require_pydantic_model_metaclass_unchanged(self, code: CreationCode) -> None:
        """Prove `pydantic.ModelMetaclass.__new__` / `__prepare__` produces the same
        model class when moving plain non-field methods onto a plain intermediate base."""

        if code.node.name not in _METACLASS_CREATION_HOOKS:
            self.reads(code, self.metaclass_roles(code.node)).require()
            return
        if code.node.name == "__prepare__":
            return
        if any(isinstance(base, ast.Subscript) for base in self.class_node(self.composer).bases):
            raise NeedsInput(
                f"{code.location} `{self.composer.qualname}` subscripts a base under "
                "`ModelMetaclass`: NRA needs a proof that generic metadata stays unchanged",
                NeededInput.PROOF,
            )
        for indexed in self.ancestry:
            if indexed.symbol == PYDANTIC_BASE_MODEL:
                continue
            for hook_name in _PYDANTIC_COMPLETION_HOOKS:
                hook = self.method(indexed, hook_name)
                if hook is not None:
                    self.reads(hook, {self.first_parameter(hook.node): NEW_CLASS}).require()
        if not self.moved:
            raise NeedsInput(
                f"{code.location} `ModelMetaclass.__new__` runs on `{self.composer.qualname}`: "
                f"NRA needs a proof that `{self.owner_name}` leaves it unchanged",
                NeededInput.PROOF,
            )
        bad_moved = sorted(
            name
            for name in self.moved
            if name in PYDANTIC_RESERVED_NAMES or name.startswith("_")
        )
        if bad_moved:
            raise NeedsInput(
                f"{code.location} moving {bad_moved} from `{self.composer.qualname}` may "
                "affect `ModelMetaclass` fields, config, or private attributes",
                NeededInput.PROOF,
            )
        for name, statement in self.own_bindings(self.composer.symbol, composed=False):
            if name not in self.moved:
                continue
            if not self._statement_is_plain_callable(self.composer, statement):
                raise NeedsInput(
                    f"{code.location} moving non-callable or custom-decorated `{name}` from "
                    f"`{self.composer.qualname}` may change `ModelMetaclass` schema or decorators",
                    NeededInput.PROOF,
                )
        for statement in self.runtime_body(self.composer, self.class_node(self.composer).body):
            if isinstance(statement, ast.AnnAssign) and declared_names(statement) & self.moved:
                raise NeedsInput(
                    f"{code.location} moving annotated field `{sorted(declared_names(statement) & self.moved)}` "
                    f"from `{self.composer.qualname}` may change `ModelMetaclass` fields",
                    NeededInput.PROOF,
                )
        before_set = frozenset(self.walk.before)
        after_set = frozenset(self.walk.after)
        if not before_set.issubset(after_set):
            raise NeedsInput(
                f"{code.location} `{self.composer.qualname}` drops bases from MRO under `ModelMetaclass`",
                NeededInput.PROOF,
            )
        for symbol in self.walk.after:
            if symbol in before_set:
                continue
            if symbol == "typing.Generic" or native_root_type(symbol) is not None:
                raise NeedsInput(
                    f"{code.location} gaining `{symbol}` on `{self.composer.qualname}` may "
                    "change `ModelMetaclass` metadata",
                    NeededInput.PROOF,
                )
            gained = self.walked(symbol)
            gained_node = self.class_node(gained)
            if gained_node.decorator_list:
                raise NeedsInput(
                    f"{code.location} gained base `{gained.qualname}` has decorators under `ModelMetaclass`",
                    NeededInput.PROOF,
                )
            for keyword in gained_node.keywords:
                if keyword.arg not in ("declared_name", "affix", "discovery_package"):
                    raise NeedsInput(
                        f"{code.location} gained base `{gained.qualname}` passes `{keyword.arg}` "
                        "keyword to `ModelMetaclass`",
                        NeededInput.PROOF,
                    )
            if not gained.base_references_are_complete:
                raise NeedsInput(
                    f"{code.location} gained base `{gained.qualname}` has unresolved bases under `ModelMetaclass`",
                    NeededInput.PROOF,
                )
            for ref in gained.base_references:
                ref_sym = ref.qualified_name
                if ref_sym in before_set:
                    continue
                if (native := native_root_type(ref_sym)) is not None and ref_sym != "typing.Generic":
                    if "model_config" not in vars(native) and "Config" not in vars(native):
                        continue
                raise NeedsInput(
                    f"{code.location} gained base `{gained.qualname}` adds base `{ref_sym}` "
                    "outside existing MRO under `ModelMetaclass`",
                    NeededInput.PROOF,
                )
            for statement in self.runtime_body(gained, gained_node.body):
                if isinstance(statement, ast.AnnAssign):
                    raise NeedsInput(
                        f"{code.location} gained base `{gained.qualname}` declares annotated "
                        "field under `ModelMetaclass`",
                        NeededInput.PROOF,
                    )
                if isinstance(statement, ast.Pass) or (
                    isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                ):
                    continue
                if not self._statement_is_plain_callable(gained, statement):
                    raise NeedsInput(
                        f"{code.location} gained base `{gained.qualname}` binds non-callable "
                        "member under `ModelMetaclass`",
                        NeededInput.PROOF,
                    )
                bound_names = declared_names(statement)
                if any(n in PYDANTIC_RESERVED_NAMES or n.startswith("_") for n in bound_names):
                    raise NeedsInput(
                        f"{code.location} gained base `{gained.qualname}` binds reserved/private "
                        f"{sorted(bound_names)} under `ModelMetaclass`",
                        NeededInput.PROOF,
                    )

    def reads(self, code: CreationCode, roles: dict[str, Role]) -> CreationReads:
        """How one creation function's reads are judged: here, a new owner joins the bases."""

        return CreationReads(self, code, roles)

    def bases_unchanged(self) -> bool:
        """Whether this move leaves `composer.__bases__` identical."""

        return False

    def changed_direct_bases_for_membership(self) -> frozenset[str] | None:
        """Existing class symbols whose direct presence in `composer.__bases__`
        changes under this move, or `None` when any class's membership may change."""

        return None

    @classmethod
    def dropping(
        cls,
        snapshot: CodemodSourceSnapshot,
        composer: CompactIndexedClass,
        ancestry: tuple[CompactIndexedClass, ...],
        dropped: tuple[str, ...],
    ) -> ClassCreationProof:
        """The proof that dropping restated bases leaves the class's creation as it
        is: its order does not change, so only creation code reading `bases` sees it."""

        return BaseDropCreationProof(
            snapshot,
            composer,
            ancestry,
            " + ".join(f"`{symbol.rpartition('.')[2]}`" for symbol in dropped),
            frozenset(),
            frozenset(),
            MroWalk.unmoved(ancestry),
            dropped,
        )

    @classmethod
    def rebasing(
        cls,
        snapshot: CodemodSourceSnapshot,
        composer: CompactIndexedClass,
        ancestry: tuple[CompactIndexedClass, ...],
        dropped: tuple[str, ...],
        replacement: CompactIndexedClass,
    ) -> ClassCreationProof:
        """The caller proves the replacement is declared/imported before the composer."""
        return replace(
            cls.dropping(snapshot, composer, ancestry, dropped),
            direct_subclass_effect=ReplacementDirectSubclassEffect(replacement),
        )

    @classmethod
    def constructing(
        cls,
        snapshot: CodemodSourceSnapshot,
        composer: CompactIndexedClass,
        ancestry: tuple[CompactIndexedClass, ...],
    ) -> ClassCreationProof:
        """The proof that creating `composer` keeps the parameters its declarations give a call."""

        return cls(
            snapshot, composer, ancestry, composer.qualname, CONSTRUCTION_NAMES, frozenset(),
            MroWalk.unmoved(ancestry),
        )

    def require_construction_kept(self) -> None:
        """Calling the class binds the parameters its declared MRO gives it.

        A decorator may replace the class, a metaclass `__call__` decides what a
        call binds, and creation code may store an `__init__` or annotations;
        anything else creation runs leaves the binding alone.
        """

        for indexed in self.ancestry:
            if not indexed.class_decorators_are_promotion_safe:
                raise NeedsInput(
                    f"{indexed.file_path}:{indexed.line} `{indexed.qualname}` is decorated by code "
                    "that may replace what a call binds: NRA needs a proof of its parameters",
                    NeededInput.PROOF,
                )
        for metaclass in self.metaclasses():
            for indexed in self.metaclass_ancestry(metaclass):
                call = self.method(indexed, "__call__")
                if call is not None:
                    raise NeedsInput(
                        f"{call.location} metaclass `{indexed.qualname}` defines `__call__`, which "
                        f"decides what a call to `{self.composer.qualname}` binds",
                        NeededInput.PROOF,
                    )
        for code, roles in self.creation_code():
            ConstructionReads(self, code, roles).require()

    def creation_code(self) -> Iterator[tuple[CreationCode, dict[str, Role]]]:
        """Each function that runs while the composer is created, with what its names hold."""

        for indexed in self.ancestry:
            hook = self.method(indexed, "__init_subclass__")
            if hook is not None:
                yield hook, {self.first_parameter(hook.node): NEW_CLASS}
        for metaclass in self.metaclasses():
            for code in self.metaclass_code(metaclass):
                yield code, self.metaclass_roles(code.node)

    @property
    def class_index(self):
        return self.snapshot.class_overlap_verdicts.class_index

    def carriers(
        self, order: tuple[str, ...], composed: bool, attributes: frozenset[str], stored: frozenset[str]
    ) -> tuple[str, ...]:
        """The names a first-found walk of `order` meets whose winning value may
        have one of `attributes`, in the order it meets them; `stored` are those
        scanned code may store on a function a class body declares."""

        found: dict[str, bool] = {}
        for symbol in order:
            if native_root_type(symbol) is not None:
                continue
            indexed = self.walked(symbol)
            for name, statement in self.own_bindings(symbol, composed):
                found.setdefault(name, self.may_carry(indexed, statement, attributes, stored))
        return tuple(name for name, carries in found.items() if carries)

    def walked(self, symbol: str) -> CompactIndexedClass:
        """A class the walk of the composer's MRO visits: the scan's or an installed one."""

        indexed = self.snapshot.class_overlap_verdicts.ancestor(symbol)
        if indexed is None:
            raise NeedsInput(
                f"`{symbol}` has no declaration NRA can read, and the walk of "
                f"`{self.composer.qualname}`'s MRO reads its names",
                NeededInput.PROOF,
            )
        return indexed

    def own_bindings(self, symbol: str, composed: bool) -> Iterator[tuple[str, ast.stmt]]:
        """Each name a scanned class's own body puts in `vars()`, with the
        statement binding it, in binding order; once composed, the composer's
        body no longer binds the names it deletes."""

        indexed = self.walked(symbol)
        for statement in self.runtime_body(indexed, self.class_node(indexed).body):
            names = declared_names(statement)
            if not names and not (
                isinstance(statement, (ast.Pass, ast.ClassDef))
                or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant))
            ):
                raise NeedsInput(
                    f"{indexed.file_path}:{statement.lineno} `{indexed.qualname}` binds names a "
                    f"statement decides, which the walk of `{self.composer.qualname}`'s MRO reads: "
                    "NRA needs a proof of the order it binds them",
                    NeededInput.PROOF,
                )
            if isinstance(statement, ast.ClassDef):
                names = frozenset((statement.name,))
            if isinstance(statement, ast.AnnAssign) and not optional_values(statement):
                continue
            for name in names:
                if not (composed and symbol == self.walk.composer and name in self.walk.deleted):
                    yield name, statement

    def runtime_body(self, indexed: CompactIndexedClass, body: list[ast.stmt]) -> Iterator[ast.stmt]:
        """The statements of a class body that run: `if TYPE_CHECKING:` is false
        whenever the module is imported, so its body declares names for a type
        checker and binds none; what its `else` holds runs in its place."""

        for statement in body:
            if isinstance(statement, ast.If) and self.resolved(indexed, statement.test, statement.lineno) in (
                "typing.TYPE_CHECKING", "typing_extensions.TYPE_CHECKING"
            ):
                yield from self.runtime_body(indexed, statement.orelse)
            else:
                yield statement

    def binders(self, order: tuple[str, ...], composed: bool, name: str) -> tuple[str, ...]:
        """The classes of `order` whose own `vars()` holds `name`: what a walk
        keeping each class with `name in vars(c)` selects."""

        return tuple(
            symbol
            for symbol in order
            if (
                name in vars(native)
                if (native := native_root_type(symbol)) is not None
                else any(bound == name for bound, _ in self.own_bindings(symbol, composed))
            )
        )

    def is_subclass_of(self, symbol: str, target_symbol: str) -> bool:
        """Whether `symbol` is `target_symbol` or descends from it along known bases.
        Refuses (via `NeedsInput`) if any reachable ancestor has incomplete base references."""

        if symbol == target_symbol:
            return True
        target_native = native_root_type(target_symbol)
        if (native := native_root_type(symbol)) is not None:
            return target_native is not None and issubclass(native, target_native)
        pending = [symbol]
        visited: set[str] = set()
        while pending:
            current_sym = pending.pop()
            if current_sym in visited:
                continue
            visited.add(current_sym)
            if current_sym == target_symbol:
                return True
            if (current_native := native_root_type(current_sym)) is not None:
                if target_native is not None and issubclass(current_native, target_native):
                    return True
                continue
            indexed = self.walked(current_sym)
            if not indexed.base_references_are_complete:
                raise NeedsInput(
                    f"`{indexed.qualname}` has unresolved bases, so NRA cannot prove "
                    f"whether it subclasses `{target_symbol}`",
                    NeededInput.PROOF,
                )
            for reference in indexed.base_references:
                base_sym = reference.qualified_name
                if base_sym == target_symbol:
                    return True
                if (base_native := native_root_type(base_sym)) is not None:
                    if target_native is not None and issubclass(base_native, target_native):
                        return True
                    continue
                if base_sym not in visited:
                    pending.append(base_sym)
        return False

    def require_subclass_walk_kept(
        self,
        filter_symbol: str,
        read_attrs: frozenset[str],
        node: ast.AST,
        reads: CreationReads,
    ) -> None:
        """A walk over `cls.__mro__` that enters its body only when
        `issubclass(ancestor, filter_symbol)` sees the exact same classes in the
        exact same order when filtering `before` and `after` yields the same tuple
        and none of the attributes read off `ancestor` is a moved name."""

        moved_read = sorted(read_attrs & self.moved)
        if moved_read:
            reads.refuse(node, f"reads moved attribute(s) {moved_read} off MRO subclasses")
        before = tuple(s for s in self.walk.before if self.is_subclass_of(s, filter_symbol))
        after = tuple(s for s in self.walk.after if self.is_subclass_of(s, filter_symbol))
        if before != after:
            reads.refuse(
                node,
                f"visits `{filter_symbol}` subclasses {list(before)}, and {list(after)} once composed,",
            )

    def _statement_is_plain_callable(
        self, indexed: CompactIndexedClass, statement: ast.stmt
    ) -> bool:
        """Whether `statement` binds a plain Python function or modelled decorator
        from `FUNCTION_DECORATORS`, which cannot be an instance of a user-defined
        non-builtin class."""

        if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            return False
        return all(
            self.resolved(indexed, decorator, decorator.lineno) in FUNCTION_DECORATORS
            for decorator in statement.decorator_list
        )

    def _binding_may_match_type(
        self, indexed: CompactIndexedClass, statement: ast.stmt, filter_symbol: str
    ) -> bool:
        """Whether `statement` may bind an instance of `filter_symbol` (non-builtin
        classes cannot match plain functions/descriptors, primitive or container
        literals, or class objects whose metaclass does not subclass `filter_symbol`)."""

        if not filter_symbol.startswith("builtins."):
            if self._statement_is_plain_callable(indexed, statement):
                return False
            value: ast.expr | None = None
            match statement:
                case ast.Assign(value=assigned) | ast.AnnAssign(value=assigned):
                    value = assigned
            if value is not None:
                if isinstance(
                    value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set)
                ):
                    return False
                if isinstance(value, (ast.Name, ast.Attribute)):
                    resolved = self.resolved(indexed, value, statement.lineno)
                    if resolved is not None and (
                        target := self.snapshot.class_overlap_verdicts.ancestor(resolved)
                    ) is not None:
                        if not target.metaclass_names:
                            return False
                        try:
                            if all(
                                not self.is_subclass_of(meta, filter_symbol)
                                for meta in target.metaclass_names
                            ):
                                return False
                        except NeedsInput:
                            pass
        return True

    def _type_filtered_bindings(
        self, order: tuple[str, ...], composed: bool, filter_symbol: str
    ) -> tuple[tuple[str, str], ...]:
        """`(symbol, name)` pairs along `order` whose bound value could be an instance
        of `filter_symbol`."""

        matches: list[tuple[str, str]] = []
        for symbol in order:
            if native_root_type(symbol) is not None:
                continue
            indexed = self.walked(symbol)
            for name, statement in self.own_bindings(symbol, composed):
                if self._binding_may_match_type(indexed, statement, filter_symbol):
                    matches.append((symbol, name))
        return tuple(matches)

    def type_filtered_bindings_unchanged(self, filter_symbol: str) -> bool:
        """Whether the sequence of `(symbol, name)` bindings that could match `filter_symbol`
        along the MRO is identical before and after. When the MRO itself is unchanged,
        only bindings deleted from the composer can differ."""

        if self.walk.before == self.walk.after:
            if not self.walk.deleted:
                return True
            composer = self.walk.composer
            if native_root_type(composer) is not None:
                return True
            indexed = self.walked(composer)
            return not any(
                name in self.walk.deleted and self._binding_may_match_type(indexed, statement, filter_symbol)
                for name, statement in self.own_bindings(composer, False)
            )
        before = self._type_filtered_bindings(self.walk.before, False, filter_symbol)
        after = self._type_filtered_bindings(self.walk.after, True, filter_symbol)
        return before == after

    def require_type_filtered_dict_walk_kept(
        self, filter_symbol: str, node: ast.AST, reads: CreationReads
    ) -> None:
        """A reversed MRO walk updating a dict with `{k: v for k, v in base.__dict__.items() if isinstance(v, T)}`
        produces the exact same dict in the exact same order when the sequence of
        `(symbol, name)` bindings that could match `T` is identical before and after,
        or when moved bindings shift cleanly from the composer onto a gained base with
        the exact same dict key order and winning declarations."""

        if self.type_filtered_bindings_unchanged(filter_symbol):
            return
        before = self._type_filtered_bindings(tuple(reversed(self.walk.before)), False, filter_symbol)
        after = self._type_filtered_bindings(tuple(reversed(self.walk.after)), True, filter_symbol)
        if before == after:
            return
        before_winners: dict[str, str] = {}
        for symbol, name in before:
            before_winners[name] = symbol
        after_winners: dict[str, str] = {}
        for symbol, name in after:
            after_winners[name] = symbol
        before_set = frozenset(self.walk.before)
        if list(before_winners.keys()) == list(after_winners.keys()) and all(
            after_winners[name] == b_owner
            or (
                b_owner == self.walk.composer
                and name in self.walk.deleted
                and after_winners[name] not in before_set
            )
            for name, b_owner in before_winners.items()
        ):
            return
        reads.refuse(
            node,
            f"collects `{filter_symbol}` bindings {list(before)}, and {list(after)} once composed,",
        )

    def require_prefixed_dict_member_walk_kept(
        self, prefix: str, node: ast.AST, reads: CreationReads
    ) -> None:
        """A comprehension `(base for base in cls.__mro__ if key in base.__dict__ ...)`
        where `key` always begins with constant `prefix` selects the same bases in the
        same order when no moved name, no auto namespace key, and no gained or dropped
        base binds any attribute starting with `prefix`, and the relative order of
        existing bases binding `prefix*` stays identical."""

        if any(auto.startswith(prefix) for auto in AUTO_CLASS_NAMESPACE_KEYS):
            reads.refuse(node, f"checks `{prefix}*` in base namespaces, overlapping auto class keys")
        matching_moved = sorted(name for name in self.moved if name.startswith(prefix))
        if matching_moved:
            reads.refuse(node, f"checks `{prefix}*` in base namespaces while moving {matching_moved}")

        def _prefixed_binders(order: tuple[str, ...], composed: bool) -> tuple[str, ...]:
            found: list[str] = []
            for symbol in order:
                if native_root_type(symbol) is not None:
                    continue
                if any(name.startswith(prefix) for name, _stmt in self.own_bindings(symbol, composed)):
                    found.append(symbol)
            return tuple(found)

        before = _prefixed_binders(self.walk.before, False)
        after = _prefixed_binders(self.walk.after, True)
        if before != after:
            reads.refuse(
                node,
                f"checks `{prefix}*` in base namespaces: {list(before)} before, {list(after)} once composed",
            )

    def require_generic_origin_bases_walk_kept(
        self, target_symbol: str, node: ast.AST, reads: CreationReads
    ) -> None:
        """A walk over `types.get_original_bases(cls)` that skips every base whose
        `typing.get_origin(base)` is `None` or not a subclass of `target_symbol`
        sees the exact same parameterized bases in the exact same order when no
        existing subscripted `target_symbol` base of `composer` is dropped or
        removed (composing/extracting unsubscripted bases adds `get_origin(b) is None`)."""

        changed = self.changed_direct_bases_for_membership()
        for base in self.class_node(self.composer).bases:
            if not isinstance(base, ast.Subscript):
                continue
            origin = self.resolved(self.composer, base.value, base.lineno)
            if origin is None:
                reads.refuse(
                    node,
                    "iterates `get_original_bases(cls)` with an unresolved subscripted base",
                )
            if self.is_subclass_of(origin, target_symbol):
                if (changed is not None and origin in changed) or origin not in self.walk.after:
                    reads.refuse(
                        node,
                        f"drops subscripted `{target_symbol}` base `{origin}`",
                    )

    def _class_dir_keys(self, symbol: str, composed: bool) -> frozenset[str]:
        """The keys `type.__dir__` collects from `symbol.__dict__`."""

        indexed = self.walked(symbol)
        class_def = self.class_node(indexed)
        keys: set[str] = {"__module__", "__doc__", "__firstlineno__", "__static_attributes__"}
        for name, _ in self.own_bindings(symbol, composed):
            keys.add(name)
        has_annotation = any(
            isinstance(statement, ast.AnnAssign)
            and not (
                composed
                and symbol == self.walk.composer
                and declared_names(statement).issubset(self.walk.deleted)
            )
            for statement in self.runtime_body(indexed, class_def.body)
        )
        if "__slots__" not in keys:
            keys.update(_UNSLOTTED_INSTANCE_KEYS)
        if has_annotation:
            keys.update(("__annotations__", "__annotate_func__"))
        if any(isinstance(base, ast.Subscript) for base in class_def.bases):
            keys.add("__orig_bases__")
        return frozenset(keys)

    def require_dir_kept(
        self,
        node: ast.AST,
        reads: CreationReads,
        prefixes: tuple[str, ...] | None = None,
    ) -> None:
        """`dir(cls)` returns the sorted union of `c.__dict__.keys()` along `cls.__mro__`
        when no metaclass overrides `__dir__`. Keeping all old MRO classes and matching
        `composer`'s pre-move keys against `composer`'s post-move keys plus every plain
        gained base's keys proves `dir(cls)` is identical before and after (or, when
        `prefixes` is given, identical on all keys starting with any of `prefixes`)."""

        for symbol in self.metaclasses():
            for indexed in self.metaclass_ancestry(symbol):
                if self.method(indexed, "__dir__"):
                    reads.refuse(node, f"lists attributes through `{indexed.qualname}`'s own `__dir__`")
        if prefixes is not None:
            matching_moved = sorted(name for name in self.moved if name.startswith(prefixes))
            if matching_moved:
                reads.refuse(node, f"`dir()` changes attribute set by {matching_moved}")
        before_set = frozenset(self.walk.before)
        after_set = frozenset(self.walk.after)
        if not before_set.issubset(after_set):
            reads.refuse(node, "drops classes from the MRO that `dir()` reads")
        gained = tuple(symbol for symbol in self.walk.after if symbol not in before_set)
        for symbol in gained:
            indexed = self.walked(symbol)
            class_def = self.class_node(indexed)
            if class_def.decorator_list or class_def.keywords:
                reads.refuse(
                    node, f"gained base `{indexed.qualname}` has decorators or class keywords affecting `dir()`"
                )
            if not indexed.base_references_are_complete or any(
                NativeMroBase.for_qualified_name(ref.qualified_name) is None
                and ref.qualified_name != "typing.Generic"
                for ref in indexed.base_references
            ):
                reads.refuse(node, f"gained base `{indexed.qualname}` has non-native bases affecting `dir()`")
            for name, statement in self.own_bindings(symbol, composed=True):
                if name in self.moved or self._statement_is_plain_callable(indexed, statement):
                    continue
                match statement:
                    case ast.Assign(value=ast.Constant()) | ast.AnnAssign(value=ast.Constant()):
                        continue
                reads.refuse(node, f"gained base `{indexed.qualname}` binds non-trivial `{name}` affecting `dir()`")
        composer_before = self._class_dir_keys(self.walk.composer, composed=False)
        composer_after = self._class_dir_keys(self.walk.composer, composed=True)
        gained_keys = frozenset().union(*(self._class_dir_keys(symbol, composed=True) for symbol in gained))
        diff = composer_before ^ (composer_after | gained_keys)
        if prefixes is not None:
            diff = frozenset(key for key in diff if key.startswith(prefixes))
        if not diff:
            return
        unchanged = tuple(symbol for symbol in self.walk.before if symbol != self.walk.composer)
        unresolved: list[str] = []
        for key in sorted(diff):
            if key in _UNSLOTTED_INSTANCE_KEYS:
                if any(
                    native_root_type(symbol) is None
                    and "__slots__" not in {name for name, _ in self.own_bindings(symbol, composed=False)}
                    for symbol in unchanged
                ):
                    continue
            elif any(
                key in vars(native)
                if (native := native_root_type(symbol)) is not None
                else any(bound == key for bound, _ in self.own_bindings(symbol, composed=False))
                for symbol in unchanged
            ):
                continue
            unresolved.append(key)
        if unresolved:
            reads.refuse(node, f"`dir()` changes attribute set by {unresolved}")

    def require_isabstract_kept(self, node: ast.AST, reads: CreationReads) -> None:
        """`inspect.isabstract(cls)` checks only whether `cls` has any unimplemented
        `@abstractmethod` in its own namespace or its bases' `__abstractmethods__`.
        Moving concrete members (with `abstract_moved` empty) and neither gaining nor
        dropping abstract methods leaves `inspect.isabstract(cls)` unchanged."""

        if self.abstract_moved or (
            self.moved & frozenset(("__abstractmethods__", "__isabstractmethod__"))
        ):
            reads.refuse(node, "changes abstract methods read by `inspect.isabstract()`")
        before_set = frozenset(self.walk.before)
        after_set = frozenset(self.walk.after)
        for symbol in self.walk.after:
            if symbol in before_set:
                continue
            indexed = self.walked(symbol)
            if indexed.abstract_method_names:
                reads.refuse(
                    node,
                    f"gained base `{indexed.qualname}` declares abstract methods "
                    f"{sorted(indexed.abstract_method_names)} read by `inspect.isabstract()`",
                )
            if not indexed.base_references_are_complete:
                reads.refuse(
                    node,
                    f"gained base `{indexed.qualname}` has unresolved bases that may "
                    "add abstract methods read by `inspect.isabstract()`",
                )
        for symbol in self.walk.before:
            if symbol in after_set:
                continue
            indexed = self.walked(symbol)
            if indexed.abstract_method_names:
                reads.refuse(
                    node,
                    f"dropped base `{indexed.qualname}` declares abstract methods "
                    f"{sorted(indexed.abstract_method_names)} read by `inspect.isabstract()`",
                )

    def require_selection_kept(self, name: str, node: ast.AST, reads: CreationReads) -> None:
        """A walk keeping the classes whose own body binds `name` selects the same
        classes in the same order when the move neither gives `name` to a class
        it adds nor takes it from one it keeps. A dunder name may be bound by
        class creation itself, which no body shows."""

        if name.startswith("__") and name.endswith("__"):
            reads.refuse(node, "selects classes by a name class creation binds by itself")
        before = self.binders(self.walk.before, False, name)
        after = self.binders(self.walk.after, True, name)
        if before != after:
            reads.refuse(node, f"selects {list(before)} for `{name}`, and {list(after)} once composed,")

    def may_carry(
        self,
        indexed: CompactIndexedClass,
        statement: ast.stmt,
        attributes: frozenset[str],
        stored: frozenset[str],
    ) -> bool:
        """Whether the value one statement of `indexed`'s body binds may have one
        of `attributes`. A function has its type's, those `stored` on functions,
        and what each modelled decorator applied to it makes of it; a literal
        only its own type's. Anything else may have any."""

        match statement:
            case ast.FunctionDef(decorator_list=decorators) | ast.AsyncFunctionDef(decorator_list=decorators):
                kind: type = types.FunctionType
                carried = set(stored)
                for decorator in reversed(decorators):
                    modelled = self.function_decorator(indexed, decorator)
                    if modelled is None:
                        return True
                    kind = modelled.returns or kind
                    carried |= modelled.stores
                return any(hasattr(kind, attribute) or attribute in carried for attribute in attributes)
            case ast.Assign(value=value) | ast.AnnAssign(value=value) if value is not None:
                try:
                    literal = ast.literal_eval(value)
                except ValueError:
                    return True
                return any(hasattr(literal, attribute) for attribute in attributes)
        return True

    def function_decorator(self, indexed: CompactIndexedClass, decorator: ast.expr) -> FunctionDecorator | None:
        """The model of a decorator a scanned class body names, resolved where the
        body runs; none for a call, a name the body binds, or a class outside the scan."""

        if self.class_index.class_for(indexed.symbol) is None:
            return None
        match decorator:
            case ast.Name() | ast.Attribute():
                body = self.class_node(indexed).body
                qualified = self.resolved(
                    indexed,
                    decorator,
                    decorator.lineno,
                    frozenset(name for statement in body for name in declared_names(statement)),
                )
                return None if qualified is None else FUNCTION_DECORATORS.get(qualified)
        return None

    def stored_on_functions(self, attributes: frozenset[str]) -> frozenset[str]:
        """Those of `attributes` scanned code may store on a function a class body
        declares: each `X.<attribute> = ...`, `setattr(X, "<attribute>", ...)` and
        `X.__dict__["<attribute>"] = ...` whose `X` is not the function a decorator
        receives. A store under a name no constant spells is not seen."""

        stored: set[str] = set()
        for module in self.snapshot.parsed_modules:
            if not any(attribute in module.source for attribute in attributes):
                continue
            parents = module.syntax_index.parent_index
            for node in ast.walk(module.module):
                match node:
                    case (
                        ast.Attribute(value=subject, attr=str(attribute), ctx=ast.Store())
                        | ast.Call(
                            func=ast.Name(id="setattr"), args=[subject, ast.Constant(value=str(attribute)), *_]
                        )
                        | ast.Subscript(
                            value=ast.Attribute(value=subject, attr="__dict__")
                            | ast.Call(func=ast.Name(id="vars"), args=[subject]),
                            slice=ast.Constant(value=str(attribute)),
                            ctx=ast.Store(),
                        )
                    ) if attribute in attributes and not self.decorated_parameter(subject, parents):
                        stored.add(attribute)
        return frozenset(stored)

    def decorated_parameter(self, subject: ast.expr, parents: AstParentIndex) -> bool:
        """Whether `subject` is what a decorator receives: the first parameter,
        never rebound, of an undecorated function applied only as `@function`, or
        returned by an undecorated factory applied only as `@factory(...)`, read
        in that function's own body, outside any lambda."""

        function = parents.enclosing_function(subject)
        if function is None:
            return False
        ancestors = parents.ancestors(subject)
        within = (subject, *ancestors[: ancestors.index(function)])
        if any(isinstance(node, ast.Lambda) for node in within) or not any(
            statement is within[-1] for statement in function.body
        ):
            return False
        match subject, function:
            case ast.Name(id=parameter), ast.FunctionDef(decorator_list=[]) | ast.AsyncFunctionDef(
                decorator_list=[]
            ) if parameter == self.first_parameter(function):
                pass
            case _:
                return False
        for node in ast.walk(function):
            match node:
                case (
                    ast.Name(id=name, ctx=ast.Store() | ast.Del())
                    | ast.FunctionDef(name=name)
                    | ast.AsyncFunctionDef(name=name)
                    | ast.ClassDef(name=name)
                    | ast.ExceptHandler(name=str(name))
                    | ast.MatchAs(name=str(name))
                    | ast.MatchStar(name=str(name))
                    | ast.MatchMapping(rest=str(name))
                ) if name == parameter and node is not function:
                    return False
                case ast.alias(name=imported, asname=renamed) if (renamed or imported.partition(".")[0]) == parameter:
                    return False
                case ast.Global(names=names) | ast.Nonlocal(names=names) if parameter in names:
                    return False
        uses = tuple(self.uses(function.name))
        if all(use.decorates() for use in uses):
            return True
        match parents.get(function):
            case ast.FunctionDef(decorator_list=[]) | ast.AsyncFunctionDef(decorator_list=[]) as factory:
                return all(use.returned_by(factory) for use in uses) and all(
                    use.called_to_decorate() for use in self.uses(factory.name)
                )
        return False

    def uses(self, name: str) -> Iterator[FunctionReference]:
        """Each place scanned code may refer to a function by `name`: a name, an
        attribute, a renaming import, or a constant string outside `__all__`."""

        for module in self.snapshot.parsed_modules:
            if name not in module.source:
                continue
            parents = module.syntax_index.parent_index
            for node in ast.walk(module.module):
                reference = FunctionReference(node, parents)
                match node:
                    case ast.Name(id=found) | ast.Attribute(attr=found) if found == name:
                        yield reference
                    case ast.alias(name=found, asname=str(renamed)) if (
                        found.rpartition(".")[2] == name and renamed != name
                    ):
                        yield reference
                    case ast.Constant(value=str(found)) if found == name and not reference.exported():
                        yield reference

    def require_walk_kept(self, attributes: frozenset[str], node: ast.AST, reads: CreationReads) -> None:
        """A walk reading only `attributes` of each name's winner answers the same
        when those winners keep their values and the names whose winners may
        carry one of them keep their order. The name check of the composed
        ancestry keeps every value; this keeps the order."""

        if any(hasattr(kind, attribute) for kind in _IMPLICIT_VALUES for attribute in attributes):
            reads.refuse(node, "reads an attribute what class creation binds by itself may have")
        stored = self.stored_on_functions(attributes)
        before = self.carriers(self.walk.before, False, attributes, stored)
        after = self.carriers(self.walk.after, True, attributes, stored)
        if before != after:
            reads.refuse(
                node,
                f"meets {list(before)} in that order, and {list(after)} once composed,",
            )

    def method(
        self, indexed: CompactIndexedClass, name: str
    ) -> CreationCode | None:
        return next(self.methods(indexed, frozenset((name,))), None)

    def methods(self, indexed: CompactIndexedClass, names: frozenset[str]) -> Iterator[CreationCode]:
        for statement in self.class_node(indexed).body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name in names:
                yield CreationCode(statement, f"{indexed.file_path}:{statement.lineno}", indexed)

    def class_node(self, indexed: CompactIndexedClass) -> ast.ClassDef:
        """Its declaration: the scan's, or else the installed module's source."""

        if self.class_index.class_for(indexed.symbol) is None:
            return installed_class_node(indexed)
        return ResolvedClassTarget.from_rewrite_target(
            self.snapshot,
            SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname),
        ).node

    def module(self, indexed: CompactIndexedClass) -> ParsedModule:
        """Its module: the scan's, or else the installed module's source, read and
        never run. A class along the ancestry that an installed package declares
        (Textual's `DOMNode`, a metaclass a library ships) has creation code and
        names to resolve as a scanned one has; the snapshot holds only the scan."""

        if self.class_index.class_for(indexed.symbol) is not None:
            return self.snapshot.parsed_module_for_source_path(indexed.file_path)
        parsed = InstalledModule.parsed(indexed.module_name)
        if parsed is None:
            raise NeedsInput(
                f"{indexed.file_path}:{indexed.line} `{indexed.qualname}`'s module has no source NRA can read",
                NeededInput.PROOF,
            )
        return parsed

    def module_by_name(self, module_name: str) -> ParsedModule | None:
        """A module's parse by dotted name: scanned first, then installed source."""

        for parsed in self.snapshot.parsed_modules:
            if parsed.module_name == module_name:
                return parsed
        return InstalledModule.parsed(module_name)

    def module_constant_str(self, owner: CompactIndexedClass, expr: ast.Name) -> str | None:
        """The string literal a module-level or imported constant holds when its defining
        module binds it once at top level to a string literal and never rebinds or deletes it."""

        qualified = self.resolved(owner, expr, self.module_end(owner))
        if qualified is None or "." not in qualified:
            return None
        module_name, _, attr_name = qualified.rpartition(".")
        parsed = self.module_by_name(module_name)
        if parsed is None:
            return None
        if any(
            isinstance(node, ast.Global) and attr_name in node.names
            for node in ast.walk(parsed.module)
        ):
            return None
        found: str | None = None
        for statement in parsed.module.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=target)], value=ast.Constant(value=str() as text)) if (
                    target == attr_name
                ):
                    if found is not None:
                        return None
                    found = text
                case ast.AnnAssign(target=ast.Name(id=target), value=ast.Constant(value=str() as text)) if (
                    target == attr_name
                ):
                    if found is not None:
                        return None
                    found = text
                case _:
                    for child in ast.walk(statement):
                        match child:
                            case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == attr_name:
                                if isinstance(
                                    statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                                ):
                                    break
                                return None
                            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(
                                name=name
                            ) if name == attr_name and child is statement:
                                return None
                            case ast.alias(name=imported, asname=renamed) if (
                                (renamed or imported.partition(".")[0]) == attr_name
                                and isinstance(statement, (ast.Import, ast.ImportFrom))
                            ):
                                return None
        return found

    def installed_packages(self) -> frozenset[str]:
        """The installed packages that declare a class of the ancestry or of its
        metaclasses' ancestry: the code outside the scan that runs as the class is
        created and may keep it."""

        classes = [*self.ancestry]
        for metaclass in self.metaclasses():
            classes.extend(self.metaclass_ancestry(metaclass))
        return frozenset(
            indexed.module_name.partition(".")[0]
            for indexed in classes
            if self.class_index.class_for(indexed.symbol) is None
        )

    @staticmethod
    def first_parameter(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        arguments = (*node.args.posonlyargs, *node.args.args)
        return arguments[0].arg if arguments else ""

    def metaclasses(self) -> Iterator[str]:
        """The qualified metaclass every class in the ancestry names."""

        for indexed in self.ancestry:
            node = self.class_node(indexed)
            for keyword in node.keywords:
                if keyword.arg == "metaclass":
                    yield self.qualified(indexed, keyword.value, node.lineno)

    def module_end(self, indexed: CompactIndexedClass) -> int:
        """The line after `indexed`'s module: where a name reads its final binding."""

        return len(self.module(indexed).source.splitlines()) + 1

    def qualified(self, indexed: CompactIndexedClass, reference: ast.expr, line: int) -> str:
        qualified = self.resolved(indexed, reference, line)
        if qualified is None:
            raise NeedsInput(
                f"{indexed.file_path}:{line} `{ast.unparse(reference)}` is unbound at class creation",
                NeededInput.PROOF,
            )
        return qualified

    def resolved(
        self,
        indexed: CompactIndexedClass,
        reference: ast.expr,
        line: int,
        class_bound: frozenset[str] = frozenset(),
    ) -> str | None:
        """What `reference` names in `indexed`'s module at `line`, unless it is
        unbound there or one of `class_bound`, which a class body binds first."""

        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            self.module(indexed),
            reference,
            line=line,
            preceding_class_bound_names=class_bound,
        )
        return None if witness is None else self.canonical(witness.qualified_name)

    @cached_property
    def _scanned_root_packages(self) -> frozenset[str]:
        return frozenset(
            module_name.split(".", 1)[0]
            for module_name in self.snapshot.module_import_graph.known_module_names
        )

    def canonical(self, qualified_name: str) -> str:
        """The defining module's spelling of an importable name; a scanned name as is."""

        if self.class_index.class_for(qualified_name) is not None:
            return qualified_name
        module_name, _, attribute = qualified_name.rpartition(".")
        if module_name and module_name.split(".", 1)[0] in self._scanned_root_packages:
            return qualified_name
        try:
            value = getattr(import_module(module_name or "builtins"), attribute)
            return f"{value.__module__}.{value.__qualname__}"
        except (ImportError, AttributeError):
            # Not importable, or a plain value (`typing.TYPE_CHECKING`): the name as spelled.
            return qualified_name

    def metaclass_code(self, symbol: str) -> Iterator[CreationCode]:
        """The creation methods along a metaclass's ancestry."""

        hooks = CREATION_METHODS | self.modelled_hooks()
        for indexed in self.metaclass_ancestry(symbol):
            yield from self.methods(indexed, hooks)

    def _walk_metaclasses(
        self, roots: Iterable[str]
    ) -> tuple[tuple[CompactIndexedClass, ...], frozenset[str]]:
        """Walk metaclass ancestries from `roots`, returning `(classes, models)` where
        `classes` are the non-modelled metaclasses (scanned or installed) and `models`
        are the `MODELLED_METACLASSES` reached."""

        classes: list[CompactIndexedClass] = []
        models: set[str] = set()
        pending: list[tuple[str, str | None]] = [(root, None) for root in roots]
        seen: set[str] = set()
        while pending:
            raw_current, origin_module = pending.pop()
            current = self.canonical(raw_current)
            if current in seen:
                continue
            seen.add(current)
            if current in MODELLED_METACLASSES:
                models.add(current)
                continue
            indexed = self.snapshot.class_overlap_verdicts.ancestor(current)
            if indexed is None:
                alias_mod = origin_module or (current.rpartition(".")[0] or None)
                alias_name = current.rpartition(".")[2]
                if alias_mod is not None and InstalledModule.is_stub_c_extension_metaclass_alias(
                    alias_name, alias_mod
                ):
                    continue
                raise NeedsInput(
                    f"`{self.composer.qualname}`'s metaclass `{current}` has no source NRA can read "
                    "and is none of its creation models: NRA needs a proof of what it reads",
                    NeededInput.PROOF,
                )
            classes.append(indexed)
            pending.extend(
                (".".join(reference.resolved_parts), indexed.module_name)
                for reference in indexed.base_references
            )
        return tuple(classes), frozenset(models)

    def metaclass_ancestry(self, symbol: str) -> Iterator[CompactIndexedClass]:
        """The classes along a metaclass's ancestry, the scan's or an installed
        module's source; a modelled metaclass ends its branch, and one NRA cannot
        read refuses."""

        yield from self._walk_metaclasses((symbol,))[0]

    def preserves_plain_abstract_methods(self) -> bool:
        """Whether moving an `@abstractmethod` onto a plain (non-`ABC`) composed base
        preserves class creation's `__abstractmethods__` semantics.

        `ABCMeta.__new__` reads `base.__abstractmethods__` rather than `vars(base)`, so
        when `ABCMeta` is in the metaclass hierarchy only bases whose own metaclass
        populates `__abstractmethods__` qualify. Without `ABCMeta`, plain `type` does
        not populate `__abstractmethods__`, `AbstractHooksMeta.__init__` walks
        `vars(base)` across `cls.__mro__` (plain bases included), and any custom
        metaclass or `__init_subclass__` hook is still audited by `creation_code()`."""

        _, models = self._walk_metaclasses(self.metaclasses())
        return ABC_META not in models

    @staticmethod
    def modelled_hooks() -> frozenset[str]:
        """Methods a modelled metaclass calls on its subclass while creating a class."""

        return frozenset(
            name for name, value in vars(AutoRegisterMeta).items()
            if callable(getattr(value, "__func__", value)) and not name.startswith("__")
        )

    def metaclass_roles(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Role]:
        """By position for type's creation protocol; by name for a modelled hook."""

        names = [argument.arg for argument in (*node.args.posonlyargs, *node.args.args)]
        if node.name in _METACLASS_CREATION_HOOKS:
            return dict(zip(names[2:4], (BASES, NAMESPACE)))
        if node.name == "__init__":
            return dict(zip((names[0], *names[2:4]), (NEW_CLASS, BASES, NAMESPACE)))
        by_name = {
            param_name: role
            for role in (NEW_CLASS, NAMESPACE, BASES)
            for param_name in role.parameter_names
        }
        static = any(
            isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
            for decorator in node.decorator_list
        )
        return {name: by_name[name] for name in names[0 if static else 1:] if name in by_name}


AUTO_CLASS_NAMESPACE_KEYS = frozenset(
    {
        "__module__",
        "__qualname__",
        "__doc__",
        "__firstlineno__",
        "__static_attributes__",
        "__annotations__",
        "__annotate_func__",
        "__orig_bases__",
        "__type_params__",
        "__classcell__",
    }
)


@dataclass
class CreationReads:
    """One creation function's reads of the three facts the move changes."""

    proof: ClassCreationProof
    code: CreationCode
    roles: dict[str, Role]
    depth: int = 0
    texts: dict[str, str] = field(default_factory=dict)
    """The parameters every followed call hands one constant text."""

    def require(self) -> None:
        if self.depth > DEPTH:
            self.refuse(self.code.node, "calls too deep to follow")
        self.parents = {
            child: parent for parent in ast.walk(self.code.node) for child in ast.iter_child_nodes(parent)
        }
        skipped = self.unmatched_prefix_namespace_nodes() | self._dead_init_subclass_branch_nodes()
        for node in ast.walk(self.code.node):
            if node in skipped:
                continue
            match node:
                case ast.For(iter=ast.Name(id=source)) | ast.comprehension(iter=ast.Name(id=source)) if (
                    source in self.roles
                ):
                    element = self.roles[source].element(self, node)
                    match node.target:
                        case _ if element is None:
                            pass
                        case ast.Name(id=target):
                            self.roles[target] = element
                        case target:
                            self.refuse(target, "unpacks what it iterates")
                case ast.For(iter=iterated, target=ast.Name(id=target)) | ast.comprehension(
                    iter=iterated, target=ast.Name(id=target)
                ) if (element := self.walked(iterated)) is not None:
                    self.roles[target] = element
                case ast.Assign(targets=[ast.Name(id=target)], value=value) | ast.AnnAssign(
                    target=ast.Name(id=target), value=value
                ) if value is not None and self.is_super_call(unwrap_cast(value), "__new__"):
                    self.roles[target] = NEW_CLASS
        for node in ast.walk(self.code.node):
            if node in skipped:
                continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in self.roles:
                self.require_use(node, self.roles[node.id])

    def unmatched_prefix_namespace_nodes(self) -> frozenset[ast.AST]:
        """Nodes inside `for k[, v] in namespace[.items()|.keys()]: if k.startswith(P) ...:`
        loops whose body never executes on the composer either before or after the move."""

        skipped: set[ast.AST] = set()
        for node in ast.walk(self.code.node):
            if isinstance(node, ast.For) and self._is_unmatched_prefix_namespace_loop(node):
                skipped.update(ast.walk(node))
        return frozenset(skipped)

    def _constant_kwarg_entry(
        self, expr: ast.expr, module: ParsedModule
    ) -> tuple[str | None, bool, bool] | None:
        """Return `(str_value_or_None, is_none_literal, truthy)` for a constant kwarg expression."""

        text = resolve_constant_str_expr(self.proof.snapshot, module, expr)
        if text is not None:
            return (text, False, bool(text))
        try:
            value = ast.literal_eval(expr)
        except (ValueError, TypeError, SyntaxError):
            return None
        if value is None:
            return (None, True, False)
        if value is True:
            return (None, False, True)
        if value is False:
            return (None, False, False)
        return None

    def _init_subclass_kwarg_constants(self) -> dict[str, tuple[str | None, bool, bool]]:
        """Constant keyword arguments bound for `self.proof.composer` when `self.code`
        is an `__init_subclass__` hook running at top level."""

        if self.depth != 0 or not self.code.is_method:
            return {}
        if self.code.owner is None or self.code.node.name != "__init_subclass__":
            return {}
        composer_node = self.proof.class_node(self.proof.composer)
        explicit_keywords: dict[str, ast.expr] = {}
        for keyword in composer_node.keywords:
            match keyword.arg:
                case None:
                    return {}
                case kw_name if kw_name != "metaclass":
                    explicit_keywords[kw_name] = keyword.value
        earlier_hooks: list[CreationCode] = []
        for ancestor in self.proof.ancestry:
            if ancestor.symbol == self.code.owner.symbol:
                break
            hook = self.proof.method(ancestor, "__init_subclass__")
            if hook is not None:
                earlier_hooks.append(hook)
        if earlier_hooks:
            return {}
        reassigned: set[str] = set()
        for ast_node in ast.walk(self.code.node):
            for name_node in NameExpression.within((ast_node,)):
                if self._in_own_function_scope(ast_node) and not any(
                    NameRead.within(ast.iter_child_nodes(ast_node))
                ):
                    reassigned.add(name_node.id)
        composer_mod = self.proof.module(self.proof.composer)
        owner_mod = self.proof.module(self.code.owner)
        args = self.code.node.args
        bound: dict[str, tuple[str | None, bool, bool]] = {}
        for kwarg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            name = kwarg.arg
            if name in reassigned:
                continue
            if name in explicit_keywords:
                entry = self._constant_kwarg_entry(explicit_keywords[name], composer_mod)
            elif kw_default is not None:
                entry = self._constant_kwarg_entry(kw_default, owner_mod)
            else:
                entry = None
            if entry is not None:
                bound[name] = entry
        positional = (*args.posonlyargs, *args.args)
        first_default_idx = len(positional) - len(args.defaults)
        for idx, pos_arg in enumerate(positional[1:], start=1):
            name = pos_arg.arg
            if name in reassigned or name in bound:
                continue
            if name in explicit_keywords:
                entry = self._constant_kwarg_entry(explicit_keywords[name], composer_mod)
            elif idx >= first_default_idx:
                entry = self._constant_kwarg_entry(
                    args.defaults[idx - first_default_idx], owner_mod
                )
            else:
                entry = None
            if entry is not None:
                bound[name] = entry
        return bound

    def _dead_init_subclass_branch_nodes(self) -> frozenset[ast.AST]:
        """Nodes inside statically untaken branches guarded by known `__init_subclass__`
        keyword arguments."""

        constants = self._init_subclass_kwarg_constants()
        if not constants:
            return frozenset()
        dead: set[ast.AST] = set()
        for node in IfStatement.within(ast.walk(self.code.node)):
            test_src = ast.unparse(node.test)
            taken: bool | None = None
            for name, (_str_val, is_none, truthy) in constants.items():
                if test_src in (f"{name} is not None", f"None is not {name}"):
                    taken = not is_none
                    break
                if test_src in (f"{name} is None", f"None is {name}"):
                    taken = is_none
                    break
                if test_src == name:
                    taken = truthy
                    break
                if test_src == f"not {name}":
                    taken = not truthy
                    break
            if taken is None:
                continue
            untaken = node.orelse if taken else node.body
            for stmt in untaken:
                dead.update(ast.walk(stmt))
        return frozenset(dead)

    def _ancestry_class_constant_str(self, attr: str) -> str | None:
        """Resolve `cls.<attr>` across `(composer, *ancestry)` in MRO order when the
        winning concrete binding is a single constant string and `<attr>` is unmoved."""

        if attr in self.proof.moved:
            return None
        for indexed in (self.proof.composer, *self.proof.ancestry):
            mod = self.proof.module(indexed)
            found = single_assigned_class_constant_str(mod, indexed.qualname, attr)
            if found is not None:
                return found
            class_node = self.proof.class_node(indexed)
            for stmt in class_node.body:
                assignment = AssignmentStatement.decoded(stmt)
                if assignment is not None and assignment.values:
                    if any(t.id == attr for t in NameExpression.within(assignment.targets)):
                        return None
            if any(defn.name == attr for defn in FunctionDefinition.within(class_node.body)):
                return None
            if any(defn.name == attr for defn in ClassDefinition.within(class_node.body)):
                return None
        return None

    def _in_own_function_scope(self, node: ast.AST) -> bool:
        """Whether a `Store`/`Del` of a name at `node` binds `self.code.node`'s own
        scope rather than a nested function, class, lambda, or comprehension target."""

        current = self.parents.get(node)
        while current is not None and current is not self.code.node:
            if isinstance(current, NestedScope.members):
                return False
            if isinstance(current, ast.comprehension) and any(
                bound is node for bound in ast.walk(current.target)
            ):
                return False
            current = self.parents.get(current)
        return current is self.code.node

    def single_local_value(self, name: str) -> ast.expr | None:
        """The single expression `self.code.node` binds to non-parameter local `name`."""

        arguments = self.code.node.args
        if any(
            argument.arg == name
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ) or any(
            isinstance(node, SCOPE_DECLARATION_NODES) and name in node.names
            for node in ast.walk(self.code.node)
        ):
            return None
        stores = [
            node
            for node in ast.walk(self.code.node)
            if isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(node)
        ]
        if len(stores) != 1:
            return None
        match self.parents.get(stores[0]):
            case ast.Assign(targets=[target], value=value) | ast.AnnAssign(
                target=target, value=value
            ) if target is stores[0] and value is not None:
                return value
        return None

    @staticmethod
    def joined_str_avoids(value: ast.expr, names: Iterable[str]) -> bool:
        """Whether `value` is an f-string with a constant prefix or suffix no name in `names` has."""

        if not isinstance(value, ast.JoinedStr) or not value.values:
            return False
        first, last = value.values[0], value.values[-1]
        prefix = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ""
        suffix = last.value if isinstance(last, ast.Constant) and isinstance(last.value, str) else ""
        return bool(prefix or suffix) and not any(
            name.startswith(prefix) and name.endswith(suffix) for name in names
        )

    def _resolved_constant_str(self, expr: ast.expr) -> str | None:
        text = self.text(expr)
        if text is not None:
            return text
        for access in AttributeAccess.within((expr,)):
            for receiver in NameExpression.within((access.value,)):
                if self.roles.get(receiver.id) is NEW_CLASS:
                    found = self._ancestry_class_constant_str(access.attr)
                    if found is not None:
                        return found
        match expr:
            case ast.Attribute(value=ast.Name(id=param), attr=attr) if (
                self.code.is_method
                and param == ClassCreationProof.first_parameter(self.code.node)
            ):
                if self.code.owner is not None:
                    owner_mod = self.proof.module(self.code.owner)
                    found = single_assigned_class_constant_str(
                        owner_mod, self.code.owner.qualname, attr
                    )
                    if found is not None:
                        return found
                elif self.code.parsed_module is not None:
                    enclosing_cls = self.code.parsed_module.syntax_index.parent_index.get(
                        self.code.node
                    )
                    if isinstance(enclosing_cls, ast.ClassDef):
                        found = single_assigned_class_constant_str(
                            self.code.parsed_module, enclosing_cls.name, attr
                        )
                        if found is not None:
                            return found
        if not isinstance(expr, ast.Name):
            return None
        kwarg_entry = self._init_subclass_kwarg_constants().get(expr.id)
        if kwarg_entry is not None and kwarg_entry[0] is not None:
            return kwarg_entry[0]
        bound = self.single_local_value(expr.id)
        if isinstance(bound, ast.Constant) and isinstance(bound.value, str):
            return bound.value
        if self.code.owner is None:
            return None
        params = {
            arg.arg
            for arg in (
                *self.code.node.args.posonlyargs,
                *self.code.node.args.args,
                *self.code.node.args.kwonlyargs,
            )
        }
        if self.code.node.args.vararg is not None:
            params.add(self.code.node.args.vararg.arg)
        if self.code.node.args.kwarg is not None:
            params.add(self.code.node.args.kwarg.arg)
        if expr.id in params or any(
            isinstance(node, ast.Name)
            and node.id == expr.id
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(self.code.node)
        ):
            return None
        return self.proof.module_constant_str(self.code.owner, expr)

    def _namespace_mutated_outside(self, ns_name: str, inside: frozenset[ast.AST]) -> bool:
        """Whether `ns_name` is mutated (subscript write, update, setdefault) or passed to
        a non-super call outside `inside`."""

        for node in ast.walk(self.code.node):
            if node in inside or not (isinstance(node, ast.Name) and node.id == ns_name):
                continue
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                return True
            parent = self.parents.get(node)
            match parent:
                case ast.Subscript(value=value, ctx=ast.Store() | ast.Del()) if value is node:
                    return True
                case ast.Attribute(value=value, attr="update" | "setdefault" | "pop" | "popitem" | "clear") if (
                    value is node
                ):
                    return True
                case ast.Call() if node in parent.args and not self.is_super_call(parent):
                    return True
        return False

    def _is_unmatched_prefix_namespace_loop(self, loop: ast.For) -> bool:
        if loop.orelse:
            return False
        match loop.iter:
            case ast.Name(id=ns) if self.roles.get(ns) is NAMESPACE:
                view = "keys"
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=ns), attr=("items" | "keys") as view),
                args=[],
                keywords=[],
            ) if self.roles.get(ns) is NAMESPACE:
                pass
            case _:
                return False
        match view, loop.target:
            case "items", ast.Tuple(elts=[ast.Name(id=key), ast.Name(id=value)]):
                bound_vars = (key, value)
            case "keys", ast.Name(id=key):
                bound_vars = (key,)
            case _:
                return False
        match loop.body:
            case [ast.If(test=guard, orelse=[])]:
                pass
            case _:
                return False
        inside = frozenset(ast.walk(loop))
        if any(
            isinstance(node, ast.Name) and node.id in bound_vars and node not in inside
            for node in ast.walk(self.code.node)
        ):
            return False
        first = (
            guard.values[0]
            if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And)
            else guard
        )
        match first:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=tested), attr="startswith"),
                args=[prefix_expr],
                keywords=[],
            ) if tested == key:
                prefix = self._resolved_constant_str(prefix_expr)
            case _:
                return False
        if not prefix:
            return False
        if any(auto.startswith(prefix) for auto in AUTO_CLASS_NAMESPACE_KEYS):
            return False
        if self._namespace_mutated_outside(ns, inside):
            return False
        if any(name.startswith(prefix) for name in self.proof.moved):
            return False
        composer = self.proof.composer.symbol
        if any(name.startswith(prefix) for name, _ in self.proof.own_bindings(composer, False)):
            return False
        if any(name.startswith(prefix) for name, _ in self.proof.own_bindings(composer, True)):
            return False
        return True

    def refuse(self, node: ast.AST, what: str) -> NoReturn:
        span = ast_line_span(node)
        line = (span[0] if span is not None else self.code.node.lineno) - self.code.node.lineno
        file_path, _, start = self.code.location.rpartition(":")
        location = f"{file_path}:{int(start) + line}" if start.isdigit() else self.code.location
        raise NeedsInput(
            f"{location} `{ast.unparse(node)}` {what} while `{self.proof.composer.qualname}` is "
            f"created: {self.unproved}",
            NeededInput.PROOF,
        )

    @property
    def unproved(self) -> str:
        return f"NRA needs a proof that the new base `{self.proof.owner_name}` leaves it unchanged"

    @staticmethod
    def is_super_call(node: ast.AST | None, *names: str) -> bool:
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id="super")), attr=attr)):
                return attr in (names or SUPER_CREATION)
        return False

    def require_use(self, node: ast.Name, role: Role) -> None:
        parent = self.parents.get(node)
        if isinstance(parent, ast.Call) and node in parent.args and self.is_super_call(parent):
            return
        match parent:
            case ast.Call(func=ast.Name(id="super"), args=args) if node in args:
                grandparent = self.parents.get(parent)
                if isinstance(grandparent, ast.Attribute) and self.is_super_call(
                    self.parents.get(grandparent)
                ):
                    return
        if isinstance(parent, _ITERATING_LOOP_NODES) and parent.iter is node:
            return
        role.require(self, node, parent)

    def iterated(self, loop: ast.For | ast.comprehension, role: Role) -> Role | None:
        """Iterating a value whose role yields nothing reads all of it."""

        self.refuse(loop.iter, role.iteration)

    def walked(self, iterable: ast.expr) -> Role | None:
        """What a loop over a value read from a role yields, when these reads follow
        it: nothing here, where each read of a role's name is judged where it stands."""

        return None

    def constant_key(self, node: ast.AST | None) -> bool:
        if isinstance(node, ast.expr):
            resolved = self._resolved_constant_str(node)
            if resolved is not None and resolved not in self.proof.moved:
                return True
        if isinstance(node, ast.Name):
            if self.constant_loop_key(node):
                return True
            if not self.comprehension_binds(node):
                bound = self.single_local_value(node.id)
                if bound is not None and self.joined_str_avoids(bound, self.proof.moved):
                    return True
        return False

    def constant_loop_key(self, node: ast.Name) -> bool:
        """Whether `node` is a comprehension or `for`-loop variable ranging strictly
        over literal string keys none of which is moved."""

        return constant_loop_key_avoids(self.parents, node, self.proof.moved)

    def plain_class(self, kind: ast.expr) -> bool:
        """Whether `kind` names a class NRA reads whose order names no metaclass:
        `isinstance` then asks its real order, which no builtin/function/tuple is in."""

        owner = self.code.owner
        if owner is None:
            return False
        qualified = self.proof.resolved(owner, kind, self.proof.module_end(owner))
        verdicts = self.proof.snapshot.class_overlap_verdicts
        found = None if qualified is None else verdicts.ancestor(qualified)
        if found is None:
            return False
        pending, seen = [found], set()
        while pending:
            current = pending.pop()
            if current.symbol in seen:
                continue
            seen.add(current.symbol)
            if any(keyword.arg == "metaclass" for keyword in self.proof.class_node(current).keywords):
                return False
            for reference in current.base_references:
                qualified_name = ".".join(reference.resolved_parts)
                if native_root_type(qualified_name) is not None:
                    continue
                base = verdicts.ancestor(qualified_name)
                if base is None:
                    return False
                pending.append(base)
        return True

    def _is_type_filtered_namespace_loop(self, loop: ast.For | ast.comprehension, view: str) -> bool:
        """Whether a walk of `ns.values()` / `ns.items()` guards every use behind
        `isinstance(value, T)` for a plain non-builtin class `T` whose matching
        bindings along the MRO are unchanged by the move."""

        match view, loop.target:
            case "items", ast.Tuple(elts=[ast.Name(id=key), ast.Name(id=value)]):
                bound_vars: tuple[str, ...] = (key, value)
            case "values", ast.Name(id=value):
                bound_vars = (value,)
            case _:
                return False
        if isinstance(loop, ast.comprehension):
            if not loop.ifs:
                return False
            guard = loop.ifs[0]
        else:
            match loop.body:
                case [ast.If(test=guard, orelse=[])] if not loop.orelse:
                    pass
                case _:
                    return False
            if self._leaked_loop_read(loop, bound_vars) is not None:
                return False
        first = guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard
        owner = self.code.owner
        if owner is None:
            return False
        match first:
            case ast.Call(func=ast.Name() as inst_fn, args=[ast.Name(id=tested), filter_expr], keywords=[]) if (
                tested == value
                and self.is_builtin(inst_fn, "builtins.isinstance")
                and self.plain_class(filter_expr)
            ):
                filter_symbol = self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))
                if filter_symbol is None:
                    return False
                return self.proof.type_filtered_bindings_unchanged(filter_symbol)
        return False

    def require_namespace(self, node: ast.AST, parent: ast.AST | None) -> None:
        if not self.proof.moved and not self.proof.abstract_moved:
            return
        if (
            namespace_feeds_get_type_hints_localns(node, self.parents)
            and self.proof.moved.isdisjoint(self.proof.snapshot.module_set.fact(AnnotationNames).names)
        ):
            return
        match parent:
            case ast.Subscript(value=value, slice=key) if value is node and self.constant_key(key):
                return
            case ast.Compare(left=key, ops=[ast.In() | ast.NotIn()], comparators=[value]) if (
                value is node and self.constant_key(key)
            ):
                return
            case ast.Attribute(attr="get" | "pop" | "setdefault"):
                call = self.parents.get(parent)
                if isinstance(call, ast.Call) and call.args and self.constant_key(call.args[0]):
                    return
            case ast.Attribute(value=value, attr="values" | "items" as view) if value is node:
                call = self.parents.get(parent)
                loop = self.parents.get(call) if call is not None else None
                if (
                    isinstance(call, ast.Call)
                    and call.func is parent
                    and not call.args
                    and not call.keywords
                    and isinstance(loop, _ITERATING_LOOP_NODES)
                    and loop.iter is call
                    and self._is_type_filtered_namespace_loop(loop, view)
                ):
                    return
        if isinstance(parent, ast.Call) and node in parent.args:
            self.follow(parent, node, NAMESPACE)
            return
        self.refuse(parent or node, "reads the class namespace")

    def require_bases(self, node: ast.Name, parent: ast.AST | None) -> None:
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            return
        if isinstance(parent, (ast.If, ast.While, ast.BoolOp, ast.IfExp)):
            if not self.proof.composer.base_references:
                self.refuse(parent, "tests whether the class has bases")
            return
        if isinstance(parent, ast.Call) and node in parent.args:
            self.follow(parent, node, BASES)
            return
        self.refuse(parent or node, "reads the class's bases")

    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None:
        """A base's metaclass, dispatched on: `X.handler_for(type(base))(base)`
        where `X`'s handler for `type` answers a constant."""

        dispatch = parent
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id == "type":
            handler = self.parents.get(parent)
            dispatch = self.parents.get(handler) if handler is not None else None
        if isinstance(dispatch, ast.Call) and self.constant_plain_dispatch(dispatch, node.id):
            return
        self.refuse(parent or node, "reads a base of the class")

    def dispatch_table(self, call: ast.Call, base: str) -> ast.ClassDef | None:
        """The class `X` of `X.handler_for(type(base))(base)` on the base `base` names."""

        match call:
            case ast.Call(
                func=ast.Call(
                    func=ast.Attribute(value=ast.Name(id=table), attr="handler_for"),
                    args=[ast.Call(func=ast.Name(id="type"), args=[ast.Name(id=dispatched)])],
                ),
                args=[ast.Name(id=passed)],
            ) if dispatched == passed == base:
                owner = self.code.owner if table in ("cls", "self") else None
                return None if owner is None else self.proof.class_node(owner)
        return None

    @staticmethod
    def handlers(table: ast.ClassDef) -> Iterator[tuple[tuple[str, ...], ast.FunctionDef]]:
        """Each `@handles(...)` method of a dispatch table, with what it handles."""

        for statement in table.body:
            if isinstance(statement, ast.FunctionDef):
                for decorator in statement.decorator_list:
                    if (
                        isinstance(decorator, ast.Call)
                        and isinstance(decorator.func, ast.Name)
                        and decorator.func.id == "handles"
                    ):
                        yield tuple(ast.unparse(argument) for argument in decorator.args), statement

    def answer(self, handler: ast.FunctionDef) -> ast.expr | None:
        """The literal a handler returns, when it does nothing else."""

        body = [
            item for item in handler.body
            if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))
        ]
        if len(body) == 1 and isinstance(body[0], ast.Return):
            value = body[0].value
            if value is None:
                return ast.Constant(None)
            if self.is_literal(value):
                return value
        return None

    def plain_answer(self, table: ast.ClassDef) -> ast.expr | None:
        return next(
            (self.answer(handler) for names, handler in self.handlers(table) if names == ("type",)),
            None,
        )

    def constant_plain_dispatch(self, call: ast.Call, base: str) -> bool:
        """`X.handler_for(type(base))(base)` where `X`'s handler for `type` answers a constant."""

        table = self.dispatch_table(call, base)
        return table is not None and self.plain_answer(table) is not None

    @staticmethod
    def is_literal(node: ast.expr) -> bool:
        try:
            ast.literal_eval(node)
        except ValueError:
            return False
        return True

    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        match parent:
            case ast.Attribute(attr=attr, ctx=ast.Store()):
                return
            case ast.Attribute(attr="__mro__") if (
                self.first_found_walk(parent)
                or self.binding_walk(parent)
                or self.subclass_filtered_walk(parent)
                or self.reversed_type_filtered_dict_walk(parent)
                or self.prefixed_dict_member_walk(parent)
                or self.mro_membership_unchanged(parent)
                or self.mro_original_bases_walk(parent)
            ):
                return
            case ast.Attribute(attr="__dict__", ctx=ast.Load()):
                # `cls.__dict__` is the new class's own namespace, identical to `vars(cls)`.
                self.require_namespace(parent, self.parents.get(parent))
                return
            case ast.Attribute(attr="__bases__", ctx=ast.Load()) if (
                self.proof.bases_unchanged() or self.bases_membership_unchanged(parent)
            ):
                return
            case ast.Attribute(attr=attr) if attr in INTROSPECTION:
                self.refuse(parent, "introspects the new class")
            case ast.Attribute(attr=attr):
                call = self.parents.get(parent)
                if isinstance(call, ast.Call) and call.func is parent:
                    for code in self.called(call, attr):
                        static = any(
                            isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
                            for decorator in code.node.decorator_list
                        )
                        if static:
                            self.descend(code, {}, call, 0)
                        else:
                            self.descend(code, {ClassCreationProof.first_parameter(code.node): NEW_CLASS}, call, 1)
                return
            case ast.Return() | ast.Assign() | ast.Compare() | ast.AnnAssign():
                return
            case ast.Subscript(value=target, slice=slice_expr, ctx=ast.Store()) if (
                slice_expr is node
                and self.plain_class_identity()
                and self.is_plain_module_dict(target)
            ):
                return
            case ast.arguments() if self._is_deferred_lambda_default(node, parent):
                return
            case ast.Call(func=ast.Name(id="cast" | "issubclass" | "isinstance")):
                return
            case ast.Call(func=ast.Name() as func, args=[value, _, _], keywords=[]) if (
                value is node
                and self.is_builtin(func, "builtins.setattr")
                and self.plain_class_setattr()
            ):
                # A store on the class, whatever the name: it reads nothing of it.
                return
            case ast.Call(func=ast.Name(id="getattr" | "hasattr" | "setattr"), args=[value, key, *_]) if (
                value is node and isinstance(key, ast.Constant) and key.value not in INTROSPECTION
            ):
                return
            case ast.Call(func=ast.Name() as func, args=[value], keywords=[]) if (
                value is node and self.is_builtin(func, "builtins.vars")
            ):
                # `vars(cls)` is the new class's own namespace: a read of it
                # is the namespace's read, which the moved names leave alone
                # unless it asks for one of them or reads all of it.
                self.require_namespace(parent, self.parents.get(parent))
                return
            case ast.Call(func=ast.Name() | ast.Attribute() as func, args=[value], keywords=[]) if (
                value is node
                and self.is_builtin(func, "types.get_original_bases")
                and self.generic_origin_bases_walk(parent)
            ):
                return
            case ast.Call() if node in parent.args:
                self.follow(parent, node, NEW_CLASS)
                return
        self.refuse(parent or node, "uses the new class")

    def plain_class_setattr(self) -> bool:
        """Whether no metaclass along the ancestry overrides `__setattr__`."""

        return not any(
            self.proof.method(indexed, "__setattr__") is not None
            for metaclass in self.proof.metaclasses()
            for indexed in self.proof.metaclass_ancestry(metaclass)
        )

    def plain_class_identity(self) -> bool:
        """Whether no metaclass along the ancestry overrides `__hash__` or `__eq__`."""

        return not any(
            self.proof.method(indexed, name) is not None
            for metaclass in self.proof.metaclasses()
            for indexed in self.proof.metaclass_ancestry(metaclass)
            for name in ("__hash__", "__eq__")
        )

    def _is_plain_dict_value(self, value: ast.expr | None) -> bool:
        match value:
            case ast.Dict():
                return True
            case ast.Call(func=ast.Name() | ast.Attribute() as func):
                return self.is_builtin(func, "builtins.dict")
            case _:
                return False

    def is_plain_module_dict(self, expr: ast.expr) -> bool:
        """Whether `expr` names a module-level plain `dict` never rebound to another type."""

        match expr:
            case ast.Name(id=name):
                pass
            case _:
                return False
        if self.code.owner is None:
            return False
        arguments = self.code.node.args
        if any(
            arg.arg == name
            for arg in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ):
            return False
        if any(
            isinstance(inner, ast.Name)
            and inner.id == name
            and isinstance(inner.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(inner)
            for inner in ast.walk(self.code.node)
        ):
            return False
        parsed = self.proof.module(self.code.owner)
        if any(
            isinstance(node, ast.Global) and name in node.names
            for node in ast.walk(parsed.module)
        ):
            return False
        found_dict_binding = False
        for stmt in parsed.module.body:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=target_name)], value=value) if (
                    target_name == name
                ):
                    if not self._is_plain_dict_value(value):
                        return False
                    found_dict_binding = True
                case ast.AnnAssign(target=ast.Name(id=target_name), value=value) if (
                    target_name == name
                ):
                    if value is not None:
                        if not self._is_plain_dict_value(value):
                            return False
                        found_dict_binding = True
                case _:
                    collector = ScopeBindingCollector()
                    collector.visit(stmt)
                    if name in collector.binding_nodes:
                        return False
                    if any(
                        isinstance(target, ast.Name) and target.id == name
                        for inner in ast.walk(stmt)
                        if isinstance(inner, ast.Delete)
                        for target in inner.targets
                    ):
                        return False
        return found_dict_binding

    def _is_deferred_lambda_default(self, node: ast.Name, arguments: ast.arguments) -> bool:
        """Whether `node` is bound as a default argument of a stored `lambda` not called during creation."""

        if not (
            any(default is node for default in arguments.defaults)
            or any(default is node for default in arguments.kw_defaults)
        ):
            return False
        match self.parents.get(arguments):
            case ast.Lambda() as lam:
                pass
            case _:
                return False
        return isinstance(
            self.parents.get(lam),
            (ast.Assign, ast.AnnAssign, ast.Return, ast.Dict, ast.Tuple, ast.List, ast.Set),
        )

    def called(self, call: ast.Call, attr: str) -> tuple[CreationCode, ...]:
        """The functions a call of `attr` on the new class may run: the one its
        declared order gives it, falling back to any definition on the ancestry
        or metaclass ancestry (such as a metaclass method called on the built
        class) when declarations do not single out a scanned class method."""

        try:
            return (
                self.proof.class_index.declared_member(self.proof.composer.symbol, attr).answer(
                    NewClassCall(self, call)
                ),
            )
        except NeedsInput:
            if attr in self.proof.moved:
                raise
            defined = [
                code
                for indexed in self.proof.ancestry
                if (code := self.proof.method(indexed, attr)) is not None
            ]
            for metaclass in self.proof.metaclasses():
                defined.extend(
                    code
                    for indexed in self.proof.metaclass_ancestry(metaclass)
                    if (code := self.proof.method(indexed, attr)) is not None
                )
            if not defined:
                raise
            return tuple(defined)

    def is_builtin(self, func: ast.Name | ast.Attribute, qualified_name: str) -> bool:
        """Whether `func` names this builtin where the function body runs: its
        module's final binding of the name, in a scanned module or an installed
        one's source."""

        owner = self.code.owner
        return (
            owner is not None
            and self.proof.resolved(owner, func, self.proof.module_end(owner)) == qualified_name
        )

    def mro_membership_unchanged(self, target: ast.expr) -> bool:
        """Whether `X in cls.__mro__` / `X not in cls.__mro__` is unchanged because
        re-homing direct bases into a composite keeps every prior ancestor in `__mro__`."""

        if not isinstance(self.proof, BaseDropCreationProof):
            return False
        match self.parents.get(target):
            case ast.Compare(
                ops=[ast.In() | ast.NotIn()],
                comparators=[comparator],
            ) if comparator is target:
                return True
        return False

    def bases_membership_unchanged(self, target: ast.expr) -> bool:
        """Whether `Root in cls.__bases__` / `Root in bases` (or `not in`) tests an
        existing resolved class whose direct membership in `composer.__bases__` is
        unaffected by the move."""

        changed = self.proof.changed_direct_bases_for_membership()
        if changed is None:
            return False
        owner = self.code.owner
        if owner is None:
            return False
        match self.parents.get(target):
            case ast.Compare(
                left=tested,
                ops=[ast.In() | ast.NotIn()],
                comparators=[comparator],
            ) if comparator is target:
                root = self.proof.resolved(owner, tested, self.proof.module_end(owner))
                return root is not None and root not in changed
        return False

    def first_found_walk(self, attribute: ast.Attribute) -> bool:
        """`for o in cls.__mro__: for n, v in vars(o).items(): found.setdefault(n, v)`:
        each name's lookup winner, in the order the walk meets it. Its other
        reads must be `getattr` of constant attributes of those winners."""

        walk = self.parents.get(attribute)
        match walk:
            case ast.For(
                target=ast.Name(id=visited),
                iter=walked,
                body=[
                    ast.For(
                        target=ast.Tuple(elts=[ast.Name(id=name), ast.Name(id=value)]),
                        iter=ast.Call(
                            func=ast.Attribute(
                                value=ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=owner)]),
                                attr="items",
                            ),
                            args=[],
                        ),
                        body=[
                            ast.Expr(
                                value=ast.Call(
                                    func=ast.Attribute(value=ast.Name(id=found), attr="setdefault"),
                                    args=[ast.Name(id=key), ast.Name(id=kept)],
                                )
                            )
                        ],
                        orelse=[],
                    ) as inner
                ],
                orelse=[],
            ) if walked is attribute and owner == visited and key == name and kept == value:
                pass
            case _:
                return False
        assert isinstance(walk, ast.For)
        walked_nodes = frozenset(ast.walk(walk))
        for node in ast.walk(self.code.node):
            if (
                isinstance(node, ast.Name)
                and node.id in (visited, name, value)
                and node not in walked_nodes
                and not self.comprehension_binds(node)
            ):
                self.refuse(node, "reads what the walk of the MRO left behind")
        attributes = self.found_reads(found, walk)
        self.proof.require_walk_kept(attributes, walk, self)
        del inner
        return True

    def binding_walk(self, attribute: ast.Attribute) -> bool:
        """`(c for c in cls.__mro__ if "<name>" in vars(c))`, or
        `for c in cls.__mro__ [if ... else ...]: if name in c.__dict__: ...`
        where `name` is a constant string (or constant-passed parameter):
        the classes whose own body binds the name, in C3 order."""

        generator = self.parents.get(attribute)
        comprehension = self.parents.get(generator) if generator is not None else None
        match generator, comprehension:
            case (
                ast.comprehension(
                    target=ast.Name(id=visited),
                    iter=walked,
                    ifs=[
                        ast.Compare(
                            left=key_expr,
                            ops=[ast.In()],
                            comparators=[
                                ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=owner)], keywords=[])
                                | ast.Attribute(value=ast.Name(id=owner), attr="__dict__")
                            ],
                        )
                    ],
                    is_async=0,
                ),
                ast.GeneratorExp(elt=ast.Name(id=kept), generators=[_])
                | ast.ListComp(elt=ast.Name(id=kept), generators=[_])
                | ast.SetComp(elt=ast.Name(id=kept), generators=[_]),
            ) if walked is attribute and owner == visited and kept == visited and (name := self.text(key_expr)) is not None:
                self.proof.require_selection_kept(name, attribute, self)
                return True
        walk = generator
        if isinstance(walk, ast.IfExp) and walk.body is attribute:
            walk = self.parents.get(walk)
        match walk:
            case ast.For(
                target=ast.Name(id=visited),
                body=[
                    ast.If(
                        test=ast.Compare(
                            left=key_expr,
                            ops=[ast.In()],
                            comparators=[
                                ast.Attribute(value=ast.Name(id=owner), attr="__dict__")
                                | ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=owner)], keywords=[])
                            ],
                        ),
                        body=if_body,
                        orelse=[],
                    )
                ],
                orelse=[],
            ) if owner == visited and (name := self.text(key_expr)) is not None:
                if (leaked := self._leaked_loop_read(walk, (visited,))) is not None:
                    self.refuse(leaked, "reads what the binding walk of the MRO left behind")
                for stmt in if_body:
                    for node in ast.walk(stmt):
                        if isinstance(node, ast.Name) and node.id == visited:
                            node_parent = self.parents.get(node)
                            match node_parent:
                                case ast.Attribute(value=v, attr="__dict__") if v is node:
                                    sub = self.parents.get(node_parent)
                                    match sub:
                                        case ast.Subscript(value=d, slice=slice_expr) if (
                                            d is node_parent and self.text(slice_expr) == name
                                        ):
                                            continue
                                        case _:
                                            return False
                                case ast.Attribute(value=v, attr=attr) if v is node and attr in INTROSPECTION:
                                    return False
                                case ast.Call(func=ast.Name() as fn, args=[v], keywords=[]) if v is node and self.is_builtin(fn, "builtins.vars"):
                                    return False
                self.proof.require_selection_kept(name, attribute, self)
                return True
        return False

    def subclass_filtered_walk(self, attribute: ast.Attribute) -> bool:
        """`for ancestor in cls.__mro__: if issubclass(ancestor, Filter): ...`
        or `(base for base in cls.__mro__ if issubclass(base, Filter))`:
        only classes descending from `Filter` are kept or enter the loop body."""

        walk = self.parents.get(attribute)
        match walk:
            case ast.Call(func=ast.Name() as rev_fn, args=[arg], keywords=[]) if (
                arg is attribute and self.is_builtin(rev_fn, "builtins.reversed")
            ):
                walk = self.parents.get(walk)
        if isinstance(walk, ast.comprehension):
            comprehension = self.parents.get(walk)
            match walk, comprehension:
                case (
                    ast.comprehension(
                        target=ast.Name(id=visited),
                        ifs=ifs,
                        is_async=0,
                    ),
                    ast.GeneratorExp(elt=elt, generators=[_])
                    | ast.ListComp(elt=elt, generators=[_])
                    | ast.SetComp(elt=elt, generators=[_]),
                ) if ifs:
                    filter_expr, extra_guards = self._extract_subclass_filter_exprs(ifs, visited)
                    if filter_expr is None:
                        return False
                    elt_attrs = self._collect_visited_attrs((elt, *extra_guards), visited)
                    if elt_attrs is None:
                        return False
                    owner = self.code.owner
                    if owner is None:
                        return False
                    filter_symbol = self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))
                    if filter_symbol is None:
                        return False
                    self.proof.require_subclass_walk_kept(filter_symbol, elt_attrs, attribute, self)
                    return True
            return False
        if walk is None:
            return False
        for_walk = _AstReadShapeVisitor.for_of(walk)
        if for_walk is None or for_walk.orelse:
            return False
        loop_var = _AstReadShapeVisitor.name_of(for_walk.target)
        if loop_var is None:
            return False
        extracted = self._extract_subclass_loop_body(for_walk.body, loop_var)
        if extracted is None:
            return False
        filter_expr, extra_guards, if_body = extracted
        if filter_expr is None:
            return False
        owner = self.code.owner
        if owner is None:
            return False
        filter_symbol = self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))
        if filter_symbol is None:
            return False
        if (leaked := self._leaked_loop_read(for_walk, (loop_var,))) is not None:
            self.refuse(leaked, "reads what the subclass-filtered MRO walk left behind")
        read_attrs = self._collect_visited_attrs((*extra_guards, *if_body), loop_var)
        if read_attrs is None:
            return False
        self.proof.require_subclass_walk_kept(filter_symbol, read_attrs, attribute, self)
        return True

    def _issubclass_target_expr(self, conjunct: ast.expr, visited: str) -> ast.expr | None:
        call_parts = _AstReadShapeVisitor.call_of(conjunct)
        if call_parts is None:
            return None
        check_fn, args, keywords = call_parts
        if keywords or len(args) != 2:
            return None
        fn_name = _AstReadShapeVisitor.name_node_of(check_fn)
        if fn_name is None or _AstReadShapeVisitor.name_of(args[0]) != visited:
            return None
        return args[1] if self.is_builtin(fn_name, "builtins.issubclass") else None

    def _extract_subclass_filter_exprs(
        self,
        exprs: Sequence[ast.expr],
        visited: str,
    ) -> tuple[ast.expr | None, tuple[ast.expr, ...]]:
        conjuncts: list[ast.expr] = []
        for expr in exprs:
            and_vals = _AstReadShapeVisitor.boolop_and_of(expr)
            if and_vals is not None:
                conjuncts.extend(and_vals)
            else:
                conjuncts.append(expr)
        filter_expr: ast.expr | None = None
        extra: list[ast.expr] = []
        for conjunct in conjuncts:
            if filter_expr is None:
                found_target = self._issubclass_target_expr(conjunct, visited)
                if found_target is not None:
                    filter_expr = found_target
                    continue
            extra.append(conjunct)
        return (filter_expr, tuple(extra))

    def _extract_subclass_loop_body(
        self,
        body: Sequence[ast.stmt],
        visited: str,
    ) -> tuple[ast.expr | None, tuple[ast.expr, ...], Sequence[ast.stmt]] | None:
        """Recognize either `if issubclass(c, Target) [and ...]: ...` or
        leading `if not issubclass(c, Target): continue` / `if not <role>: continue` guards."""

        extra_guards: list[ast.expr] = []
        filter_expr: ast.expr | None = None
        for index, stmt in enumerate(body):
            if_parts = _AstReadShapeVisitor.if_of(stmt)
            if if_parts is None:
                break
            test, if_body, orelse = if_parts
            if orelse:
                break
            if _AstReadShapeVisitor.is_single_continue(if_body):
                negated = _AstReadShapeVisitor.unary_not_of(test)
                if negated is not None:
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
        if filter_expr is not None:
            return (filter_expr, tuple(extra_guards), body)
        return None

    def _is_vars_call_on(self, node_parent: ast.AST, target_node: ast.AST) -> bool:
        call_parts = _AstReadShapeVisitor.call_of(node_parent)
        if call_parts is None:
            return False
        fn, args, kw = call_parts
        if kw or len(args) != 1:
            return False
        if args[0] is not target_node:
            return False
        fn_name = _AstReadShapeVisitor.name_node_of(fn)
        return fn_name is not None and self.is_builtin(fn_name, "builtins.vars")

    def _collect_visited_attrs(
        self,
        nodes: Sequence[ast.AST],
        visited: str,
    ) -> frozenset[str] | None:
        read_attrs: set[str] = set()
        for root in nodes:
            for node in ast.walk(root):
                if _AstReadShapeVisitor.name_of(node) != visited:
                    continue
                node_parent = self.parents.get(node)
                if node_parent is None:
                    continue
                attr_pair = _AstReadShapeVisitor.attr_of(node_parent)
                if attr_pair is not None and attr_pair[0] is node:
                    attr = attr_pair[1]
                    if attr == "__dict__":
                        grand = self.parents.get(node_parent)
                        checked = (
                            _AstReadShapeVisitor.dict_membership_attr(grand, node_parent)
                            if grand is not None
                            else None
                        )
                        if checked is not None:
                            read_attrs.add(checked)
                            continue
                        return None
                    if attr in INTROSPECTION:
                        return None
                    read_attrs.add(attr)
                    continue
                if self._is_vars_call_on(node_parent, node):
                    return None
        return frozenset(read_attrs)

    def reversed_type_filtered_dict_walk(self, attribute: ast.Attribute) -> bool:
        """`for base in reversed(cls.__mro__): d.update({k: v for k, v in base.__dict__.items() if isinstance(v, T)})`."""

        rev_call = self.parents.get(attribute)
        match rev_call:
            case ast.Call(func=ast.Name() as rev_fn, args=[arg], keywords=[]) if (
                arg is attribute and self.is_builtin(rev_fn, "builtins.reversed")
            ):
                pass
            case _:
                return False
        walk = self.parents.get(rev_call)
        match walk:
            case ast.For(
                target=ast.Name(id=visited),
                iter=walked,
                body=[
                    ast.Expr(
                        value=ast.Call(
                            func=ast.Attribute(attr="update"),
                            args=[
                                ast.DictComp(
                                    key=ast.Name(id=k_out),
                                    value=ast.Name(id=v_out),
                                    generators=[
                                        ast.comprehension(
                                            target=ast.Tuple(elts=[ast.Name(id=k_in), ast.Name(id=v_in)]),
                                            iter=ast.Call(
                                                func=ast.Attribute(
                                                    value=ast.Attribute(value=ast.Name(id=owner_name), attr="__dict__")
                                                    | ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=owner_name)], keywords=[]),
                                                    attr="items",
                                                ),
                                                args=[],
                                                keywords=[],
                                            ),
                                            ifs=[
                                                ast.Call(
                                                    func=ast.Name() as inst_fn,
                                                    args=[ast.Name(id=v_test), filter_expr],
                                                    keywords=[],
                                                )
                                            ],
                                            is_async=0,
                                        )
                                    ],
                                )
                            ],
                            keywords=[],
                        )
                    )
                ],
                orelse=[],
            ) if (
                walked is rev_call
                and owner_name == visited
                and k_out == k_in
                and v_out == v_in == v_test
                and self.is_builtin(inst_fn, "builtins.isinstance")
            ):
                pass
            case _:
                return False
        assert isinstance(walk, ast.For)
        owner = self.code.owner
        if owner is None:
            return False
        filter_symbol = self.proof.resolved(owner, filter_expr, self.proof.module_end(owner))
        if filter_symbol is None:
            return False
        if (leaked := self._leaked_loop_read(walk, (visited,))) is not None:
            self.refuse(leaked, "reads what the reversed MRO walk left behind")
        self.proof.require_type_filtered_dict_walk_kept(filter_symbol, attribute, self)
        return True

    def prefixed_dict_member_walk(self, attribute: ast.Attribute) -> bool:
        """`(base for base in cls.__mro__ if name in base.__dict__ [and ...])` where
        `name` is a single-assigned f-string with a constant prefix no moved or
        gained/dropped base binds."""

        comp = self.parents.get(attribute)
        match comp:
            case ast.comprehension(
                target=ast.Name(id=visited), iter=iterated, ifs=[guard, *_], is_async=0
            ) if iterated is attribute:
                pass
            case _:
                return False
        enclosing = self.parents.get(comp)
        match enclosing:
            case (
                ast.GeneratorExp(elt=ast.Name(id=out), generators=[only])
                | ast.ListComp(elt=ast.Name(id=out), generators=[only])
                | ast.SetComp(elt=ast.Name(id=out), generators=[only])
            ) if only is comp and out == visited:
                pass
            case _:
                return False
        first = (
            guard.values[0]
            if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And)
            else guard
        )
        match first:
            case ast.Compare(
                left=ast.Name(id=key_name),
                ops=[ast.In()],
                comparators=[
                    ast.Attribute(value=ast.Name(id=dict_owner), attr="__dict__", ctx=ast.Load())
                    | ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=dict_owner)], keywords=[])
                ],
            ) if dict_owner == visited:
                pass
            case _:
                return False
        bound = self.single_local_value(key_name)
        if not isinstance(bound, ast.JoinedStr) or not bound.values:
            return False
        first_part = bound.values[0]
        if not (isinstance(first_part, ast.Constant) and isinstance(first_part.value, str) and first_part.value):
            return False
        self.proof.require_prefixed_dict_member_walk_kept(first_part.value, attribute, self)
        return True

    def generic_origin_bases_walk(self, call: ast.Call) -> bool:
        """`for base in get_original_bases(cls): origin = get_origin(base);
        if origin is None or not issubclass(origin, Target): continue; ...`
        skips every unsubscripted base and every subscripted base outside `Target`."""

        walk = self.parents.get(call)
        match walk:
            case ast.For(
                target=ast.Name(id=base_var),
                iter=iterated,
                body=[
                    ast.Assign(
                        targets=[ast.Name(id=origin_var)],
                        value=ast.Call(
                            func=ast.Name() | ast.Attribute() as origin_fn,
                            args=[ast.Name(id=base_arg)],
                            keywords=[],
                        ),
                    ),
                    ast.If(
                        test=ast.BoolOp(
                            op=ast.Or(),
                            values=[
                                ast.Compare(
                                    left=ast.Name(id=none_lhs),
                                    ops=[ast.Is()],
                                    comparators=[ast.Constant(value=None)],
                                ),
                                ast.UnaryOp(
                                    op=ast.Not(),
                                    operand=ast.Call(
                                        func=ast.Name() as issub_fn,
                                        args=[ast.Name(id=sub_lhs), target_expr],
                                        keywords=[],
                                    ),
                                ),
                            ],
                        ),
                        body=[ast.Continue()],
                        orelse=[],
                    ),
                    *_,
                ],
                orelse=[],
            ) if (
                iterated is call
                and base_arg == base_var
                and none_lhs == origin_var
                and sub_lhs == origin_var
                and self.is_builtin(origin_fn, "typing.get_origin")
                and self.is_builtin(issub_fn, "builtins.issubclass")
            ):
                pass
            case _:
                return False
        assert isinstance(walk, ast.For)
        owner = self.code.owner
        if owner is None:
            return False
        target_symbol = self.proof.resolved(owner, target_expr, self.proof.module_end(owner))
        if target_symbol is None:
            return False
        if (leaked := self._leaked_loop_read(walk, (base_var, origin_var))) is not None:
            self.refuse(leaked, "reads what the `get_original_bases` walk left behind")
        self.proof.require_generic_origin_bases_walk_kept(target_symbol, call, self)
        return True

    def mro_original_bases_walk(self, attribute: ast.Attribute) -> bool:
        """`(elt for owner in cls.__mro__ for base in get_original_bases(owner)
        if get_origin(base) is Target)` visits only subscripted `Target[...]` bases
        along the MRO; adding or dropping unsubscripted bases that preserve existing
        MRO order leaves every yielded match and its order unchanged."""

        first_gen = self.parents.get(attribute)
        comprehension = self.parents.get(first_gen) if first_gen is not None else None
        match first_gen, comprehension:
            case (
                ast.comprehension(
                    target=ast.Name(id=owner_var),
                    iter=iterated,
                    ifs=[],
                    is_async=0,
                ),
                ast.GeneratorExp(elt=elt, generators=[gen0, gen1])
                | ast.ListComp(elt=elt, generators=[gen0, gen1])
                | ast.SetComp(elt=elt, generators=[gen0, gen1]),
            ) if iterated is attribute and gen0 is first_gen:
                pass
            case _:
                return False
        match gen1:
            case ast.comprehension(
                target=ast.Name(id=base_var),
                iter=ast.Call(
                    func=ast.Name() | ast.Attribute() as orig_bases_fn,
                    args=[ast.Name(id=owner_arg)],
                    keywords=[],
                ),
                ifs=[filter_test],
                is_async=0,
            ) if (
                owner_arg == owner_var
                and self.is_builtin(orig_bases_fn, "types.get_original_bases")
            ):
                pass
            case _:
                return False
        target_expr: ast.expr | None = None
        match filter_test:
            case ast.Compare(
                left=ast.Call(
                    func=ast.Name() | ast.Attribute() as origin_fn,
                    args=[ast.Name(id=tested_base)],
                    keywords=[],
                ),
                ops=[ast.Is() | ast.Eq()],
                comparators=[rhs],
            ) if tested_base == base_var and self.is_builtin(origin_fn, "typing.get_origin"):
                target_expr = rhs
            case ast.Call(
                func=ast.Name() as issub_fn,
                args=[
                    ast.Call(
                        func=ast.Name() | ast.Attribute() as origin_fn,
                        args=[ast.Name(id=tested_base)],
                        keywords=[],
                    ),
                    rhs,
                ],
                keywords=[],
            ) if (
                tested_base == base_var
                and self.is_builtin(issub_fn, "builtins.issubclass")
                and self.is_builtin(origin_fn, "typing.get_origin")
            ):
                target_expr = rhs
        if target_expr is None:
            return False
        if any(
            isinstance(node, ast.Name) and node.id == owner_var and isinstance(node.ctx, ast.Load)
            for node in ast.walk(elt)
        ):
            return False
        owner = self.code.owner
        if owner is None:
            return False
        target_symbol = self.proof.resolved(owner, target_expr, self.proof.module_end(owner))
        if target_symbol is None:
            return False
        before_set = frozenset(self.proof.walk.before)
        if tuple(sym for sym in self.proof.walk.after if sym in before_set) != self.proof.walk.before:
            return False
        added = frozenset(self.proof.walk.after) - before_set
        for sym in added:
            indexed = self.proof.walked(sym)
            if any(isinstance(b, ast.Subscript) for b in self.proof.class_node(indexed).bases):
                return False
        self.proof.require_generic_origin_bases_walk_kept(target_symbol, attribute, self)
        return True

    def _leaked_loop_read(self, walk: ast.For, names: tuple[str, ...]) -> ast.Name | None:
        """A `Load` of any loop variable in `names` outside `walk` that is not
        shadowed by an enclosing comprehension or another `for` loop's body."""

        walked_nodes = frozenset(ast.walk(walk))
        for node in ast.walk(self.code.node):
            match node:
                case ast.Name(id=name, ctx=ast.Load()) if name in names and node not in walked_nodes:
                    if not self.comprehension_binds(node) and not self._enclosing_for_body_binds(node, walk):
                        return node
        return None

    def _enclosing_for_body_binds(self, node: ast.Name, ignored_walk: ast.For) -> bool:
        """Whether `node` sits inside the body of a different `for` loop whose
        target binds `node.id` (so `node` reads that loop's target, not `ignored_walk`)."""

        child: ast.AST = node
        current = self.parents.get(node)
        while current is not None:
            if isinstance(current, ast.For) and current is not ignored_walk:
                if child in current.body and any(
                    isinstance(bound, ast.Name) and bound.id == node.id
                    for bound in ast.walk(current.target)
                ):
                    return True
            child = current
            current = self.parents.get(current)
        return False

    def comprehension_binds(self, node: ast.Name) -> bool:
        """Whether a comprehension around `node` binds its name: its own scope's variable."""

        current = self.parents.get(node)
        while current is not None:
            if isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(
                isinstance(bound, ast.Name) and bound.id == node.id
                for generator in current.generators
                for bound in ast.walk(generator.target)
            ):
                return True
            current = self.parents.get(current)
        return False

    def found_reads(self, found: str, walk: ast.For) -> frozenset[str]:
        """The constant attributes read of the winners `found` maps names to:
        it starts empty, the walk fills it, and only `found.items()` reads it,
        each value only through `getattr(value, "<attribute>", default)`."""

        walked_nodes = frozenset(ast.walk(walk))
        attributes: set[str] = set()
        for node in ast.walk(self.code.node):
            if not (isinstance(node, ast.Name) and node.id == found) or node in walked_nodes:
                continue
            parent = self.parents.get(node)
            if isinstance(node.ctx, ast.Store):
                match parent:
                    case ast.Assign(value=ast.Dict(keys=[])) | ast.AnnAssign(value=ast.Dict(keys=[])):
                        continue
                    case ast.Assign(value=ast.Call(func=ast.Name(id="dict"), args=[], keywords=[])):
                        continue
                self.refuse(parent or node, "fills what the walk of the MRO found")
            call = self.parents.get(parent) if parent is not None else None
            loop = self.parents.get(call) if call is not None else None
            match parent, call, loop:
                case (
                    ast.Attribute(attr="items"),
                    ast.Call(args=[], keywords=[]),
                    ast.comprehension(target=ast.Tuple(elts=[ast.Name(), ast.Name(id=value)]))
                    | ast.For(target=ast.Tuple(elts=[ast.Name(), ast.Name(id=value)])),
                ) if loop.iter is call:
                    scope = self.parents.get(loop) if isinstance(loop, ast.comprehension) else loop
                    attributes |= self.value_reads(value, scope)
                    continue
            self.refuse(parent or node, "uses what the walk of the MRO found")
        return frozenset(attributes)

    def value_reads(self, value: str, scope: ast.AST | None) -> set[str]:
        attributes: set[str] = set()
        for node in ast.walk(scope) if scope is not None else ():
            if not (isinstance(node, ast.Name) and node.id == value and isinstance(node.ctx, ast.Load)):
                continue
            match self.parents.get(node):
                case ast.Call(func=ast.Name(id="getattr"), args=[subject, ast.Constant(value=str(attribute)), *_]) if (
                    subject is node and attribute not in INTROSPECTION
                ):
                    attributes.add(attribute)
                case other:
                    self.refuse(other or node, "reads a lookup winner the MRO walk found")
        return attributes

    def _constant_str_prefixes(self, expr: ast.expr) -> tuple[str, ...] | None:
        single = self._resolved_constant_str(expr)
        if single is not None:
            return (single,) if single else None
        match expr:
            case ast.Tuple(elts=elts) if elts:
                values = [self._resolved_constant_str(elt) for elt in elts]
                if all(value for value in values):
                    return tuple(value for value in values if value is not None)
        return None

    def _dir_filter_prefixes(self, call: ast.Call) -> tuple[str, ...] | None:
        """When `dir(cls)` is only iterated behind `name.startswith(prefix_or_prefixes)`,
        return the constant prefix tuple; otherwise None."""

        loop = self.parents.get(call)
        match loop:
            case ast.comprehension(target=ast.Name(id=key), iter=iterated, ifs=[guard, *_], is_async=0) if (
                iterated is call
            ):
                pass
            case ast.For(
                target=ast.Name(id=key),
                iter=iterated,
                body=[ast.If(test=guard, orelse=[])],
                orelse=[],
            ) if iterated is call and self._leaked_loop_read(loop, (key,)) is None:
                pass
            case _:
                return None
        first = guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard
        match first:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=tested), attr="startswith"),
                args=[prefix_expr],
                keywords=[],
            ) if tested == key:
                return self._constant_str_prefixes(prefix_expr)
        return None

    def follow(self, call: ast.Call, node: ast.Name, role: Role) -> None:
        """A role passed to a function: modelled, or read the same way."""

        if self.stored_by_reference(call, node):
            return
        match call:
            case ast.Call(args=[arg], keywords=[]) if (
                role is NEW_CLASS
                and arg is node
                and self.code.owner is not None
                and self.is_builtin(call.func, "builtins.dir")
            ):
                self.proof.require_dir_kept(call, self, prefixes=self._dir_filter_prefixes(call))
                return
            case ast.Call(args=[arg], keywords=[]) if (
                role is NEW_CLASS
                and arg is node
                and self.code.owner is not None
                and self.proof.resolved(self.code.owner, call.func, call.lineno)
                == "inspect.isabstract"
            ):
                self.proof.require_isabstract_kept(call, self)
                return
        target = self.callee(call.func)
        if target is True:
            return
        if target is None:
            self.refuse(call, "passes it to a function NRA cannot read")
        assert isinstance(target, CreationCode)
        static = any(
            isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
            for decorator in target.node.decorator_list
        )
        skip = 0 if (not target.is_method or static) else 1
        passed_pos: dict[int, Role] = {}
        for idx, arg in enumerate(call.args):
            if arg is node:
                passed_pos[idx] = role
        passed_kw: dict[str, Role] = {}
        for kw in call.keywords:
            if kw.arg is not None and kw.value is node:
                passed_kw[kw.arg] = role
        self.descend(
            target,
            {},
            call,
            skip,
            passed=passed_pos,
            passed_kw=passed_kw,
        )

    def descend(
        self,
        code: CreationCode,
        roles: dict[str, Role],
        call: ast.Call,
        skip: int,
        passed: dict[int, Role] | None = None,
        passed_kw: dict[str, Role] | None = None,
    ) -> None:
        names = [argument.arg for argument in (*code.node.args.posonlyargs, *code.node.args.args)][skip:]
        kwonly = {argument.arg for argument in code.node.args.kwonlyargs}
        mapped = dict(roles)
        for index, argument in enumerate(call.args):
            role = (passed or {}).get(index) or (
                self.roles.get(argument.id) if isinstance(argument, ast.Name) else None
            )
            if role is not None and index < len(names):
                mapped[names[index]] = role
        for keyword in call.keywords:
            if keyword.arg is None or (keyword.arg not in names and keyword.arg not in kwonly):
                continue
            role = (passed_kw or {}).get(keyword.arg) or (
                self.roles.get(keyword.value.id)
                if isinstance(keyword.value, ast.Name)
                else None
            )
            if role is not None:
                mapped[keyword.arg] = role
        handed = [(names[index], argument) for index, argument in enumerate(call.args) if index < len(names)]
        handed.extend(
            (keyword.arg, keyword.value)
            for keyword in call.keywords
            if keyword.arg in names or keyword.arg in kwonly
        )
        texts = {
            name: text for name, argument in handed if (text := self.text(argument)) is not None
        }
        type(self)(self.proof, code, mapped, self.depth + 1, texts).require()

    def text(self, node: ast.AST | None) -> str | None:
        """The one text `node` holds: a constant, or a parameter the call that reached
        this function handed a constant and the function never rebinds."""

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.texts and not any(
            isinstance(other, ast.Name) and other.id == node.id and isinstance(other.ctx, (ast.Store, ast.Del))
            for other in ast.walk(self.code.node)
        ):
            return self.texts[node.id]
        return None

    def stored_by_reference(self, call: ast.Call, node: ast.Name) -> bool:
        """`container.add(value)` on a container proved a builtin one: the call keeps
        a reference and, for a hashing container, hashes it by its metaclass."""

        match call.func:
            case ast.Attribute(value=receiver, attr=attr) if node in call.args and self.code.owner is not None:
                owner = self.code.owner
                container = self.builtin_container(receiver, owner, self.proof.module_end(owner))
                if container is None or attr not in REFERENCE_STORES[container.kind]:
                    return False
                if container.kind is not list:
                    self.require_plain_hash(call)
                return True
        return False

    def require_plain_hash(self, call: ast.Call) -> None:
        """Hashing the class runs its metaclass's `__hash__` and `__eq__`: only
        `type`'s, or a modelled metaclass's, are known to read nothing."""

        for symbol in self.proof.metaclasses():
            for indexed in self.proof.metaclass_ancestry(symbol):
                if self.proof.method(indexed, "__hash__") or self.proof.method(indexed, "__eq__"):
                    self.refuse(call, f"hashes the class with `{indexed.qualname}`'s own `__hash__` or `__eq__`")

    def builtin_container(
        self, expr: ast.expr, owner: CompactIndexedClass, line: int
    ) -> BuiltinContainer | None:
        """The builtin container `expr` evaluates to, read where `owner`'s module
        binds its names at `line`: an empty display or builtin call, a class
        attribute declared with a builtin container type and value, or the value
        `setdefault` returns from such a mapping. None when NRA cannot prove it."""

        match expr:
            case ast.Name(id=local) if (stored := self.local_container(local)) is not None:
                return self.builtin_container(stored, owner, line)
            case ast.Dict(keys=[]):
                return BuiltinContainer(dict, (), owner, line)
            case ast.List(elts=[]):
                return BuiltinContainer(list, (), owner, line)
            case ast.Call(func=ast.Name() as name, args=[], keywords=[]):
                kind = BUILTIN_CONTAINERS.get(self.proof.qualified(owner, name, line))
                return BuiltinContainer(kind, (), owner, line) if kind is not None else None
            case ast.Attribute(value=ast.Name() as holder, attr=attr):
                indexed = self.proof.snapshot.class_overlap_verdicts.ancestor(self.proof.qualified(owner, holder, line))
                return self.declared_container(indexed, attr) if indexed is not None else None
            case ast.Call(func=ast.Attribute(value=receiver, attr="setdefault"), args=[_, default], keywords=[]):
                mapping = self.builtin_container(receiver, owner, line)
                if mapping is None or mapping.kind is not dict or len(mapping.arguments) != 2:
                    return None
                value = self.annotated_container(mapping.arguments[1], mapping.owner, mapping.line)
                stored = self.builtin_container(default, owner, line)
                if value is None or stored is None or stored.kind is not value.kind:
                    return None
                return value
        return None

    def local_container(self, name: str) -> ast.expr | None:
        """The value the creation function binds its own local `name` to, when these
        reads follow what a local container keeps: not here, where what is stored in
        one is read again by code these reads do not see."""

        return None

    def declared_container(self, indexed: CompactIndexedClass, attr: str) -> BuiltinContainer | None:
        """A class attribute whose declared type and declared value are the same
        builtin container. The declared type is the proof of what later
        bindings hold, as a type checker enforces it."""

        for statement in self.proof.class_node(indexed).body:
            match statement:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=value) if (
                    name == attr and value is not None
                ):
                    declared = self.annotated_container(annotation, indexed, statement.lineno)
                    stored = self.builtin_container(value, indexed, statement.lineno)
                    if declared is None or stored is None or stored.kind is not declared.kind:
                        return None
                    return declared
        return None

    def annotated_container(
        self, annotation: ast.expr, owner: CompactIndexedClass, line: int
    ) -> BuiltinContainer | None:
        """The builtin container an annotation names, `ClassVar` unwrapped."""

        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            annotation = ast.parse(annotation.value, mode="eval").body
        head, arguments = (
            (annotation.value, annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice])
            if isinstance(annotation, ast.Subscript)
            else (annotation, [])
        )
        if not isinstance(head, (ast.Name, ast.Attribute)):
            return None
        qualified = self.proof.qualified(owner, head, line)
        if qualified == "typing.ClassVar" and len(arguments) == 1:
            return self.annotated_container(arguments[0], owner, line)
        kind = BUILTIN_CONTAINERS.get(qualified)
        return BuiltinContainer(kind, tuple(arguments), owner, line) if kind is not None else None

    @staticmethod
    def _single_module_function(
        parsed: ParsedModule, func_name: str
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        found: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        for stmt in parsed.module.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == func_name:
                if found is not None:
                    return None
                found = stmt
            elif isinstance(stmt, ast.ClassDef) and stmt.name == func_name:
                return None
            else:
                for child in ast.walk(stmt):
                    match child:
                        case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == func_name:
                            if isinstance(
                                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                            ):
                                break
                            return None
        return found

    @staticmethod
    def _creation_code(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        parsed: ParsedModule,
        owner: CompactIndexedClass | None,
        *,
        is_method: bool,
    ) -> CreationCode:
        return CreationCode(
            node,
            f"{parsed.file_path}:{node.lineno}",
            owner,
            is_method=is_method,
            parsed_module=parsed,
        )

    def callee(self, func: ast.expr) -> CreationCode | bool | None:
        """The function a call reaches, in the scan or an installed module's source,
        or True for a modelled one."""

        match func:
            case ast.Name(id=func_name):
                parsed = self.code.parsed_module or (
                    self.proof.module(self.code.owner)
                    if self.code.owner is not None
                    else None
                )
                if parsed is None:
                    return None
                local_bound = {
                    arg.arg
                    for arg in (
                        *self.code.node.args.posonlyargs,
                        *self.code.node.args.args,
                        *self.code.node.args.kwonlyargs,
                    )
                }
                if self.code.node.args.vararg is not None:
                    local_bound.add(self.code.node.args.vararg.arg)
                if self.code.node.args.kwarg is not None:
                    local_bound.add(self.code.node.args.kwarg.arg)
                if func_name in local_bound:
                    return None
                if any(
                    isinstance(child, ast.Name)
                    and child.id == func_name
                    and isinstance(child.ctx, (ast.Store, ast.Del))
                    for child in ast.walk(self.code.node)
                ):
                    return None
                same_mod_fn = self._single_module_function(parsed, func_name)
                if same_mod_fn is not None:
                    return self._creation_code(
                        same_mod_fn, parsed, self.code.owner, is_method=False
                    )
                same_mod_ctor = module_callees(parsed.module.body).get(func_name)
                if same_mod_ctor is not None and same_mod_ctor.binds_receiver:
                    return self._creation_code(
                        same_mod_ctor.function, parsed, self.code.owner, is_method=True
                    )
                end_line = (
                    parsed.module.body[-1].end_lineno
                    or parsed.module.body[-1].lineno
                    if parsed.module.body
                    else func.lineno
                )
                witness = self.proof.snapshot.module_binding_proof.reference_or_builtin_witness_at(
                    parsed, func, line=end_line
                )
                if witness is None:
                    return None
                mod_name, _, attr = witness.qualified_name.rpartition(".")
                if not mod_name or not attr:
                    return None
                target_parsed = next(
                    (
                        scanned
                        for scanned in self.proof.snapshot.parsed_modules
                        if scanned.module_name == mod_name
                    ),
                    None,
                ) or InstalledModule.parsed(mod_name)
                if target_parsed is None:
                    return None
                target_fn = self._single_module_function(target_parsed, attr)
                if target_fn is None:
                    return None
                return self._creation_code(
                    target_fn,
                    target_parsed,
                    self.code.owner if target_parsed.file_path == parsed.file_path else None,
                    is_method=False,
                )
            case ast.Attribute(value=ast.Name(id=receiver), attr=attr):
                if (
                    receiver in ("cls", "mcs", "self")
                    and self.code.is_method
                    and self.code.owner is not None
                ):
                    return self.proof.method(self.code.owner, attr)
                owner = self.code.owner
                if owner is None:
                    return None
                # A function body looks a global up when it runs: the module's final binding.
                # A receiver the module does not bind is the function's own local.
                qualified = self.proof.resolved(owner, func.value, self.proof.module_end(owner))
                if qualified is None:
                    return None
                if qualified in MODELLED_METACLASSES:
                    return True
                indexed = self.proof.snapshot.class_overlap_verdicts.ancestor(qualified)
                if indexed is None:
                    return None
                verdicts = self.proof.snapshot.class_overlap_verdicts
                try:
                    order = verdicts.linearized(indexed.symbol)
                except NeedsInput:
                    order = (indexed.symbol,)
                for symbol in order:
                    anc = verdicts.ancestor(symbol)
                    if anc is None:
                        continue
                    found = self.proof.method(anc, attr)
                    if found is not None:
                        return found
                return None
        return None


@dataclass(frozen=True)
class BaseDropCreationProof(ClassCreationProof):
    """Dropping restated bases leaves the class's creation unchanged."""

    dropped: tuple[str, ...] = ()
    """The symbols of the bases the drop removes."""

    @cached_property
    def header_is_subscripted(self) -> bool:
        """Whether the class's header subscripts a base: creation then keeps the
        header's bases in the class's own namespace, as `__orig_bases__`."""

        return any(isinstance(base, ast.Subscript) for base in self.class_node(self.composer).bases)

    def reads(self, code: CreationCode, roles: dict[str, Role]) -> CreationReads:
        return BaseDropReads(self, code, roles)

    def _family_meta_drop_unchanged(self, code: CreationCode) -> bool:
        if code.node.name != "__new__":
            return False
        return "metaclass_registry.declared_family.DeclaredFamily" not in self.dropped

    def require_pydantic_model_metaclass_unchanged(self, code: CreationCode) -> None:
        """Dropping a redundant non-`BaseModel`, non-`Generic` base that binds no
        `model_config` / `Config` leaves `ModelMetaclass.__new__` unchanged when the
        class header is unsubscripted and its MRO stays identical."""

        if code.node.name not in _METACLASS_CREATION_HOOKS:
            self.reads(code, self.metaclass_roles(code.node)).require()
            return
        if code.node.name == "__prepare__":
            return
        if self.header_is_subscripted:
            raise NeedsInput(
                f"{code.location} `{self.composer.qualname}` subscripts a base under "
                "`ModelMetaclass`: NRA needs a proof that dropping "
                f"{self.owner_name} leaves generic metadata unchanged",
                NeededInput.PROOF,
            )
        for indexed in self.ancestry:
            if indexed.symbol == PYDANTIC_BASE_MODEL:
                continue
            for hook_name in _PYDANTIC_COMPLETION_HOOKS:
                hook = self.method(indexed, hook_name)
                if hook is not None:
                    self.reads(hook, {self.first_parameter(hook.node): NEW_CLASS}).require()
        verdicts = self.snapshot.class_overlap_verdicts
        for dropped_symbol in self.dropped:
            if dropped_symbol == "typing.Generic":
                raise NeedsInput(
                    f"{code.location} dropping `typing.Generic` from `{self.composer.qualname}` "
                    "changes `ModelMetaclass` generic checks",
                    NeededInput.PROOF,
                )
            if self.is_subclass_of(dropped_symbol, PYDANTIC_BASE_MODEL):
                raise NeedsInput(
                    f"{code.location} dropping `BaseModel` subclass `{dropped_symbol}` from "
                    f"`{self.composer.qualname}` may change `_collect_bases_data`",
                    NeededInput.PROOF,
                )
            if (native := native_root_type(dropped_symbol)) is not None:
                if any(
                    "model_config" in vars(anc) or "Config" in vars(anc)
                    for anc in inspect.getmro(native)
                ):
                    raise NeedsInput(
                        f"{code.location} dropped base `{dropped_symbol}` carries `model_config`",
                        NeededInput.PROOF,
                    )
                continue
            order = verdicts.linearized(dropped_symbol)
            for sym in order:
                if (anc_native := native_root_type(sym)) is not None:
                    if "model_config" in vars(anc_native) or "Config" in vars(anc_native):
                        raise NeedsInput(
                            f"{code.location} dropped base `{dropped_symbol}` inherits `model_config`",
                            NeededInput.PROOF,
                        )
                    continue
                if any(
                    name in ("model_config", "Config")
                    for name, _ in self.own_bindings(sym, composed=False)
                ):
                    raise NeedsInput(
                        f"{code.location} dropped base `{dropped_symbol}` carries `model_config` or `Config`",
                        NeededInput.PROOF,
                    )

    def changed_direct_bases_for_membership(self) -> frozenset[str] | None:
        return frozenset(self.dropped)


@dataclass
class OrderPreservingReads(CreationReads):
    """One creation function's reads when the class's MRO stays identical
    (`walk.before == walk.after`): walking `__mro__` visits the same classes in
    the same order, each judged as the new class, and plain dataclass/record
    constructors only store a class reference without reading its namespace."""

    def _is_specialized_mro_walk(self, attribute: ast.Attribute) -> bool:
        return (
            self.first_found_walk(attribute)
            or self.binding_walk(attribute)
            or self.subclass_filtered_walk(attribute)
            or self.reversed_type_filtered_dict_walk(attribute)
            or self.prefixed_dict_member_walk(attribute)
            or self.mro_original_bases_walk(attribute)
        )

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
            case ast.Call() if node in parent.args and self.only_stores(parent):
                return
        super().require_new_class(node, parent)

    def only_stores(self, call: ast.Call) -> bool:
        """Whether the call constructs a value that only keeps what it is handed: a
        class NRA reads, none of whose order writes its own `__new__`, `__init__` or
        `__post_init__` and which names no metaclass, so `object` or the dataclass
        decorator's generated `__init__` assigns each argument to a field. The class
        is the one the function's module names, or the `cls` of a classmethod."""

        owner = self.code.owner
        if owner is None or not isinstance(call.func, ast.Name):
            return False
        constructed: CompactIndexedClass | None
        if call.func.id == ClassCreationProof.first_parameter(self.code.node) and any(
            isinstance(decorator, ast.Name) and decorator.id == "classmethod"
            for decorator in self.code.node.decorator_list
        ):
            constructed = owner
        else:
            qualified = self.proof.resolved(owner, call.func, self.proof.module_end(owner))
            constructed = (
                None if qualified is None else self.proof.snapshot.class_overlap_verdicts.ancestor(qualified)
            )
        if constructed is None:
            return False
        pending, seen = [constructed], set()
        while pending:
            current = pending.pop()
            if current.symbol in seen:
                continue
            seen.add(current.symbol)
            node = self.proof.class_node(current)
            if node.keywords or any(
                isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                and statement.name in ("__new__", "__init__", "__post_init__")
                for statement in node.body
            ):
                return False
            for reference in current.base_references:
                qualified_name = ".".join(reference.resolved_parts)
                if native_root_type(qualified_name) is not None:
                    continue
                base = self.proof.snapshot.class_overlap_verdicts.ancestor(qualified_name)
                if base is None:
                    return False
                pending.append(base)
        return True

    def walked_by(self, order: ast.Attribute) -> ast.For | ast.comprehension | None:
        """The loop that walks `<new class>.__mro__` one class at a time: straight,
        `reversed`, or as one arm of a conditional that walks other classes otherwise."""

        if self.proof.walk.before != self.proof.walk.after:
            return None
        walked: ast.AST = order
        around = self.parents.get(walked)
        while True:
            match around:
                case ast.Call(func=ast.Name(id="reversed"), args=[only], keywords=[]) if only is walked:
                    pass
                case ast.IfExp(body=body, orelse=orelse) if walked is body or walked is orelse:
                    pass
                case _:
                    break
            walked, around = around, self.parents.get(around)
        if isinstance(around, _ITERATING_LOOP_NODES) and around.iter is walked and isinstance(
            around.target, ast.Name
        ):
            return around
        return None

    def walked(self, iterable: ast.expr) -> Role | None:
        """A class of the new class's order, which may be the new class itself,
        unless a specialized MRO walk already proves the whole loop directly."""

        if self.proof.walk.before != self.proof.walk.after:
            return None
        match iterable:
            case ast.Call(func=ast.Name(id="reversed"), args=[inner], keywords=[]):
                return self.walked(inner)
            case ast.IfExp(body=body, orelse=orelse):
                return self.walked(body) or self.walked(orelse)
            case ast.Attribute(value=ast.Name(id=name), attr="__mro__") if self.roles.get(name) is NEW_CLASS:
                if self._is_specialized_mro_walk(iterable):
                    return None
                return NEW_CLASS
        return None


@dataclass
class BaseDropReads(OrderPreservingReads):
    """One creation function's reads of a base list a drop shortens: truthiness and
    passing it on stay the same; reading any one base could meet the dropped one."""

    proof: BaseDropCreationProof

    @property
    def unproved(self) -> str:
        return f"NRA needs a proof that dropping {self.proof.owner_name} leaves it unchanged"

    def require_bases(self, node: ast.Name, parent: ast.AST | None) -> None:
        if self.bases_membership_unchanged(node):
            return
        match parent:
            case ast.Subscript(
                value=value,
                slice=ast.Constant(value=index),
                ctx=ast.Load(),
            ) if value is node and index.__class__ is int and self._dropped_preserves_base_index(index):
                return
        super().require_bases(node, parent)

    def _dropped_preserves_base_index(self, index: int) -> bool:
        """Whether `bases[index]` resolves to the identical base class before and after the drop."""

        dropped = frozenset(self.proof.dropped)
        before = tuple(".".join(ref.resolved_parts) for ref in self.proof.composer.base_references)
        after = tuple(sym for sym in before if sym not in dropped)
        try:
            return before[index] == after[index]
        except IndexError:
            return False

    def _dropped_base_has_own_binding(self, attr: str) -> bool | None:
        """Whether any dropped base declares `attr` in its own namespace (`None` if unresolved)."""

        verdicts = self.proof.snapshot.class_overlap_verdicts
        for symbol in self.proof.dropped:
            if (native := native_root_type(symbol)) is not None:
                if attr in vars(native):
                    return True
                continue
            if verdicts.ancestor(symbol) is None:
                return None
            if any(name == attr for name, _ in self.proof.own_bindings(symbol, composed=False)):
                return True
        return False

    def _dropped_base_has_mro_binding(self, attr: str) -> bool | None:
        """Whether any dropped base resolves `attr` anywhere along its MRO (`None` if unresolved)."""

        verdicts = self.proof.snapshot.class_overlap_verdicts
        for symbol in self.proof.dropped:
            if (native := native_root_type(symbol)) is not None:
                if hasattr(native, attr):
                    return True
                continue
            try:
                order = verdicts.linearized(symbol)
            except NeedsInput:
                return None
            for anc_sym in order:
                if (anc_native := native_root_type(anc_sym)) is not None:
                    if attr in vars(anc_native):
                        return True
                    continue
                if verdicts.ancestor(anc_sym) is None:
                    return None
                if any(name == attr for name, _ in self.proof.own_bindings(anc_sym, composed=False)):
                    return True
        return False

    def _is_absent_dropped_base_read(self, node: ast.Name, parent: ast.AST | None) -> bool:
        """Whether reading `node` (one element of `bases`) is provably skipped/falsy for every dropped base."""

        match parent:
            case ast.Attribute(value=value, attr="__dict__", ctx=ast.Load()) if value is node:
                get_attr = self.parents.get(parent)
                get_call = self.parents.get(get_attr) if isinstance(get_attr, ast.Attribute) and get_attr.attr == "get" else None
                if not (
                    isinstance(get_call, ast.Call)
                    and get_call.func is get_attr
                    and 1 <= len(get_call.args) <= 2
                    and not get_call.keywords
                ):
                    return False
                key_name = self._resolved_constant_str(get_call.args[0])
                if key_name is None or self._dropped_base_has_own_binding(key_name) is not False:
                    return False
                if len(get_call.args) == 2:
                    if not isinstance(get_call.args[1], ast.Constant):
                        return False
                    default_value = get_call.args[1].value
                else:
                    default_value = None
                expr: ast.AST = get_call
                expr_parent = self.parents.get(expr)
                match expr_parent:
                    case ast.Compare(
                        left=lhs,
                        ops=[ast.Is() | ast.Eq()],
                        comparators=[ast.Constant(value=expected)],
                    ) if lhs is get_call and expected != default_value:
                        expr = expr_parent
                    case _ if bool(default_value):
                        return False
                comp = self.parents.get(expr)
                if not (
                    isinstance(comp, ast.GeneratorExp)
                    and comp.elt is expr
                    and len(comp.generators) == 1
                    and isinstance(comp.generators[0].target, ast.Name)
                    and comp.generators[0].target.id == node.id
                    and isinstance(comp.generators[0].iter, ast.Name)
                    and self.roles.get(comp.generators[0].iter.id) is BASES
                ):
                    return False
                any_call = self.parents.get(comp)
                return (
                    isinstance(any_call, ast.Call)
                    and isinstance(any_call.func, ast.Name)
                    and self.is_builtin(any_call.func, "builtins.any")
                    and any_call.args == [comp]
                    and not any_call.keywords
                )
            case ast.Call(
                func=ast.Name() as fn,
                args=[value, key_expr, ast.Constant(value=None)],
                keywords=[],
            ) if value is node and self.is_builtin(fn, "builtins.getattr"):
                attr_name = self._resolved_constant_str(key_expr)
                if attr_name is None or self._dropped_base_has_mro_binding(attr_name) is not False:
                    return False
                cursor: ast.AST | None = parent
                while cursor is not None and not self._is_sequence_comprehension(cursor):
                    cursor = self.parents.get(cursor)
                match cursor:
                    case (
                        ast.GeneratorExp(generators=[gen])
                        | ast.ListComp(generators=[gen])
                        | ast.SetComp(generators=[gen])
                    ) if (
                        isinstance(gen.target, ast.Name)
                        and gen.target.id == node.id
                        and isinstance(gen.iter, ast.Name)
                        and self.roles.get(gen.iter.id) is BASES
                    ):
                        return any(
                            self._guard_excludes_none_getattr(guard, node.id, attr_name)
                            for guard in gen.ifs
                        )
                return False
        return False

    @staticmethod
    def _is_sequence_comprehension(node: ast.AST) -> bool:
        match node:
            case ast.GeneratorExp() | ast.ListComp() | ast.SetComp():
                return True
        return False

    def _guard_excludes_none_getattr(
        self,
        guard: ast.expr,
        base_var: str,
        attr_name: str,
    ) -> bool:
        """Whether `guard` is false whenever `getattr(base_var, attr_name, None)` is `None`."""

        conjuncts = (
            guard.values
            if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And)
            else [guard]
        )
        for conjunct in conjuncts:
            match conjunct:
                case ast.Compare(
                    left=ast.Call(
                        func=ast.Name() as fn,
                        args=[ast.Name(id=tested), key_expr, ast.Constant(value=None)],
                        keywords=[],
                    ),
                    ops=[ast.IsNot()],
                    comparators=[ast.Constant(value=None)],
                ) if (
                    tested == base_var
                    and self.is_builtin(fn, "builtins.getattr")
                    and self._resolved_constant_str(key_expr) == attr_name
                ):
                    return True
                case ast.Call(
                    func=ast.Name() as fn,
                    args=[ast.Name(id=tested), key_expr, ast.Constant(value=None)],
                    keywords=[],
                ) if (
                    tested == base_var
                    and self.is_builtin(fn, "builtins.getattr")
                    and self._resolved_constant_str(key_expr) == attr_name
                ):
                    return True
        return False

    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None:
        """A base's metaclass dispatched on, and the answers flattened: a dropped
        native base reaches the handler for `type`, and an empty answer adds nothing;
        or an own-namespace / MRO-attribute read that no dropped base binds."""

        if self._is_absent_dropped_base_read(node, parent):
            return
        dispatch = parent
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id == "type":
            handler = self.parents.get(parent)
            dispatch = self.parents.get(handler) if handler is not None else None
        flattened = isinstance(dispatch, ast.Call) and (
            isinstance(loop := self.parents.get(dispatch), ast.comprehension) and loop.iter is dispatch
        )
        table = self.dispatch_table(dispatch, node.id) if isinstance(dispatch, ast.Call) else None
        if flattened and table is not None and self.dropped_reach_empty_plain_answer(table):
            return
        self.refuse(parent or node, "reads a base of the class, which may be a dropped one")

    def follow(self, call: ast.Call, node: ast.Name, role: Role) -> None:
        """`dataclasses.dataclass(cls, ...)` on the new class builds its fields from
        each class's own annotations along the order, which the drop keeps, and never
        reads the header's bases; `dir(cls)` is the names of every class in the order;
        a metaclass filter over `bases` consumed only by truthiness and a unique-root
        set reduction stays identical when a retained base inherits each kept dropped
        base without re-rooting; anything else is followed as before."""

        owner = self.code.owner
        if (
            role is NEW_CLASS
            and owner is not None
            and call.args[:1] == [node]
            and self.proof.resolved(owner, call.func, self.proof.module_end(owner)) in ORDER_READERS
        ):
            return
        if role is BASES and call.args == [node] and not call.keywords and self._reduced_metaclass_filter_kept(call):
            return
        super().follow(call, node, role)

    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        """The drop keeps the class's order and its own body, so a read of either is
        the read it was: `__annotations__`; and its namespace, which holds the
        header's bases only as `__orig_bases__`, set when a base is subscripted."""

        match parent:
            case ast.Attribute(attr="__annotations__" | "__annotate__", ctx=ast.Load()):
                return
            case ast.Attribute(attr="__dict__", ctx=ast.Load()) if (
                not self.proof.header_is_subscripted or self.asks_no_header_bases(parent)
            ):
                return
            case ast.Call(func=ast.Name(id="getattr" | "hasattr"), args=[value, ast.Name(id=key), *_]) if (
                value is node and self.namespace_key(key)
            ):
                return
            case ast.Call(func=ast.Name() as func, args=[value], keywords=[]) if (
                value is node
                and self.is_builtin(func, "builtins.vars")
                and (not self.proof.header_is_subscripted or self.asks_no_header_bases(parent))
            ):
                return
        super().require_new_class(node, parent)

    def namespace_key(self, name: str) -> bool:
        """Whether `name` holds only names some class of the order binds in its own
        namespace: the one variable of a loop over `vars(c)` or `c.__dict__`, their
        keys or the names of their items, for a class `c` of the order. A namespace
        holds the header's bases as `__orig_bases__` alone, and without a subscripted
        base that attribute is an ancestor's, which the drop leaves as it is."""

        stores = [
            node for node in ast.walk(self.code.node)
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)
        ]
        if len(stores) != 1:
            return False
        target: ast.AST = stores[0]
        loop = self.parents.get(target)
        if isinstance(loop, ast.Tuple) and loop.elts and loop.elts[0] is target and len(loop.elts) == 2:
            target, loop, items = loop, self.parents.get(loop), True
        else:
            items = False
        if not isinstance(loop, _ITERATING_LOOP_NODES) or loop.target is not target:
            return False
        walked = loop.iter
        match walked:
            case ast.Call(func=ast.Attribute(value=namespace, attr="items"), args=[], keywords=[]) if items:
                pass
            case ast.Call(func=ast.Attribute(value=namespace, attr="keys"), args=[], keywords=[]) if not items:
                pass
            case namespace if not items:
                pass
            case _:
                return False
        match namespace:
            case ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=owner)], keywords=[]):
                pass
            case ast.Attribute(value=ast.Name(id=owner), attr="__dict__"):
                pass
            case _:
                return False
        if self.roles.get(owner) is not NEW_CLASS:
            return False
        return not self.proof.header_is_subscripted or self.skips_header_bases(loop, "items" if items else "keys")

    def local_container(self, name: str) -> ast.expr | None:
        """The value the creation function binds its own local `name` to, when it
        binds it once and not as a parameter: `found = []`, `seen: set[type] = set()`.
        What such a container keeps is read again as a class, and the one read of a
        class the drop changes is of its bases, which `BasesReaders` judges wherever
        it stands."""

        return self.single_local_value(name)

    def require_namespace(self, node: ast.AST, parent: ast.AST | None) -> None:
        """The namespace the class body filled is the same body's: creation adds the
        header's bases to it, as `__orig_bases__`, only when a base is subscripted."""

        if not self.proof.header_is_subscripted or self.asks_no_header_bases(node):
            return
        super().require_namespace(node, parent)

    def iterated(self, loop: ast.For | ast.comprehension, role: Role) -> Role | None:
        if role is NAMESPACE and (
            not self.proof.header_is_subscripted or self.skips_header_bases(loop, "keys")
        ):
            return None
        return super().iterated(loop, role)

    def asks_no_header_bases(self, namespace: ast.AST) -> bool:
        """Whether this read of a class namespace is the same whatever its
        `__orig_bases__` holds. The header subscripts a base before the drop and
        after it, so the key is there either way and asking whether a key is among
        the names answers the same; a read of a value asks for another key or only
        whether the value is an instance of a class no tuple is; a walk of the
        entries passes that one by (`skips_header_bases`)."""

        parent = self.parents.get(namespace)
        match parent:
            case ast.Subscript(value=value, slice=key) if value is namespace:
                return self.other_key(key) or self.only_tested(parent)
            case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[value]) if value is namespace:
                return True
            case ast.Attribute(attr="get"):
                call = self.parents.get(parent)
                return isinstance(call, ast.Call) and call.func is parent and bool(call.args) and self.other_key(
                    call.args[0]
                )
            case ast.Attribute(attr="items" | "values" | "keys" as view):
                call = self.parents.get(parent)
                loop = self.parents.get(call) if call is not None else None
                return (
                    isinstance(call, ast.Call)
                    and call.func is parent
                    and not call.args
                    and not call.keywords
                    and isinstance(loop, _ITERATING_LOOP_NODES)
                    and loop.iter is call
                    and (self.skips_header_bases(loop, view) or self.finds_no_header_bases(loop))
                )
            case ast.For() | ast.comprehension() if parent.iter is namespace:
                return self.skips_header_bases(parent, "keys")
        return False

    def finds_no_header_bases(self, inner: ast.For | ast.comprehension) -> bool:
        """Whether the walk is the first-found walk of the order (`first_found_walk`),
        whose winners are read only through `getattr(winner, "<name>", default)`, and
        no tuple has any of those names: the winner for `__orig_bases__` answers each
        read with its default, whatever the tuple holds."""

        outer = self.parents.get(inner)
        if not isinstance(inner, ast.For) or not isinstance(outer, ast.For) or outer.body != [inner]:
            return False
        walked = outer.iter
        if not (isinstance(walked, ast.Attribute) and walked.attr == "__mro__") or not self.first_found_walk(walked):
            return False
        match inner.body:
            case [ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=found), attr="setdefault")))]:
                return all(not hasattr((), attribute) for attribute in self.found_reads(found, outer))
        return False

    def only_tested(self, read: ast.AST) -> bool:
        """Whether the value read is used for one thing: `isinstance(<read>, C)` for a
        class NRA reads that names no metaclass, which is false of every tuple."""

        match self.parents.get(read):
            case ast.Call(func=ast.Name(id="isinstance"), args=[tested, kind], keywords=[]) if tested is read:
                return self.plain_class(kind)
        return False

    def other_key(self, key: ast.AST | None) -> bool:
        """The key is never `__orig_bases__`: a constant, a parameter handed one, the
        variable of a loop over a display of constants, or a local bound once to a
        text with a constant start or end `__orig_bases__` has not."""

        text = self._resolved_constant_str(key) if isinstance(key, ast.expr) else None
        if text is not None:
            return text != HEADER_BASES
        if not isinstance(key, ast.Name):
            return False
        bound = self.single_local_value(key.id)
        if bound is not None and self.joined_str_avoids(bound, (HEADER_BASES,)):
            return True
        stores = [
            node for node in ast.walk(self.code.node)
            if isinstance(node, ast.Name) and node.id == key.id and isinstance(node.ctx, ast.Store)
        ]
        if len(stores) != 1:
            return False
        match self.parents.get(stores[0]):
            case ast.For(target=target, iter=ast.Tuple(elts=texts) | ast.List(elts=texts) | ast.Set(elts=texts)) | (
                ast.comprehension(target=target, iter=ast.Tuple(elts=texts) | ast.List(elts=texts) | ast.Set(elts=texts))
            ) if target is stores[0]:
                return all(
                    isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value != HEADER_BASES
                    for item in texts
                )
        return False

    def skips_header_bases(self, loop: ast.For | ast.comprehension, view: str) -> bool:
        """Whether a walk of a namespace's entries does nothing with the entry
        `__orig_bases__`, whose value is a tuple before the drop and after it.

        Everything the walk does with an entry stands behind one test, the
        comprehension's first condition or the `if` that is the loop's whole body, and
        the test's first term is false for that entry: `isinstance(value, C)` for a
        class NRA reads that names no metaclass, `getattr(value, "<name>", <false>)`
        for a name a tuple has not, `callable(value)`, or `name.startswith("<text>")`
        for a text `__orig_bases__` does not start with."""

        match view, loop.target:
            case "items", ast.Tuple(elts=[ast.Name(id=key), ast.Name(id=value)]):
                pass
            case "values", ast.Name(id=value):
                key = None
            case "keys", ast.Name(id=key):
                value = None
            case _:
                return False
        if isinstance(loop, ast.comprehension):
            guard = loop.ifs[0] if loop.ifs else None
        else:
            match loop.body:
                case [ast.If(test=guard, orelse=[])] if not loop.orelse:
                    pass
                case _:
                    return False
            inside = frozenset(ast.walk(loop))
            if any(
                isinstance(node, ast.Name) and node.id in (key, value) and node not in inside
                for node in ast.walk(self.code.node)
            ):
                return False
        if guard is None:
            return False
        first = guard.values[0] if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else guard
        owner = self.code.owner
        match first:
            case ast.Call(func=ast.Name(id="isinstance"), args=[ast.Name(id=tested), kind], keywords=[]) if (
                tested == value
            ):
                return self.plain_class(kind)
            case ast.Call(
                func=ast.Name(id="getattr"),
                args=[ast.Name(id=tested), ast.Constant(value=str() as attribute), ast.Constant(value=absent)],
                keywords=[],
            ) if tested == value:
                return not absent and not hasattr((), attribute)
            case ast.Call(func=ast.Name(id="callable"), args=[ast.Name(id=tested)], keywords=[]) if tested == value:
                return True
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=tested), attr="startswith"), args=[prefix], keywords=[]
            ) if tested == key and owner is not None:
                text = self._resolved_constant_str(prefix)
                return text is not None and not HEADER_BASES.startswith(text)
        return False

    def metaclass_ancestors_of(self, symbol: str) -> frozenset[str] | None:
        """Qualified non-`type`/`object` metaclass ancestors of `symbol` (native or scanned)."""

        if (native := native_root_type(symbol)) is not None:
            return frozenset(
                f"{ancestor.__module__}.{ancestor.__qualname__}"
                for ancestor in inspect.getmro(type(native))
                if ancestor not in (type, object)
            )
        verdicts = self.proof.snapshot.class_overlap_verdicts
        try:
            order = verdicts.linearized(symbol)
        except NeedsInput:
            return None
        ancestors: set[str] = set()
        for current_symbol in order:
            if (native := native_root_type(current_symbol)) is not None:
                ancestors.update(
                    f"{ancestor.__module__}.{ancestor.__qualname__}"
                    for ancestor in inspect.getmro(type(native))
                    if ancestor not in (type, object)
                )
                continue
            indexed = verdicts.ancestor(current_symbol)
            if indexed is None:
                return None
            node = self.proof.class_node(indexed)
            for keyword in node.keywords:
                if keyword.arg != "metaclass":
                    continue
                meta_symbol = self.proof.qualified(indexed, keyword.value, node.lineno)
                if (native_meta := native_root_type(meta_symbol)) is not None:
                    ancestors.update(
                        f"{ancestor.__module__}.{ancestor.__qualname__}"
                        for ancestor in inspect.getmro(native_meta)
                        if ancestor not in (type, object)
                    )
                    continue
                try:
                    chain, _ = self.proof._walk_metaclasses((meta_symbol,))
                except NeedsInput:
                    return None
                ancestors.add(meta_symbol)
                for meta_cls in chain:
                    ancestors.add(meta_cls.symbol)
                    for base_ref in meta_cls.base_references:
                        base_sym = ".".join(base_ref.resolved_parts)
                        if (native_base := native_root_type(base_sym)) is not None:
                            ancestors.update(
                                f"{ancestor.__module__}.{ancestor.__qualname__}"
                                for ancestor in inspect.getmro(native_base)
                                if ancestor not in (type, object)
                            )
        return frozenset(ancestors)

    def metaclass_mro_of(self, symbol: str) -> tuple[str, ...] | None:
        """Ordered metaclass MRO of `symbol` from its most-derived metaclass to `builtins.type`."""

        if (native := native_root_type(symbol)) is not None:
            return tuple(
                f"{ancestor.__module__}.{ancestor.__qualname__}"
                for ancestor in inspect.getmro(type(native))
                if ancestor is not object
            )
        verdicts = self.proof.snapshot.class_overlap_verdicts
        try:
            order = verdicts.linearized(symbol)
        except NeedsInput:
            return None
        meta_mros: list[tuple[str, ...]] = []
        for current_symbol in order:
            if (native := native_root_type(current_symbol)) is not None:
                mro = tuple(
                    f"{ancestor.__module__}.{ancestor.__qualname__}"
                    for ancestor in inspect.getmro(type(native))
                    if ancestor is not object
                )
                if mro != ("builtins.type",):
                    meta_mros.append(mro)
                continue
            indexed = verdicts.ancestor(current_symbol)
            if indexed is None:
                return None
            for ref in indexed.registry_facts.metaclass_references:
                meta_symbol = self.proof.canonical(".".join(ref.resolved_parts))
                if (native_meta := native_root_type(meta_symbol)) is not None:
                    meta_mros.append(
                        tuple(
                            f"{ancestor.__module__}.{ancestor.__qualname__}"
                            for ancestor in inspect.getmro(native_meta)
                            if ancestor is not object
                        )
                    )
                    continue
                try:
                    mro = verdicts.linearized(meta_symbol)
                except NeedsInput:
                    try:
                        chain, _ = self.proof._walk_metaclasses((meta_symbol,))
                    except NeedsInput:
                        return None
                    ordered: list[str] = [meta_symbol]
                    for meta_cls in chain:
                        if meta_cls.symbol not in ordered:
                            ordered.append(meta_cls.symbol)
                        for base_ref in meta_cls.base_references:
                            base_sym = ".".join(base_ref.resolved_parts)
                            if (native_base := native_root_type(base_sym)) is not None:
                                for anc in inspect.getmro(native_base):
                                    if anc is not object:
                                        name = f"{anc.__module__}.{anc.__qualname__}"
                                        if name not in ordered:
                                            ordered.append(name)
                            elif base_sym not in ordered:
                                ordered.append(base_sym)
                    if "builtins.type" not in ordered:
                        ordered.append("builtins.type")
                    mro = tuple(ordered)
                else:
                    if "builtins.type" not in mro:
                        mro = (*mro, "builtins.type")
                meta_mros.append(mro)
        if not meta_mros:
            return ("builtins.type",)
        most_derived = max(meta_mros, key=len)
        most_derived_set = frozenset(most_derived)
        if not all(mro[0] in most_derived_set for mro in meta_mros):
            return None
        return most_derived

    def dropped_reach_empty_plain_answer(self, table: ast.ClassDef) -> bool:
        empty_values: tuple[object, ...] = ((), [], None, frozenset(), set())
        plain = self.plain_answer(table)
        if plain is None or ast.literal_eval(plain) not in empty_values:
            return False
        handler_by_symbol: dict[str, ast.FunctionDef] = {}
        for names, handler in self.handlers(table):
            for name in names:
                handler_by_symbol[self.handled_symbol(name, handler)] = handler
        for symbol in self.proof.dropped:
            meta_mro = self.metaclass_mro_of(symbol)
            if meta_mro is None:
                return False
            winning_handler: ast.FunctionDef | None = None
            for meta_sym in meta_mro:
                if meta_sym in handler_by_symbol:
                    winning_handler = handler_by_symbol[meta_sym]
                    break
            if winning_handler is None:
                return False
            answer = self.answer(winning_handler)
            if answer is not None and ast.literal_eval(answer) in empty_values:
                continue
            if self._handler_returns_empty_for_unregistered_family_member(
                winning_handler, symbol, empty_values
            ):
                continue
            return False
        return True

    def _handler_returns_empty_for_unregistered_family_member(
        self,
        handler: ast.FunctionDef,
        symbol: str,
        empty_values: tuple[object, ...],
    ) -> bool:
        """Whether `handler` is `return (...) if base in dict.values(base.__registry_config__.registry_dict) else ()`
        and `symbol` explicitly opts out of registration with `declared_name=None`."""

        body = [
            stmt
            for stmt in handler.body
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
        ]
        if len(body) != 1:
            return False
        params = [arg.arg for arg in (*handler.args.posonlyargs, *handler.args.args)]
        if not params:
            return False
        base_param = params[-1]
        match body[0]:
            case ast.Return(
                value=ast.IfExp(
                    test=ast.Compare(
                        left=ast.Name(id=tested),
                        ops=[ast.In()],
                        comparators=[
                            ast.Call(
                                func=ast.Attribute(value=ast.Name(id="dict"), attr="values"),
                                args=[
                                    ast.Attribute(
                                        value=ast.Attribute(
                                            value=ast.Name(id=cfg_owner),
                                            attr="__registry_config__",
                                        ),
                                        attr="registry_dict",
                                    )
                                ],
                                keywords=[],
                            )
                        ],
                    ),
                    orelse=orelse_expr,
                )
            ) if tested == base_param and cfg_owner == base_param:
                pass
            case _:
                return False
        try:
            if ast.literal_eval(orelse_expr) not in empty_values:
                return False
        except (ValueError, TypeError, SyntaxError):
            return False
        indexed = self.proof.snapshot.class_overlap_verdicts.ancestor(symbol)
        if indexed is None:
            return False
        for kw in self.proof.class_node(indexed).keywords:
            match kw:
                case ast.keyword(arg="declared_name", value=ast.Constant(value=None)):
                    return True
        return False

    def handled_symbol(self, name: str, handler: ast.FunctionDef) -> str:
        """The qualified name a handler's `@handles` argument spells in its module."""

        return self._handled_symbol_in(self.code.owner, name, handler)

    def _handled_symbol_in(
        self, owner: CompactIndexedClass | None, name: str, handler: ast.FunctionDef
    ) -> str:
        if owner is None:
            return name
        module = self.proof.module(owner)
        witness = self.proof.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            module, ast.parse(name, mode="eval").body, line=handler.lineno
        )
        return name if witness is None else witness.qualified_name

    def _metaclass_filter_kept_metas(self, callee: CreationCode) -> frozenset[str] | None:
        """If `callee` is a pure metaclass filter flattening `cls.handler_for(type(b))(b)`
        over its bases parameter (returning `()` for `type` and `(b,)` or `()` for every
        other `@handles` handler), return the qualified metaclass symbols it keeps."""

        if callee.owner is None:
            return None
        body = [
            item
            for item in callee.node.body
            if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))
        ]
        if len(body) != 1:
            return None
        params = [arg.arg for arg in (*callee.node.args.posonlyargs, *callee.node.args.args)]
        if len(params) < 2:
            return None
        bases_param = params[1]
        match body[0]:
            case ast.Return(
                value=ast.Call(
                    func=ast.Name(id="tuple" | "list" | "set" | "frozenset"),
                    args=[
                        ast.GeneratorExp(
                            elt=ast.Name(id=elem),
                            generators=[
                                ast.comprehension(
                                    target=ast.Name(id=base_var),
                                    iter=ast.Name(id=iter_name),
                                    ifs=[],
                                    is_async=0,
                                ),
                                ast.comprehension(
                                    target=ast.Name(id=inner_var),
                                    iter=ast.Call(
                                        func=ast.Call(
                                            func=ast.Attribute(
                                                value=ast.Name(id="cls" | "self"),
                                                attr="handler_for",
                                            ),
                                            args=[
                                                ast.Call(
                                                    func=ast.Name(id="type"),
                                                    args=[ast.Name(id=typed_var)],
                                                    keywords=[],
                                                )
                                            ],
                                            keywords=[],
                                        ),
                                        args=[ast.Name(id=passed_var)],
                                        keywords=[],
                                    ),
                                    ifs=[],
                                    is_async=0,
                                ),
                            ],
                        )
                    ],
                    keywords=[],
                )
            ) if (
                iter_name == bases_param
                and typed_var == passed_var == base_var
                and elem == inner_var
            ):
                pass
            case _:
                return None
        table = self.proof.class_node(callee.owner)
        plain = self.plain_answer(table)
        if plain is None or ast.literal_eval(plain) not in ((), [], None, frozenset(), set()):
            return None
        kept: set[str] = set()
        for names, handler in self.handlers(table):
            if names == ("type",):
                continue
            literal = self.answer(handler)
            if literal is not None and ast.literal_eval(literal) in ((), [], None, frozenset(), set()):
                continue
            handler_body = [
                item
                for item in handler.body
                if not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant))
            ]
            handler_params = [arg.arg for arg in (*handler.args.posonlyargs, *handler.args.args)]
            if len(handler_params) != 1 or len(handler_body) != 1:
                return None
            match handler_body[0]:
                case ast.Return(value=ast.Tuple(elts=[ast.Name(id=ret)]) | ast.List(elts=[ast.Name(id=ret)])) if (
                    ret == handler_params[0]
                ):
                    for name in names:
                        kept.add(self._handled_symbol_in(callee.owner, name, handler))
                case _:
                    return None
        return frozenset(kept) if kept else None

    def _reduced_metaclass_filter_kept(self, call: ast.Call) -> bool:
        """Whether `result = Filter.of(bases)` in this creation function is only consumed by
        truthiness and unique-root set reductions whose values stay identical when dropping
        each restated base."""

        owner = self.code.owner
        if owner is None:
            return False
        parent = self.parents.get(call)
        match parent:
            case ast.Assign(targets=[ast.Name(id=result_name)], value=assigned) if assigned is call:
                pass
            case ast.AnnAssign(target=ast.Name(id=result_name), value=assigned) if assigned is call:
                pass
            case _:
                return False
        stores = [
            node
            for node in ast.walk(self.code.node)
            if isinstance(node, ast.Name) and node.id == result_name and isinstance(node.ctx, ast.Store)
        ]
        if len(stores) != 1:
            return False
        target = self.callee(call.func)
        if not isinstance(target, CreationCode):
            return False
        kept_metas = self._metaclass_filter_kept_metas(target)
        if kept_metas is None:
            return False

        reductions: list[tuple[str, str, str | None]] = []
        for node in ast.walk(self.code.node):
            if not (isinstance(node, ast.Name) and node.id == result_name and isinstance(node.ctx, ast.Load)):
                continue
            use = self.parents.get(node)
            match use:
                case ast.Call(func=ast.Name() as fn, args=[arg], keywords=[]) if (
                    arg is node and self.is_builtin(fn, "builtins.bool")
                ):
                    continue
                case ast.UnaryOp(op=ast.Not()) | ast.If() | ast.IfExp() | ast.BoolOp():
                    continue
                case ast.comprehension(target=ast.Name(id=elem_var), iter=iter_node, ifs=ifs, is_async=0) if (
                    iter_node is node
                ):
                    comp = self.parents.get(use)
                    if not isinstance(comp, ast.SetComp) or len(comp.generators) != 1:
                        return False
                    match comp.elt:
                        case ast.Attribute(value=ast.Name(id=attr_base), attr=attr_name, ctx=ast.Load()) if (
                            attr_base == elem_var
                        ):
                            pass
                        case _:
                            return False
                    sentinel_symbol: str | None = None
                    if ifs:
                        if len(ifs) != 1:
                            return False
                        match ifs[0]:
                            case ast.Compare(
                                left=ast.Name(id=tested),
                                ops=[ast.IsNot()],
                                comparators=[sentinel_expr],
                            ) if tested == elem_var:
                                sentinel_symbol = self.proof.resolved(
                                    owner, sentinel_expr, self.proof.module_end(owner)
                                )
                                if sentinel_symbol is None:
                                    return False
                            case _:
                                return False
                    comp_parent = self.parents.get(comp)
                    match comp_parent:
                        case ast.Assign(targets=[ast.Name(id=roots_name)], value=v) if v is comp:
                            pass
                        case ast.AnnAssign(target=ast.Name(id=roots_name), value=v) if v is comp:
                            pass
                        case _:
                            return False
                    reductions.append((roots_name, attr_name, sentinel_symbol))
                case _:
                    return False

        verdicts = self.proof.snapshot.class_overlap_verdicts
        dropped_set = frozenset(self.proof.dropped)
        retained_direct = tuple(
            ".".join(ref.resolved_parts)
            for ref in self.proof.composer.base_references
            if ".".join(ref.resolved_parts) not in dropped_set
        )
        for dropped_symbol in self.proof.dropped:
            d_metas = self.metaclass_ancestors_of(dropped_symbol)
            if d_metas is None:
                return False
            if d_metas.isdisjoint(kept_metas):
                continue
            covered = False
            for retained in retained_direct:
                try:
                    retained_order = verdicts.linearized(retained)
                except NeedsInput:
                    continue
                if dropped_symbol not in retained_order:
                    continue
                r_metas = self.metaclass_ancestors_of(retained)
                if r_metas is None or r_metas.isdisjoint(kept_metas):
                    continue
                if all(
                    (sentinel is not None and dropped_symbol == sentinel)
                    or (
                        dropped_symbol != sentinel
                        and retained != sentinel
                        and self._unique_root_attr_inherited(
                            roots_name, attr_name, result_name, retained, dropped_symbol
                        )
                    )
                    for roots_name, attr_name, sentinel in reductions
                ):
                    covered = True
                    break
            if not covered:
                return False
        return True

    def _unique_root_attr_inherited(
        self,
        roots_name: str,
        attr_name: str,
        result_name: str,
        retained: str,
        dropped: str,
    ) -> bool:
        """Prove from this metaclass creation function that `retained.<attr_name>` equals
        `dropped.<attr_name>` because the function enforces a single root in `roots_name`,
        only sets `cls.<attr_name> = cls` under an inspectable `is_root` condition, and
        otherwise propagates the unique root from `roots_name`, while no class between
        `retained` and `dropped` triggers `is_root` or binds `attr_name` directly."""

        has_uniqueness_guard = False
        for stmt in ast.walk(self.code.node):
            match stmt:
                case ast.If(
                    test=ast.Compare(
                        left=ast.Call(func=ast.Name(id="len"), args=[ast.Name(id=checked)], keywords=[]),
                        ops=[ast.Gt()],
                        comparators=[ast.Constant(value=1)],
                    ),
                    body=[ast.Raise()],
                ) if checked == roots_name:
                    has_uniqueness_guard = True
                    break
        if not has_uniqueness_guard:
            return False

        new_class_names = frozenset(name for name, role in self.roles.items() if role is NEW_CLASS)
        namespace_names = frozenset(name for name, role in self.roles.items() if role is NAMESPACE)
        if not new_class_names:
            return False
        attr_assigns = [
            stmt
            for stmt in ast.walk(self.code.node)
            if isinstance(stmt, ast.Assign)
            and any(
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id in new_class_names
                and t.attr == attr_name
                for t in stmt.targets
            )
        ]
        if len(attr_assigns) != 2:
            return False

        root_expr: ast.expr | None = None
        for stmt in ast.walk(self.code.node):
            match stmt:
                case ast.If(
                    test=test_expr,
                    body=[
                        ast.Assign(
                            targets=[ast.Attribute(value=ast.Name(id=lhs1), attr=a1)],
                            value=ast.Name(id=rhs1),
                        )
                    ],
                    orelse=[
                        ast.For(
                            target=ast.Name(id=loop_var),
                            iter=ast.Name(id=iter_name),
                            body=[
                                ast.Assign(
                                    targets=[ast.Attribute(value=ast.Name(id=lhs2), attr=a2)],
                                    value=ast.Name(id=rhs2),
                                )
                            ],
                            orelse=[],
                        )
                    ],
                ) if (
                    lhs1 in new_class_names
                    and rhs1 == lhs1
                    and lhs2 in new_class_names
                    and a1 == a2 == attr_name
                    and iter_name == roots_name
                    and rhs2 == loop_var
                ):
                    root_expr = test_expr
                    break
        if root_expr is None:
            return False
        if isinstance(root_expr, ast.Name):
            resolved = self.single_local_value(root_expr.id)
            if resolved is None:
                return False
            root_expr = resolved

        kwonly_params = frozenset(arg.arg for arg in self.code.node.args.kwonlyargs)
        root_keywords: set[str] = set()
        root_namespace_keys: set[str] = set()
        terms = (
            list(root_expr.values)
            if isinstance(root_expr, ast.BoolOp) and isinstance(root_expr.op, ast.Or)
            else [root_expr]
        )
        for term in terms:
            match term:
                case ast.Compare(
                    left=ast.Name(id=kw), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]
                ) if kw in kwonly_params:
                    root_keywords.add(kw)
                case ast.Name(id=kw) if kw in kwonly_params:
                    root_keywords.add(kw)
                case ast.Compare(
                    left=ast.Constant(value=str() as key),
                    ops=[ast.In()],
                    comparators=[ast.Name(id=ns)],
                ) if ns in namespace_names:
                    root_namespace_keys.add(key)
                case ast.BoolOp(
                    op=ast.And(),
                    values=[
                        ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=empty_roots)),
                        ast.Call(func=ast.Name(id="bool"), args=[ast.Name(id=nonempty)], keywords=[]),
                    ],
                ) if empty_roots == roots_name and nonempty == result_name:
                    continue
                case ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=empty_roots)) if empty_roots == roots_name:
                    continue
                case _:
                    return False

        forbidden_body_names = root_namespace_keys | {attr_name}
        verdicts = self.proof.snapshot.class_overlap_verdicts
        try:
            retained_order = verdicts.linearized(retained)
        except NeedsInput:
            return False
        for current in retained_order:
            if current == dropped:
                continue
            try:
                current_order = verdicts.linearized(current)
            except NeedsInput:
                return False
            if dropped not in current_order:
                continue
            indexed = verdicts.ancestor(current)
            if indexed is None:
                return False
            node = self.proof.class_node(indexed)
            if any(keyword.arg in root_keywords for keyword in node.keywords):
                return False
            for stmt in node.body:
                match stmt:
                    case ast.Assign(targets=targets):
                        for target in targets:
                            if any(
                                isinstance(bound, ast.Name) and bound.id in forbidden_body_names
                                for bound in ast.walk(target)
                            ):
                                return False
                    case ast.AnnAssign(target=ast.Name(id=bound)) if bound in forbidden_body_names:
                        return False
                    case ast.FunctionDef(name=bound) | ast.AsyncFunctionDef(name=bound) | ast.ClassDef(
                        name=bound
                    ) if bound in forbidden_body_names:
                        return False
        return True


@dataclass
class ConstructionReads(CreationReads):
    """One creation function's stores of what a call to the class binds.

    Reading bases, the namespace or the new class changes no parameter; only a
    store of a name in `CONSTRUCTION_NAMES`, or a function NRA cannot read, can.
    """

    unproved = ConstantProperty[str]('NRA needs a proof that its creation keeps the parameters a call binds')

    def require_bases(self, node: ast.Name, parent: ast.AST | None) -> None:
        return

    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None:
        return

    def iterated(self, loop: ast.For | ast.comprehension, role: Role) -> Role | None:
        """Iterating reads, and reading stores no parameter."""

        return None

    def require_new_class(self, node: ast.Name, parent: ast.AST | None) -> None:
        match parent:
            case ast.Attribute(attr=attr, ctx=ast.Store()) if attr in self.proof.moved:
                self.refuse(parent, "sets what a call binds")
            case ast.Attribute(attr=attr, ctx=ast.Load()) if attr in INTROSPECTION:
                return
            case ast.Call(func=ast.Name(id="setattr"), args=[value, ast.Constant(value=key), *_]) if (
                value is node and key in self.proof.moved
            ):
                self.refuse(parent, "sets what a call binds")
        super().require_new_class(node, parent)


@dataclass(frozen=True)
class NewClassCall(DefinedMemberAnswers[CreationCode]):
    """A method creation calls on the new class, resolved along its declared MRO.

    The move leaves that resolution unchanged: the new owner binds only names it
    takes from the composer's own body, which came first in the MRO already.
    """

    reads: CreationReads
    call: ast.Call

    def assigned(
        self, owner: CompactIndexedClass, declaration: CompactClassMemberDeclaration
    ) -> CreationCode:
        self.reads.refuse(self.call, f"calls a value `{owner.qualname}` assigns, not a method it defines")

    def defined(
        self, owner: CompactIndexedClass, declaration: CompactCallableMemberDeclaration
    ) -> CreationCode:
        code = self.reads.proof.method(owner, declaration.name)
        if code is None:
            self.reads.refuse(self.call, f"calls `{declaration.name}`, which `{owner.qualname}` binds without a def")
        return code

    def missing(self) -> CreationCode:
        self.reads.refuse(self.call, "calls a method no class in its MRO declares")

    def ambiguous(self) -> CreationCode:
        self.reads.refuse(self.call, "calls a method its first declaring class binds twice")

    def open(self) -> CreationCode:
        authority = self.reads.proof.class_index.declared_mro_authority
        mro = authority.resolve(self.reads.proof.composer.symbol).mro_type
        outside = (
            [entry.__name__ for entry in mro.__mro__ if authority.bases.is_opaque(entry)]
            if mro is not None
            else []
        )
        self.reads.refuse(
            self.call,
            f"calls a method no scanned class declares; the MRO reaches {outside or 'an unresolved base'} "
            "outside the scan",
        )



