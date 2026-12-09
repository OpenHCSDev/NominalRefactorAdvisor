"""Delete a member that restates the definition its class would inherit anyway.

`class BackToModel(WatchEnd)` declaring `settled` exactly as `WatchEnd` does
keeps a second copy of one answer: without it, lookup reaches `WatchEnd.settled`,
the same declaration bound to the same names. A copy is the same only when
the class-body normal form says so (kind, syntax with the docstring dropped,
and what each free name is bound to) and nothing in it reads the class it sits
in (`ClassBodyNormalForm.reads_its_class`: the class cell, a mangled private
name, a name the class body binds). What can still see the deletion is code
that reads the class namespace: creation code is read by `ClassCreationProof`,
and every other `vars(X)` or `X.__dict__` read must either be of a named class
whose order does not hold the class, or ask for one constant key it is not.
"""

from __future__ import annotations

import ast
import copy
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial
from typing import ClassVar

from nominal_refactor_advisor.foreign_family import NestedScope
from nominal_refactor_advisor.ast_field_decoders import (
    TYPE_PARAMETERS,
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import SCOPE_DECLARATION_NODES
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleSet,
    ParsedModuleSetFact,
)
from nominal_refactor_advisor.class_index import PER_CLASS_NAMES, CompactIndexedClass
from nominal_refactor_advisor.class_mro import native_root_type
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.codemod_statement_source import StatementDeletionSource
from nominal_refactor_advisor.enum_semantics import PythonEnumBaseKind
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ReceiverSpan
from nominal_refactor_advisor.refactor_concepts import RestatedOverrideConcept
from nominal_refactor_advisor.refactors.class_creation import (
    INTROSPECTION,
    AnnotationNames,
    ClassCreationProof,
    CreationCode,
    CreationReads,
    MroWalk,
    OrderPreservingReads,
    Role,
    constant_loop_key_avoids,
    namespace_feeds_get_type_hints_localns,
    resolve_class_constant_str,
    resolve_constant_str_expr,
    resolve_module_constant_str,
    single_assigned_class_constant_str,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    RestatedDeclarations,
    obsolete_import_edits,
    require_static_c3,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.class_attribute_reads import ClassAttributeReaders


def inherited_restatements(verdicts: ClassOverlapVerdicts, symbol: str) -> tuple[tuple[str, str], ...]:
    """Each member `symbol` declares exactly as the next class in its C3 order
    declaring that name does, with that class: what lookup reaches once the
    member goes. A member is not one when either copy reads its class, when the
    next binder is native or outside the scan, or when its order is unknown; an
    annotated declaration is not one either, since `__annotations__`, like
    `__slots__`, is read from each class's own body."""

    decls_by_symbol = verdicts.bodies.declarations_by_symbol
    mine_by_name = decls_by_symbol.get(symbol)
    if not mine_by_name:
        return ()
    indexed = verdicts.class_index.class_for(symbol)
    if indexed is None or not indexed.base_references:
        return ()
    eligible = [
        (name, mine)
        for name, mine in mine_by_name.items()
        if name not in PER_CLASS_NAMES and not mine.declaration.reads_its_class and not mine.kind.is_field
    ]
    if not eligible:
        return ()
    try:
        order = verdicts.linearized(symbol)
    except NeedsInput:
        return ()
    ancestors = order[1:]
    if not ancestors:
        return ()
    found: list[tuple[str, str]] = []
    for name, mine in eligible:
        inherited = next_binder(verdicts, ancestors, name)
        if inherited is None:
            continue
        theirs = decls_by_symbol[inherited][name]
        if not theirs.declaration.reads_its_class and mine.same_declaration_as(theirs):
            found.append((name, inherited))
    return tuple(found)


def next_binder(verdicts: ClassOverlapVerdicts, order: tuple[str, ...], name: str) -> str | None:
    """The scanned class of `order` whose own body first declares `name`; none
    when a native or unscanned class comes first, since its namespace is not
    the class-body index's."""

    classes_by_symbol = verdicts.class_index.classes_by_symbol
    decls_by_symbol = verdicts.bodies.declarations_by_symbol
    for symbol in order:
        native = native_root_type(symbol)
        if native is not None:
            if name in vars(native):
                return None
            continue
        if symbol not in classes_by_symbol:
            return None
        decls = decls_by_symbol.get(symbol)
        if decls is None:
            return None
        if name in decls:
            return symbol
    return None


@dataclass(frozen=True)
class NamespaceReads(ParsedModuleSetFact):
    """Every read of a class namespace, `vars(X)` or `X.__dict__`, in one state's
    modules, with the node it is read in; an instance's own `self.__dict__` holds
    no class member and is no such read."""

    reads: tuple[tuple[ParsedModule, ast.expr, ast.AST | None, ast.AST | None], ...]
    """Each module, the read, the node it is read in and the node around that.
    A read of a parameter annotated as an instance (`instance_annotation`) reads
    that instance's own `__dict__`, which holds no class member; any other read
    is left for the type checker (`NamespaceReaders.require_unread`)."""

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> NamespaceReads:
        found: list[tuple[ParsedModule, ast.expr, ast.AST | None, ast.AST | None]] = []
        for module in modules:
            if "__dict__" not in module.source and "vars" not in module.source:
                continue
            reads = tuple(cls.found_in_module(module))
            if not reads:
                continue
            imported_modules = cls.imported_module_names(module.module)
            parents = module.syntax_index.parent_index
            for read in reads:
                if (
                    cls.reads_an_instance(read, parents)
                    or cls.reads_imported_module(read, parents, imported_modules)
                    or cls.mutates_instance_dict(read, parents)
                ):
                    continue
                parent = parents.get(read)
                found.append((module, read, parent, None if parent is None else parents.get(parent)))
        return cls(tuple(found))

    INSTANCE_DICT_MUTATORS = frozenset(("setdefault", "pop", "popitem", "update", "clear"))

    @classmethod
    def mutates_instance_dict(cls, read: ast.expr, parents: dict[ast.AST, ast.AST]) -> bool:
        """A class's `__dict__` is a read-only `mappingproxy`, which has no mutating
        methods (`setdefault`, `pop`, `update`, `clear`) and forbids item assignment or
        deletion; any mutation of `X.__dict__` therefore targets an instance dictionary."""

        parent = parents.get(read)
        match parent:
            case ast.Subscript(value=target, ctx=ast.Store() | ast.Del()) if target is read:
                return True
            case ast.Attribute(value=target, attr=method) if (
                target is read and method in cls.INSTANCE_DICT_MUTATORS
            ):
                grandparent = parents.get(parent)
                return isinstance(grandparent, ast.Call) and grandparent.func is parent
        return False

    @staticmethod
    def imported_module_names(tree: ast.Module) -> frozenset[str]:
        """Top-level `import mod` / `import mod as alias` names that the module body never rebinds."""

        imported = {
            alias.asname or alias.name.partition(".")[0]
            for statement in tree.body
            if isinstance(statement, ast.Import)
            for alias in statement.names
        }
        if not imported:
            return frozenset()
        rebound = {
            node.id
            for statement in tree.body
            if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
        }
        return frozenset(imported - rebound)

    @staticmethod
    def reads_imported_module(
        read: ast.expr,
        parents: dict[ast.AST, ast.AST],
        imported_modules: frozenset[str],
    ) -> bool:
        """Whether `vars(mod)` or `mod.__dict__` reads an unshadowed imported module."""

        match read:
            case ast.Attribute(value=ast.Name(id=name)) | ast.Call(args=[ast.Name(id=name)]) if (
                name in imported_modules
            ):
                pass
            case _:
                return False
        scope = parents.get(read)
        while scope is not None:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = scope.args
                if any(
                    arg.arg == name
                    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
                ) or any(
                    (
                        variadic_parameter.arg == name
                        for variadic_parameter in variadic_parameters(args)
                    )
                ):
                    return False
                if any(
                    isinstance(node, ast.Name)
                    and node.id == name
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    for node in ast.walk(scope)
                ):
                    return False
            elif isinstance(scope, ast.ClassDef):
                if any(
                    isinstance(node, ast.Name)
                    and node.id == name
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    for statement in scope.body
                    if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    for node in ast.walk(statement)
                ):
                    return False
            scope = parents.get(scope)
        return True

    @staticmethod
    def reads_an_instance(read: ast.expr, parents: dict[ast.AST, ast.AST]) -> bool:
        match read:
            case ast.Attribute(value=ast.Name(id=name)) | ast.Call(args=[ast.Name(id=name)]):
                pass
            case _:
                return False
        scope = parents.get(read)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            scope = parents.get(scope)
        if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        arguments = scope.args
        annotations = [
            argument.annotation
            for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
            if argument.arg == name
        ] + [
            statement.annotation
            for statement in ast.walk(scope)
            if isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == name
        ]
        return bool(annotations) and all(
            annotation is not None and NamespaceReads.instance_annotation(annotation) for annotation in annotations
        )

    @staticmethod
    def instance_annotation(annotation: ast.expr) -> bool:
        """An annotation naming a class, not `type[...]`: its values are instances.
        `object` and `Any` admit classes too, so they prove nothing."""

        outer = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        match outer:
            case (
                ast.Name(id="type" | "Type" | "object" | "Any")
                | ast.Attribute(attr="type" | "Type" | "Any")
                | ast.Constant()
            ):
                return False
        return True

    @staticmethod
    def receiver(read: ast.expr) -> tuple[ast.expr, ...]:
        """The expression whose namespace `X.__dict__` or `vars(X)` reads."""

        match read:
            case ast.Attribute(value=receiver) | ast.Call(args=[receiver]):
                return (receiver,)
        return ()

    @staticmethod
    def found_in_module(module: ParsedModule) -> Iterator[ast.expr]:
        index = module.syntax_index
        if "__dict__" in module.source:
            for _idx, node in index.indexed_nodes_of_type(ast.Attribute):
                if node.attr != "__dict__" or not isinstance(node.ctx, ast.Load):
                    continue
                if isinstance(node.value, ast.Name) and node.value.id == "self":
                    continue
                if NamespaceReads.names_a_module(node.value):
                    continue
                yield node
        if "vars" in module.source:
            for _idx, node in index.indexed_nodes_of_type(ast.Call):
                if (
                    not isinstance(node.func, ast.Name)
                    or node.func.id != "vars"
                    or len(node.args) != 1
                    or node.keywords
                ):
                    continue
                receiver = node.args[0]
                if isinstance(receiver, ast.Name) and receiver.id == "self":
                    continue
                if NamespaceReads.names_a_module(receiver):
                    continue
                yield node

    @staticmethod
    def found(tree: ast.AST) -> Iterator[ast.expr]:
        for node in ast.walk(tree):
            match node:
                case ast.Attribute(value=ast.Name(id="self")) | ast.Call(args=[ast.Name(id="self")]):
                    continue
                case ast.Attribute(value=receiver, attr="__dict__", ctx=ast.Load()) | ast.Call(
                    func=ast.Name(id="vars"), args=[receiver], keywords=[]
                ) if NamespaceReads.names_a_module(receiver):
                    continue
                case ast.Attribute(attr="__dict__", ctx=ast.Load()):
                    yield node
                case ast.Call(func=ast.Name(id="vars"), args=[_], keywords=[]):
                    yield node

    @staticmethod
    def names_a_module(receiver: ast.expr) -> bool:
        """`sys.modules[...]` is a module, whose namespace holds no class member."""

        match receiver:
            case ast.Subscript(value=ast.Attribute(value=ast.Name(id="sys"), attr="modules")):
                return True
        return False


ANNOTATION_SLOTS = frozenset({"__annotations__", "__annotate__"})


@dataclass(frozen=True)
class OwnAnnotationKeys:
    """Which names, at one read of `vars(R)` inside a function, only hold names
    `R`'s own annotations declare. `R` keeps one value around the read: a
    parameter never rebound, or the target of the one loop it is bound by. The
    key is bound only by loops the read sits in, each iterating `R`'s own
    annotations within that value of `R`: `get_annotations(R, ...)` or
    `R.__annotations__`, through `tuple`, `list`, `sorted`, `reversed`, `iter` or
    `enumerate` (the second target), or a name assigned one of those as a
    statement of that region before the read."""

    scope: ast.FunctionDef | ast.AsyncFunctionDef
    parents: dict[ast.AST, ast.AST]
    read: ast.expr
    receiver: str
    region: ast.FunctionDef | ast.AsyncFunctionDef | ast.For | ast.AsyncFor

    WRAPPERS: ClassVar[frozenset[str]] = frozenset({"tuple", "list", "sorted", "reversed", "iter"})

    @classmethod
    def hold(cls, module: ParsedModule, read: ast.expr, key: str) -> bool:
        """Whether `key`, at this read, only holds names its receiver's own
        annotations declare."""

        parents = module.syntax_index.parent_index
        scope: ast.AST | None = parents.get(read)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = parents.get(scope)
        match scope, NamespaceReads.receiver(read):
            case ast.FunctionDef() | ast.AsyncFunctionDef(), (ast.Name(id=receiver),):
                return any(
                    keys.holds(key) for keys in cls(scope, parents, read, receiver, scope).bound_once()
                )
        return False

    def bound_once(self) -> tuple[OwnAnnotationKeys, ...]:
        """This reader with `region` the node within which `R` keeps one value,
        when there is one."""

        stores = self.stores(self.receiver)
        if self.receiver in self.parameters():
            return () if stores else (self,)
        match stores:
            case [store]:
                loop = self.parents.get(store)
                if isinstance(loop, (ast.For, ast.AsyncFor)) and loop.target is store and self.inside(loop.body, self.read):
                    return (replace(self, region=loop),)
        return ()

    def holds(self, key: str) -> bool:
        stores = self.stores(key)
        return bool(stores) and key not in self.parameters() and all(self.loop_binds(store) for store in stores)

    def loop_binds(self, store: ast.Name) -> bool:
        target = self.parents.get(store)
        if isinstance(target, ast.Tuple) and len(target.elts) == 2 and target.elts[1] is store:
            loop = self.parents.get(target)
            if not (isinstance(loop, (ast.For, ast.AsyncFor)) and loop.target is target):
                return False
            match loop.iter:
                case ast.Call(func=ast.Name(id="enumerate"), args=[keys], keywords=[]):
                    pass
                case _:
                    return False
        elif isinstance(target, (ast.For, ast.AsyncFor)) and target.target is store:
            loop, keys = target, target.iter
        else:
            return False
        return self.inside(loop.body, self.read) and self.inside([self.region], loop) and self.annotations(keys, loop)

    def annotations(self, keys: ast.expr, loop: ast.stmt) -> bool:
        match keys:
            case ast.Call(func=ast.Name(id=wrapper), args=[inner], keywords=[]) if wrapper in self.WRAPPERS:
                return self.annotations(inner, loop)
            case ast.Call(func=ast.Name(id="get_annotations") | ast.Attribute(attr="get_annotations"), args=[ast.Name(id=owner), *_]):
                return owner == self.receiver and self.inside(self.region_body(), keys)
            case ast.Attribute(value=ast.Name(id=owner), attr="__annotations__"):
                return owner == self.receiver and self.inside(self.region_body(), keys)
            case ast.Name(id=name) if name not in self.parameters():
                stores = self.stores(name)
                body = self.region_body()
                reading = next((index for index, statement in enumerate(body) if self.inside([statement], loop)), None)
                return bool(stores) and reading is not None and all(
                    isinstance(assigned := self.parents.get(store), ast.Assign)
                    and assigned.targets == [store]
                    and assigned in body[:reading]
                    and self.annotations(assigned.value, loop)
                    for store in stores
                )
        return False

    def region_body(self) -> list[ast.stmt]:
        return self.region.body

    def parameters(self) -> frozenset[str]:
        arguments = self.scope.args
        return frozenset(
            argument.arg
            for argument in (
                *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        )

    def stores(self, name: str) -> list[ast.Name]:
        return [
            node
            for node in ast.walk(self.scope)
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
        ]

    @staticmethod
    def inside(statements: list[ast.stmt] | list[ast.AST], node: ast.AST) -> bool:
        return any(inner is node for statement in statements for inner in ast.walk(statement))


@dataclass(frozen=True)
class AttributeWrite:
    """One attribute write site (`x.a = v`, `x.a += v`, or `setattr(x, 'a', v)`)."""

    module: ParsedModule
    enclosing_class: ast.ClassDef | None
    receiver: ast.expr | None
    value: ast.expr | None
    is_self_write: bool


@dataclass(frozen=True)
class AttributeWriteIndex(ParsedModuleSetFact):
    """Every attribute write (`x.a = v`, `x.a += v`, `setattr(x, "a", v)`) across one
    state's modules, indexed by attribute name so `NamespaceReaders.keys_avoid` checks
    each attribute in O(writes of that attribute) instead of walking every module AST."""

    writes_by_attribute: dict[str, tuple[AttributeWrite, ...]]

    @staticmethod
    def enclosing_class(module: ParsedModule, node: ast.AST) -> ast.ClassDef | None:
        parents = module.syntax_index.parent_index
        current: ast.AST | None = parents.get(node)
        while current is not None:
            if isinstance(current, ast.ClassDef):
                return current
            current = parents.get(current)
        return None

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> AttributeWriteIndex:
        writes: dict[str, list[AttributeWrite]] = {}
        for scanned in modules:
            index = scanned.syntax_index
            for _idx, node in index.indexed_nodes_of_type(ast.Assign):
                value = node.value
                for target in node.targets:
                    if isinstance(target, ast.Attribute):
                        owner = cls.enclosing_class(scanned, target)
                        is_self = (
                            owner is not None
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                        )
                        writes.setdefault(target.attr, []).append(
                            AttributeWrite(
                                module=scanned,
                                enclosing_class=owner,
                                receiver=target.value,
                                value=value,
                                is_self_write=is_self,
                            )
                        )
            for _idx, node in index.indexed_nodes_of_type(ast.AugAssign):
                if isinstance(node.target, ast.Attribute):
                    writes.setdefault(node.target.attr, []).append(
                        AttributeWrite(
                            module=scanned,
                            enclosing_class=cls.enclosing_class(scanned, node.target),
                            receiver=node.target.value,
                            value=None,
                            is_self_write=False,
                        )
                    )
            for _idx, node in index.indexed_nodes_of_type(ast.Call):
                match node:
                    case ast.Call(
                        func=ast.Name(id="setattr"),
                        args=[receiver, ast.Constant(value=str() as name), *rest],
                    ):
                        writes.setdefault(name, []).append(
                            AttributeWrite(
                                module=scanned,
                                enclosing_class=cls.enclosing_class(scanned, node),
                                receiver=receiver,
                                value=rest[0] if len(rest) == 1 and not node.keywords else None,
                                is_self_write=False,
                            )
                        )
        return cls({attr: tuple(entries) for attr, entries in writes.items()})


@dataclass(frozen=True)
class NamespaceReaders(ClassAttributeReaders):
    """Every read of a class namespace in the repository, judged against the
    members a deletion takes from one class."""

    def require_unread(
        self,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
        *,
        preserved_on_ancestor: frozenset[str] = frozenset(),
    ) -> None:
        """Every namespace read the syntax does not settle is asked of the type
        checker, in one batch: a receiver whose every value is an instance that is
        not a class reads that instance's own `__dict__`, and one typed `type[C]`
        reads only `C` or a subclass, never a class that does not subclass `C`."""

        open_reads = {
            ReceiverSpan.of(module.file_path, receiver): (module, read, parent)
            for module, read, parent, around in self.snapshot.module_set.fact(NamespaceReads).reads
            if self.reaches(module, read, indexed)
            and not self.asks_another_key(module, read, parent, around, indexed, deleted)
            and not self.checks_mro_membership_only(
                module,
                read,
                parent,
                around,
                indexed,
                deleted,
                preserved_on_ancestor=preserved_on_ancestor,
            )
            and not self.resolves_annotations_only(module, read, deleted)
            and not self.values_filtered_to_types(module, read, parent, around, indexed, deleted)
            and not self.asserts_type_hints_only(module, read, parent, around)
            for receiver in NamespaceReads.receiver(read)
        }
        if not open_reads:
            return
        answers = self.snapshot.type_checker.receiver_types(open_reads)

        def where(module: ParsedModule, read: ast.expr, parent: ast.AST | None) -> str:
            return (
                f"{module.file_path}:{read.lineno} `{ast.unparse(parent or read)}` reads a class "
                f"namespace, and deleting {', '.join(f'`{name}`' for name in sorted(deleted))} from "
                f"`{indexed.qualname}` could change what it sees"
            )

        NeedsInput.every(
            *(
                partial(
                    answers[span].require_namespace_unseen,
                    where(module, read, parent),
                    partial(self.family_holds, indexed=indexed),
                )
                if self.typed_at_read(module, read)
                else partial(self.require_bound_once, where(module, read, parent), read)
                for span, (module, read, parent) in open_reads.items()
            )
        )

    @staticmethod
    def typed_at_read(module: ParsedModule, read: ast.expr) -> bool:
        """Whether the type checker's type of the receiver holds at the read: a
        name only when its scope binds it once (`bound_once`), since a later
        binding from an untyped value leaves the type of the first in place; any
        other receiver is typed by its declarations."""

        match NamespaceReads.receiver(read):
            case (ast.Name() as name,):
                return module.fact(ModuleNodeIndex).bound_once(name)
        return True

    @staticmethod
    def require_bound_once(where: str, read: ast.expr) -> None:
        raise NeedsInput(
            f"{where}; `{ast.unparse(NamespaceReads.receiver(read)[0])}` is bound more than once "
            "where it is read, so no one type holds every value it has",
            NeededInput.PROOF,
        )

    def _single_local_constant_str(
        self,
        module: ParsedModule,
        site: ast.AST,
        name: str,
        depth: int = 0,
    ) -> str | None:
        if depth > 4:
            return None
        parents = module.syntax_index.parent_index
        scope = self._enclosing_function(module, site)
        while scope is not None:
            if self._is_comprehension_shadowed(parents, site, scope, name):
                return None
            arguments = scope.args
            if any(
                argument.arg == name
                for argument in (
                    *arguments.posonlyargs,
                    *arguments.args,
                    *arguments.kwonlyargs,
                    *(
                        extra
                        for extra in (arguments.vararg, arguments.kwarg)
                        if extra is not None
                    ),
                )
            ) or any(
                isinstance(node, SCOPE_DECLARATION_NODES) and name in node.names
                for node in ast.walk(scope)
                if self._in_own_function_scope(scope, parents, node)
            ):
                return None
            stores = [
                node
                for node in ast.walk(scope)
                if isinstance(node, ast.Name)
                and node.id == name
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and self._in_own_function_scope(scope, parents, node)
            ]
            if not stores:
                # May be captured from an enclosing function scope.
                site = scope
                scope = self._enclosing_function(module, scope)
                continue
            if len(stores) != 1:
                return None
            match parents.get(stores[0]):
                case ast.Assign(targets=[target], value=value) | ast.AnnAssign(
                    target=target, value=value
                ) if target is stores[0] and value is not None:
                    rhs = value
                case _:
                    return None
            direct = resolve_constant_str_expr(self.snapshot, module, rhs)
            if direct is not None:
                return direct
            if isinstance(rhs, ast.Name):
                return self._single_local_constant_str(module, stores[0], rhs.id, depth + 1)
            return None
        return None

    def _cls_param_constant_str_avoids(
        self,
        module: ParsedModule,
        read: ast.AST,
        param_name: str,
        attr_name: str,
        deleted: frozenset[str],
    ) -> bool:
        """Whether `cls.<ATTR>` / `mcs.<ATTR>` inside `__new__`, `__init_subclass__`, or
        `@classmethod` resolves to a constant string disjoint from `deleted` across the
        owning class and all scanned subclasses."""

        parents = module.syntax_index.parent_index
        scope = self._enclosing_function(module, read)
        if scope is None or self._is_comprehension_shadowed(parents, read, scope, param_name):
            return False
        owner_cls = parents.get(scope)
        if not isinstance(owner_cls, ast.ClassDef):
            return False
        is_classmethod = scope.name in ("__new__", "__init_subclass__") or any(
            isinstance(dec, ast.Name) and dec.id == "classmethod"
            for dec in scope.decorator_list
        )
        if not is_classmethod:
            return False
        positional = (*scope.args.posonlyargs, *scope.args.args)
        if not positional or positional[0].arg != param_name:
            return False
        if any(
            isinstance(node, ast.Name)
            and node.id == param_name
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(scope, parents, node)
            for node in ast.walk(scope)
        ):
            return False
        owner_symbol = self._class_symbol(module, owner_cls)
        if owner_symbol is None:
            return False
        verdicts = self.snapshot.class_overlap_verdicts
        owner_indexed = verdicts.class_index.class_for(owner_symbol)
        if owner_indexed is None:
            return False
        base_val = single_assigned_class_constant_str(module, owner_indexed.qualname, attr_name)
        if base_val is None or base_val in deleted:
            return False
        for desc_sym in verdicts.class_index.descendant_symbols(owner_symbol):
            desc_indexed = verdicts.class_index.class_for(desc_sym)
            if desc_indexed is None:
                return False
            desc_node = self._class_node(desc_indexed)
            if desc_node is None:
                return False
            declares_attr = any(
                (
                    isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == attr_name for t in stmt.targets)
                )
                or (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == attr_name
                )
                or (
                    isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and stmt.name == attr_name
                )
                for stmt in desc_node.body
            )
            if not declares_attr:
                continue
            desc_mod = self.snapshot.parsed_module_for_source_path(desc_indexed.file_path)
            desc_val = single_assigned_class_constant_str(
                desc_mod, desc_indexed.qualname, attr_name
            )
            if desc_val is None or desc_val in deleted:
                return False
        owner_mro_universe = verdicts.mro_universe_for_family(owner_symbol)
        for entry in self.snapshot.module_set.fact(AttributeWriteIndex).writes_by_attribute.get(
            attr_name, ()
        ):
            if self._write_receiver_outside_universe(entry, owner_mro_universe):
                continue
            if not self._write_value_avoids(entry, deleted):
                return False
        return True

    def _key_asks_other(
        self,
        module: ParsedModule,
        read: ast.expr,
        key: ast.AST | None,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
    ) -> bool:
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value not in deleted
        match key:
            case ast.Attribute(value=ast.Name(id="self"), attr=attribute):
                return self.keys_avoid(module, read, attribute, deleted)
            case ast.Attribute(value=ast.Name(id=param_name), attr=attribute):
                resolved_attr = resolve_class_constant_str(self.snapshot, module, key)
                if resolved_attr is not None and resolved_attr not in deleted:
                    return True
                return self._cls_param_constant_str_avoids(
                    module, read, param_name, attribute, deleted
                )
            case ast.Attribute():
                resolved_attr = resolve_class_constant_str(self.snapshot, module, key)
                return resolved_attr is not None and resolved_attr not in deleted
            case ast.Name(id=name):
                if constant_loop_key_avoids(
                    module.syntax_index.parent_index, key, deleted
                ):
                    return True
                resolved_local = self._single_local_constant_str(module, read, name)
                if resolved_local is not None and resolved_local not in deleted:
                    return True
                if self.local_text_avoids(module, read, name, deleted):
                    return True
                if self.private_param_avoids(module, read, name, deleted):
                    return True
                resolved_constant = resolve_module_constant_str(self.snapshot, module, name)
                if resolved_constant is not None and resolved_constant not in deleted:
                    return True
                annotated = self.own_annotations(indexed)
                return (
                    annotated is not None
                    and deleted.isdisjoint(annotated)
                    and OwnAnnotationKeys.hold(module, read, name)
                )
        return False

    def _expr_asks_other(
        self,
        module: ParsedModule,
        expr_node: ast.expr,
        expr_parent: ast.AST | None,
        expr_around: ast.AST | None,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
    ) -> bool:
        match expr_parent:
            case ast.Subscript(value=value, slice=key) if value is expr_node:
                return self._key_asks_other(module, expr_node, key, indexed, deleted)
            case ast.Compare(
                left=key, ops=[ast.In() | ast.NotIn()], comparators=[value]
            ) if value is expr_node:
                return self._key_asks_other(module, expr_node, key, indexed, deleted)
            case ast.Attribute(value=value, attr="get" | "pop" | "setdefault") if (
                value is expr_node
            ):
                return (
                    isinstance(expr_around, ast.Call)
                    and expr_around.func is expr_parent
                    and bool(expr_around.args)
                    and self._key_asks_other(
                        module, expr_node, expr_around.args[0], indexed, deleted
                    )
                )
            case ast.Match(subject=value, cases=cases) if value is expr_node:
                def mapping_case_asks_other(pattern: ast.pattern) -> bool:
                    match pattern:
                        case ast.MatchAs(pattern=None, name=None):
                            return True
                        case ast.MatchMapping(keys=keys, rest=None):
                            return all(
                                self._key_asks_other(module, expr_node, key, indexed, deleted)
                                for key in keys
                            )
                        case ast.MatchOr(patterns=alts):
                            return all(mapping_case_asks_other(alt) for alt in alts)
                    return False

                return bool(cases) and all(
                    mapping_case_asks_other(case.pattern) for case in cases
                )
            case ast.comprehension(
                iter=iterated, target=ast.Name(id=element), ifs=[]
            ) if iterated is expr_node:
                # `"k" in {name for c in order for name in vars(c)}`: the names are
                # collected only to ask whether one constant is among them.
                match expr_around:
                    case (
                        ast.SetComp(elt=ast.Name(id=kept))
                        | ast.ListComp(elt=ast.Name(id=kept))
                        | ast.GeneratorExp(elt=ast.Name(id=kept))
                    ) if kept == element:
                        return any(
                            isinstance(node, ast.Compare)
                            and len(node.ops) == 1
                            and isinstance(node.ops[0], (ast.In, ast.NotIn))
                            and node.comparators[0] is expr_around
                            and self._key_asks_other(
                                module, expr_node, node.left, indexed, deleted
                            )
                            for node in ast.walk(module.module)
                        )
        return False

    @staticmethod
    def _is_frozen_dataclass(class_node: ast.ClassDef) -> bool:
        for dec in class_node.decorator_list:
            match dec:
                case ast.Call(
                    func=ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"),
                    keywords=keywords,
                ):
                    if any(
                        kw.arg == "frozen"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in keywords
                    ):
                        return True
        return False

    @staticmethod
    def _body_without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        match body:
            case [ast.Expr(value=ast.Constant(value=str())), *rest]:
                return rest
        return body

    @staticmethod
    def _extract_dict_literal_value(
        snapshot: CodemodSourceSnapshot,
        module: ParsedModule,
        mapping: ast.expr,
        meta_key: str,
    ) -> tuple[bool, ast.expr | None]:
        """Return `(found, value_expr)` for `meta_key` in a dict literal `mapping`,
        or `(False, None)` when absent. Returns `(True, None)` on non-literal/unproved dicts."""

        if not isinstance(mapping, ast.Dict):
            return (True, None)
        for k, v in zip(mapping.keys, mapping.values):
            if k is None:
                return (True, None)
            resolved = resolve_constant_str_expr(snapshot, module, k)
            if resolved is None:
                return (True, None)
            if resolved == meta_key:
                return (True, v)
        return (False, None)

    def _metadata_field_key_expr(
        self,
        target_mod: ParsedModule,
        rhs: ast.expr,
        meta_key: str,
        meta_offset: int | None,
    ) -> tuple[bool, ast.expr | None]:
        """Resolve one dataclass field's metadata key expression for `meta_key`.

        Returns `(participates, key_expr)`: `(False, None)` means the field does not
        carry `meta_key` and is skipped by `if meta_key in field.metadata`;
        `(True, None)` means the field could participate but its key is not provable;
        `(True, expr)` means `expr` is the exact key expression in `target_mod`.
        """

        if not isinstance(rhs, ast.Call):
            return (False, None)

        def _extract_from_field_call(
            field_call: ast.Call,
            arg_bindings: dict[str, ast.expr] | None = None,
        ) -> tuple[bool, ast.expr | None]:
            meta_expr: ast.expr | None = None
            for kw in field_call.keywords:
                match kw:
                    case ast.keyword(arg=None):
                        return (True, None)
                    case ast.keyword(arg="metadata", value=val):
                        meta_expr = val
            if meta_expr is None:
                return (False, None)
            found, val_expr = self._extract_dict_literal_value(
                self.snapshot, target_mod, meta_expr, meta_key
            )
            if not found:
                return (False, None)
            if val_expr is None:
                return (True, None)
            if meta_offset is not None:
                if not isinstance(val_expr, ast.Tuple) or meta_offset >= len(val_expr.elts):
                    return (True, None)
                val_expr = val_expr.elts[meta_offset]
            if arg_bindings is not None:
                if isinstance(val_expr, ast.Name) and val_expr.id in arg_bindings:
                    return (True, arg_bindings[val_expr.id])
                return (True, val_expr)
            return (True, val_expr)

        callee_name = (
            rhs.func.id
            if isinstance(rhs.func, ast.Name)
            else rhs.func.attr
            if isinstance(rhs.func, ast.Attribute)
            else None
        )
        if callee_name == "field":
            return _extract_from_field_call(rhs)
        if not isinstance(rhs.func, ast.Name):
            return (True, None)
        helper_fn = next(
            (
                stmt
                for stmt in target_mod.module.body
                if isinstance(stmt, ast.FunctionDef) and stmt.name == rhs.func.id
            ),
            None,
        )
        if helper_fn is None:
            return (True, None)
        kw_bindings: dict[str, ast.expr] = {}
        for kw in rhs.keywords:
            match kw:
                case ast.keyword(arg=None):
                    return (True, None)
                case ast.keyword(arg=str() as kw_name, value=kw_val):
                    kw_bindings[kw_name] = kw_val
        effective_body = self._body_without_docstring(helper_fn.body)
        if len(effective_body) != 1 or not isinstance(effective_body[0], ast.Return):
            return (True, None)
        ret_val = effective_body[0].value
        if not isinstance(ret_val, ast.Call):
            return (True, None)
        ret_callee = (
            ret_val.func.id
            if isinstance(ret_val.func, ast.Name)
            else ret_val.func.attr
            if isinstance(ret_val.func, ast.Attribute)
            else None
        )
        if ret_callee != "field":
            return (True, None)
        pos_params = (*helper_fn.args.posonlyargs, *helper_fn.args.args)
        if len(rhs.args) > len(pos_params):
            return (True, None)
        bindings: dict[str, ast.expr] = {
            param.arg: arg for param, arg in zip(pos_params, rhs.args)
        }
        bindings.update(kw_bindings)
        return _extract_from_field_call(ret_val, bindings)

    def _parse_metadata_fields_helper(
        self,
        target_mod: ParsedModule,
        helper_name: str,
        target_slot: int,
    ) -> tuple[str, int | None, bool] | None:
        """Inspect a helper `def helper(cls): return tuple((decl.name, *decl.metadata[KEY])
        for decl in fields(cls) if KEY in decl.metadata)` and return
        `(meta_key, meta_offset, filters_missing_meta)` for unpacked position `target_slot`."""

        helper_fn = next(
            (
                stmt
                for stmt in target_mod.module.body
                if isinstance(stmt, ast.FunctionDef) and stmt.name == helper_name
            ),
            None,
        )
        if helper_fn is None:
            return None
        pos_params = (*helper_fn.args.posonlyargs, *helper_fn.args.args)
        if len(pos_params) != 1:
            return None
        cls_param = pos_params[0].arg
        effective_body = self._body_without_docstring(helper_fn.body)
        if len(effective_body) != 1 or not isinstance(effective_body[0], ast.Return):
            return None
        ret = effective_body[0].value
        gen: ast.GeneratorExp | ast.ListComp | None = None
        match ret:
            case ast.Call(
                func=ast.Name(id="tuple" | "list"),
                args=[ast.GeneratorExp() as inner_gen],
                keywords=[],
            ):
                gen = inner_gen
            case ast.GeneratorExp() | ast.ListComp():
                gen = ret
            case _:
                return None
        if len(gen.generators) != 1:
            return None
        comp = gen.generators[0]
        if not isinstance(comp.target, ast.Name):
            return None
        decl_var = comp.target.id
        match comp.iter:
            case ast.Call(
                func=ast.Name(id="fields") | ast.Attribute(attr="fields"),
                args=[ast.Name(id=iter_arg)],
                keywords=[],
            ) if iter_arg == cls_param:
                pass
            case _:
                return None
        elt = gen.elt
        if not isinstance(elt, ast.Tuple):
            return None
        meta_key_expr: ast.expr | None = None
        meta_offset: int | None = None
        starred_seen = False
        for idx, item in enumerate(elt.elts):
            if isinstance(item, ast.Starred):
                if starred_seen:
                    return None
                starred_seen = True
                match item.value:
                    case ast.Subscript(
                        value=ast.Attribute(value=ast.Name(id=owner), attr="metadata"),
                        slice=k_expr,
                    ) if owner == decl_var and target_slot >= idx:
                        meta_key_expr = k_expr
                        meta_offset = target_slot - idx
                        break
                    case _:
                        return None
            elif idx == target_slot:
                match item:
                    case ast.Subscript(
                        value=ast.Attribute(value=ast.Name(id=owner), attr="metadata"),
                        slice=k_expr,
                    ) if owner == decl_var:
                        meta_key_expr = k_expr
                        meta_offset = None
                        break
                    case _:
                        return None
        if meta_key_expr is None:
            return None
        meta_key = resolve_constant_str_expr(self.snapshot, target_mod, meta_key_expr)
        if meta_key is None:
            return None
        filters_missing = False
        for cond in comp.ifs:
            match cond:
                case ast.Compare(
                    left=cond_key,
                    ops=[ast.In()],
                    comparators=[ast.Attribute(value=ast.Name(id=owner), attr="metadata")],
                ) if owner == decl_var:
                    if resolve_constant_str_expr(self.snapshot, target_mod, cond_key) == meta_key:
                        filters_missing = True
        return (meta_key, meta_offset, filters_missing)

    def _feeds_metadata_keyed_classmethod(
        self,
        caller_mod: ParsedModule,
        ns_expr: ast.expr,
        call_node: ast.AST | None,
        deleted: frozenset[str],
    ) -> bool:
        """Whether passing `ns_expr` into `TargetCls.from_namespace(ns_expr, ...)` only
        reads constant metadata keys declared on `TargetCls`'s dataclass fields, none of
        which are in `deleted`."""

        if not isinstance(call_node, ast.Call):
            return False
        if not isinstance(call_node.func, ast.Attribute):
            return False
        cls_expr = call_node.func.value
        method_name = call_node.func.attr
        arg_pos: int | None = None
        kw_name: str | None = None
        for idx, arg in enumerate(call_node.args):
            if arg is ns_expr:
                arg_pos = idx
                break
        if arg_pos is None:
            for kw in call_node.keywords:
                match kw:
                    case ast.keyword(arg=str() as k_name, value=k_val) if k_val is ns_expr:
                        kw_name = k_name
                        break
        if arg_pos is None and kw_name is None:
            return False

        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            caller_mod, cls_expr, line=cls_expr.lineno
        )
        if witness is not None:
            target_symbol = witness.qualified_name
        elif isinstance(cls_expr, ast.Name):
            target_symbol = f"{caller_mod.module_name}.{cls_expr.id}"
        else:
            return False
        verdicts = self.snapshot.class_overlap_verdicts
        target_indexed = verdicts.class_index.class_for(target_symbol)
        if target_indexed is None:
            return False
        target_cls = self._class_node(target_indexed)
        if target_cls is None or target_cls.bases:
            return False
        target_mod = self.snapshot.parsed_module_for_source_path(target_indexed.file_path)
        method = next(
            (
                stmt
                for stmt in target_cls.body
                if isinstance(stmt, ast.FunctionDef)
                and stmt.name == method_name
                and any(
                    isinstance(dec, ast.Name) and dec.id == "classmethod"
                    for dec in stmt.decorator_list
                )
            ),
            None,
        )
        if method is None:
            return False
        pos_params = (*method.args.posonlyargs, *method.args.args)
        if not pos_params:
            return False
        cls_param = pos_params[0].arg
        if arg_pos is not None:
            if arg_pos + 1 >= len(pos_params):
                return False
            ns_param = pos_params[arg_pos + 1].arg
        else:
            assert kw_name is not None
            all_param_names = {
                p.arg for p in (*pos_params[1:], *method.args.kwonlyargs)
            }
            if kw_name not in all_param_names:
                return False
            ns_param = kw_name
        parents = target_mod.syntax_index.parent_index
        if any(
            isinstance(node, ast.Name)
            and node.id == ns_param
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(method)
        ):
            return False

        ns_loads = [
            node
            for node in ast.walk(method)
            if isinstance(node, ast.Name)
            and node.id == ns_param
            and isinstance(node.ctx, ast.Load)
        ]
        if not ns_loads:
            return True

        def _extract_loop_key_source(key_node: ast.AST) -> tuple[str, int] | None:
            if not isinstance(key_node, ast.Name):
                return None
            key_var = key_node.id
            cursor: ast.AST | None = parents.get(key_node)
            while cursor is not None and cursor is not method:
                comps: list[ast.comprehension] = []
                if isinstance(cursor, (ast.DictComp, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
                    comps = list(cursor.generators)
                elif isinstance(cursor, ast.For):
                    match cursor.target, cursor.iter:
                        case (
                            ast.Tuple(elts=elts),
                            ast.Call(
                                func=ast.Name(id=helper_name),
                                args=[ast.Name(id=c_arg)],
                                keywords=[],
                            ),
                        ) if c_arg == cls_param:
                            for slot, elt in enumerate(elts):
                                if isinstance(elt, ast.Name) and elt.id == key_var:
                                    return (helper_name, slot)
                for comp in comps:
                    match comp.target, comp.iter:
                        case (
                            ast.Tuple(elts=elts),
                            ast.Call(
                                func=ast.Name(id=helper_name),
                                args=[ast.Name(id=c_arg)],
                                keywords=[],
                            ),
                        ) if c_arg == cls_param:
                            for slot, elt in enumerate(elts):
                                if isinstance(elt, ast.Name) and elt.id == key_var:
                                    return (helper_name, slot)
                cursor = parents.get(cursor)
            return None

        helper_sources: set[tuple[str, int]] = set()
        for load in ns_loads:
            p = parents.get(load)
            gp = parents.get(p) if p is not None else None
            key_node: ast.AST | None = None
            match p:
                case ast.Subscript(value=v, slice=k) if v is load:
                    key_node = k
                case ast.Compare(left=k, ops=[ast.In() | ast.NotIn()], comparators=[v]) if (
                    v is load
                ):
                    key_node = k
                case ast.Attribute(value=v, attr="get" | "pop" | "setdefault") if v is load:
                    if isinstance(gp, ast.Call) and gp.func is p and gp.args:
                        key_node = gp.args[0]
            if key_node is None:
                return False
            if isinstance(key_node, ast.expr):
                direct = resolve_constant_str_expr(self.snapshot, target_mod, key_node)
                if direct is not None:
                    if direct in deleted:
                        return False
                    continue
            source = _extract_loop_key_source(key_node)
            if source is None:
                return False
            helper_sources.add(source)

        for helper_name, target_slot in helper_sources:
            parsed_helper = self._parse_metadata_fields_helper(
                target_mod, helper_name, target_slot
            )
            if parsed_helper is None:
                return False
            meta_key, meta_offset, filters_missing = parsed_helper
            for stmt in target_cls.body:
                match stmt:
                    case ast.AnnAssign(target=ast.Name(), annotation=ann, value=field_val):
                        pass
                    case _:
                        continue
                ann_head = ann.value if isinstance(ann, ast.Subscript) else ann
                if isinstance(ann_head, ast.Name) and ann_head.id == "ClassVar":
                    continue
                if isinstance(ann_head, ast.Attribute) and ann_head.attr == "ClassVar":
                    continue
                if field_val is None:
                    if not filters_missing:
                        return False
                    continue
                participates, key_expr = self._metadata_field_key_expr(
                    target_mod, field_val, meta_key, meta_offset
                )
                if not participates:
                    if not filters_missing:
                        return False
                    continue
                if key_expr is None:
                    return False
                resolved_key = resolve_constant_str_expr(self.snapshot, target_mod, key_expr)
                if resolved_key is None or resolved_key in deleted:
                    return False
        return True

    def _isinstance_guard_disjoint(
        self,
        module: ParsedModule,
        attr_node: ast.Attribute,
        carrier_symbol: str,
        carrier_family: frozenset[str],
    ) -> bool:
        """Whether `attr_node.value` is a name narrowed by an enclosing `if isinstance(name, C):`
        to a scanned class disjoint from `carrier_family`."""

        if not isinstance(attr_node.value, ast.Name):
            return False
        var_name = attr_node.value.id
        parents = module.syntax_index.parent_index
        verdicts = self.snapshot.class_overlap_verdicts
        cursor: ast.AST | None = parents.get(attr_node)
        prev: ast.AST = attr_node
        while cursor is not None:
            match cursor:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Module():
                    break
                case ast.If(
                    test=ast.Call(
                        func=ast.Name(id="isinstance"),
                        args=[ast.Name(id=checked), cls_expr],
                        keywords=[],
                    ),
                    body=if_body,
                ) if checked == var_name and prev in if_body:
                    witness = (
                        self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
                            module, cls_expr, line=cls_expr.lineno
                        )
                    )
                    qname = (
                        witness.qualified_name
                        if witness is not None
                        else (
                            f"{module.module_name}.{cls_expr.id}"
                            if isinstance(cls_expr, ast.Name)
                            else ""
                        )
                    )
                    if qname and verdicts.class_index.class_for(qname) is not None:
                        if (
                            qname not in carrier_family
                            and carrier_symbol not in verdicts.class_index.ancestor_symbols(qname)
                        ):
                            return True
            prev = cursor
            cursor = parents.get(cursor)
        return False

    def _frozen_dataclass_field_asks_other(
        self,
        carrier_mod: ParsedModule,
        carrier_cls: ast.ClassDef,
        field_name: str,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
    ) -> bool:
        """Whether every read of `*.<field_name>` across the repository that can target
        an instance of frozen dataclass `carrier_cls` only reads keys disjoint from `deleted`."""

        if not self._is_frozen_dataclass(carrier_cls):
            return False
        carrier_symbol = self._class_symbol(carrier_mod, carrier_cls)
        if carrier_symbol is None:
            return False
        verdicts = self.snapshot.class_overlap_verdicts
        carrier_family = frozenset(
            (carrier_symbol, *verdicts.class_index.descendant_symbols(carrier_symbol))
        )
        unchecked_receivers: dict[ReceiverSpan, tuple[ParsedModule, ast.expr]] = {}
        for scanned in self.snapshot.module_set:
            if field_name not in scanned.source:
                continue
            parents = scanned.syntax_index.parent_index
            for _idx, call in scanned.syntax_index.indexed_nodes_of_type(ast.Call):
                match call:
                    case ast.Call(
                        func=ast.Name(id="getattr"),
                        args=[_, ast.Constant(value=str() as attr_val), *_],
                    ) if attr_val == field_name:
                        return False
            for _idx, attr_node in scanned.syntax_index.indexed_nodes_of_type(ast.Attribute):
                if attr_node.attr != field_name or not isinstance(attr_node.ctx, ast.Load):
                    continue
                recv = attr_node.value
                if isinstance(recv, ast.Name) and recv.id == "self":
                    encl = AttributeWriteIndex.enclosing_class(scanned, attr_node)
                    encl_sym = None if encl is None else self._class_symbol(scanned, encl)
                    if encl_sym is not None and encl_sym not in carrier_family:
                        continue
                attr_parent = parents.get(attr_node)
                attr_around = None if attr_parent is None else parents.get(attr_parent)
                if self._expr_asks_other(
                    scanned, attr_node, attr_parent, attr_around, indexed, deleted
                ):
                    continue
                if self._feeds_metadata_keyed_classmethod(
                    scanned, attr_node, attr_parent, deleted
                ):
                    continue
                if self._isinstance_guard_disjoint(
                    scanned, attr_node, carrier_symbol, carrier_family
                ):
                    continue
                unchecked_receivers[ReceiverSpan.of(scanned.file_path, recv)] = (scanned, recv)
        if not unchecked_receivers:
            return True
        answers = self.snapshot.type_checker.receiver_types(unchecked_receivers)
        for span, (scanned, recv) in unchecked_receivers.items():
            if isinstance(recv, ast.Name) and not scanned.fact(ModuleNodeIndex).bound_once(recv):
                return False
            inferred = answers[span].inferred_instance_classes()
            if not inferred:
                return False
            for sym in inferred:
                if (
                    sym in carrier_family
                    or carrier_symbol in verdicts.class_index.ancestor_symbols(sym)
                ):
                    return False
        return True

    def _local_var_asks_other(
        self,
        module: ParsedModule,
        enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        assigned_var: str,
        binding_stmt: ast.AST,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
        *,
        allow_dataclass_store: bool = False,
    ) -> bool:
        parent_index = module.syntax_index.parent_index

        def local_nodes_and_nested_scopes(
            fn: ast.FunctionDef | ast.AsyncFunctionDef,
        ) -> tuple[list[ast.AST], list[ast.AST]]:
            own_nodes: list[ast.AST] = []
            nested_scopes: list[ast.AST] = []
            stack: list[ast.AST] = list(fn.body)
            while stack:
                node = stack.pop()
                if isinstance(
                    node,
                    NestedScope.members,
                ):
                    nested_scopes.append(node)
                    continue
                own_nodes.append(node)
                stack.extend(ast.iter_child_nodes(node))
            return own_nodes, nested_scopes

        # A class's `vars(C)` is always `mappingproxy`, never a `MutableMapping`.
        # If `ns = vars(x)` is immediately followed by `if not isinstance(ns, MutableMapping): raise/return`,
        # no class can ever reach past that guard, so deleting a class member cannot change what it sees.
        def _is_mutable_mapping_check(call: ast.AST, var_name: str) -> bool:
            match call:
                case ast.Call(
                    func=ast.Name(id="isinstance"),
                    args=[ast.Name(id=checked), type_expr],
                    keywords=[],
                ) if checked == var_name:
                    witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
                        module, type_expr, line=type_expr.lineno
                    )
                    return witness is not None and witness.qualified_name in (
                        "collections.abc.MutableMapping",
                        "typing.MutableMapping",
                    )
            return False

        binding_parent = parent_index.get(binding_stmt)
        for attr_name in ("body", "orelse", "finalbody"):
            siblings = getattr(binding_parent, attr_name, None)
            if isinstance(siblings, list) and binding_stmt in siblings:
                idx = siblings.index(binding_stmt)
                if idx + 1 < len(siblings):
                    match siblings[idx + 1]:
                        case ast.If(
                            test=ast.UnaryOp(op=ast.Not(), operand=inner),
                            body=if_body,
                            orelse=[],
                        ) if (
                            _is_mutable_mapping_check(inner, assigned_var)
                            and self._stmts_always_exit(if_body)
                        ):
                            return True

        own_nodes, nested_scopes = local_nodes_and_nested_scopes(enclosing_fn)
        forbidden_names: set[str] = set()
        for node in own_nodes:
            if isinstance(node, SCOPE_DECLARATION_NODES):
                forbidden_names.update(node.names)
        for nested in nested_scopes:
            for inner in ast.walk(nested):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
                    forbidden_names.add(inner.id)

        worklist = [assigned_var]
        checked: set[str] = set()
        while worklist:
            var = worklist.pop()
            if var in checked:
                continue
            if var in forbidden_names:
                return False
            checked.add(var)
            for node in own_nodes:
                if not (
                    isinstance(node, ast.Name)
                    and node.id == var
                    and isinstance(node.ctx, ast.Load)
                ):
                    continue
                use_parent = parent_index.get(node)
                use_around = parent_index.get(use_parent) if use_parent is not None else None
                if self._expr_asks_other(
                    module, node, use_parent, use_around, indexed, deleted
                ):
                    continue
                match use_parent:
                    case ast.Call(
                        func=ast.Name(id="isinstance"),
                        args=[checked_arg, _],
                        keywords=[],
                    ) if checked_arg is node:
                        continue
                    case ast.Assign(targets=[ast.Name(id=alias)], value=v) if v is node:
                        worklist.append(alias)
                    case ast.AnnAssign(target=ast.Name(id=alias), value=v) if v is node:
                        worklist.append(alias)
                    case ast.keyword(arg=str() as field_name, value=v) if (
                        allow_dataclass_store
                        and v is node
                        and isinstance(use_around, ast.Call)
                        and isinstance(parent_index.get(use_around), ast.Return)
                    ):
                        encl_cls = parent_index.get(enclosing_fn)
                        is_cls_ctor = (
                            isinstance(encl_cls, ast.ClassDef)
                            and any(
                                isinstance(dec, ast.Name) and dec.id == "classmethod"
                                for dec in enclosing_fn.decorator_list
                            )
                            and isinstance(use_around.func, ast.Name)
                            and bool(enclosing_fn.args.posonlyargs or enclosing_fn.args.args)
                            and use_around.func.id
                            == (*enclosing_fn.args.posonlyargs, *enclosing_fn.args.args)[0].arg
                        )
                        if is_cls_ctor and isinstance(encl_cls, ast.ClassDef):
                            if self._frozen_dataclass_field_asks_other(
                                module, encl_cls, field_name, indexed, deleted
                            ):
                                continue
                        return False
                    case _:
                        return False
        return True

    def _private_helper_return_asks_other(
        self,
        module: ParsedModule,
        read: ast.expr,
        parent: ast.AST | None,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
    ) -> bool:
        """When a private top-level helper `_helper(...)` returns `vars(x)` and is never
        imported outside `module` or referenced except by direct calls in `module`, trace
        every call site in `module` (including storage into a frozen dataclass field)."""

        if not (isinstance(parent, ast.Return) and parent.value is read):
            return False
        parents = module.syntax_index.parent_index
        helper_fn = self._enclosing_function(module, read)
        if (
            not isinstance(helper_fn, ast.FunctionDef)
            or parents.get(helper_fn) is not module.module
            or not helper_fn.name.startswith("_")
        ):
            return False
        helper_name = helper_fn.name
        for scanned in self.snapshot.module_set:
            if scanned.module_name == module.module_name:
                continue
            if helper_name not in scanned.source and "*" not in scanned.source:
                continue
            for stmt in scanned.module.body:
                match stmt:
                    case ast.ImportFrom(module=mod_name, names=aliases, level=0) if (
                        mod_name == module.module_name
                    ):
                        if any(alias.name in (helper_name, "*") for alias in aliases):
                            return False
        call_sites: list[ast.Call] = []
        for node in ast.walk(module.module):
            if not (isinstance(node, ast.Name) and node.id == helper_name):
                continue
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                return False
            if isinstance(node.ctx, ast.Load):
                node_parent = parents.get(node)
                if isinstance(node_parent, ast.Call) and node_parent.func is node:
                    call_sites.append(node_parent)
                else:
                    return False
        for call in call_sites:
            call_parent = parents.get(call)
            call_around = None if call_parent is None else parents.get(call_parent)
            if self._expr_asks_other(module, call, call_parent, call_around, indexed, deleted):
                continue
            assigned_var: str | None = None
            binding_stmt: ast.AST | None = None
            match call_parent:
                case ast.Assign(targets=[ast.Name(id=var_name)], value=v) if v is call:
                    assigned_var = var_name
                    binding_stmt = call_parent
                case ast.AnnAssign(target=ast.Name(id=var_name), value=v) if v is call:
                    assigned_var = var_name
                    binding_stmt = call_parent
            if assigned_var is None or binding_stmt is None:
                return False
            caller_fn = self._enclosing_function(module, binding_stmt)
            if caller_fn is None:
                return False
            if not self._local_var_asks_other(
                module,
                caller_fn,
                assigned_var,
                binding_stmt,
                indexed,
                deleted,
                allow_dataclass_store=True,
            ):
                return False
        return True

    def asks_another_key(
        self,
        module: ParsedModule,
        read: ast.expr,
        parent: ast.AST | None,
        around: ast.AST | None,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
    ) -> bool:
        """Whether the read asks only for keys no deleted name can be: one
        constant key that is not deleted (`ns["k"]`, `ns.get("k")`, `"k" in ns`, or
        `"k" in {name for ... in ns}`, which collects the names to ask the same),
        `self.<attribute>` whose every write builds a text with a constant
        prefix or suffix no deleted name has, `cls.<ATTR>` / `mcs.<ATTR>` constant
        class strings, a local the function binds once to such a text
        (`local_text_avoids`), a private top-level `return vars(x)` helper whose
        every call site only queries keys disjoint from `deleted`, or a name that
        only holds what the read class's own annotations declare (`OwnAnnotationKeys`)
        while the class losing the members annotates none of them."""

        if self._expr_asks_other(module, read, parent, around, indexed, deleted):
            return True

        if self._private_helper_return_asks_other(module, read, parent, indexed, deleted):
            return True

        # Local variable binding inside a function (`ns = vars(x)` or
        # `ns = vars(x) if cond else {}`): if every load of `ns` (and any local
        # alias `ns2 = ns`) only queries keys disjoint from `deleted`, and nothing
        # captures or exports it, deleting `deleted` cannot change what the read
        # observes.
        assigned_var: str | None = None
        binding_stmt: ast.AST | None = None
        match parent:
            case ast.Assign(targets=[ast.Name(id=var_name)], value=value) if value is read:
                assigned_var = var_name
                binding_stmt = parent
            case ast.AnnAssign(target=ast.Name(id=var_name), value=value) if value is read:
                assigned_var = var_name
                binding_stmt = parent
            case ast.IfExp(body=branch_body, orelse=branch_else) if (
                branch_body is read or branch_else is read
            ):
                match around:
                    case ast.Assign(targets=[ast.Name(id=var_name)], value=value) if value is parent:
                        assigned_var = var_name
                        binding_stmt = around
                    case ast.AnnAssign(target=ast.Name(id=var_name), value=value) if value is parent:
                        assigned_var = var_name
                        binding_stmt = around
        if assigned_var is None or binding_stmt is None:
            return False

        parent_index = module.syntax_index.parent_index
        cursor: ast.AST | None = binding_stmt
        enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        while cursor is not None:
            if isinstance(cursor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                enclosing_fn = cursor
                break
            if isinstance(cursor, (ast.ClassDef, ast.Module)):
                return False
            cursor = parent_index.get(cursor)
        if enclosing_fn is None:
            return False

        return self._local_var_asks_other(
            module, enclosing_fn, assigned_var, binding_stmt, indexed, deleted
        )

    def own_annotations(self, indexed: CompactIndexedClass) -> frozenset[str] | None:
        """The names `indexed`'s own body annotates, or None when the body also
        spells `__annotations__` or `__annotate__` and so may set others."""

        module = self.snapshot.parsed_module_for_source_path(indexed.file_path)
        for node in ast.walk(module.module):
            if (
                isinstance(node, ast.ClassDef)
                and node.name == indexed.simple_name
                and indexed.line in (node.lineno, *(decorator.lineno for decorator in node.decorator_list))
            ):
                if any(
                    isinstance(inner, ast.Name) and inner.id in ANNOTATION_SLOTS
                    or isinstance(inner, ast.Attribute) and inner.attr in ANNOTATION_SLOTS
                    or isinstance(inner, ast.Constant) and inner.value in ANNOTATION_SLOTS
                    for inner in ast.walk(node)
                ):
                    return None
                return frozenset(
                    statement.target.id
                    for statement in node.body
                    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
                )
        return None

    def resolves_annotations_only(self, module: ParsedModule, read: ast.expr, deleted: frozenset[str]) -> bool:
        """The namespace only becomes `localns` of `get_type_hints`, directly or
        merged through `dict(...)` and `|`, so it answers only names annotations
        spell: no deleted name is one of them."""

        return (
            namespace_feeds_get_type_hints_localns(read, module.syntax_index.parent_index)
            and deleted.isdisjoint(self.snapshot.module_set.fact(AnnotationNames).names)
        )

    NON_STRING_BUILTINS: ClassVar[frozenset[str]] = frozenset(
        {"int", "float", "bool", "bytes", "None"}
    )
    NON_TYPE_DECORATORS: ClassVar[frozenset[str]] = frozenset(
        {"classmethod", "staticmethod", "property", "abstractmethod", "override", "cached_property"}
    )

    def _class_symbol(self, module: ParsedModule, node: ast.ClassDef) -> str | None:
        lines = (node.lineno, *(decorator.lineno for decorator in node.decorator_list))
        for indexed in self.snapshot.class_overlap_verdicts.class_index.classes_by_symbol.values():
            if (
                indexed.file_path == module.file_path
                and indexed.simple_name == node.name
                and indexed.line in lines
            ):
                return indexed.symbol
        return None

    def _class_node(self, indexed: CompactIndexedClass) -> ast.ClassDef | None:
        module = self.snapshot.parsed_module_for_source_path(indexed.file_path)
        for node in ast.walk(module.module):
            if (
                isinstance(node, ast.ClassDef)
                and node.name == indexed.simple_name
                and indexed.line
                in (node.lineno, *(decorator.lineno for decorator in node.decorator_list))
            ):
                return node
        return None

    @classmethod
    def _is_non_string_annotation(cls, annotation: ast.expr | None) -> bool:
        match annotation:
            case ast.Name(id=name):
                return name in cls.NON_STRING_BUILTINS
            case ast.Constant(value=None):
                return True
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                return cls._is_non_string_annotation(left) and cls._is_non_string_annotation(right)
        return False

    @classmethod
    def non_string_value(cls, module: ParsedModule, value: ast.expr) -> bool:
        """Whether `value` is provably never a `str` (so it can never match a deleted
        class-namespace identifier key)."""

        match value:
            case ast.Constant(value=constant):
                return not isinstance(constant, str)
            case ast.UnaryOp(op=ast.UAdd() | ast.USub() | ast.Invert() | ast.Not()):
                return True
            case ast.Name(id=name):
                parents = module.syntax_index.parent_index
                scope: ast.AST | None = parents.get(value)
                while scope is not None and not isinstance(
                    scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ):
                    scope = parents.get(scope)
                if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return False
                arguments = scope.args
                annotations = [
                    argument.annotation
                    for argument in (
                        *arguments.posonlyargs,
                        *arguments.args,
                        *arguments.kwonlyargs,
                    )
                    if argument.arg == name
                ]
                if not annotations or not all(
                    cls._is_non_string_annotation(annotation) for annotation in annotations
                ):
                    return False
                return not any(
                    isinstance(node, ast.Name)
                    and node.id == name
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    for node in ast.walk(scope)
                )
        return False

    @staticmethod
    def _self_alias_class(module: ParsedModule, receiver: ast.Name) -> ast.ClassDef | None:
        """When `receiver` is a closure-captured alias bound once to `self` in an enclosing
        method (`fake = self`), return that enclosing method's `ClassDef`."""

        parents = module.syntax_index.parent_index
        scope: ast.AST | None = parents.get(receiver)
        while scope is not None:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stores = [
                    node
                    for node in ast.walk(scope)
                    if isinstance(node, ast.Name)
                    and node.id == receiver.id
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                ]
                if len(stores) == 1:
                    assigned = parents.get(stores[0])
                    if (
                        isinstance(assigned, ast.Assign)
                        and assigned.targets == [stores[0]]
                        and isinstance(assigned.value, ast.Name)
                        and assigned.value.id == "self"
                    ):
                        enclosing = AttributeWriteIndex.enclosing_class(module, assigned)
                        if enclosing is not None:
                            return enclosing
                    return None
                if stores:
                    return None
            scope = parents.get(scope)
        return None

    def _write_receiver_outside_universe(
        self, entry: AttributeWrite, owner_mro_universe: frozenset[str] | None
    ) -> bool:
        if owner_mro_universe is None:
            return False
        if entry.is_self_write and entry.enclosing_class is not None:
            other_symbol = self._class_symbol(entry.module, entry.enclosing_class)
            return other_symbol is not None and other_symbol not in owner_mro_universe
        if isinstance(entry.receiver, ast.Name):
            alias_owner = self._self_alias_class(entry.module, entry.receiver)
            if alias_owner is not None:
                other_symbol = self._class_symbol(entry.module, alias_owner)
                return other_symbol is not None and other_symbol not in owner_mro_universe
        return False

    def _write_value_avoids(self, entry: AttributeWrite, deleted: frozenset[str]) -> bool:
        if entry.value is None:
            return False
        return self.text_avoids(entry.value, deleted) or self.non_string_value(
            entry.module, entry.value
        )

    def keys_avoid(self, module: ParsedModule, read: ast.expr, attribute: str, deleted: frozenset[str]) -> bool:
        """Every write of `attribute` that can reach the reading class's `self` writes a key
        provably disjoint from `deleted` (either a formatted text whose prefix/suffix avoids
        `deleted`, or a non-`str` value), and writes on unrelated classes' `self` or
        `self`-aliases cannot affect it."""

        owner = AttributeWriteIndex.enclosing_class(module, read)
        if owner is None:
            return False
        entries = self.snapshot.module_set.fact(AttributeWriteIndex).writes_by_attribute.get(
            attribute, ()
        )
        if not entries:
            return False
        owner_symbol = self._class_symbol(module, owner)
        owner_mro_universe = (
            None
            if owner_symbol is None
            else self.snapshot.class_overlap_verdicts.mro_universe_for_family(owner_symbol)
        )
        saw_owner_write = False
        for entry in entries:
            is_same_owner = (
                entry.module.file_path == module.file_path
                and entry.enclosing_class is owner
                and entry.is_self_write
            )
            if is_same_owner:
                saw_owner_write = True
                if not self._write_value_avoids(entry, deleted):
                    return False
                continue
            if self._write_receiver_outside_universe(entry, owner_mro_universe):
                continue
            if self._write_value_avoids(entry, deleted):
                continue
            return False
        return saw_owner_write

    _ENUM_BASE_SYMBOLS: ClassVar[frozenset[str]] = frozenset(
        kind.qualified_name for kind in PythonEnumBaseKind
    ) | frozenset({"enum.ReprEnum"})
    _ENUM_BASE_NAMES: ClassVar[frozenset[str]] = frozenset(
        symbol.rsplit(".", 1)[-1] for symbol in _ENUM_BASE_SYMBOLS
    )
    _BUILTIN_VALUE_BASE_SYMBOLS: ClassVar[frozenset[str]] = frozenset(
        {
            "builtins.bool",
            "builtins.int",
            "builtins.float",
            "builtins.complex",
            "builtins.str",
            "builtins.bytes",
            "builtins.bytearray",
            "builtins.tuple",
            "builtins.list",
            "builtins.dict",
            "builtins.set",
            "builtins.frozenset",
            "typing.Protocol",
            "typing_extensions.Protocol",
        }
    )

    def _is_enum_class(self, indexed_cls: CompactIndexedClass) -> bool:
        if indexed_cls.enum_declaration.identity_reasons:
            return True
        class_index = self.snapshot.class_overlap_verdicts.class_index
        classes = class_index.classes_by_symbol
        seen: set[str] = set()
        stack: list[CompactIndexedClass] = [indexed_cls]
        while stack:
            current = stack.pop()
            if current.symbol in seen:
                continue
            seen.add(current.symbol)
            for base_symbol in current.resolved_base_symbols:
                if base_symbol in self._ENUM_BASE_SYMBOLS:
                    return True
                parent_cls = classes.get(base_symbol)
                if parent_cls is not None:
                    stack.append(parent_cls)
            for base_name in current.declared_base_names:
                if base_name.rsplit(".", 1)[-1] in self._ENUM_BASE_NAMES:
                    return True
        return False

    def _is_enum_member_expr(self, module: ParsedModule, value: ast.expr) -> bool:
        match value:
            case ast.Attribute(value=owner_expr, attr=attr_name) if not attr_name.startswith("_"):
                pass
            case _:
                return False
        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            module, owner_expr, line=value.lineno
        )
        if witness is None:
            return False
        enum_cls = self.snapshot.class_overlap_verdicts.class_index.classes_by_symbol.get(
            witness.qualified_name
        )
        if enum_cls is None or not self._is_enum_class(enum_cls):
            return False
        if attr_name in enum_cls.method_names:
            return False
        enum_node = self._class_node(enum_cls)
        if enum_node is None:
            return False
        for stmt in enum_node.body:
            match stmt:
                case ast.ClassDef(name=nested_name) if nested_name == attr_name:
                    return False
                case ast.Assign(targets=targets) if any(
                    isinstance(t, ast.Name) and t.id == attr_name for t in targets
                ):
                    return True
                case ast.AnnAssign(target=ast.Name(id=bound_name)) if bound_name == attr_name:
                    return True
        return False

    def _is_provably_non_type_value(self, module: ParsedModule, value: ast.expr) -> bool:
        match value:
            case ast.Constant() | ast.Tuple() | ast.List() | ast.Set() | ast.Dict():
                return True
            case ast.Attribute():
                return self._is_enum_member_expr(module, value)
        return False

    def _concrete_non_enum_dataclass(
        self, module: ParsedModule, target_expr: ast.expr
    ) -> CompactIndexedClass | None:
        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            module, target_expr, line=target_expr.lineno
        )
        if witness is None:
            return None
        class_index = self.snapshot.class_overlap_verdicts.class_index
        classes = class_index.classes_by_symbol
        target_cls = classes.get(witness.qualified_name)
        if (
            target_cls is None
            or not target_cls.dataclass_declaration.generates_construction
            or self._is_enum_class(target_cls)
        ):
            return None
        seen: set[str] = set()
        stack: list[CompactIndexedClass] = [target_cls]
        while stack:
            current = stack.pop()
            if current.symbol in seen:
                continue
            seen.add(current.symbol)
            if current.metaclass_names or "__subclasshook__" in current.member_binding_names:
                return None
            for base_symbol in current.resolved_base_symbols:
                if (
                    base_symbol in self._ENUM_BASE_SYMBOLS
                    or base_symbol in self._BUILTIN_VALUE_BASE_SYMBOLS
                ):
                    return None
                parent_cls = classes.get(base_symbol)
                if parent_cls is not None:
                    stack.append(parent_cls)
        return target_cls

    def deleted_are_non_types(
        self, indexed: CompactIndexedClass, deleted: frozenset[str]
    ) -> bool:
        """Whether every member in `deleted` on `indexed` is a plain/standard-decorated
        function/method/property, literal constant/container, resolved Enum member, or
        absent from a straight-line class body (e.g. a newly hoisted step method name),
        so never `isinstance(..., type)` or an instance of an unrelated concrete dataclass."""

        node = self._class_node(indexed)
        if node is None or not deleted:
            return False
        declaring_module = self.snapshot.parsed_module_for_source_path(indexed.file_path)
        matched: set[str] = set()
        has_dynamic_body = False
        for statement in node.body:
            match statement:
                case ast.FunctionDef(name=name, decorator_list=decorators) | ast.AsyncFunctionDef(
                    name=name, decorator_list=decorators
                ) if name in deleted:
                    for decorator in decorators:
                        match decorator:
                            case ast.Name(id=dec_name) | ast.Attribute(attr=dec_name) if (
                                dec_name in self.NON_TYPE_DECORATORS
                            ):
                                continue
                            case _:
                                return False
                    matched.add(name)
                case ast.ClassDef(name=name) if name in deleted:
                    return False
                case ast.Assign(targets=targets, value=value):
                    hit = [
                        target.id
                        for target in targets
                        if isinstance(target, ast.Name) and target.id in deleted
                    ]
                    if hit:
                        if self._is_provably_non_type_value(declaring_module, value):
                            matched.update(hit)
                        else:
                            return False
                case ast.AnnAssign(target=ast.Name(id=name), value=value) if name in deleted:
                    if value is not None and self._is_provably_non_type_value(
                        declaring_module, value
                    ):
                        matched.add(name)
                    else:
                        return False
                case (
                    ast.If()
                    | ast.For()
                    | ast.AsyncFor()
                    | ast.While()
                    | ast.With()
                    | ast.AsyncWith()
                    | ast.Try()
                    | ast.TryStar()
                    | ast.Match()
                    | ast.Import()
                    | ast.ImportFrom()
                ):
                    has_dynamic_body = True
        return matched == deleted or not has_dynamic_body

    def _isinstance_target_excludes_non_types(
        self, module: ParsedModule, target_expr: ast.expr
    ) -> bool:
        match target_expr:
            case ast.Name(id="type"):
                witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
                    module, target_expr, line=target_expr.lineno
                )
                return witness is None or witness.qualified_name == "builtins.type"
            case ast.Name() | ast.Attribute():
                return self._concrete_non_enum_dataclass(module, target_expr) is not None
        return False

    def _is_isinstance_non_type_filter(
        self, module: ParsedModule, expr: ast.expr, var_name: str
    ) -> bool:
        match expr:
            case ast.Call(
                func=ast.Name(id="isinstance"),
                args=[ast.Name(id=checked), target_expr],
                keywords=[],
            ) if checked == var_name:
                return self._isinstance_target_excludes_non_types(module, target_expr)
            case ast.BoolOp(op=ast.And(), values=values):
                return any(
                    self._is_isinstance_non_type_filter(module, value, var_name)
                    for value in values
                )
        return False

    def _skips_non_types(
        self, module: ParsedModule, test: ast.expr, var_name: str
    ) -> bool:
        match test:
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return self._is_isinstance_non_type_filter(module, operand, var_name)
            case ast.BoolOp(op=ast.Or(), values=values):
                return any(
                    self._skips_non_types(module, value, var_name) for value in values
                )
        return False

    @classmethod
    def _worklist_only_feeds_type_filtered_pop(
        cls,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        parents: dict[ast.AST, ast.AST],
        worklist: str,
        loop: ast.While,
        pop_assign: ast.Assign,
    ) -> bool:
        for node in ast.walk(scope):
            if not (isinstance(node, ast.Name) and node.id == worklist):
                continue
            parent = parents.get(node)
            if isinstance(node.ctx, ast.Store):
                match parent:
                    case ast.Assign(targets=[target], value=ast.List(elts=[])) if target is node:
                        continue
                    case ast.AnnAssign(target=target, value=ast.List(elts=[])) if target is node:
                        continue
                return False
            if parent is loop and loop.test is node:
                continue
            match parent:
                case ast.Attribute(value=target, attr="pop") if target is node:
                    call = parents.get(parent)
                    if (
                        isinstance(call, ast.Call)
                        and call.func is parent
                        and not call.args
                        and not call.keywords
                        and parents.get(call) is pop_assign
                        and pop_assign.value is call
                    ):
                        continue
                case ast.Attribute(value=target, attr="extend" | "append") if target is node:
                    call = parents.get(parent)
                    if (
                        isinstance(call, ast.Call)
                        and call.func is parent
                        and isinstance(parents.get(call), ast.Expr)
                    ):
                        continue
            return False
        return True

    def values_filtered_to_types(
        self,
        module: ParsedModule,
        read: ast.expr,
        parent: ast.AST | None,
        around: ast.AST | None,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
    ) -> bool:
        """`vars(X).values()` / `X.__dict__.values()` or `.items()` feeds only a loop,
        comprehension, or worklist that filters values via `isinstance(v, type)` or
        `isinstance(v, ConcreteDataclass)`, and every deleted member is a non-type
        method, property, literal constant/container, or Enum member."""

        iter_kind: str = ""
        match parent, around:
            case (
                ast.Attribute(value=target, attr=("values" | "items") as kind),
                ast.Call(func=func, args=[], keywords=[]),
            ) if target is read and func is parent:
                iter_kind = kind
            case _:
                return False
        if not self.deleted_are_non_types(indexed, deleted):
            return False
        parents = module.syntax_index.parent_index
        enclosing = parents.get(around)
        if iter_kind == "items":
            match enclosing:
                case ast.For(
                    target=ast.Tuple(elts=[ast.Name(), ast.Name(id=elem)]),
                    iter=iterated,
                    body=[ast.If(test=test, body=[ast.Continue()], orelse=[]), *_],
                ) if iterated is around:
                    return self._skips_non_types(module, test, elem)
                case ast.comprehension(
                    target=ast.Tuple(elts=[ast.Name(), ast.Name(id=elem)]),
                    iter=iterated,
                    ifs=[first_if, *_],
                ) if iterated is around:
                    return self._is_isinstance_non_type_filter(module, first_if, elem)
            return False
        match enclosing:
            case ast.For(
                target=ast.Name(id=elem),
                iter=iterated,
                body=[ast.If(test=test, body=[ast.Continue()], orelse=[]), *_],
            ) if iterated is around:
                return self._skips_non_types(module, test, elem)
            case ast.comprehension(
                target=ast.Name(id=elem),
                iter=iterated,
                ifs=[first_if, *_],
            ) if iterated is around:
                return self._is_isinstance_non_type_filter(module, first_if, elem)
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=worklist), attr="extend"),
                args=[arg],
                keywords=[],
            ) if arg is around and isinstance(parents.get(enclosing), ast.Expr):
                scope: ast.AST | None = parents.get(enclosing)
                loop: ast.While | None = None
                while scope is not None and not isinstance(
                    scope, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    if isinstance(scope, ast.While) and isinstance(scope.test, ast.Name) and scope.test.id == worklist:
                        loop = scope
                    scope = parents.get(scope)
                if (
                    loop is None
                    or not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
                    or len(loop.body) < 2
                ):
                    return False
                match loop.body[0], loop.body[1]:
                    case (
                        ast.Assign(
                            targets=[ast.Name(id=elem)],
                            value=ast.Call(
                                func=ast.Attribute(value=ast.Name(id=popped), attr="pop"),
                                args=[],
                                keywords=[],
                            ),
                        ) as pop_assign,
                        ast.If(test=test, body=[ast.Continue()], orelse=[]),
                    ) if popped == worklist and self._skips_non_types(module, test, elem):
                        return self._worklist_only_feeds_type_filtered_pop(
                            scope, parents, worklist, loop, pop_assign
                        )
        return False

    @staticmethod
    def _is_pure_type_hints_assert_body(statements: list[ast.stmt]) -> tuple[bool, bool]:
        """Returns `(all_pure, saw_type_hints_assert)` for a loop body that only unwraps
        members and asserts `get_type_hints(...)` with no mutations, returns, or other calls."""

        saw_assert = False
        allowed_calls = frozenset({"get_type_hints", "isfunction"})
        for statement in statements:
            match statement:
                case ast.Pass():
                    continue
                case ast.Assign(targets=[ast.Name()], value=value):
                    if any(isinstance(inner, ast.Call) for inner in ast.walk(value)):
                        return False, False
                case ast.Match(subject=ast.Name(), cases=cases):
                    for case in cases:
                        if case.guard is not None:
                            return False, False
                        ok, inner_assert = NamespaceReaders._is_pure_type_hints_assert_body(
                            case.body
                        )
                        if not ok:
                            return False, False
                        saw_assert = saw_assert or inner_assert
                case ast.If(test=test, body=body, orelse=orelse):
                    for inner in ast.walk(test):
                        if isinstance(inner, ast.Call):
                            match inner.func:
                                case ast.Name(id=fn) | ast.Attribute(attr=fn) if fn in allowed_calls:
                                    continue
                                case _:
                                    return False, False
                    ok_body, body_assert = NamespaceReaders._is_pure_type_hints_assert_body(body)
                    ok_else, else_assert = NamespaceReaders._is_pure_type_hints_assert_body(orelse)
                    if not (ok_body and ok_else):
                        return False, False
                    saw_assert = saw_assert or body_assert or else_assert
                case ast.Assert(test=ast.Call(func=ast.Name(id="get_type_hints") | ast.Attribute(attr="get_type_hints")), msg=msg):
                    if msg is not None and any(isinstance(inner, ast.Call) for inner in ast.walk(msg)):
                        return False, False
                    saw_assert = True
                case _:
                    return False, False
        return True, saw_assert

    def checks_mro_membership_only(
        self,
        module: ParsedModule,
        read: ast.expr,
        parent: ast.AST | None,
        around: ast.AST | None,
        indexed: CompactIndexedClass,
        deleted: frozenset[str],
        *,
        preserved_on_ancestor: frozenset[str] = frozenset(),
    ) -> bool:
        """`any(k in base.__dict__ for base in X.__mro__)` tests membership across the
        whole MRO. When every deleted member is already bound by a strict ancestor of
        `indexed`, any MRO containing `indexed` also contains that ancestor, so the
        membership result is identical before and after deletion."""

        if not deleted:
            return False
        match parent, around:
            case (
                ast.Compare(ops=[ast.In()], comparators=[target]),
                ast.GeneratorExp(
                    elt=elt,
                    generators=[
                        ast.comprehension(
                            target=ast.Name(id=loop_var),
                            iter=ast.Attribute(attr="__mro__"),
                            ifs=[],
                            is_async=0,
                        )
                    ],
                ),
            ) if target is read and elt is parent:
                pass
            case _:
                return False
        receivers = NamespaceReads.receiver(read)
        if not (
            len(receivers) == 1
            and isinstance(receivers[0], ast.Name)
            and receivers[0].id == loop_var
        ):
            return False
        call = module.syntax_index.parent_index.get(around)
        match call:
            case ast.Call(
                func=ast.Name(id="any"),
                args=[arg],
                keywords=[],
            ) if arg is around:
                pass
            case _:
                return False
        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            module, call.func, line=call.lineno
        )
        if witness is not None and witness.qualified_name != "builtins.any":
            return False
        class_index = self.snapshot.class_overlap_verdicts.class_index
        classes = class_index.classes_by_symbol
        ancestors = class_index.ancestor_symbols(indexed.symbol)
        return all(
            name in preserved_on_ancestor
            or any(
                name in classes[anc].member_binding_names
                for anc in ancestors
                if anc in classes
            )
            for name in deleted
        )

    def asserts_type_hints_only(
        self,
        module: ParsedModule,
        read: ast.expr,
        parent: ast.AST | None,
        around: ast.AST | None,
    ) -> bool:
        """`for name, member in vars(cls).items(): ... assert get_type_hints(callback)`
        only checks that existing members' annotations resolve, with no side effects,
        counts, or return values that deleting a member from `vars(cls)` can break."""

        match parent, around:
            case (
                ast.Attribute(value=target, attr="items"),
                ast.Call(func=func, args=[], keywords=[]),
            ) if target is read and func is parent:
                pass
            case _:
                return False
        loop = module.syntax_index.parent_index.get(around)
        match loop:
            case ast.For(
                target=ast.Tuple(elts=[ast.Name(), ast.Name()]),
                iter=iterated,
                body=body,
                orelse=[],
            ) if iterated is around:
                ok, saw_assert = self._is_pure_type_hints_assert_body(body)
                return ok and saw_assert
        return False

    def local_text_avoids(self, module: ParsedModule, read: ast.expr, name: str, deleted: frozenset[str]) -> bool:
        """The key is a local of the function the read stands in, bound there once,
        to a text with a constant prefix or suffix no deleted name has:
        `name = f"action_{declared}"`, then `name in base.__dict__`. A parameter, a
        second binding, or a comprehension around the read binding the name is not
        that local."""

        parents = module.syntax_index.parent_index
        scope: ast.AST | None = parents.get(read)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if isinstance(scope, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(
                isinstance(bound, ast.Name) and bound.id == name
                for generator in scope.generators
                for bound in ast.walk(generator.target)
            ):
                return False
            scope = parents.get(scope)
        if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        arguments = scope.args
        if any(
            argument.arg == name
            for argument in (
                *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ) or any(
            isinstance(node, SCOPE_DECLARATION_NODES) and name in node.names for node in ast.walk(scope)
        ):
            return False
        stores = [
            node for node in ast.walk(scope)
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
        ]
        if len(stores) != 1:
            return False
        match parents.get(stores[0]):
            case ast.Assign(targets=[target], value=value) if target is stores[0]:
                return self.text_avoids(value, deleted)
        return False

    def private_param_avoids(
        self,
        module: ParsedModule,
        read: ast.expr,
        name: str,
        deleted: frozenset[str],
    ) -> bool:
        """The key is an unmutated parameter of a top-level private helper
        (`def _helper(..., attr: str)`), never referenced outside `module`, never
        escaped or dynamically looked up by name, and every direct call passes a
        string expression disjoint from `deleted`."""

        parents = module.syntax_index.parent_index
        scope: ast.AST | None = parents.get(read)
        while scope is not None and not isinstance(
            scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        ):
            if isinstance(
                scope, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ) and any(
                isinstance(bound, ast.Name) and bound.id == name
                for generator in scope.generators
                for bound in ast.walk(generator.target)
            ):
                return False
            scope = parents.get(scope)
        if (
            not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
            or parents.get(scope) is not module.module
            or not scope.name.startswith("_")
            or scope.name.startswith("__")
            or scope.decorator_list
            or scope.args.vararg is not None
            or scope.args.kwarg is not None
        ):
            return False

        positional = (*scope.args.posonlyargs, *scope.args.args)
        pos_index: int | None = next(
            (idx for idx, arg in enumerate(positional) if arg.arg == name), None
        )
        kw_index: int | None = next(
            (idx for idx, arg in enumerate(scope.args.kwonlyargs) if arg.arg == name), None
        )
        accepts_keyword = (
            kw_index is not None
            or any(arg.arg == name for arg in scope.args.args)
        )
        if pos_index is None and kw_index is None:
            return False

        default_expr: ast.expr | None = None
        if pos_index is not None:
            default_offset = len(positional) - len(scope.args.defaults)
            if pos_index >= default_offset:
                default_expr = scope.args.defaults[pos_index - default_offset]
        elif kw_index is not None:
            default_expr = scope.args.kw_defaults[kw_index]

        for node in ast.walk(scope):
            if node is scope:
                continue
            match node:
                case ast.Name(id=ident, ctx=ast.Store() | ast.Del()) if ident == name:
                    return False
                case ast.Global(names=names) | ast.Nonlocal(names=names) if name in names:
                    return False
                case (
                    ast.ExceptHandler(name=bound)
                    | ast.MatchAs(name=bound)
                    | ast.MatchStar(name=bound)
                    | ast.MatchMapping(rest=bound)
                    | ast.FunctionDef(name=bound)
                    | ast.AsyncFunctionDef(name=bound)
                    | ast.ClassDef(name=bound)
                ) if bound == name:
                    return False
                case ast.alias(name=alias_name, asname=asname) if (
                    (asname or alias_name.split(".", 1)[0]) == name
                ):
                    return False

        helper_name = scope.name
        for other in self.snapshot.parsed_modules:
            if other.file_path == module.file_path:
                continue
            if helper_name not in other.source:
                continue
            for node in ast.walk(other.module):
                match node:
                    case ast.Name(id=ident) if ident == helper_name:
                        return False
                    case ast.Attribute(attr=attr) if attr == helper_name:
                        return False
                    case ast.alias(name=alias_name, asname=asname) if (
                        alias_name == helper_name or asname == helper_name
                    ):
                        return False
                    case ast.Constant(value=val) if val == helper_name:
                        return False

        def arg_avoids(expr: ast.expr) -> bool:
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                return expr.value not in deleted
            return self.text_avoids(expr, deleted)

        for node in ast.walk(module.module):
            if node is scope:
                continue
            match node:
                case ast.Attribute(attr=attr) if attr == helper_name:
                    return False
                case ast.Constant(value=val) if val == helper_name:
                    return False
                case (
                    ast.FunctionDef(name=bound)
                    | ast.AsyncFunctionDef(name=bound)
                    | ast.ClassDef(name=bound)
                    | ast.ExceptHandler(name=bound)
                    | ast.MatchAs(name=bound)
                    | ast.MatchStar(name=bound)
                    | ast.MatchMapping(rest=bound)
                ) if bound == helper_name:
                    return False
                case ast.alias(name=alias_name, asname=asname) if (
                    (asname or alias_name.split(".", 1)[0]) == helper_name
                ):
                    return False
                case ast.Name(id=ident, ctx=ast.Store() | ast.Del()) if ident == helper_name:
                    return False
                case ast.Name(id=ident, ctx=ast.Load()) if ident == helper_name:
                    call = parents.get(node)
                    if not isinstance(call, ast.Call) or call.func is not node:
                        return False
                    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
                        kw.arg is None for kw in call.keywords
                    ):
                        return False
                    passed: ast.expr | None = None
                    if pos_index is not None and pos_index < len(call.args):
                        passed = call.args[pos_index]
                    elif accepts_keyword:
                        for kw in call.keywords:
                            if kw.arg == name:
                                passed = kw.value
                                break
                    if passed is None:
                        passed = default_expr
                    if passed is None or not arg_avoids(passed):
                        return False
        return True

    @staticmethod
    def text_avoids(value: ast.expr, deleted: frozenset[str]) -> bool:
        return CreationReads.joined_str_avoids(value, deleted)


@dataclass(frozen=True)
class MemberDeletionCreationProof(ClassCreationProof):
    """Deleting restated members leaves the class's creation unchanged: its order
    stays, and only creation code reading its own namespace can see them go."""

    bases_modified: bool = False
    changed_direct_bases: frozenset[str] = frozenset()
    bases_only_replaced_in_place: bool = False

    def reads(self, code: CreationCode, roles: dict[str, Role]) -> CreationReads:
        return MemberDeletionReads(self, code, roles)

    def bases_unchanged(self) -> bool:
        return not self.bases_modified

    def changed_direct_bases_for_membership(self) -> frozenset[str] | None:
        return self.changed_direct_bases


@dataclass
class MemberDeletionReads(OrderPreservingReads):
    """One creation function's reads, judged against the deleted members."""

    proof: MemberDeletionCreationProof

    @property
    def unproved(self) -> str:
        return f"NRA needs a proof that deleting {self.proof.owner_name} leaves it unchanged"

    def _replaced_base_declares_key(self, key: str) -> bool:
        verdicts = self.proof.snapshot.class_overlap_verdicts
        for symbol in self.proof.changed_direct_bases:
            if symbol not in verdicts.bodies.declarations_by_symbol:
                return True
            if key in verdicts.bodies.declarations_of(symbol):
                return True
        return False

    def require_base(self, node: ast.Name, parent: ast.AST | None) -> None:
        if self.proof.bases_unchanged() or self.proof.bases_only_replaced_in_place:
            match parent:
                case ast.Call(
                    func=ast.Name(id="getattr" | "hasattr"),
                    args=[value, key_expr, *_],
                ) if value is node:
                    attr = self._resolved_constant_str(key_expr)
                    if (
                        attr is not None
                        and attr not in INTROSPECTION
                        and attr not in self.proof.moved
                    ):
                        return
                case ast.Attribute(value=value, attr="__dict__", ctx=ast.Load()) if (
                    value is node
                ):
                    dict_parent = self.parents.get(parent)
                    key_expr: ast.expr | None = None
                    match dict_parent:
                        case ast.Subscript(value=d, slice=k) if d is parent:
                            key_expr = k
                        case ast.Compare(
                            left=k, ops=[ast.In() | ast.NotIn()], comparators=[d]
                        ) if d is parent:
                            key_expr = k
                        case ast.Attribute(value=d, attr="get") if d is parent:
                            call = self.parents.get(dict_parent)
                            if (
                                isinstance(call, ast.Call)
                                and call.func is dict_parent
                                and call.args
                            ):
                                key_expr = call.args[0]
                    if key_expr is not None:
                        key = self._resolved_constant_str(key_expr)
                        if (
                            key is not None
                            and key not in self.proof.moved
                            and (
                                self.proof.bases_unchanged()
                                or not self._replaced_base_declares_key(key)
                            )
                        ):
                            return
        super().require_base(node, parent)


class HeaderSlotAligner(ABC):
    """Per-slot strategy invoked polymorphically by `HeaderAnnotationSlot.align_sibling_slot`."""

    @abstractmethod
    def align_return(self, slot: ReturnAnnotationSlot) -> None:
        raise NotImplementedError

    @abstractmethod
    def align_named_param(self, slot: HeaderAnnotationSlot) -> None:
        raise NotImplementedError

    @abstractmethod
    def require_uniform(self, slot: HeaderAnnotationSlot) -> None:
        raise NotImplementedError


class HeaderAnnotationSlot(ABC):
    """One annotation position on a method header."""

    @abstractmethod
    def __str__(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def annotation_on(
        self, statement: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.expr | None:
        raise NotImplementedError

    @abstractmethod
    def set_annotation_on(
        self,
        statement: ast.FunctionDef | ast.AsyncFunctionDef,
        replacement: ast.expr | None,
    ) -> None:
        raise NotImplementedError

    def align_sibling_slot(self, aligner: HeaderSlotAligner) -> None:
        aligner.align_named_param(self)

    def preserves_self_return_for(
        self,
        inherited_value: str,
        child_value: str,
        child_class_name: str,
    ) -> bool:
        del inherited_value, child_value, child_class_name
        return False

    def strips_typing_self_for(self, replacement: str) -> bool:
        del replacement
        return False


@dataclass(frozen=True)
class ReturnAnnotationSlot(HeaderAnnotationSlot):
    """Return annotation slot (`-> T`) on a method header."""

    def __str__(self) -> str:
        return "return"

    def annotation_on(
        self, statement: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.expr | None:
        annotations = declared_annotations(statement)
        return annotations[0] if annotations else None

    def set_annotation_on(
        self,
        statement: ast.FunctionDef | ast.AsyncFunctionDef,
        replacement: ast.expr | None,
    ) -> None:
        statement.returns = replacement

    def align_sibling_slot(self, aligner: HeaderSlotAligner) -> None:
        aligner.align_return(self)

    def preserves_self_return_for(
        self,
        inherited_value: str,
        child_value: str,
        child_class_name: str,
    ) -> bool:
        return (
            inherited_value in ("Self", "typing.Self")
            and child_value == child_class_name
        )

    def strips_typing_self_for(self, replacement: str) -> bool:
        return replacement in ("Self", "Self | None")


@dataclass(frozen=True)
class _IndexedParamAnnotationSlot(HeaderAnnotationSlot):
    """Indexed positional parameter annotation slot (`posonly` or `arg`)."""

    index: int
    _prefix: ClassVar[str]

    def __str__(self) -> str:
        return f"{self._prefix}:{self.index}"

    @abstractmethod
    def _param_list(self, args: ast.arguments) -> list[ast.arg]:
        raise NotImplementedError

    @abstractmethod
    def _replace_param_list(
        self, args: ast.arguments, updated: list[ast.arg]
    ) -> None:
        raise NotImplementedError

    def annotation_on(
        self, statement: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.expr | None:
        params = self._param_list(statement.args)
        if self.index >= len(params):
            return None
        annotations = declared_annotations(params[self.index])
        return annotations[0] if annotations else None

    def set_annotation_on(
        self,
        statement: ast.FunctionDef | ast.AsyncFunctionDef,
        replacement: ast.expr | None,
    ) -> None:
        params = list(self._param_list(statement.args))
        arg = copy.copy(params[self.index])
        arg.annotation = replacement
        params[self.index] = arg
        self._replace_param_list(statement.args, params)


@dataclass(frozen=True)
class PosOnlyAnnotationSlot(_IndexedParamAnnotationSlot):
    """Positional-only parameter annotation slot."""

    _prefix: ClassVar[str] = "posonly"

    def _param_list(self, args: ast.arguments) -> list[ast.arg]:
        return args.posonlyargs

    def _replace_param_list(
        self, args: ast.arguments, updated: list[ast.arg]
    ) -> None:
        args.posonlyargs = updated


@dataclass(frozen=True)
class ArgAnnotationSlot(_IndexedParamAnnotationSlot):
    """Regular positional/keyword parameter annotation slot."""

    _prefix: ClassVar[str] = "arg"

    def _param_list(self, args: ast.arguments) -> list[ast.arg]:
        return args.args

    def _replace_param_list(
        self, args: ast.arguments, updated: list[ast.arg]
    ) -> None:
        args.args = updated


@dataclass(frozen=True)
class _OptionalSingleArgSlot(HeaderAnnotationSlot):
    """Optional single variadic parameter annotation slot (`*args` or `**kwargs`)."""

    _label: ClassVar[str]

    def __str__(self) -> str:
        return self._label

    def align_sibling_slot(self, aligner: HeaderSlotAligner) -> None:
        aligner.require_uniform(self)

    @abstractmethod
    def _single_arg(self, args: ast.arguments) -> ast.arg | None:
        raise NotImplementedError

    @abstractmethod
    def _replace_single_arg(self, args: ast.arguments, updated: ast.arg) -> None:
        raise NotImplementedError

    def annotation_on(
        self, statement: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.expr | None:
        arg = self._single_arg(statement.args)
        if arg is None:
            return None
        annotations = declared_annotations(arg)
        return annotations[0] if annotations else None

    def set_annotation_on(
        self,
        statement: ast.FunctionDef | ast.AsyncFunctionDef,
        replacement: ast.expr | None,
    ) -> None:
        arg = self._single_arg(statement.args)
        if arg is None:
            return
        copied = copy.copy(arg)
        copied.annotation = replacement
        self._replace_single_arg(statement.args, copied)


@dataclass(frozen=True)
class VarArgAnnotationSlot(_OptionalSingleArgSlot):
    """`*args` annotation slot."""

    _label: ClassVar[str] = "vararg"

    def _single_arg(self, args: ast.arguments) -> ast.arg | None:
        return args.vararg

    def _replace_single_arg(self, args: ast.arguments, updated: ast.arg) -> None:
        args.vararg = updated


@dataclass(frozen=True)
class KwArgAnnotationSlot(_OptionalSingleArgSlot):
    """`**kwargs` annotation slot."""

    _label: ClassVar[str] = "kwarg"

    def _single_arg(self, args: ast.arguments) -> ast.arg | None:
        return args.kwarg

    def _replace_single_arg(self, args: ast.arguments, updated: ast.arg) -> None:
        args.kwarg = updated


@dataclass(frozen=True)
class KwOnlyAnnotationSlot(HeaderAnnotationSlot):
    """Keyword-only parameter annotation slot, keyed by parameter name."""

    name: str

    def __str__(self) -> str:
        return f"kwonly:{self.name}"

    def annotation_on(
        self, statement: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.expr | None:
        for arg in statement.args.kwonlyargs:
            if arg.arg == self.name:
                annotations = declared_annotations(arg)
                return annotations[0] if annotations else None
        return None

    def set_annotation_on(
        self,
        statement: ast.FunctionDef | ast.AsyncFunctionDef,
        replacement: ast.expr | None,
    ) -> None:
        kwonlyargs = list(statement.args.kwonlyargs)
        for index, arg in enumerate(kwonlyargs):
            if arg.arg == self.name:
                copied = copy.copy(arg)
                copied.annotation = replacement
                kwonlyargs[index] = copied
                break
        statement.args.kwonlyargs = kwonlyargs


RETURN_ANNOTATION_SLOT = ReturnAnnotationSlot()
_VARARG_ANNOTATION_SLOT = VarArgAnnotationSlot()
_KWARG_ANNOTATION_SLOT = KwArgAnnotationSlot()


def method_header_annotations(statement: ast.stmt) -> dict[HeaderAnnotationSlot, str]:
    """Non-empty parameter and return annotations spelled on one method header."""

    if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    annotations: dict[HeaderAnnotationSlot, str] = {}
    args = statement.args
    for index, arg in enumerate(args.posonlyargs):
        for ann in declared_annotations(arg):
            annotations[PosOnlyAnnotationSlot(index)] = ast.unparse(ann)
    for index, arg in enumerate(args.args):
        for ann in declared_annotations(arg):
            annotations[ArgAnnotationSlot(index)] = ast.unparse(ann)
    vararg_ann = _VARARG_ANNOTATION_SLOT.annotation_on(statement)
    if vararg_ann is not None:
        annotations[_VARARG_ANNOTATION_SLOT] = ast.unparse(vararg_ann)
    for arg in args.kwonlyargs:
        for ann in declared_annotations(arg):
            annotations[KwOnlyAnnotationSlot(arg.arg)] = ast.unparse(ann)
    kwarg_ann = _KWARG_ANNOTATION_SLOT.annotation_on(statement)
    if kwarg_ann is not None:
        annotations[_KWARG_ANNOTATION_SLOT] = ast.unparse(kwarg_ann)
    for ret in declared_annotations(statement):
        annotations[RETURN_ANNOTATION_SLOT] = ast.unparse(ret)
    return annotations


@dataclass(frozen=True)
class RestatedOverrideDeletion:
    """One class's members that restate what it inherits, proved deletable."""

    overlap: OverlapClass
    restated: tuple[tuple[RestatedDeclarations, str], ...]
    """Each restatement, with the class whose copy lookup reaches instead."""

    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, overlap: OverlapClass) -> RestatedOverrideDeletion:
        verdicts = snapshot.class_overlap_verdicts
        found = inherited_restatements(verdicts, overlap.symbol)
        if not found:
            raise NeedsInput(
                f"`{overlap.qualname}` restates nothing it would inherit", NeededInput.SOURCE_CHANGE
            )
        names = frozenset(name for name, _inherited in found)
        dunders = sorted(name for name in names if name.startswith("__") and name.endswith("__"))
        if dunders:
            raise NeedsInput(
                f"`{overlap.qualname}` restates {', '.join(f'`{name}`' for name in dunders)}, which "
                "class creation and its decorators treat by name: NRA needs a proof that deleting it "
                "leaves the class unchanged",
                NeededInput.PROOF,
            )
        ancestry = require_static_c3(snapshot, overlap.facts)
        order = verdicts.linearized(overlap.symbol)
        proof = MemberDeletionCreationProof(
            snapshot,
            overlap.facts,
            ancestry,
            " + ".join(f"`{overlap.qualname}.{name}`" for name in sorted(names)),
            names,
            frozenset(),
            MroWalk(order, order, overlap.symbol, names),
        )
        restated = []
        for name, inherited in found:
            binders = proof.binders(order, False, name)
            if binders[:2] != (overlap.symbol, inherited):
                raise NeedsInput(
                    f"`{name}` is bound by {', '.join(f'`{symbol}`' for symbol in binders)} along "
                    f"`{overlap.qualname}`'s order, not first by `{inherited}`",
                    NeededInput.PROOF,
                )
            inherited_overlap = OverlapClass.for_symbol(snapshot, inherited)
            restatement = RestatedDeclarations.require(
                snapshot, inherited_overlap, overlap, (name,)
            )
            cls._require_inherited_preserves_annotations(
                overlap, inherited_overlap, restatement, name
            )
            for statement in restatement.statements:
                cls.require_once_per_class(proof, overlap, statement)
            restated.append((restatement, inherited))
        cls.require_plain_decorators(proof, overlap)
        proof.require_unchanged()
        NamespaceReaders(snapshot).require_unread(overlap.facts, names)
        return cls(overlap, tuple(restated))

    @staticmethod
    def _require_inherited_preserves_annotations(
        overlap: OverlapClass,
        inherited_overlap: OverlapClass,
        restatement: RestatedDeclarations,
        name: str,
    ) -> None:
        """Deleting an override must not silently drop or alter type annotations the
        subclass declared and the inherited definition lacks or spells differently."""

        if len(restatement.statements) != 1:
            return
        child_annotations = method_header_annotations(restatement.statements[0])
        if not child_annotations:
            return
        inherited_statements = inherited_overlap.statements_declaring((name,))
        if len(inherited_statements) != 1:
            return
        inherited_annotations = method_header_annotations(inherited_statements[0])
        generic_subst = _generic_type_parameter_map(overlap, inherited_overlap)
        changed = [
            f"{slot}: `{value}`"
            for slot, value in child_annotations.items()
            if not _annotation_preserved_by_inherited(
                slot,
                value,
                inherited_annotations.get(slot),
                child_class_name=overlap.node.name,
                generic_subst=generic_subst,
            )
        ]
        if changed:
            raise NeedsInput(
                f"`{overlap.qualname}.{name}` declares type annotation(s) ({', '.join(changed)}) "
                f"not matched on `{inherited_overlap.qualname}.{name}`: align the annotations on "
                f"`{inherited_overlap.qualname}.{name}` before deleting the override",
                NeededInput.SOURCE_CHANGE,
            )

    @staticmethod
    def require_once_per_class(
        proof: ClassCreationProof, overlap: OverlapClass, statement: ast.stmt
    ) -> None:
        """What the class body evaluates for the member does nothing per class:
        it calls nothing, a decorator NRA models aside."""

        evaluated: list[ast.AST] = []
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in statement.decorator_list:
                if proof.function_decorator(overlap.facts, decorator) is None:
                    raise NeedsInput(
                        f"`@{ast.unparse(decorator)}` on `{overlap.qualname}.{statement.name}` runs "
                        "once for each class body: NRA needs a proof that one run serves both",
                        NeededInput.PROOF,
                    )
            evaluated.extend((*statement.args.defaults, *(d for d in statement.args.kw_defaults if d)))
        elif isinstance(statement, ast.Assign):
            evaluated.append(statement.value)
        if any(isinstance(node, ast.Call) for value in evaluated for node in ast.walk(value)):
            raise NeedsInput(
                f"`{overlap.qualname}` builds a value for `{min(_names(statement))}` with a call, once "
                "for each class body: NRA needs a proof that one value serves both",
                NeededInput.PROOF,
            )

    _RICH_REPR_AUTO_SENSITIVE = frozenset({"__rich_repr__", "__repr__", "__init__"})

    @staticmethod
    def require_plain_decorators(proof: ClassCreationProof, overlap: OverlapClass) -> None:
        """A class decorator may read the namespace it receives; `dataclass` reads
        only annotated names and the methods it generates, and `rich.repr.auto`
        reads only `__rich_repr__` / `__init__` and writes `__repr__` /
        `__rich_repr__`, none of which an unrelated deletion here touches."""

        for decorator in overlap.node.decorator_list:
            called = decorator.func if isinstance(decorator, ast.Call) else decorator
            qualified = proof.qualified(overlap.facts, called, decorator.lineno)
            if qualified == "dataclasses.dataclass":
                continue
            if (
                qualified == "rich.repr.auto"
                and not (proof.moved & RestatedOverrideDeletion._RICH_REPR_AUTO_SENSITIVE)
            ):
                continue
            raise NeedsInput(
                f"`{overlap.qualname}` is decorated by `{ast.unparse(decorator)}`, which may read "
                "its namespace: NRA needs a proof that deleting members leaves it unchanged",
                NeededInput.PROOF,
            )

    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        deletion = StatementDeletionSource(
            source=snapshot.sources_by_file_path[self.overlap.file_path],
            node=self.overlap.node,
            file_path=self.overlap.file_path,
        )
        written = tuple(
            statement for restatement, _inherited in self.restated for statement in restatement.written_statements
        )
        statements = tuple(
            statement for restatement, _inherited in self.restated for statement in restatement.statements
        )
        return (
            *deletion.physical_edits(
                file_path=self.overlap.file_path,
                replacements=deletion.replacements_for_statements(written),
                rationale=rationale,
            ),
            *obsolete_import_edits(snapshot, self.overlap.file_path, statements, rationale),
        )

    def rationale(self) -> str:
        return " ".join(
            f"Deletes `{self.overlap.qualname}.{name}`: `{inherited.rpartition('.')[2]}` declares it the same way."
            for restatement, inherited in self.restated
            for name in restatement.names
        )


def _names(statement: ast.stmt) -> frozenset[str]:
    if isinstance(statement, ast.Assign):
        return frozenset(target.id for target in statement.targets if isinstance(target, ast.Name)) or frozenset(("?",))
    return frozenset((getattr(statement, "name", "?"),))


@dataclass(frozen=True, kw_only=True)
class DeleteRestatedOverridesOperation(RepositorySourceReprovedOperation):
    """Delete every member the target class declares exactly as the class it
    would inherit the member from, then each import only those members read."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        deletion = RestatedOverrideDeletion.proved(snapshot, OverlapClass.require(snapshot, self.target))
        return deletion.edits(snapshot, self.rationale_text(deletion.rationale()))


class RestatedOverrideFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    RestatedOverrideConcept,
):
    """One deletion of the members the finding's class restates."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "deleting a restated member needs source context and its class",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        symbol = index.symbol_for(file_path=evidence.file_path, qualname=evidence.symbol)
        indexed = None if symbol is None else index.classes_by_symbol.get(symbol)
        if indexed is None:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        operation = DeleteRestatedOverridesOperation(target=source_rewrite_target(indexed))
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason="The class inherits the same declaration: every lookup reaches an identical copy.",
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


def _generic_params_of_class(node: ast.ClassDef) -> tuple[str, ...]:
    """Type parameter names declared via `class Foo[T, U]` or `class Foo(Generic[T, U])`."""

    params: list[str] = []
    for name in TYPE_PARAMETERS.names(node):
        if name not in params:
            params.append(name)
    for base in node.bases:
        if (
            isinstance(base, ast.Subscript)
            and (
                (isinstance(base.value, ast.Name) and base.value.id == "Generic")
                or (isinstance(base.value, ast.Attribute) and base.value.attr == "Generic")
            )
        ):
            items = base.slice.elts if isinstance(base.slice, ast.Tuple) else (base.slice,)
            for item in items:
                if isinstance(item, ast.Name) and item.id not in params:
                    params.append(item.id)
    return tuple(params)


def _generic_type_parameter_map(
    overlap: OverlapClass,
    inherited_overlap: OverlapClass,
) -> dict[str, str]:
    """Map type parameters on `inherited_overlap` to concrete type arguments bound by `overlap`."""

    params = _generic_params_of_class(inherited_overlap.node)
    if not params:
        return {}
    inherited_name = inherited_overlap.node.name
    for base in overlap.node.bases:
        if not isinstance(base, ast.Subscript):
            continue
        base_name = (
            base.value.id
            if isinstance(base.value, ast.Name)
            else (base.value.attr if isinstance(base.value, ast.Attribute) else None)
        )
        if base_name != inherited_name:
            continue
        args = base.slice.elts if isinstance(base.slice, ast.Tuple) else (base.slice,)
        if len(args) == len(params):
            return {
                param: ast.unparse(arg)
                for param, arg in zip(params, args, strict=True)
            }
    return {}


def _substitute_type_params(annotation: str, subst: dict[str, str]) -> str:
    if not subst:
        return annotation
    try:
        tree = ast.parse(annotation, mode="eval")
    except SyntaxError:
        return annotation

    class _Subst(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            replacement = subst.get(node.id)
            if replacement is None:
                return node
            return ast.parse(replacement, mode="eval").body

    return ast.unparse(_Subst().visit(tree.body))


def _annotation_preserved_by_inherited(
    slot: HeaderAnnotationSlot,
    child_value: str,
    inherited_value: str | None,
    *,
    child_class_name: str,
    generic_subst: dict[str, str],
) -> bool:
    if inherited_value is None:
        return False
    if inherited_value == child_value:
        return True
    if slot.preserves_self_return_for(inherited_value, child_value, child_class_name):
        return True
    if generic_subst and _substitute_type_params(inherited_value, generic_subst) == child_value:
        return True
    return False


__all__ = (
    "DeleteRestatedOverridesOperation",
    "MemberDeletionCreationProof",
    "NamespaceReaders",
    "NamespaceReads",
    "RestatedOverrideDeletion",
    "RestatedOverrideFindingRecipeSynthesizer",
    "inherited_restatements",
    "next_binder",
)
