"""Lexical dependency projection for movable Python declarations."""

from __future__ import annotations

import ast
import copy
import weakref
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from contextlib import (
    contextmanager,
    nullcontext,
)
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from typing import Callable, ClassVar, TypeAlias

from nominal_refactor_advisor.ast_field_decoders import TYPE_PARAMETERS
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    NoStatementValue,
    StatementValue,
    StatementValueQuestion,
    SuppliedValue,
)
from nominal_refactor_advisor.annotation_semantics import (
    ModuleNameReferenceScope,
    StringizedAnnotationSurface,
)
from nominal_refactor_advisor.assignment_projection import (
    NamedAssignmentSelection,
    SingleAssignmentAndValueNameProjection,
)
from nominal_refactor_advisor.lexical_scopes import (
    ClassNamespaceScope,
    FunctionBindingProjection as FunctionBindingProjection,
    LexicalNameResolution,
    LexicalScopeContext as LexicalScopeContext,
    ModuleNamespaceScope,
    TypeParameterScope,
)
from nominal_refactor_advisor.lexical_bindings import (
    DictionaryEvaluationVisitor,
    FunctionAnnotationVisitor,
    ImportBoundNameProjection,
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ScopeBindingCollector,
    _store_names,
)
from nominal_refactor_advisor.source_geometry import SourceByteSpan

MovableDeclaration: TypeAlias = (
    ast.ClassDef
    | ast.FunctionDef
    | ast.AsyncFunctionDef
    | ast.Assign
    | ast.AnnAssign
    | ast.TypeAlias
    | ast.If
)


def _has_private_identifiers(nodes: tuple[ast.AST, ...]) -> bool:
    names = (
        *(node.id for node in nodes if isinstance(node, ast.Name)),
        *(node.attr for node in nodes if isinstance(node, ast.Attribute)),
        *(node.arg for node in nodes if isinstance(node, ast.arg)),
        *(
            node.name
            for node in nodes
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ),
    )
    return any(name.startswith("__") and not name.endswith("__") for name in names)


def _has_non_cooperative_super_reference(nodes: tuple[ast.AST, ...]) -> bool:
    """True when `nodes` contains a `super` reference other than zero-arg `super().<attr>`."""

    zero_arg_super_name_ids: set[int] = set()
    for node in nodes:
        match node:
            case ast.Attribute(
                value=ast.Call(func=ast.Name(id="super") as super_name, args=[], keywords=[])
            ):
                zero_arg_super_name_ids.add(id(super_name))
    return any(
        isinstance(node, ast.Name)
        and node.id == "super"
        and id(node) not in zero_arg_super_name_ids
        for node in nodes
    )


class ClassScopeDependency(StrEnum):
    """Python syntax whose meaning can depend on its enclosing class owner."""

    SUPER_REFERENCE = (
        "super_reference",
        lambda nodes: any(
            isinstance(node, ast.Name) and node.id == "super" for node in nodes
        ),
        "preserve the super binding, current class cell, and receiver/MRO lookup; "
        "source-level composed ancestry alone is not a runtime certificate",
    )
    CLASS_CELL_REFERENCE = (
        "class_cell_reference",
        lambda nodes: any(
            isinstance(node, ast.Name) and node.id == "__class__" for node in nodes
        ),
        "preserve class-cell identity and current contents",
    )
    PRIVATE_NAME_MANGLING = (
        "private_name_mangling",
        _has_private_identifiers,
        "preserve the identifiers Python compiles under the original class name",
    )

    predicate: Callable[[tuple[ast.AST, ...]], bool]
    promotion_requirement: str

    def __new__(
        cls,
        value: str,
        predicate: Callable[[tuple[ast.AST, ...]], bool],
        promotion_requirement: str,
    ) -> ClassScopeDependency:
        member = str.__new__(cls, value)
        member._value_ = value
        member.predicate = predicate
        member.promotion_requirement = promotion_requirement
        return member

    @classmethod
    def from_node(
        cls, node: ast.AST, *, admit_zero_arg_super: bool = False
    ) -> tuple[ClassScopeDependency, ...]:
        has_super = False
        has_class_cell = False
        has_private = False
        zero_arg_super_ids: set[int] = set()
        super_name_ids: list[int] = []

        name_type = ast.Name
        attr_type = ast.Attribute
        call_type = ast.Call
        arg_type = ast.arg
        func_type = ast.FunctionDef
        async_func_type = ast.AsyncFunctionDef
        class_type = ast.ClassDef
        skip_types = (ast.Constant, ast.Load, ast.Store, ast.Del)
        list_type = list
        ast_type = ast.AST

        stack: list[ast.AST] = [node]
        pop = stack.pop
        append = stack.append
        while stack:
            cur = pop()
            cur_type = type(cur)
            if cur_type is name_type:
                nid: str = cur.id  # type: ignore[attr-defined]
                if nid == "super":
                    if admit_zero_arg_super:
                        super_name_ids.append(id(cur))
                    else:
                        has_super = True
                elif nid == "__class__":
                    has_class_cell = True
                elif not has_private and nid.startswith("__") and not nid.endswith("__"):
                    has_private = True
                continue
            if cur_type is attr_type:
                attr_name: str = cur.attr  # type: ignore[attr-defined]
                if not has_private and attr_name.startswith("__") and not attr_name.endswith("__"):
                    has_private = True
                val = cur.value  # type: ignore[attr-defined]
                if (
                    admit_zero_arg_super
                    and type(val) is call_type
                    and not val.args
                    and not val.keywords
                    and type(val.func) is name_type
                    and val.func.id == "super"
                ):
                    zero_arg_super_ids.add(id(val.func))
            elif cur_type is arg_type:
                aname: str = cur.arg  # type: ignore[attr-defined]
                if not has_private and aname.startswith("__") and not aname.endswith("__"):
                    has_private = True
            elif (
                cur_type is func_type
                or cur_type is async_func_type
                or cur_type is class_type
            ):
                dname: str = cur.name  # type: ignore[attr-defined]
                if not has_private and dname.startswith("__") and not dname.endswith("__"):
                    has_private = True
            if has_super and has_class_cell and has_private:
                break
            node_dict = cur.__dict__
            for field_name in cur_type._fields:
                child = node_dict.get(field_name)
                if type(child) is list_type:
                    for item in child:
                        if isinstance(item, ast_type) and type(item) not in skip_types:
                            append(item)
                elif isinstance(child, ast_type) and type(child) not in skip_types:
                    append(child)

        if admit_zero_arg_super and super_name_ids:
            has_super = any(sid not in zero_arg_super_ids for sid in super_name_ids)
        found: list[ClassScopeDependency] = []
        if has_super:
            found.append(cls.SUPER_REFERENCE)
        if has_class_cell:
            found.append(cls.CLASS_CELL_REFERENCE)
        if has_private:
            found.append(cls.PRIVATE_NAME_MANGLING)
        return tuple(found)


class ModuleBindingResolutionPhase(StrEnum):
    """Module snapshot from which one direct source reference resolves."""

    SOURCE_POSITION = "source_position", lambda line: line
    FINAL_MODULE = "final_module", lambda _line: None

    snapshot_line_resolver: Callable[[int], int | None]

    def __new__(
        cls,
        value: str,
        snapshot_line_resolver: Callable[[int], int | None],
    ) -> ModuleBindingResolutionPhase:
        member = str.__new__(cls, value)
        member._value_ = value
        member.snapshot_line_resolver = snapshot_line_resolver
        return member

    def snapshot_line_for(self, reference: ast.Name) -> int | None:
        return self.snapshot_line_at(reference.lineno)

    def snapshot_line_at(self, line: int) -> int | None:
        return self.snapshot_line_resolver(line)


class DeclarationDependencyUse(StrEnum):
    """Execution context and evaluation policy of an external reference."""

    EXECUTION = "execution", True, False, lambda phase, _eager: phase
    EVALUATED_ANNOTATION = (
        "evaluated_annotation",
        True,
        True,
        lambda phase, eager: (
            phase if eager else ModuleBindingResolutionPhase.FINAL_MODULE
        ),
    )
    DEFERRED_ANNOTATION = (
        "deferred_annotation",
        False,
        False,
        lambda _phase, _eager: ModuleBindingResolutionPhase.FINAL_MODULE,
    )

    is_direct_source: bool
    is_direct_annotation: bool
    phase_resolver: Callable[
        [ModuleBindingResolutionPhase, bool], ModuleBindingResolutionPhase
    ]

    def __new__(
        cls,
        value: str,
        is_direct_source: bool,
        is_direct_annotation: bool,
        phase_resolver: Callable[
            [ModuleBindingResolutionPhase, bool], ModuleBindingResolutionPhase
        ],
    ) -> DeclarationDependencyUse:
        member = str.__new__(cls, value)
        member._value_ = value
        member.is_direct_source = is_direct_source
        member.is_direct_annotation = is_direct_annotation
        member.phase_resolver = phase_resolver
        return member

    def binding_phase(
        self, phase: ModuleBindingResolutionPhase, *, eager_annotations: bool
    ) -> ModuleBindingResolutionPhase:
        return self.phase_resolver(phase, eager_annotations)


@dataclass(frozen=True)
class ModuleNameReferenceSurface(ModuleNameReferenceScope):
    """One direct source name and its module-binding evaluation phase."""

    reference: ast.Name
    use: DeclarationDependencyUse
    binding_phase: ModuleBindingResolutionPhase
    resolution: LexicalNameResolution = LexicalNameResolution.EXTERNAL
    binding_scope: ast.AST | None = None

    @property
    def required_reference(self) -> ast.Name:
        self.resolution.require_known(self.reference.id)
        return self.reference

    @property
    def binding_snapshot_line(self) -> int | None:
        return self.binding_phase.snapshot_line_for(self.reference)


@dataclass(frozen=True)
class DeclarationDependencyProjection:
    """External names partitioned by their use in moved declarations."""

    execution_names: frozenset[str]
    evaluated_annotation_names: frozenset[str]
    deferred_annotation_names: frozenset[str]
    annotation_count: int

    @classmethod
    def from_declarations(
        cls,
        declarations: Sequence[ast.stmt],
    ) -> DeclarationDependencyProjection:
        projection = ModuleLexicalDependencyProjection.from_module(
            ast.Module(body=list(declarations), type_ignores=[])
        )
        for surface in projection.name_surfaces:
            surface.resolution.require_known(surface.reference.id)
        return cls(
            execution_names=projection.names_for_use(
                DeclarationDependencyUse.EXECUTION
            ),
            evaluated_annotation_names=projection.names_for_use(
                DeclarationDependencyUse.EVALUATED_ANNOTATION
            ),
            deferred_annotation_names=projection.names_for_use(
                DeclarationDependencyUse.DEFERRED_ANNOTATION
            ),
            annotation_count=projection.annotation_count,
        )

    @property
    def annotation_names(self) -> frozenset[str]:
        return self.evaluated_annotation_names | self.deferred_annotation_names

    @property
    def names(self) -> frozenset[str]:
        return self.execution_names | self.annotation_names

    @property
    def annotation_only_names(self) -> frozenset[str]:
        return self.annotation_names - self.execution_names


@dataclass(frozen=True)
class ModuleLexicalDependencyProjection:
    """Reference-bearing dependency surfaces from one lexical traversal."""

    name_surfaces: tuple[ModuleNameReferenceSurface, ...]
    stringized_annotations: tuple[StringizedAnnotationSurface, ...]
    annotation_count: int
    name_bindings: tuple[ModuleNameReferenceSurface, ...] = ()
    name_surface_stmt_indices: tuple[int, ...] = ()
    stringized_stmt_indices: tuple[int, ...] = ()

    def names_for_use(self, use: DeclarationDependencyUse) -> frozenset[str]:
        return frozenset(
            surface.reference.id for surface in self.name_surfaces if surface.use is use
        )

    @cached_property
    def direct_external_bindings(self) -> tuple[ModuleNameReferenceSurface, ...]:
        """Direct-source reads that no enclosing function or class scope binds:
        the module, a builtin, or nothing must answer them."""

        return tuple(
            surface
            for surface in self.name_bindings
            if surface.use.is_direct_source
            and surface.resolution is LexicalNameResolution.EXTERNAL
        )

    @cached_property
    def direct_name_surfaces(self) -> tuple[ModuleNameReferenceSurface, ...]:
        return tuple(
            surface for surface in self.name_surfaces if surface.use.is_direct_source
        )

    @classmethod
    def require_class_body_independence(cls, node: ast.ClassDef) -> None:
        """Check direct lexical dependencies before removing a class scope.

        Compare references by AST identity, not just name: a lambda's parameter
        may shadow a class field with exactly the same spelling.
        """

        if node.decorator_list or node.keywords or _type_parameter_names(node):
            raise ValueError("class scope header contains unrepresented declarations")
        if any(isinstance(statement, ast.AnnAssign) for statement in node.body):
            raise ValueError(
                "class scope contains annotations not carried by the declaration"
            )
        dependencies = ClassScopeDependency.from_node(node)
        if dependencies:
            raise ValueError(f"class scope dependencies: {', '.join(dependencies)}")
        original = cls.from_module(ast.Module(body=[node], type_ignores=[]))
        flattened = cls.from_module(ast.Module(body=node.body, type_ignores=[]))
        original_references = frozenset(original.external_name_references)
        exposed = tuple(
            reference
            for reference in flattened.external_name_references
            if reference not in original_references
        )
        if exposed:
            raise ValueError(
                "class scope binds moved references: "
                + ", ".join(sorted({reference.id for reference in exposed}))
            )

    @classmethod
    def external_name_ids_for_statement(
        cls,
        statement: ast.stmt,
    ) -> list[str]:
        """Collect external name IDs referenced by one standalone statement
        without polluting the module-level WeakKeyDictionary cache."""

        ast_type = ast.AST
        list_type = list
        name_type = ast.Name
        load_type = ast.Load
        store_type = ast.Store
        del_type = ast.Del
        stmt_type = type(statement)

        if stmt_type is ast.Assign or stmt_type is ast.AnnAssign:
            complex_assign_types = (
                ast.Lambda,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
                ast.NamedExpr,
            )
            if (
                stmt_type is ast.AnnAssign
                and (
                    isinstance(statement.annotation, ast.Constant)  # type: ignore[attr-defined]
                    or (
                        type(statement.annotation) is name_type  # type: ignore[attr-defined]
                        and statement.annotation.id == "TypeAlias"  # type: ignore[attr-defined]
                    )
                )
            ):
                pass
            else:
                names: set[str] = set()
                stack: list[ast.AST] = [statement]
                stack_pop = stack.pop
                stack_append = stack.append
                ok = True
                while stack:
                    cur = stack_pop()
                    cur_type = type(cur)
                    if cur_type is name_type:
                        if type(cur.ctx) is load_type:  # type: ignore[attr-defined]
                            names.add(cur.id)  # type: ignore[attr-defined]
                        continue
                    if cur_type in complex_assign_types:
                        ok = False
                        break
                    node_dict = cur.__dict__
                    for field_name in cur_type._fields:
                        child = node_dict.get(field_name)
                        if child is None:
                            continue
                        child_type = type(child)
                        if child_type is list_type:
                            for item in child:
                                if isinstance(item, ast_type):
                                    stack_append(item)
                        elif isinstance(child, ast_type):
                            stack_append(child)
                if ok:
                    return sorted(names)
        elif (
            (stmt_type is ast.FunctionDef or stmt_type is ast.AsyncFunctionDef)
            and not statement.type_params  # type: ignore[attr-defined]
            and statement.returns is None  # type: ignore[attr-defined]
        ):
            fn_args = statement.args  # type: ignore[attr-defined]
            all_args = (
                *fn_args.posonlyargs,
                *fn_args.args,
                *fn_args.kwonlyargs,
                *(
                    (fn_args.vararg,)
                    if fn_args.vararg is not None
                    else ()
                ),
                *(
                    (fn_args.kwarg,)
                    if fn_args.kwarg is not None
                    else ()
                ),
            )
            if all(arg.annotation is None for arg in all_args):
                complex_fn_types = (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                    ast.Import,
                    ast.ImportFrom,
                    ast.Global,
                    ast.Nonlocal,
                    ast.Match,
                    ast.TypeAlias,
                )
                except_type = ast.ExceptHandler
                ann_assign_type = ast.AnnAssign
                const_type = ast.Constant
                outer_reads: set[str] = set()
                outer_stack: list[ast.AST] = list(statement.decorator_list)  # type: ignore[attr-defined]
                outer_stack.extend(fn_args.defaults)
                for kw_default in fn_args.kw_defaults:
                    if kw_default is not None:
                        outer_stack.append(kw_default)
                ok = True
                while outer_stack:
                    cur = outer_stack.pop()
                    cur_type = type(cur)
                    if cur_type is name_type:
                        if type(cur.ctx) is load_type:  # type: ignore[attr-defined]
                            outer_reads.add(cur.id)  # type: ignore[attr-defined]
                        continue
                    if cur_type in complex_fn_types:
                        ok = False
                        break
                    node_dict = cur.__dict__
                    for field_name in cur_type._fields:
                        child = node_dict.get(field_name)
                        if child is None:
                            continue
                        child_type = type(child)
                        if child_type is list_type:
                            for item in child:
                                if isinstance(item, ast_type):
                                    outer_stack.append(item)
                        elif isinstance(child, ast_type):
                            outer_stack.append(child)
                if ok:
                    bound: set[str] = {arg.arg for arg in all_args}
                    body_reads: set[str] = set()
                    body_stack: list[ast.AST] = list(statement.body)  # type: ignore[attr-defined]
                    b_pop = body_stack.pop
                    b_append = body_stack.append
                    while body_stack:
                        cur = b_pop()
                        cur_type = type(cur)
                        if cur_type is name_type:
                            ctx_type = type(cur.ctx)  # type: ignore[attr-defined]
                            if ctx_type is load_type:
                                body_reads.add(cur.id)  # type: ignore[attr-defined]
                            elif ctx_type is store_type or ctx_type is del_type:
                                bound.add(cur.id)  # type: ignore[attr-defined]
                            continue
                        if cur_type in complex_fn_types:
                            ok = False
                            break
                        if cur_type is except_type:
                            if cur.name:  # type: ignore[attr-defined]
                                bound.add(cur.name)  # type: ignore[attr-defined]
                        elif cur_type is ann_assign_type:
                            ann = cur.annotation  # type: ignore[attr-defined]
                            if type(ann) is const_type or (
                                type(ann) is name_type and ann.id == "TypeAlias"
                            ):
                                ok = False
                                break
                        node_dict = cur.__dict__
                        for field_name in cur_type._fields:
                            child = node_dict.get(field_name)
                            if child is None:
                                continue
                            child_type = type(child)
                            if child_type is list_type:
                                for item in child:
                                    if isinstance(item, ast_type):
                                        b_append(item)
                            elif isinstance(child, ast_type):
                                b_append(child)
                    if ok:
                        return sorted(outer_reads | (body_reads - bound))

        collector = _DeclarationDependencyCollector()
        collector.visit(ast.Module(body=[statement], type_ignores=[]))
        return sorted(
            {
                surface.required_reference.id
                for surface in collector.name_surfaces
                if surface.reference is not None
            }
        )

    @classmethod
    def from_module(
        cls,
        module: ast.Module,
    ) -> ModuleLexicalDependencyProjection:
        cached = _MODULE_LEXICAL_DEPENDENCY_CACHE.get(module)
        if cached is not None:
            return cached
        collector = _DeclarationDependencyCollector()
        collector.visit(module)
        projection = cls(
            name_surfaces=tuple(collector.name_surfaces),
            stringized_annotations=tuple(collector.stringized_annotation_surfaces),
            annotation_count=collector.annotation_count,
            name_bindings=tuple(collector.name_bindings),
            name_surface_stmt_indices=tuple(collector.name_surface_stmt_indices),
            stringized_stmt_indices=tuple(collector.stringized_stmt_indices),
        )
        _MODULE_LEXICAL_DEPENDENCY_CACHE[module] = projection
        return projection

    @property
    def external_name_references(self) -> tuple[ast.Name, ...]:
        return tuple(
            surface.required_reference for surface in self.direct_name_surfaces
        )

    @property
    def direct_annotation_name_surfaces(
        self,
    ) -> tuple[ModuleNameReferenceSurface, ...]:
        return tuple(
            surface
            for surface in self.direct_name_surfaces
            if surface.use.is_direct_annotation
        )

    def external_surfaces_named(
        self,
        name: str,
    ) -> tuple[ModuleNameReferenceSurface, ...]:
        return tuple(
            surface
            for surface in self.direct_name_surfaces
            if surface.reference.id == name
        )

    def external_references_named(self, name: str) -> tuple[ast.Name, ...]:
        return tuple(
            surface.required_reference for surface in self.external_surfaces_named(name)
        )

    def referenced_names_among(self, names: Iterable[str]) -> frozenset[str]:
        """Project candidate module references from retained source evidence."""

        candidates = frozenset(names)
        direct_names = frozenset(
            surface.reference.id
            for surface in self.direct_name_surfaces
            if surface.reference.id in candidates
        )
        deferred_names = frozenset(
            name
            for name in candidates
            if any(
                surface.reference_count(name)
                and surface.resolves_module_name(name, None)
                for surface in self.stringized_annotations
            )
        )
        return direct_names | deferred_names

    def referenced_names_excluding_statements(
        self,
        excluded_stmt_indices: frozenset[int],
        names: Iterable[str],
    ) -> frozenset[str]:
        """Project candidate module references outside excluded top-level statements."""

        if not excluded_stmt_indices:
            return self.referenced_names_among(names)
        candidates = frozenset(names)
        if not candidates:
            return frozenset()
        direct_names = frozenset(
            surface.reference.id
            for surface, stmt_idx in zip(
                self.name_surfaces, self.name_surface_stmt_indices
            )
            if stmt_idx not in excluded_stmt_indices
            and surface.use.is_direct_source
            and surface.reference.id in candidates
        )
        remaining = candidates - direct_names
        if not remaining or not self.stringized_annotations:
            return direct_names
        retained_stringized = tuple(
            surface
            for surface, stmt_idx in zip(
                self.stringized_annotations, self.stringized_stmt_indices
            )
            if stmt_idx not in excluded_stmt_indices
        )
        if not retained_stringized:
            return direct_names
        deferred_names = frozenset(
            name
            for name in remaining
            if any(
                surface.reference_count(name)
                and surface.resolves_module_name(name, None)
                for surface in retained_stringized
            )
        )
        return direct_names | deferred_names


_MODULE_LEXICAL_DEPENDENCY_CACHE: weakref.WeakKeyDictionary[
    ast.Module, ModuleLexicalDependencyProjection
] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class FunctionBindingsABC(ABC):
    """Recover owned reads after removing the selected lexical bindings once."""

    node: ast.FunctionDef | ast.AsyncFunctionDef

    @abstractmethod
    def selected_names(self) -> frozenset[str]:
        """The bindings removed by this projection."""
        raise NotImplementedError

    @abstractmethod
    def without_binding(self) -> ast.FunctionDef | ast.AsyncFunctionDef:
        """Project the function without this binding, retaining reference identities."""
        raise NotImplementedError

    def required_references(self) -> tuple[ast.Name, ...]:
        without_binding = self.without_binding()
        bindings = FunctionBindingProjection.from_function(without_binding)
        names = self.selected_names()
        if names & (
            bindings.local_names | bindings.global_names | bindings.nonlocal_names
        ) or any(
            isinstance(child, ast.Nonlocal) and names.intersection(child.names)
            for child in ast.walk(self.node)
        ):
            raise ValueError(f"Bindings {sorted(names)!r} have additional bindings")
        original_external = frozenset(self.external_references(self.node))
        references = tuple(
            reference
            for reference in self.external_references(without_binding)
            if reference not in original_external
        )
        self.require_reference_order(references)
        return references

    def require_reference_order(self, references: tuple[ast.Name, ...]) -> None:
        """Parameter bindings have no initializer-order constraint."""

    def external_references(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> tuple[ast.Name, ...]:
        names = self.selected_names()
        return tuple(
            reference
            for reference in ModuleLexicalDependencyProjection.from_module(
                ast.Module(body=[node], type_ignores=[]),
            ).external_name_references
            if reference.id in names
        )


@dataclass(frozen=True)
class FunctionBindingABC(FunctionBindingsABC):
    """One selected binding using the shared multi-binding reference proof."""

    binding_name: str
    selection_type: ClassVar[type[FunctionNamedBindingsABC]]

    def selected_names(self) -> frozenset[str]:
        return frozenset((self.binding_name,))


@dataclass(frozen=True)
class FunctionNamedBindingsABC(FunctionBindingsABC):
    """One source-selected set sharing its names and lexical proof."""

    binding_names: frozenset[str]

    def selected_names(self) -> frozenset[str]:
        return self.binding_names


class ParameterBindingSelection(FunctionBindingsABC):
    """Remove selected parameters without changing reference identities."""

    def without_binding(self) -> ast.FunctionDef | ast.AsyncFunctionDef:
        names = self.selected_names()
        missing = names - LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(self.node)
        if missing:
            raise ValueError(f"No parameters {sorted(missing)!r} on {self.node.name!r}")
        arguments = copy.copy(self.node.args)
        for field_name, value in ast.iter_fields(arguments):
            if isinstance(value, list):
                setattr(
                    arguments,
                    field_name,
                    [
                        item
                        for item in value
                        if not isinstance(item, ast.arg) or item.arg not in names
                    ],
                )
            elif isinstance(value, ast.arg) and value.arg in names:
                setattr(arguments, field_name, None)
        without_binding = copy.copy(self.node)
        without_binding.args = arguments
        return without_binding


@dataclass(frozen=True)
class FunctionParameterBindings(ParameterBindingSelection, FunctionNamedBindingsABC):
    """Unmodified parameters removed together for one lexical traversal."""


@dataclass(frozen=True)
class FunctionParameterBinding(FunctionBindingABC, ParameterBindingSelection):
    """One unmodified parameter using the shared parameter-removal authority."""

    selection_type = FunctionParameterBindings


class LocalBindingSelection(FunctionBindingsABC):
    """Select and remove direct single-name initializers in one pass."""

    @cached_property
    def assignments_by_name(self) -> dict[str, ast.stmt]:
        return {
            SingleAssignmentAndValueNameProjection(statement).required_name: statement
            for statement in NamedAssignmentSelection(
                tuple(sorted(self.selected_names()))
            ).statements(self.node.body)
        }

    def without_binding(self) -> ast.FunctionDef | ast.AsyncFunctionDef:
        selected = frozenset(self.assignments_by_name.values())
        body: list[ast.stmt] = []
        for statement in self.node.body:
            if statement not in selected:
                body.append(statement)
                continue
            value = SingleAssignmentAndValueNameProjection(statement).value
            if value is None:
                raise ValueError(
                    "Local projection requires a single-name assignment with a value"
                )
            body.append(ast.Expr(value=value))
        without_binding = copy.copy(self.node)
        without_binding.body = body
        return without_binding

    def require_reference_order(self, references: tuple[ast.Name, ...]) -> None:
        spans = {
            name: SourceByteSpan.require_node(statement)
            for name, statement in self.assignments_by_name.items()
        }
        for read in references:
            span = spans[read.id]
            if (read.lineno - 1, read.col_offset) < (
                span.end_line_index,
                span.end_byte,
            ):
                raise ValueError(
                    f"Local binding {read.id!r} is read before its initializer completes"
                )


@dataclass(frozen=True)
class FunctionLocalBindings(LocalBindingSelection, FunctionNamedBindingsABC):
    """Selected local bindings share one initializer and scope traversal."""


@dataclass(frozen=True)
class FunctionLocalBinding(FunctionBindingABC, LocalBindingSelection):
    """One direct, single-name assignment with no other writes to its binding."""

    selection_type = FunctionLocalBindings

    @property
    def assignment(self) -> ast.stmt:
        return self.assignments_by_name[self.binding_name]


@dataclass(frozen=True)
class FunctionBindingSelections(FunctionBindingsABC):
    """Joint parameter/local selection, sharing the final lexical traversal."""

    selections: tuple[FunctionBindingsABC, ...]

    def selected_names(self) -> frozenset[str]:
        return frozenset().union(
            *(selection.selected_names() for selection in self.selections)
        )

    def without_binding(self) -> ast.FunctionDef | ast.AsyncFunctionDef:
        node = self.node
        for selection in self.selections:
            node = replace(selection, node=node).without_binding()
        return node

    def require_reference_order(self, references: tuple[ast.Name, ...]) -> None:
        for selection in self.selections:
            names = selection.selected_names()
            selection.require_reference_order(
                tuple(read for read in references if read.id in names)
            )


@dataclass(frozen=True)
class _AnnotatedAssignmentReads(StatementValueQuestion[None]):
    """A valued annotation reads its value, then its target; a bare one reads neither."""

    collector: _DeclarationDependencyCollector
    target: ast.expr

    def _visit_value(self, value: ast.expr) -> None:
        self.collector.visit(value)

    def supplied(self, value: SuppliedValue) -> None:
        self._visit_value(value.value)
        self.collector.visit(self.target)

    def bare(self, value: NoStatementValue) -> None:
        """A bare annotation reads no value and binds no target."""


@dataclass(frozen=True)
class _TypeAliasAnnotatedAssignmentReads(_AnnotatedAssignmentReads):
    """PEP 613 `Name: TypeAlias = ...` evaluates its RHS as a type expression."""

    def _visit_value(self, value: ast.expr) -> None:
        self.collector.visit_annotation(value)


class _DeclarationDependencyCollector(
    FunctionAnnotationVisitor,
    LexicalScopeContext,
    DictionaryEvaluationVisitor[None],
):
    """Resolve names against the lexical scopes carried by moved declarations."""

    def visit_unordered_annotations(self, roots: tuple[ast.expr, ...]) -> None:
        """Inventory cannot choose class bindings from an unknown root order."""
        scope = self._active_class_scope
        if scope is None:
            super().visit_unordered_annotations(roots)
            return
        bindings = ScopeBindingCollector()
        for expression in roots:
            bindings.visit(expression)
        with scope.unproved_execution(bindings.bound_names):
            super().visit_unordered_annotations(roots)

    def __init__(self) -> None:
        super().__init__()
        self.use = DeclarationDependencyUse.EXECUTION
        self.binding_phase = ModuleBindingResolutionPhase.SOURCE_POSITION
        self.annotation_count = 0
        self._current_stmt_idx = -1
        self.name_surfaces: list[ModuleNameReferenceSurface] = []
        self.name_surface_stmt_indices: list[int] = []
        self.name_bindings: list[ModuleNameReferenceSurface] = []
        self.stringized_annotation_surfaces: list[StringizedAnnotationSurface] = []
        self.stringized_stmt_indices: list[int] = []

    def visit_Module(self, node: ast.Module) -> None:
        with self._scope(ModuleNamespaceScope(node)):
            for stmt_idx, stmt in enumerate(node.body):
                self._current_stmt_idx = stmt_idx
                self.visit(stmt)
            self._current_stmt_idx = -1

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._record_class_binding((node.id,), LexicalNameResolution.INTERNAL)
            return
        if isinstance(node.ctx, ast.Del):
            self._record_class_binding((node.id,), LexicalNameResolution.EXTERNAL)
            return
        resolution, binding_scope = self._resolve_name_binding(node.id)
        self._record_reference(node, resolution, binding_scope)

    def _record_reference(
        self,
        node: ast.Name,
        resolution: LexicalNameResolution,
        binding_scope: ast.AST | None,
    ) -> None:
        surface = ModuleNameReferenceSurface(
            owner_classes=self.owner_classes,
            reference=node,
            use=self.use,
            binding_phase=self.binding_phase,
            resolution=resolution,
            binding_scope=binding_scope,
        )
        self.name_bindings.append(surface)
        if resolution.is_external_candidate:
            self.name_surfaces.append(surface)
            self.name_surface_stmt_indices.append(self._current_stmt_idx)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        super().visit_Lambda(node)
        with self._scope(FunctionBindingProjection.from_function(node)):
            with self._binding_phase(ModuleBindingResolutionPhase.FINAL_MODULE):
                self.visit(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_class(node)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        with self._type_parameter_scope(node):
            self._visit_type_parameters(node)
            self._visit_annotation(node.value)
        self._record_class_binding((node.name.id,), LexicalNameResolution.INTERNAL)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        reads_cls = (
            _TypeAliasAnnotatedAssignmentReads
            if ExpressionReference.decoded(node.annotation).terminal_name == "TypeAlias"
            else _AnnotatedAssignmentReads
        )
        StatementValue.of(node).answer(reads_cls(self, node.target))
        self._visit_annotation(
            node.annotation,
            evaluation_sensitive=(self.scopes[-1].records_variable_annotations),
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self.visit(node.target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            resolution, binding_scope = self._resolve_name_binding(node.target.id)
            self._record_reference(
                node.target,
                self.scopes[-1].augmented_read_resolution(resolution),
                binding_scope,
            )
        else:
            self.visit(node.target)
        self.visit(node.value)
        self._record_class_binding(
            _store_names(node.target), LexicalNameResolution.INTERNAL
        )

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        self._record_class_binding(
            ImportBoundNameProjection(node).names(), LexicalNameResolution.INTERNAL
        )

    visit_ImportFrom = visit_Import

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node, (node.key, node.value))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        first, *remaining = node.generators
        self.visit(first.iter)
        with self._binding_phase(ModuleBindingResolutionPhase.FINAL_MODULE):
            self._visit_comprehension_tail(
                node,
                first,
                remaining,
                (node.elt,),
            )

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit_argument_defaults(node.args)
        with self._type_parameter_scope(node):
            self._visit_type_parameters(node)
            self.visit_function_annotations(node)
            with self._scope(FunctionBindingProjection.from_function(node)):
                with self._binding_phase(ModuleBindingResolutionPhase.FINAL_MODULE):
                    self._visit_nodes(node.body)
        self._record_class_binding((node.name,), LexicalNameResolution.INTERNAL)

    def _visit_class(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        with self._type_parameter_scope(node):
            for base in node.bases:
                self.visit(base)
            for keyword in node.keywords:
                self.visit(keyword)
            self._visit_type_parameters(node)
            with self._scope(ClassNamespaceScope(node=node)):
                self._visit_nodes(node.body)
        self._record_class_binding((node.name,), LexicalNameResolution.INTERNAL)

    def _visit_type_parameters(
        self,
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | ast.TypeAlias,
    ) -> None:
        for expression in TYPE_PARAMETERS.expressions(node):
            self._visit_annotation(expression)

    def _visit_annotation(
        self,
        expression: ast.expr,
        *,
        evaluation_sensitive: bool = True,
    ) -> None:
        if evaluation_sensitive:
            self.annotation_count += 1
        stringized_surfaces = StringizedAnnotationSurface.from_annotation(
            expression,
            owner_classes=self.owner_classes,
        )
        self.stringized_annotation_surfaces.extend(stringized_surfaces)
        if stringized_surfaces:
            self.stringized_stmt_indices.extend(
                (self._current_stmt_idx,) * len(stringized_surfaces)
            )
        with self._dependency_use(DeclarationDependencyUse.EVALUATED_ANNOTATION):
            self.visit(expression)
            for surface in stringized_surfaces:
                if surface.expression is not None:
                    self._visit_deferred_annotation(surface.expression)

    visit_annotation = _visit_annotation

    def _visit_deferred_annotation(self, expression: ast.expr) -> None:
        """Visit names recursively encoded by one annotation string."""

        with self._dependency_use(DeclarationDependencyUse.DEFERRED_ANNOTATION):
            self.visit(expression)
            for surface in StringizedAnnotationSurface.from_annotation(expression):
                if surface.expression is not None:
                    self._visit_deferred_annotation(surface.expression)

    @contextmanager
    def _type_parameter_scope(
        self,
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | ast.TypeAlias,
    ) -> Iterator[None]:
        parameter_names = _type_parameter_names(node)
        context = (
            self._scope(
                TypeParameterScope(
                    node=node,
                    local_names=parameter_names,
                    global_names=frozenset(),
                    nonlocal_names=frozenset(),
                )
            )
            if parameter_names
            else nullcontext()
        )
        with context:
            yield

    def _visit_comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp,
        result_expressions: tuple[ast.expr, ...],
    ) -> None:
        first, *remaining = node.generators
        self.visit(first.iter)
        self._visit_comprehension_tail(
            node,
            first,
            remaining,
            result_expressions,
        )

    def _visit_comprehension_tail(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        first: ast.comprehension,
        remaining: list[ast.comprehension],
        result_expressions: tuple[ast.expr, ...],
    ) -> None:
        scope = FunctionBindingProjection.from_comprehension(node)
        with self._scope(scope):
            for condition in first.ifs:
                self.visit(condition)
            for generator in remaining:
                self.visit(generator.iter)
                for condition in generator.ifs:
                    self.visit(condition)
            self._visit_nodes(result_expressions)

    def _record_class_binding(
        self,
        names: Iterable[str],
        resolution: LexicalNameResolution,
    ) -> None:
        scope = self._active_class_scope
        if scope is not None:
            scope.record(names, resolution)

    def _visit_nodes(self, nodes: Iterable[ast.AST]) -> None:
        for node in nodes:
            self.visit(node)

    def _visit_alternatives(self, branches: Iterable[Iterable[ast.AST]]) -> None:
        scope = self._active_class_scope
        if scope is None:
            for branch in branches:
                self._visit_nodes(branch)
            return
        before = dict(scope.bindings)
        alternatives = []
        for branch in branches:
            scope.bindings = dict(before)
            self._visit_nodes(branch)
            alternatives.append(scope.bindings)
        scope.join(alternatives)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._visit_alternatives((node.body, node.orelse))

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        self._visit_alternatives(((node.body,), (node.orelse,)))

    def _visit_short_circuit(self, expressions: list[ast.expr]) -> None:
        alternatives = []
        scope = self._active_class_scope
        for expression in expressions:
            self.visit(expression)
            if scope is not None:
                alternatives.append(dict(scope.bindings))
        if scope is not None:
            scope.join(alternatives)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self._visit_short_circuit(node.values)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.visit(node.left)
        self._visit_short_circuit(node.comparators)

    def _visit_unproved_control_flow(self, node: ast.AST) -> None:
        """Retain uncertainty for effects needing loop or exception path proofs."""

        scope = self._active_class_scope
        if scope is None:
            self.generic_visit(node)
            return
        bindings = ScopeBindingCollector()
        bindings.visit(node)
        with scope.unproved_execution(bindings.bound_names):
            self.generic_visit(node)

    visit_For = _visit_unproved_control_flow
    visit_AsyncFor = _visit_unproved_control_flow
    visit_While = _visit_unproved_control_flow
    visit_Try = _visit_unproved_control_flow
    visit_TryStar = _visit_unproved_control_flow
    visit_With = _visit_unproved_control_flow
    visit_AsyncWith = _visit_unproved_control_flow
    visit_Match = _visit_unproved_control_flow

    @contextmanager
    def _dependency_use(
        self,
        use: DeclarationDependencyUse,
    ) -> Iterator[None]:
        previous = self.use
        self.use = use
        try:
            yield
        finally:
            self.use = previous

    @contextmanager
    def _binding_phase(
        self,
        phase: ModuleBindingResolutionPhase,
    ) -> Iterator[None]:
        previous = self.binding_phase
        self.binding_phase = phase
        try:
            yield
        finally:
            self.binding_phase = previous


def _type_parameter_names(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | ast.TypeAlias,
) -> frozenset[str]:
    return frozenset(TYPE_PARAMETERS.names(node))
