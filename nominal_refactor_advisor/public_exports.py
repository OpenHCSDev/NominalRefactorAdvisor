"""A module's public export contract: its __all__ declaration or Python's implicit underscore convention."""

from __future__ import annotations

import ast
from abc import (
    ABC,
    abstractmethod,
)
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import (
    Self,
    cast,
)

from nominal_refactor_advisor.ast_projection import (
    StatementValues,
    single_name_targets,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.export_tools import PYTHON_PUBLIC_EXPORT_ASSIGNMENT
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY


class CompactPublicNameExposure(StrEnum):
    """Proof result for one name on a module's declared public surface."""

    PUBLIC = "public", True
    PRIVATE = "private", False
    UNRESOLVED = "unresolved", True

    def __new__(cls, value: str, blocks_closed_boundary: bool) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member._blocks_closed_boundary = blocks_closed_boundary
        return member

    @property
    def blocks_closed_boundary(self) -> bool:
        return self._blocks_closed_boundary

    @property
    def proves_public_exposure(self) -> bool:
        return self is type(self).PUBLIC

    @property
    def introduces_uncertainty(self) -> bool:
        return self is type(self).UNRESOLVED


class CompactModulePublicExportContract(ABC):
    """Representation-independent declaration of one module's export policy."""

    @abstractmethod
    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        raise NotImplementedError

    @abstractmethod
    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        """The moved names whose removal from this module breaks its contract."""

        raise NotImplementedError


@dataclass(frozen=True)
class CompactImplicitPublicExportContract(CompactModulePublicExportContract):
    """Python's implicit convention: leading-underscore bindings are private."""

    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        return (
            CompactPublicNameExposure.PRIVATE
            if name.startswith("_")
            else CompactPublicNameExposure.PUBLIC
        )

    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        del moved_names
        return ()


@dataclass(frozen=True)
class CompactExplicitPublicExportContract(CompactModulePublicExportContract):
    """One statically complete ``__all__`` membership declaration."""

    exported_names: tuple[str, ...]

    @classmethod
    def from_declaration(
        cls,
        declaration: ModulePublicExportSourceAuthority,
    ) -> CompactExplicitPublicExportContract | None:
        names = declaration.exported_names
        if names is None:
            return None
        return cls(names)

    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        return (
            CompactPublicNameExposure.PUBLIC
            if name in self.exported_names
            else CompactPublicNameExposure.PRIVATE
        )

    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        """An exported name may not leave while `__all__` stays and lists it.
        When `__all__` moves with every name it lists, the contract moves whole
        and nothing is broken."""

        if "__all__" in moved_names and frozenset(self.exported_names) <= frozenset(
            moved_names
        ):
            return ()
        return tuple(name for name in moved_names if name in self.exported_names)


@dataclass(frozen=True)
class CompactUnresolvedPublicExportContract(CompactModulePublicExportContract):
    """A dynamic or otherwise incomplete ``__all__`` declaration."""

    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        del name
        return CompactPublicNameExposure.UNRESOLVED

    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        return moved_names


class _ModuleScopeNameReferenceCollector(ast.NodeVisitor):
    """Collect one module binding's syntax without entering child namespaces."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.references: list[ast.Name] = []

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.name:
            self.references.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


def _module_scope_name_references(
    module: ast.Module,
    name: str,
) -> tuple[ast.Name, ...]:
    collector = _ModuleScopeNameReferenceCollector(name)
    collector.visit(module)
    return tuple(collector.references)


@dataclass(frozen=True)
class PublicExportNameReference:
    """One exact string literal in a static public-export declaration."""

    literal: ast.Constant

    @property
    def name(self) -> str:
        return cast(str, self.literal.value)

    def __post_init__(self) -> None:
        if not isinstance(self.literal.value, str):
            raise ValueError("Public export reference must contain a string")

    def renamed_source(self, literal_source: str, new_name: str) -> str:
        if literal_source.count(self.name) != 1:
            raise ValueError("Public export reference cannot be reconstructed")
        return literal_source.replace(self.name, new_name, 1)


class _ShallowNodeVisitor(ast.NodeVisitor):
    """AST visitor that dispatches only on the directly visited node."""

    def generic_visit(self, node: ast.AST) -> None:
        return


class _SingleNameIdReader(_ShallowNodeVisitor):
    """Read the identifier of a bare `ast.Name` expression, or `None`."""

    def __init__(self) -> None:
        self.name_id: str | None = None

    def visit_Name(self, node: ast.Name) -> None:
        self.name_id = node.id

    @classmethod
    def read(cls, expr: ast.expr) -> str | None:
        reader = cls()
        reader.visit(expr)
        return reader.name_id


class _PublicNamesModuleBindingCollector(_ShallowNodeVisitor):
    """Collect module-scope bindings relevant to `public_names_from_objects(...)`."""

    def __init__(self) -> None:
        self.direct_helper_names: set[str] = set()
        self.module_helper_names: set[str] = set()
        self.binding_counts: dict[str, int] = {}
        self.direct_object_names: dict[str, str] = {}
        self.simple_aliases: dict[str, str] = {}

    def collect(self, module: ast.Module) -> None:
        for statement in module.body:
            for bound_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)):
                self.binding_counts[bound_name] = self.binding_counts.get(bound_name, 0) + 1
            self.visit(statement)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.direct_object_names[node.name] = node.name

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.direct_object_names[node.name] = node.name

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.direct_object_names[node.name] = node.name

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "python_introspect":
                self.module_helper_names.add(alias.asname or alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        is_introspect = node.module == "python_introspect" and node.level == 0
        for alias in node.names:
            bound = alias.asname or alias.name
            if is_introspect and alias.name == "public_names_from_objects":
                self.direct_helper_names.add(bound)
            elif bound == alias.name and alias.name != "*":
                self.direct_object_names[alias.name] = alias.name

    def visit_Assign(self, node: ast.Assign) -> None:
        targets = single_name_targets(node)
        if len(targets) != 1:
            return
        source_name = _SingleNameIdReader.read(node.value)
        if source_name is not None:
            self.simple_aliases[targets[0].id] = source_name

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        targets = single_name_targets(node)
        if len(targets) != 1:
            return
        for _target, supplied in StatementValues.keyed(((targets[0], node),)).supplied:
            source_name = _SingleNameIdReader.read(supplied.value)
            if source_name is not None:
                self.simple_aliases[targets[0].id] = source_name

    def resolved_object_name_map(self) -> dict[str, str]:
        object_name_map: dict[str, str] = {
            name: resolved
            for name, resolved in self.direct_object_names.items()
            if self.binding_counts.get(name) == 1
        }
        for alias_name in self.simple_aliases:
            if self.binding_counts.get(alias_name) != 1:
                continue
            cursor = alias_name
            seen: set[str] = set()
            while cursor in self.simple_aliases and cursor not in seen:
                if self.binding_counts.get(cursor) != 1:
                    break
                seen.add(cursor)
                cursor = self.simple_aliases[cursor]
            if cursor in object_name_map:
                object_name_map[alias_name] = object_name_map[cursor]
        return object_name_map


class _PublicNamesCalleeMatcher(_ShallowNodeVisitor):
    """Check whether a call target names `python_introspect.public_names_from_objects`."""

    def __init__(self, collector: _PublicNamesModuleBindingCollector) -> None:
        self._collector = collector
        self.matched = False

    def visit_Name(self, node: ast.Name) -> None:
        self.matched = (
            node.id in self._collector.direct_helper_names
            and self._collector.binding_counts.get(node.id) == 1
        )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr != "public_names_from_objects":
            return
        mod_name = _SingleNameIdReader.read(node.value)
        self.matched = (
            mod_name is not None
            and mod_name in self._collector.module_helper_names
            and self._collector.binding_counts.get(mod_name) == 1
        )


class _StringConstantDecoder(_ShallowNodeVisitor):
    """Decode one string `ast.Constant` into a `PublicExportNameReference`."""

    def __init__(self) -> None:
        self.reference: PublicExportNameReference | None = None

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            self.reference = PublicExportNameReference(node)
        except ValueError:
            self.reference = None

    @classmethod
    def decode(cls, expr: ast.expr) -> PublicExportNameReference | None:
        decoder = cls()
        decoder.visit(expr)
        return decoder.reference


class _StringSequenceDecoder(_ShallowNodeVisitor):
    """Decode a static list/tuple of string literals into `PublicExportNameReference`s."""

    def __init__(self) -> None:
        self.references: list[PublicExportNameReference] = []
        self.valid = False

    def _decode_elements(self, elements: list[ast.expr]) -> None:
        refs: list[PublicExportNameReference] = []
        for elt in elements:
            ref = _StringConstantDecoder.decode(elt)
            if ref is None:
                return
            refs.append(ref)
        self.references = refs
        self.valid = True

    def visit_List(self, node: ast.List) -> None:
        self._decode_elements(node.elts)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._decode_elements(node.elts)


class _PublicNamesArgDecoder(ast.NodeVisitor):
    """Decode positional arguments of `public_names_from_objects(...)`."""

    def __init__(self, object_name_map: dict[str, str]) -> None:
        self._object_name_map = object_name_map
        self.exported: list[str] = []
        self.literal_refs: list[PublicExportNameReference] = []
        self.valid = True

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            ref = PublicExportNameReference(node)
        except ValueError:
            self.valid = False
            return
        self.exported.append(ref.name)
        self.literal_refs.append(ref)

    def visit_Name(self, node: ast.Name) -> None:
        resolved = self._object_name_map.get(node.id)
        if resolved is None:
            self.valid = False
            return
        self.exported.append(resolved)

    def generic_visit(self, node: ast.AST) -> None:
        self.valid = False


class _PublicNamesCallDecoder(_ShallowNodeVisitor):
    """Decode `__all__ = public_names_from_objects(...)` when statically proven."""

    def __init__(self, collector: _PublicNamesModuleBindingCollector) -> None:
        self._collector = collector
        self.result: tuple[tuple[str, ...], tuple[PublicExportNameReference, ...]] | None = None

    def visit_Call(self, node: ast.Call) -> None:
        callee = _PublicNamesCalleeMatcher(self._collector)
        callee.visit(node.func)
        if not callee.matched:
            return
        arg_decoder = _PublicNamesArgDecoder(self._collector.resolved_object_name_map())
        for arg in node.args:
            arg_decoder.visit(arg)
            if not arg_decoder.valid:
                return
        for keyword in node.keywords:
            if keyword.arg != "extra_names":
                return
            seq_decoder = _StringSequenceDecoder()
            seq_decoder.visit(keyword.value)
            if not seq_decoder.valid:
                return
            for ref in seq_decoder.references:
                arg_decoder.exported.append(ref.name)
                arg_decoder.literal_refs.append(ref)
        self.result = (sorted_tuple(arg_decoder.exported), tuple(arg_decoder.literal_refs))


def _resolve_public_names_from_objects_call(
    module: ast.Module,
    value: ast.expr,
) -> tuple[tuple[str, ...], tuple[PublicExportNameReference, ...]] | None:
    """Statically resolve `__all__ = public_names_from_objects(...)` imported from
    `python_introspect` when every argument's runtime exported name is proven."""

    collector = _PublicNamesModuleBindingCollector()
    collector.collect(module)
    decoder = _PublicNamesCallDecoder(collector)
    decoder.visit(value)
    return decoder.result


@dataclass(frozen=True)
class ModulePublicExportSourceAuthority:
    """Exact source declaration from which a module export contract is derived."""

    statement: ast.Assign | ast.AnnAssign
    target: ast.Name
    value: ast.expr
    _call_exported_names: tuple[str, ...] | None = None
    _call_literal_references: tuple[PublicExportNameReference, ...] | None = None

    @cached_property
    def literal_references(self) -> tuple[PublicExportNameReference, ...] | None:
        """Validate the whole literal sequence before exposing any member sites."""
        if self._call_literal_references is not None:
            return self._call_literal_references
        if not isinstance(self.value, ast.List | ast.Tuple):
            return None
        references = []
        for element in self.value.elts:
            if not isinstance(element, ast.Constant):
                return None
            try:
                references.append(PublicExportNameReference(element))
            except ValueError:
                return None
        return tuple(references)

    @cached_property
    def exported_names(self) -> tuple[str, ...] | None:
        """Complete static set of exported names, if proven."""
        if self._call_exported_names is not None:
            return self._call_exported_names
        references = self.literal_references
        if references is None:
            return None
        return sorted_tuple({reference.name for reference in references})

    @staticmethod
    def export_targets(
        statement: ast.Assign | ast.AnnAssign,
    ) -> tuple[ast.Name, ...]:
        """The `__all__` name a module-scope assignment binds, if it binds it."""

        return tuple(
            target
            for target in single_name_targets(statement)
            if target.id == PYTHON_PUBLIC_EXPORT_ASSIGNMENT
        )

    @classmethod
    def from_module(
        cls,
        module: ast.Module,
    ) -> ModulePublicExportSourceAuthority | None:
        # A bare `__all__: T` declares no export list.
        declarations = tuple(
            cls(statement, target, supplied.value)
            for (target, statement), supplied in StatementValues.keyed(
                ((target, statement), statement)
                for statement in module.body
                if isinstance(statement, ast.Assign | ast.AnnAssign)
                for target in cls.export_targets(statement)
            ).supplied
        )
        if len(declarations) != 1:
            return None
        declaration = declarations[0]
        references = _module_scope_name_references(
            module,
            PYTHON_PUBLIC_EXPORT_ASSIGNMENT,
        )
        if references != (declaration.target,):
            return None
        resolved_call = _resolve_public_names_from_objects_call(
            module, declaration.value
        )
        if resolved_call is None:
            return declaration
        call_exported_names, call_literal_refs = resolved_call
        return cls(
            statement=declaration.statement,
            target=declaration.target,
            value=declaration.value,
            _call_exported_names=call_exported_names,
            _call_literal_references=call_literal_refs,
        )

    def name_references(self, name: str) -> tuple[PublicExportNameReference, ...]:
        references = self.literal_references
        if references is None:
            return ()
        return tuple(reference for reference in references if reference.name == name)


def module_public_export_contract(
    parsed_module: ParsedModule,
) -> CompactModulePublicExportContract:
    module = parsed_module.module
    if PYTHON_PUBLIC_EXPORT_ASSIGNMENT not in (
        LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(module.body)
    ):
        return CompactImplicitPublicExportContract()
    declaration = ModulePublicExportSourceAuthority.from_module(module)
    if declaration is None:
        return CompactUnresolvedPublicExportContract()
    return (
        CompactExplicitPublicExportContract.from_declaration(declaration)
        or CompactUnresolvedPublicExportContract()
    )
