"""Dependency-tracked invalidation core shared across diff-base head, base, typing, and caches.

Hoists declaration-unit slicing, transitive name/family closure, and exact
provider-to-consumer invalidation into one nominal owner inside NRA (zero
dependency on any consumer repository):

1. ``DeclarationUnit`` + ``ModuleDeclarationUnits`` + ``ModuleUnitDelta``:
   splits Python modules into AST-digested declaration units (functions,
   module bindings, class headers, class members/signatures, instance fields,
   family memberships, side effects, import-time code), tracking unannotated
   functions explicitly so an AST signature match never hides a body-induced
   inferred return-type change.
2. ``SourceDependencyGraph`` + ``DependencyInvalidationPlan``:
   computes exact provider->consumer, class-family (MRO ancestors, descendants,
   and siblings), and symbol/attribute-reference closures using
   ``semantic_algebra.DirectedGraph.closure_from`` so changing 2-7 files
   invalidates only the affected closure while unrelated modules do zero work.
3. ``FamilyProjectionDelta`` + ``family_projection_context_signature`` +
   ``DetectorInvalidationScope``:
   keys compact detectors by their declared ``CollectedFamily`` content
   signatures (never all 989 raw module hashes) so untouched families hit in
   O(|changed|) without loading untouched modules.
4. ``ForkPointArtifactKey`` + ``SerializedArtifactBundle`` +
   ``ForkPointArtifactRegistry``:
   shared fork-point baseline artifact seam storing opaque ``(path, bytes)``
   compiler/detector payloads keyed by exact provenance (including
   ``ForkPointKey`` / provider search order, never PR-specific ``report_roots``).
"""

from __future__ import annotations

import ast
import dis
import hashlib
import json
import sys
import threading
import types
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Generic, TypeVar

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.cache_checkout import (
    checkout_relative_path,
    checkout_relative_paths,
    inferred_checkout_roots,
)
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.fork_point_types import CommitCodeIdentity
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.semantic_algebra import DirectedGraph


def _digest_text(text: str) -> str:
    return hashlib.blake2s(text.encode(), digest_size=12).hexdigest()


def _digest_json(payload: object, *, hex_chars: int = 16) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.blake2s(raw, digest_size=hex_chars // 2).hexdigest()


def _terminal_name(expr: ast.expr) -> str | None:
    return ExpressionReference.decoded(expr).terminal_name


def _bound_target_name(target: ast.expr) -> str | None:
    return ExpressionReference.decoded(target).identifier


def _loaded_names(node: ast.AST) -> frozenset[str]:
    return frozenset(
        name
        for child in ast.walk(node)
        if (name := ExpressionReference.decoded(child).terminal_name) is not None
    )


def _docstring_stmt(
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.stmt | None:
    """Return `node`'s leading docstring statement if present, else ``None``."""

    if node.body and ast.get_docstring(node, clean=False) is not None:
        return node.body[0]
    return None


class _ImportTimeCodeReducer(ast.NodeTransformer):
    """Strip function/method bodies while preserving signatures, decorators, defaults, and docstrings."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        doc_stmt = _docstring_stmt(node)
        kept_body: list[ast.stmt] = [doc_stmt] if doc_stmt is not None else [ast.Pass()]
        return ast.FunctionDef(
            name=node.name,
            args=node.args,
            body=kept_body,
            decorator_list=node.decorator_list,
            returns=node.returns,
            type_comment=node.type_comment,
            type_params=node.type_params,
        )

    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> ast.AsyncFunctionDef:
        doc_stmt = _docstring_stmt(node)
        kept_body: list[ast.stmt] = [doc_stmt] if doc_stmt is not None else [ast.Pass()]
        return ast.AsyncFunctionDef(
            name=node.name,
            args=node.args,
            body=kept_body,
            decorator_list=node.decorator_list,
            returns=node.returns,
            type_comment=node.type_comment,
            type_params=node.type_params,
        )


def _signature_skeleton(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
    """Signature, decorators, defaults, and return annotation of a callable without its body."""

    return type(node)(
        name=node.name,
        args=node.args,
        body=[ast.Pass()],
        decorator_list=node.decorator_list,
        returns=node.returns,
        type_comment=node.type_comment,
        type_params=node.type_params,
    )


@dataclass
class _ModuleDeltaAccumulator:
    """Mutable collector filled in a single polymorphic pass over touched `DeclarationUnit` keys."""

    classes: set[str] = field(default_factory=set)
    members: set[str] = field(default_factory=set)
    top_level: set[str] = field(default_factory=set)
    interface_names: set[str] = field(default_factory=set)
    changed_unannotated: set[str] = field(default_factory=set)
    has_side_effect: bool = False
    has_non_function_change: bool = False


class _TrackedUsageUnit:
    """Capability mixin for declaration units carried forward into `CodeManifest.used_keys()`."""

    @classmethod
    def collect_used_key(cls, key: str, target: list[str]) -> None:
        target.append(key)

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del qualified, path
        return key in reads.used


class DeclarationUnit(Case):
    """Nominal kind of declaration unit a Python source splits into for fine-grained invalidation."""

    @classmethod
    def key(cls, qualified: str) -> str:
        return f"{cls.value}:{qualified}"

    @classmethod
    def of_key(cls, key: str) -> type[DeclarationUnit]:
        kind, _sep, _rest = key.partition(":")
        return cls.of(kind)

    @staticmethod
    def qualified(key: str) -> str:
        _kind, _sep, rest = key.partition(":")
        return rest

    @classmethod
    def collect_used_key(cls, key: str, target: list[str]) -> None:
        del key, target

    @classmethod
    def signature_multiplicity(cls, raw_count: int) -> int:
        del raw_count
        return 1

    @classmethod
    def classify_delta(
        cls,
        qualified: str,
        acc: _ModuleDeltaAccumulator,
        unannotated_pool: frozenset[str],
    ) -> None:
        del unannotated_pool
        acc.has_non_function_change = True
        if qualified:
            acc.interface_names.add(qualified.split(".", 1)[0])
            acc.interface_names.add(qualified.rsplit(".", 1)[-1])

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del key, qualified, path, reads
        return False


class FunctionUnit(_TrackedUsageUnit, DeclarationUnit):
    """A full function or method body; interface-neutral only when return-annotated and compiler-verified."""

    value = "function"

    @classmethod
    def classify_delta(
        cls,
        qualified: str,
        acc: _ModuleDeltaAccumulator,
        unannotated_pool: frozenset[str],
    ) -> None:
        if "." in qualified:
            acc.members.add(qualified.rsplit(".", 1)[-1])
        else:
            acc.top_level.add(qualified)
        if qualified in unannotated_pool:
            acc.changed_unannotated.add(qualified)
            acc.interface_names.add(qualified.split(".", 1)[0])
            acc.interface_names.add(qualified.rsplit(".", 1)[-1])


class BindingUnit(DeclarationUnit):
    """A module-level assignment, annotation, function signature, or import binding."""

    value = "binding"

    @classmethod
    def classify_delta(
        cls,
        qualified: str,
        acc: _ModuleDeltaAccumulator,
        unannotated_pool: frozenset[str],
    ) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        acc.top_level.add(qualified.split(".", 1)[0])

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del key, path
        return qualified in reads.names


class ClassHeaderUnit(_TrackedUsageUnit, DeclarationUnit):
    """A class's name, bases, keywords, decorators, type parameters, and docstring."""

    value = "class_header"

    @classmethod
    def classify_delta(
        cls,
        qualified: str,
        acc: _ModuleDeltaAccumulator,
        unannotated_pool: frozenset[str],
    ) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        acc.classes.add(qualified)
        acc.top_level.add(qualified.split(".", 1)[0])

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del path
        return key in reads.used or qualified.rsplit(".", 1)[-1] in reads.names


class _ClassMemberDeclarationUnit(_TrackedUsageUnit, DeclarationUnit):
    """Shared base for class members and annotated fields carrying class-scoped identity."""

    @staticmethod
    def _owner_is_used(qualified: str, reads: BuildReads) -> bool:
        owner = qualified.rpartition(".")[0]
        return ClassHeaderUnit.key(owner) in reads.used or owner in reads.names

    @classmethod
    def classify_delta(
        cls,
        qualified: str,
        acc: _ModuleDeltaAccumulator,
        unannotated_pool: frozenset[str],
    ) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        if "." in qualified:
            acc.classes.add(qualified.rsplit(".", 1)[0])
        acc.members.add(qualified.rsplit(".", 1)[-1])


class MemberUnit(_ClassMemberDeclarationUnit):
    """A class-level attribute, ClassVar, or method signature + decorators."""

    value = "member"

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del key, path
        return cls._owner_is_used(qualified, reads) and qualified.rsplit(".", 1)[-1] in reads.names


class FieldUnit(_ClassMemberDeclarationUnit):
    """An annotated instance field shaping a class's layout, dataclass __init__, and equality."""

    value = "field"

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del key, path
        return cls._owner_is_used(qualified, reads)


class FamilyUnit(_TrackedUsageUnit, DeclarationUnit):
    """Transitive repository subclass membership of a base class."""

    value = "family"


class SideEffectUnit(DeclarationUnit):
    """Import-time statements that act rather than bind (calls, registrations, star imports)."""

    value = "side_effect"

    @classmethod
    def signature_multiplicity(cls, raw_count: int) -> int:
        return raw_count

    @classmethod
    def classify_delta(
        cls,
        qualified: str,
        acc: _ModuleDeltaAccumulator,
        unannotated_pool: frozenset[str],
    ) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        acc.has_side_effect = True

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del key, qualified
        return path in reads.imported


class WholeModuleUnit(DeclarationUnit):
    """A module's reduced import-time code (all function/method bodies stripped)."""

    value = "whole_module"

    @classmethod
    def is_selected_by_reads(
        cls,
        key: str,
        qualified: str,
        path: str,
        reads: BuildReads,
    ) -> bool:
        del key, qualified, path
        return reads.dynamic


@dataclass(frozen=True)
class ModuleDeclarationUnits:
    """Fine-grained AST declaration digests and static dependency edges for one Python module."""

    module_name: str
    units: Mapping[str, str]
    bases: Mapping[str, tuple[str, ...]]
    imported: tuple[str, ...]
    module_imports: Mapping[str, str]
    name_imports: Mapping[str, tuple[str, str]]
    loads: Mapping[str, tuple[str, ...]]
    unannotated_functions: frozenset[str]

    @classmethod
    def empty(cls, module_name: str) -> ModuleDeclarationUnits:
        """Empty unit record representing an absent (pre-add or post-delete) module."""

        return cls(
            module_name=module_name,
            units={},
            bases={},
            imported=(),
            module_imports={},
            name_imports={},
            loads={},
            unannotated_functions=frozenset(),
        )

    @classmethod
    def from_ast(cls, module_name: str, tree: ast.Module) -> ModuleDeclarationUnits:
        collector = _ModuleUnitCollector(docstring_stmt=_docstring_stmt(tree))
        for stmt in tree.body:
            collector.visit(stmt)
        reduced = _ImportTimeCodeReducer().visit(tree)
        collector.add_text(
            WholeModuleUnit.key(""),
            ast.dump(reduced, annotate_fields=False),
        )
        units = {
            key: _digest_text("\n".join(texts))
            for key, texts in sorted(collector.texts.items())
        }
        return cls(
            module_name=module_name,
            units=units,
            bases={
                qualified: tuple(bases)
                for qualified, bases in sorted(collector.bases.items())
            },
            imported=tuple(sorted(collector.imported)),
            module_imports=dict(sorted(collector.module_imports.items())),
            name_imports=dict(sorted(collector.name_imports.items())),
            loads={
                key: tuple(sorted(names))
                for key, names in sorted(collector.loads.items())
                if names
            },
            unannotated_functions=frozenset(collector.unannotated_functions),
        )

    @classmethod
    def from_parsed_module(cls, module: ParsedModule) -> ModuleDeclarationUnits:
        return cls.from_ast(module.module_name, module.module)

    @classmethod
    def from_source(cls, module_name: str, source: str) -> ModuleDeclarationUnits:
        return cls.from_ast(module_name, ast.parse(source))

    def unit_digest(self, key: str) -> str | None:
        return self.units.get(key)

    def resolved_internal_imports(self, known_modules: frozenset[str]) -> frozenset[str]:
        """Repository module names imported by this module, including ancestor packages."""

        targets: set[str] = set()
        for imported in self.imported:
            if not imported:
                continue
            if imported in known_modules:
                targets.add(imported)
            parts = imported.split(".")
            for depth in range(1, len(parts)):
                ancestor = ".".join(parts[:depth])
                if ancestor in known_modules:
                    targets.add(ancestor)
        targets.discard(self.module_name)
        return frozenset(targets)


class _ModuleUnitCollector(ast.NodeVisitor):
    """Collect declaration unit texts, base lists, import edges, and name loads from an AST."""

    CLASS_VAR_NAME: ClassVar[str] = "ClassVar"

    def __init__(self, *, docstring_stmt: ast.stmt | None = None) -> None:
        self._docstring_stmt = docstring_stmt
        self.texts: dict[str, list[str]] = {}
        self.bases: dict[str, list[str]] = {}
        self.imported: set[str] = set()
        self.module_imports: dict[str, str] = {}
        self.name_imports: dict[str, tuple[str, str]] = {}
        self.loads: dict[str, set[str]] = {}
        self.unannotated_functions: set[str] = set()

    def add_text(self, key: str, text: str) -> None:
        self.texts.setdefault(key, []).append(text)

    def bind_node(self, key: str, node: ast.AST) -> None:
        self.add_text(key, ast.dump(node, annotate_fields=False))
        self.loads.setdefault(key, set()).update(_loaded_names(node))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            self.module_imports[alias.asname or top] = alias.name if alias.asname else top
            self.imported.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if module:
            self.imported.add(module)
        for alias in node.names:
            if module:
                self.imported.add(f"{module}.{alias.name}")
            if alias.name == "*":
                self.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))
            else:
                self.name_imports[alias.asname or alias.name] = (module, alias.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function(node, "")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function(node, "")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_class(node, "")

    def visit_Assign(self, node: ast.Assign) -> None:
        self._record_binding(node, node.targets)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_binding(node, (node.target,))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._record_binding(node, (node.target,))

    def visit_Expr(self, node: ast.Expr) -> None:
        if node is not self._docstring_stmt:
            self.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))

    def generic_visit(self, node: ast.AST) -> None:
        self.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))

    def _record_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, owner: str
    ) -> None:
        qualified = f"{owner}{node.name}"
        whole = ast.dump(node, annotate_fields=False)
        self.add_text(FunctionUnit.key(qualified), whole)
        if not node.returns:
            self.unannotated_functions.add(qualified)
        signature = _signature_skeleton(node)
        if owner:
            self.bind_node(MemberUnit.key(qualified), signature)
        else:
            self.bind_node(BindingUnit.key(qualified), signature)

    def _record_binding(self, node: ast.stmt, targets: Sequence[ast.expr]) -> None:
        names = [name for target in targets if (name := _bound_target_name(target)) is not None]
        if len(names) != len(targets):
            self.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))
            return
        for name in names:
            self.bind_node(BindingUnit.key(name), node)

    def _record_class(self, node: ast.ClassDef, owner: str) -> None:
        qualified = f"{owner}{node.name}"
        doc_stmt = _docstring_stmt(node)
        header = ast.ClassDef(
            name=node.name,
            bases=node.bases,
            keywords=node.keywords,
            decorator_list=node.decorator_list,
            type_params=node.type_params,
            body=[doc_stmt] if doc_stmt is not None else [],
        )
        self.add_text(ClassHeaderUnit.key(qualified), ast.dump(header, annotate_fields=False))
        self.bases[qualified] = [
            name for base in node.bases if (name := _terminal_name(base)) is not None
        ]
        _ClassBodyUnitCollector(self, qualified, docstring_stmt=doc_stmt).visit_body(node.body)


class _ClassBodyUnitCollector(ast.NodeVisitor):
    """Collect class-level members, fields, nested classes, and side effects."""

    def __init__(
        self,
        module_collector: _ModuleUnitCollector,
        qualified: str,
        *,
        docstring_stmt: ast.stmt | None = None,
    ) -> None:
        self._module = module_collector
        self._qualified = qualified
        self._docstring_stmt = docstring_stmt

    def visit_body(self, body: Sequence[ast.stmt]) -> None:
        for stmt in body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._module._record_function(node, f"{self._qualified}.")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._module._record_function(node, f"{self._qualified}.")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._module.add_text(MemberUnit.key(f"{self._qualified}.{node.name}"), node.name)
        self._module._record_class(node, f"{self._qualified}.")

    def visit_Assign(self, node: ast.Assign) -> None:
        self._record_member(node, node.targets, MemberUnit)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        unit_kind: type[DeclarationUnit] = (
            MemberUnit
            if _terminal_name(node.annotation) == _ModuleUnitCollector.CLASS_VAR_NAME
            else FieldUnit
        )
        self._record_member(node, (node.target,), unit_kind)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._record_member(node, (node.target,), MemberUnit)

    def visit_Expr(self, node: ast.Expr) -> None:
        if node is not self._docstring_stmt:
            self._module.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))

    def generic_visit(self, node: ast.AST) -> None:
        self._module.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))

    def _record_member(
        self,
        node: ast.stmt,
        targets: Sequence[ast.expr],
        unit_kind: type[DeclarationUnit],
    ) -> None:
        names = [name for target in targets if (name := _bound_target_name(target)) is not None]
        if len(names) != len(targets):
            self._module.add_text(SideEffectUnit.key(""), ast.dump(node, annotate_fields=False))
            return
        for name in names:
            self._module.bind_node(unit_kind.key(f"{self._qualified}.{name}"), node)


@dataclass(frozen=True)
class ModuleUnitDelta:
    """Exact declaration-unit differences between base and head versions of one module."""

    module_name: str
    added_units: frozenset[str]
    removed_units: frozenset[str]
    changed_units: frozenset[str]
    changed_unannotated_functions: frozenset[str]
    changed_classes: frozenset[str]
    changed_member_names: frozenset[str]
    changed_top_level_names: frozenset[str]
    interface_changed_names: frozenset[str]
    has_side_effect_change: bool
    has_non_function_change: bool

    @classmethod
    def between(
        cls,
        module_name: str,
        base: ModuleDeclarationUnits,
        head: ModuleDeclarationUnits,
    ) -> ModuleUnitDelta:
        base_units = base.units
        head_units = head.units
        base_keys = frozenset(base_units)
        head_keys = frozenset(head_units)
        added = head_keys - base_keys
        removed = base_keys - head_keys
        changed = frozenset(
            key
            for key in base_keys & head_keys
            if base_units[key] != head_units[key]
        )
        unannotated_pool = base.unannotated_functions | head.unannotated_functions
        acc = _ModuleDeltaAccumulator()
        for key in added | removed | changed:
            DeclarationUnit.of_key(key).classify_delta(
                DeclarationUnit.qualified(key),
                acc,
                unannotated_pool,
            )
        return cls(
            module_name=module_name,
            added_units=added,
            removed_units=removed,
            changed_units=changed,
            changed_unannotated_functions=frozenset(acc.changed_unannotated),
            changed_classes=frozenset(acc.classes),
            changed_member_names=frozenset(acc.members),
            changed_top_level_names=frozenset(acc.top_level),
            interface_changed_names=frozenset(acc.interface_names),
            has_side_effect_change=acc.has_side_effect,
            has_non_function_change=acc.has_non_function_change,
        )

    @property
    def all_touched_units(self) -> frozenset[str]:
        return self.added_units | self.removed_units | self.changed_units

    @property
    def is_annotated_body_only(self) -> bool:
        """True only when every change is inside return-annotated function/method bodies.

        Never claims interface stability for unannotated functions, whose inferred
        return type can shift from a body-only edit.
        """

        return bool(
            self.all_touched_units
            and not self.changed_unannotated_functions
            and not self.has_non_function_change
        )


@dataclass(frozen=True)
class RepositoryUnitDelta:
    """Declaration-unit delta across changed modules, optionally fused with compiler interface changes."""

    changed_modules: frozenset[str]
    added_modules: frozenset[str]
    removed_modules: frozenset[str]
    module_deltas: Mapping[str, ModuleUnitDelta]
    compiler_interface_changed: frozenset[str] | None = None

    @classmethod
    def from_module_sets(
        cls,
        base_modules: ParsedModuleSet,
        head_modules: ParsedModuleSet,
        *,
        changed_module_names: Iterable[str] | None = None,
        compiler_interface_changed: Iterable[str] | None = None,
    ) -> RepositoryUnitDelta:
        base_by_name = {module.module_name: module for module in base_modules}
        head_by_name = {module.module_name: module for module in head_modules}
        if changed_module_names is None:
            candidates = (
                (frozenset(base_by_name) ^ frozenset(head_by_name))
                | frozenset(
                    name
                    for name in frozenset(base_by_name) & frozenset(head_by_name)
                    if base_by_name[name].source_signature != head_by_name[name].source_signature
                )
            )
        else:
            candidates = frozenset(changed_module_names)
        added = frozenset(name for name in candidates if name in head_by_name and name not in base_by_name)
        removed = frozenset(name for name in candidates if name in base_by_name and name not in head_by_name)
        deltas: dict[str, ModuleUnitDelta] = {}
        for name in sorted(candidates):
            base_mod = base_by_name.get(name)
            head_mod = head_by_name.get(name)
            base_units = (
                ModuleDeclarationUnits.empty(name)
                if base_mod is None
                else ModuleDeclarationUnits.from_parsed_module(base_mod)
            )
            head_units = (
                ModuleDeclarationUnits.empty(name)
                if head_mod is None
                else ModuleDeclarationUnits.from_parsed_module(head_mod)
            )
            deltas[name] = ModuleUnitDelta.between(name, base_units, head_units)
        compiler_set = (
            None
            if compiler_interface_changed is None
            else frozenset(compiler_interface_changed)
        )
        return cls(
            changed_modules=candidates,
            added_modules=added,
            removed_modules=removed,
            module_deltas=deltas,
            compiler_interface_changed=compiler_set,
        )

    @property
    def interface_changed_modules(self) -> frozenset[str]:
        """Modules whose external interface or compiler-observed contract changed."""

        ast_changed = frozenset(
            name
            for name, delta in self.module_deltas.items()
            if name in self.added_modules
            or name in self.removed_modules
            or not delta.is_annotated_body_only
        )
        if self.compiler_interface_changed is None:
            return ast_changed
        return ast_changed | self.compiler_interface_changed

    @property
    def changed_classes(self) -> frozenset[str]:
        return frozenset(
            cls_name
            for delta in self.module_deltas.values()
            for cls_name in delta.changed_classes
        )

    @property
    def changed_member_names(self) -> frozenset[str]:
        return frozenset(
            member
            for delta in self.module_deltas.values()
            for member in delta.changed_member_names
        )

    @property
    def interface_changed_names(self) -> frozenset[str]:
        return frozenset(
            symbol
            for delta in self.module_deltas.values()
            for symbol in delta.interface_changed_names
        )


@dataclass(frozen=True)
class DependencyInvalidationPlan:
    """Exact invalidation sets produced for a change against a ``SourceDependencyGraph``."""

    changed_modules: frozenset[str]
    direct_importers: frozenset[str]
    transitive_importers: frozenset[str]
    family_modules: frozenset[str]
    symbol_referencers: frozenset[str]
    interface_changed_modules: frozenset[str]
    interface_affected_modules: frozenset[str]

    @property
    def provider_consumer_affected(self) -> frozenset[str]:
        """Sound closure for cross-module structural detectors: changed modules, their
        direct importers (consumers of a changed provider), full MRO/sibling class
        families, and modules referencing changed declarations/attributes."""

        return (
            self.changed_modules
            | self.direct_importers
            | self.family_modules
            | self.symbol_referencers
        )

    @property
    def full_affected(self) -> frozenset[str]:
        """Conservative union including all transitive importers."""

        return self.provider_consumer_affected | self.transitive_importers

    def filter_modules(
        self,
        modules: ParsedModuleSet,
        *,
        include_transitive_importers: bool = False,
    ) -> ParsedModuleSet:
        selected = (
            self.full_affected
            if include_transitive_importers
            else self.provider_consumer_affected
        )
        return ParsedModuleSet.of(
            module for module in modules if module.module_name in selected
        )


@dataclass(frozen=True)
class SourceDependencyGraph:
    """Shared static dependency graph over a repository's modules, class families, and symbol references."""

    module_names: frozenset[str]
    import_graph: DirectedGraph[str]
    class_hierarchy_graph: DirectedGraph[str]
    classes_by_module: Mapping[str, frozenset[str]]
    module_by_class_fqn: Mapping[str, str]
    query_index: RepositoryQueryIndex | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_query_index(
        cls,
        index: RepositoryQueryIndex,
        *,
        include_local_imports: bool = True,
    ) -> SourceDependencyGraph:
        upstream, _downstream = index.internal_graph(include_local=include_local_imports)
        module_names = frozenset(index.modules_by_name)
        import_neighbors: dict[str, tuple[str, ...]] = {}
        for mod_name in sorted(module_names):
            targets = set(upstream.get(mod_name, ()))
            for target in tuple(targets):
                for depth in range(1, target.count(".") + 1):
                    ancestor = target.rsplit(".", depth)[0]
                    if ancestor in module_names and ancestor != mod_name:
                        targets.add(ancestor)
            targets.discard(mod_name)
            import_neighbors[mod_name] = tuple(sorted(targets))

        classes_by_module: dict[str, set[str]] = defaultdict(set)
        module_by_class_fqn: dict[str, str] = {}
        class_neighbors: dict[str, set[str]] = defaultdict(set)
        for fqn, record in index.classes_by_fqn.items():
            classes_by_module[record.owner_module].add(fqn)
            module_by_class_fqn[fqn] = record.owner_module
            class_neighbors.setdefault(fqn, set())
            for base_ref in record.resolved_bases:
                if base_ref in index.classes_by_fqn and base_ref != fqn:
                    class_neighbors[fqn].add(base_ref)
                else:
                    short = base_ref.rsplit(".", 1)[-1]
                    matches = index.classes_by_short_name.get(short, ())
                    if len(matches) == 1 and matches[0].fqn != fqn:
                        class_neighbors[fqn].add(matches[0].fqn)

        return cls(
            module_names=module_names,
            import_graph=DirectedGraph(import_neighbors),
            class_hierarchy_graph=DirectedGraph(
                {fqn: tuple(sorted(bases)) for fqn, bases in class_neighbors.items()}
            ),
            classes_by_module={
                mod: frozenset(fqns) for mod, fqns in classes_by_module.items()
            },
            module_by_class_fqn=module_by_class_fqn,
            query_index=index,
        )

    @classmethod
    def from_modules(
        cls,
        modules: ParsedModuleSet,
        *,
        query_index: RepositoryQueryIndex | None = None,
        include_local_imports: bool = True,
    ) -> SourceDependencyGraph:
        if query_index is not None:
            return cls.from_query_index(
                query_index,
                include_local_imports=include_local_imports,
            )
        module_names = frozenset(module.module_name for module in modules)
        units_by_module = {
            module.module_name: ModuleDeclarationUnits.from_parsed_module(module)
            for module in modules
        }
        import_neighbors = {
            name: tuple(sorted(units.resolved_internal_imports(module_names)))
            for name, units in sorted(units_by_module.items())
        }
        classes_by_module: dict[str, set[str]] = defaultdict(set)
        module_by_class_fqn: dict[str, str] = {}
        fqns_by_short: dict[str, list[str]] = defaultdict(list)
        for mod_name, units in units_by_module.items():
            for qualname in units.bases:
                fqn = f"{mod_name}.{qualname}"
                classes_by_module[mod_name].add(fqn)
                module_by_class_fqn[fqn] = mod_name
                fqns_by_short[qualname.rsplit(".", 1)[-1]].append(fqn)
        class_neighbors: dict[str, tuple[str, ...]] = {}
        for mod_name, units in units_by_module.items():
            for qualname, base_names in units.bases.items():
                fqn = f"{mod_name}.{qualname}"
                resolved: list[str] = []
                for base_name in base_names:
                    local_fqn = f"{mod_name}.{base_name}"
                    if local_fqn in module_by_class_fqn and local_fqn != fqn:
                        resolved.append(local_fqn)
                        continue
                    imported = units.name_imports.get(base_name)
                    if imported is not None:
                        imp_fqn = f"{imported[0]}.{imported[1]}"
                        if imp_fqn in module_by_class_fqn and imp_fqn != fqn:
                            resolved.append(imp_fqn)
                            continue
                    short_matches = fqns_by_short.get(base_name, ())
                    if len(short_matches) == 1 and short_matches[0] != fqn:
                        resolved.append(short_matches[0])
                class_neighbors[fqn] = tuple(sorted(set(resolved)))
        return cls(
            module_names=module_names,
            import_graph=DirectedGraph(import_neighbors),
            class_hierarchy_graph=DirectedGraph(class_neighbors),
            classes_by_module={
                mod: frozenset(fqns) for mod, fqns in classes_by_module.items()
            },
            module_by_class_fqn=module_by_class_fqn,
        )

    @cached_property
    def reverse_import_graph(self) -> DirectedGraph[str]:
        return self.import_graph.reversed

    @cached_property
    def reverse_class_hierarchy_graph(self) -> DirectedGraph[str]:
        return self.class_hierarchy_graph.reversed

    def class_family_modules_for(
        self,
        module_names: Iterable[str],
        *,
        class_names: frozenset[str] | None = None,
    ) -> frozenset[str]:
        """Modules holding any MRO ancestor, descendant, or sibling of touched classes."""

        seed_classes: set[str] = set()
        for mod_name in module_names:
            mod_classes = self.classes_by_module.get(mod_name, frozenset())
            if class_names is None:
                seed_classes.update(mod_classes)
            else:
                for fqn in mod_classes:
                    short = fqn.removeprefix(f"{mod_name}.")
                    if short in class_names or fqn in class_names:
                        seed_classes.add(fqn)
        if not seed_classes:
            return frozenset()
        ancestors = self.class_hierarchy_graph.closure_from(seed_classes)
        descendants = self.reverse_class_hierarchy_graph.closure_from(seed_classes)
        # Siblings share a direct ancestor with a touched class.
        direct_parents = {
            parent
            for cls_fqn in seed_classes
            for parent in self.class_hierarchy_graph.neighbors.get(cls_fqn, ())
        }
        siblings = {
            child
            for parent in direct_parents
            for child in self.reverse_class_hierarchy_graph.neighbors.get(parent, ())
        }
        all_classes = ancestors | descendants | siblings
        return frozenset(
            self.module_by_class_fqn[fqn]
            for fqn in all_classes
            if fqn in self.module_by_class_fqn
        )

    def symbol_referencing_modules(
        self,
        changed_modules: frozenset[str],
        *,
        symbol_names: frozenset[str],
        member_names: frozenset[str],
    ) -> frozenset[str]:
        """Modules referencing any changed top-level symbol or class member."""

        index = self.query_index
        if index is None or (not symbol_names and not member_names):
            return frozenset()
        referencers: set[str] = set()
        path_to_module = {mod.source_path: mod.import_name for mod in index.modules}
        for symbol in symbol_names:
            for mod_name in changed_modules:
                fqn = f"{mod_name}.{symbol}"
                for ref_path, _line, _scope, _kind, _expr in index.references_to(
                    fqn,
                    short_name=symbol,
                ):
                    owner = path_to_module.get(ref_path)
                    if owner is not None:
                        referencers.add(owner)
        for member in member_names:
            for site in index.field_accesses_by_name.get(member, ()):
                owner = path_to_module.get(site[0])
                if owner is not None:
                    referencers.add(owner)
        return frozenset(referencers)

    def invalidation_plan(
        self,
        changed_modules: Iterable[str],
        *,
        unit_delta: RepositoryUnitDelta | None = None,
        base_graph: SourceDependencyGraph | None = None,
    ) -> DependencyInvalidationPlan:
        """Compute the exact affected module sets for `changed_modules`."""

        changed = frozenset(changed_modules)
        direct_importers: set[str] = set()
        for mod in changed:
            direct_importers.update(self.reverse_import_graph.neighbors.get(mod, ()))
            if base_graph is not None:
                direct_importers.update(base_graph.reverse_import_graph.neighbors.get(mod, ()))

        transitive = set(self.reverse_import_graph.closure_from(changed))
        if base_graph is not None:
            transitive.update(base_graph.reverse_import_graph.closure_from(changed))

        if unit_delta is None:
            family = set(self.class_family_modules_for(changed, class_names=None))
            if base_graph is not None:
                family.update(base_graph.class_family_modules_for(changed, class_names=None))
        elif unit_delta.changed_classes:
            family = set(
                self.class_family_modules_for(changed, class_names=unit_delta.changed_classes)
            )
            if base_graph is not None:
                family.update(
                    base_graph.class_family_modules_for(
                        changed, class_names=unit_delta.changed_classes
                    )
                )
        else:
            family = set()

        symbol_names = (
            unit_delta.interface_changed_names if unit_delta is not None else frozenset()
        )
        member_names = (
            unit_delta.changed_member_names if unit_delta is not None else frozenset()
        )
        referencers = set(
            self.symbol_referencing_modules(
                changed,
                symbol_names=symbol_names,
                member_names=member_names,
            )
        )
        if base_graph is not None:
            referencers.update(
                base_graph.symbol_referencing_modules(
                    changed,
                    symbol_names=symbol_names,
                    member_names=member_names,
                )
            )

        interface_changed = (
            unit_delta.interface_changed_modules if unit_delta is not None else changed
        )
        interface_importers: set[str] = set()
        for mod in interface_changed:
            interface_importers.update(self.reverse_import_graph.neighbors.get(mod, ()))
            if base_graph is not None:
                interface_importers.update(
                    base_graph.reverse_import_graph.neighbors.get(mod, ())
                )
        interface_affected = (
            changed
            | interface_importers
            | family
            | referencers
        )
        return DependencyInvalidationPlan(
            changed_modules=changed,
            direct_importers=frozenset(direct_importers),
            transitive_importers=frozenset(transitive),
            family_modules=frozenset(family),
            symbol_referencers=frozenset(referencers),
            interface_changed_modules=interface_changed,
            interface_affected_modules=frozenset(interface_affected),
        )


def _module_family_content_signature(
    module: ParsedModule,
    family: type[CollectedFamily[object]],
) -> str | None:
    """Fast per-module content signature for `family` from memory or disk cache, else None."""

    if module.has_family_batch(family):
        return module.family_batch(family).content_signature
    return module.collected_family_cache.load_content_signature(family)


def single_family_projection_digest(
    modules: ParsedModuleSet,
    family: type[CollectedFamily[object]],
    effective_roots: tuple[Path | str, ...],
    *,
    compute_missing_max: int = 0,
    module_prefixes: tuple[str, ...] | None = None,
) -> str | None:
    """Deterministic digest of one `CollectedFamily`'s per-module content signatures.

    Reads cached per-module signatures first; when at most ``compute_missing_max``
    modules lack a cached signature (e.g. 2-16 newly edited files on ``head``),
    computes only those missing modules' batches so warm diffs hit immediately
    without serial whole-repo collection on cold caches.
    """

    loaded = CollectedFamilyCacheContext.load_content_signatures_batch(
        modules,
        family,
        compute_missing_max=compute_missing_max,
    )
    if loaded is None:
        return None
    signatures, missing = loaded
    for index, module in missing:
        computed = module.family_batch(family).content_signature
        if computed is None:
            return None
        signatures[index] = computed
    prefixes = (
        module_prefixes
        if module_prefixes is not None
        else tuple(
            f"{checkout_relative_path(module.path, effective_roots)}\0{module.module_name}\0"
            for module in modules
        )
    )
    digest = hashlib.blake2s(digest_size=16)
    digest.update(f"F:{family.__module__}.{family.__qualname__}\n".encode())
    for prefix, sig in zip(prefixes, signatures, strict=True):
        if sig is None:
            return None
        digest.update(f"{prefix}{sig}\n".encode())
    return digest.hexdigest()


class FamilyProjectionSignatureCache:
    """Per-scan memo of per-`CollectedFamily` projection digests shared across detectors."""

    def __init__(
        self,
        modules: ParsedModuleSet,
        presentation_roots: tuple[Path | str, ...] = (),
        *,
        compute_missing_max: int = 32,
        report_modules: ParsedModuleSet | None = None,
        is_report_local_family: Callable[[type[CollectedFamily[object]]], bool] | None = None,
    ) -> None:
        self._modules = modules
        self._effective_roots: tuple[Path | str, ...] = (
            presentation_roots
            if presentation_roots
            else inferred_checkout_roots(tuple(module.path for module in modules))
        )
        rel_paths = checkout_relative_paths(
            tuple(module.path for module in modules),
            self._effective_roots,
        )
        self._module_prefixes: tuple[str, ...] = tuple(
            f"{rel_path}\0{module.module_name}\0"
            for rel_path, module in zip(rel_paths, modules, strict=True)
        )
        self._report_modules = report_modules
        self._is_report_local_family = is_report_local_family
        self._report_module_prefixes: tuple[str, ...] = (
            tuple(
                f"{rel_path}\0{module.module_name}\0"
                for rel_path, module in zip(
                    checkout_relative_paths(
                        tuple(module.path for module in report_modules),
                        self._effective_roots,
                    ),
                    report_modules,
                    strict=True,
                )
            )
            if report_modules is not None
            else ()
        )
        self._compute_missing_max = compute_missing_max
        self._by_family: dict[type[CollectedFamily[object]], str | None] = {}
        self._by_report_family: dict[type[CollectedFamily[object]], str | None] = {}

    def clear_misses(self) -> None:
        """Drop memoized ``None`` misses after detector execution populates family caches."""

        for family in [key for key, value in self._by_family.items() if value is None]:
            del self._by_family[family]
        for family in [key for key, value in self._by_report_family.items() if value is None]:
            del self._by_report_family[family]

    def _preload_into_bucket(
        self,
        modules: ParsedModuleSet,
        prefixes: tuple[str, ...],
        bucket: dict[type[CollectedFamily[object]], str | None],
        families: Sequence[type[CollectedFamily[object]]],
        *,
        prefix_tag: str,
    ) -> None:
        uncached: list[type[CollectedFamily[object]]] = []
        seen: set[type[CollectedFamily[object]]] = set()
        for family in families:
            if family in bucket or family in seen:
                continue
            seen.add(family)
            uncached.append(family)
        if not uncached:
            return
        loaded_by_family = CollectedFamilyCacheContext.load_content_signatures_multi_family(
            modules,
            uncached,
            compute_missing_max=self._compute_missing_max,
        )
        for family in uncached:
            loaded = loaded_by_family.get(family)
            if loaded is None:
                bucket[family] = None
                continue
            signatures, missing = loaded
            failed = False
            for index, module in missing:
                computed = module.family_batch(family).content_signature
                if computed is None:
                    failed = True
                    break
                signatures[index] = computed
            if failed:
                bucket[family] = None
                continue
            digest = hashlib.blake2s(digest_size=16)
            digest.update(f"{prefix_tag}{family.__module__}.{family.__qualname__}\n".encode())
            for prefix, sig in zip(prefixes, signatures, strict=True):
                if sig is None:
                    failed = True
                    break
                digest.update(f"{prefix}{sig}\n".encode())
            bucket[family] = None if failed else digest.hexdigest()

    def preload_families(
        self,
        families: Sequence[type[CollectedFamily[object]]],
    ) -> None:
        """Populate cached per-family digests in one batched SQLite signature lookup."""
        is_local_fn = self._is_report_local_family
        if self._report_modules is None or is_local_fn is None:
            self._preload_into_bucket(
                self._modules,
                self._module_prefixes,
                self._by_family,
                families,
                prefix_tag="F:",
            )
            return
        report_local: list[type[CollectedFamily[object]]] = []
        repo_wide: list[type[CollectedFamily[object]]] = []
        for family in families:
            if is_local_fn(family):
                report_local.append(family)
            else:
                repo_wide.append(family)
        if report_local:
            self._preload_into_bucket(
                self._report_modules,
                self._report_module_prefixes,
                self._by_report_family,
                report_local,
                prefix_tag="F-local:",
            )
        if repo_wide:
            self._preload_into_bucket(
                self._modules,
                self._module_prefixes,
                self._by_family,
                repo_wide,
                prefix_tag="F:",
            )

    def family_digest(
        self,
        family: type[CollectedFamily[object]],
        *,
        allow_compute_all: bool = False,
    ) -> str | None:
        if family in self._by_family:
            cached = self._by_family[family]
            if cached is not None or not allow_compute_all:
                return cached
        limit = len(self._modules) if allow_compute_all else self._compute_missing_max
        digest = single_family_projection_digest(
            self._modules,
            family,
            self._effective_roots,
            compute_missing_max=limit,
            module_prefixes=self._module_prefixes,
        )
        self._by_family[family] = digest
        return digest

    def report_local_family_digest(
        self,
        family: type[CollectedFamily[object]],
        *,
        allow_compute_all: bool = False,
    ) -> str | None:
        if self._report_modules is None:
            return self.family_digest(family, allow_compute_all=allow_compute_all)
        if family in self._by_report_family:
            cached = self._by_report_family[family]
            if cached is not None or not allow_compute_all:
                return cached
        self._preload_into_bucket(
            self._report_modules,
            self._report_module_prefixes,
            self._by_report_family,
            (family,),
            prefix_tag="F-local:",
        )
        cached = self._by_report_family.get(family)
        if cached is not None or not allow_compute_all:
            return cached
        digest = single_family_projection_digest(
            self._report_modules,
            family,
            self._effective_roots,
            compute_missing_max=len(self._report_modules),
            module_prefixes=self._report_module_prefixes,
        )
        self._by_report_family[family] = digest
        return digest

    def context_signature(
        self,
        families: Sequence[type[CollectedFamily[object]]],
        *,
        allow_compute_all: bool = False,
    ) -> str | None:
        if not families:
            return None
        parts: list[tuple[str, str, str]] = []
        for family in families:
            fam_digest = self.family_digest(family, allow_compute_all=allow_compute_all)
            if fam_digest is None:
                return None
            parts.append((family.__module__, family.__qualname__, fam_digest))
        return hashlib.blake2s(
            repr(("family-projection-context-v1", tuple(parts))).encode(),
            digest_size=16,
        ).hexdigest()

    def focused_context_signature(
        self,
        families: Sequence[type[CollectedFamily[object]]],
        *,
        allow_compute_all: bool = False,
    ) -> str | None:
        """Context signature for focused report-scope shards using report-local digests when sound."""
        if not families:
            return None
        is_local_fn = self._is_report_local_family
        if self._report_modules is None or is_local_fn is None:
            return self.context_signature(families, allow_compute_all=allow_compute_all)
        has_report_local = False
        parts: list[tuple[str, str, str]] = []
        for family in families:
            if is_local_fn(family):
                has_report_local = True
                fam_digest = self.report_local_family_digest(
                    family, allow_compute_all=allow_compute_all
                )
            else:
                fam_digest = self.family_digest(family, allow_compute_all=allow_compute_all)
            if fam_digest is None:
                return None
            parts.append((family.__module__, family.__qualname__, fam_digest))
        if not has_report_local:
            return self.context_signature(families, allow_compute_all=allow_compute_all)
        return hashlib.blake2s(
            repr(("family-projection-focused-context-v1", tuple(parts))).encode(),
            digest_size=16,
        ).hexdigest()


def family_projection_context_signature(
    modules: ParsedModuleSet,
    families: Sequence[type[CollectedFamily[object]]],
    presentation_roots: tuple[Path | str, ...] = (),
    *,
    compute_missing: bool = False,
    compute_missing_max: int = 0,
) -> str | None:
    """Deterministic cache context signature keyed strictly by `families`' per-module content digests."""

    limit = len(modules) if compute_missing else compute_missing_max
    return FamilyProjectionSignatureCache(
        modules,
        presentation_roots,
        compute_missing_max=limit,
    ).context_signature(families, allow_compute_all=compute_missing)


@dataclass(frozen=True)
class FamilyProjectionDelta:
    """Per-CollectedFamily invalidation verdict between base and head on changed modules."""

    changed_families: frozenset[type[CollectedFamily[object]]]
    unchanged_families: frozenset[type[CollectedFamily[object]]]
    unknown_families: frozenset[type[CollectedFamily[object]]]

    @classmethod
    def between(
        cls,
        base_modules: ParsedModuleSet,
        head_modules: ParsedModuleSet,
        *,
        changed_module_names: Iterable[str],
        families: Sequence[type[CollectedFamily[object]]],
    ) -> FamilyProjectionDelta:
        """Compare `families` strictly on `changed_module_names` (O(|changed|), never whole-repo)."""

        base_by_name = {module.module_name: module for module in base_modules}
        head_by_name = {module.module_name: module for module in head_modules}
        changed = tuple(sorted(set(changed_module_names)))
        changed_fams: set[type[CollectedFamily[object]]] = set()
        unchanged_fams: set[type[CollectedFamily[object]]] = set()
        unknown_fams: set[type[CollectedFamily[object]]] = set()
        for family in families:
            saw_change = False
            saw_unknown = False
            for mod_name in changed:
                base_mod = base_by_name.get(mod_name)
                head_mod = head_by_name.get(mod_name)
                if base_mod is None or head_mod is None:
                    present_mod = head_mod if head_mod is not None else base_mod
                    assert present_mod is not None
                    if present_mod.family_batch(family).items:
                        saw_change = True
                        break
                    continue
                base_sig = base_mod.family_batch(family).content_signature
                head_sig = head_mod.family_batch(family).content_signature
                if base_sig is None or head_sig is None:
                    saw_unknown = True
                    break
                if base_sig != head_sig:
                    saw_change = True
                    break
            if saw_change:
                changed_fams.add(family)
            elif saw_unknown:
                unknown_fams.add(family)
            else:
                unchanged_fams.add(family)
        return cls(
            changed_families=frozenset(changed_fams),
            unchanged_families=frozenset(unchanged_fams),
            unknown_families=frozenset(unknown_fams),
        )

    def affects_any(self, families: Sequence[type[CollectedFamily[object]]]) -> bool:
        """True unless every family in `families` is certified unchanged between base and head."""

        if not families:
            return True
        return any(family not in self.unchanged_families for family in families)


class DetectorInvalidationScope(Case):
    """Nominal invalidation scope declared by a detector family."""

    @classmethod
    def affected_modules_for(
        cls,
        plan: DependencyInvalidationPlan,
        all_modules: ParsedModuleSet,
    ) -> ParsedModuleSet:
        """Select the exact module subset that must be evaluated for `plan`."""

        return plan.filter_modules(all_modules, include_transitive_importers=False)


class ModuleLocalInvalidation(DetectorInvalidationScope):
    """Findings depend strictly on each changed module in isolation."""

    value = "module_local"

    @classmethod
    def affected_modules_for(
        cls,
        plan: DependencyInvalidationPlan,
        all_modules: ParsedModuleSet,
    ) -> ParsedModuleSet:
        return ParsedModuleSet.of(
            module for module in all_modules if module.module_name in plan.changed_modules
        )


class FamilyProjectionInvalidation(DetectorInvalidationScope):
    """Findings depend strictly on the detector's declared CollectedFamily projections."""

    value = "family_projection"


class DependencyClosureInvalidation(DetectorInvalidationScope):
    """Findings depend on changed providers, their untouched consumers, and MRO families."""

    value = "dependency_closure"


class WholeRepositoryProjectionInvalidation(DetectorInvalidationScope):
    """Findings compare arbitrary unrelated modules (e.g. duplicate classes); keyed by family digest."""

    value = "whole_repository_projection"

    @classmethod
    def affected_modules_for(
        cls,
        plan: DependencyInvalidationPlan,
        all_modules: ParsedModuleSet,
    ) -> ParsedModuleSet:
        del plan
        return all_modules


@dataclass(frozen=True)
class SerializedArtifactBundle:
    """Opaque serialized compiler or analysis cache payload stored as `(relative_path, bytes)`."""

    format_tag: str
    entries: tuple[tuple[str, bytes], ...]
    namespace_identity: Hashable = ()
    mtime_generation: int = 0

    @cached_property
    def digest(self) -> str:
        hasher = hashlib.blake2s(digest_size=16)
        hasher.update(
            repr((self.format_tag, self.namespace_identity, self.mtime_generation)).encode(
                "utf-8"
            )
        )
        hasher.update(b"\n")
        for rel_path, payload in self.entries:
            hasher.update(rel_path.encode())
            hasher.update(b"\0")
            hasher.update(hashlib.blake2s(payload, digest_size=16).digest())
        return hasher.hexdigest()

    def with_next_generation(
        self,
        entries: tuple[tuple[str, bytes], ...] | None = None,
    ) -> SerializedArtifactBundle:
        """Advance virtual mtime generation for incremental compiler cache validation."""

        return SerializedArtifactBundle(
            format_tag=self.format_tag,
            entries=self.entries if entries is None else entries,
            namespace_identity=self.namespace_identity,
            mtime_generation=self.mtime_generation + 1,
        )

    def materialize_into(self, target_dir: Path) -> None:
        """Write every entry atomically into `target_dir`, validating relative paths."""

        root = target_dir.resolve()
        for rel_path, payload in self.entries:
            destination = (root / rel_path).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"artifact path escapes target directory: {rel_path!r}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)

    @classmethod
    def capture_directory(
        cls,
        source_dir: Path,
        *,
        format_tag: str,
        namespace_identity: Hashable = (),
        mtime_generation: int = 1,
    ) -> SerializedArtifactBundle:
        """Capture every file under `source_dir` as sorted opaque `(relative_path, bytes)`."""

        root = source_dir.resolve()
        entries = tuple(
            (child.relative_to(root).as_posix(), child.read_bytes())
            for child in sorted(root.rglob("*"))
            if child.is_file()
        )
        return cls(
            format_tag=format_tag,
            entries=entries,
            namespace_identity=namespace_identity,
            mtime_generation=mtime_generation,
        )


@dataclass(frozen=True)
class ForkPointArtifactKey:
    """Immutable fork-point artifact key carrying full provenance (never PR-specific report_roots).

    ``lineage`` uses worktree-independent ``CommitCodeIdentity(fork_point, code)``, and
    ``provenance`` holds the exact compiler/source provenance record (e.g. ``ForkPointKey``
    carrying ``SourceState``, working directory, provider search order, and compiler options).
    """

    lineage: CommitCodeIdentity
    slot_name: str
    provenance: Hashable


ArtifactT = TypeVar("ArtifactT")


@dataclass(frozen=True)
class BaselineArtifactSlot(Generic[ArtifactT]):
    """Typed baseline artifact bound to its exact fork-point provenance and dependency graph."""

    key: ForkPointArtifactKey
    artifact: ArtifactT
    dependency_graph: DirectedGraph[str] | None = None
    module_units: Mapping[str, ModuleDeclarationUnits] = field(default_factory=dict)
    code_manifest: CodeManifest | None = None

    def invalidated_modules_for(
        self,
        changed_modules: Iterable[str],
        *,
        compiler_interface_changed: Iterable[str] | None = None,
    ) -> frozenset[str]:
        """Modules whose baseline artifact must be rebuilt given changed modules and compiler signals."""

        changed = frozenset(changed_modules)
        if self.dependency_graph is None:
            return changed
        seeds = (
            changed
            if compiler_interface_changed is None
            else changed | frozenset(compiler_interface_changed)
        )
        return self.dependency_graph.reversed.closure_from(seeds)


class ForkPointArtifactRegistry:
    """Bounded in-memory LRU registry sharing fork-point baseline artifacts across heavy runs."""

    def __init__(self, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._lock = threading.Lock()
        self._slots: OrderedDict[ForkPointArtifactKey, BaselineArtifactSlot[object]] = (
            OrderedDict()
        )

    def get(
        self, key: ForkPointArtifactKey
    ) -> BaselineArtifactSlot[object] | None:
        with self._lock:
            slot = self._slots.get(key)
            if slot is not None:
                self._slots.move_to_end(key)
            return slot

    def put(self, slot: BaselineArtifactSlot[object]) -> None:
        with self._lock:
            self._slots[slot.key] = slot
            self._slots.move_to_end(slot.key)
            while len(self._slots) > self._capacity:
                self._slots.popitem(last=False)

    def snapshot_entries(self) -> tuple[BaselineArtifactSlot[object], ...]:
        with self._lock:
            return tuple(self._slots.values())

    def absorb(self, slots: Sequence[BaselineArtifactSlot[object]]) -> None:
        with self._lock:
            for slot in slots:
                self._slots[slot.key] = slot
                self._slots.move_to_end(slot.key)
            while len(self._slots) > self._capacity:
                self._slots.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)


SHARED_FORK_POINT_ARTIFACTS = ForkPointArtifactRegistry(capacity=8)


FuncT = TypeVar("FuncT", bound=Callable[..., object])

_LOAD_OPNAMES: frozenset[str] = frozenset(
    {
        "LOAD_NAME",
        "LOAD_GLOBAL",
        "LOAD_ATTR",
        "LOAD_METHOD",
        "LOAD_SUPER_ATTR",
    }
)
_REFLECTION_NAMES: frozenset[str] = frozenset(
    {
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "vars",
        "dir",
        "globals",
        "locals",
        "import_module",
        "__import__",
        "eval",
        "exec",
    }
)
_DYNAMIC_TOOL_IDS: tuple[int, ...] = (5, 4, 3, 2, 1)


def _callable_code(func: object) -> types.CodeType | None:
    code = getattr(func, "__code__", None)
    return code if isinstance(code, types.CodeType) else None


def _as_type(obj: object) -> type[object]:
    return obj if isinstance(obj, type) else type(obj)


@dataclass(frozen=True)
class CodeUnit:
    """One executed repository function/method identified by repo-relative path and qualname."""

    path: str
    name: str


@dataclass(frozen=True)
class _ObservedReadSurface:
    """Shared read-set surface inherited by `ExecutedUnits` and `BuildReads`."""

    names: frozenset[str]
    imported: frozenset[str]
    families: frozenset[str]


@dataclass(frozen=True)
class ExecutedUnits(_ObservedReadSurface):
    """Exact repository units, names, classes, and families observed during an execution window."""

    units: frozenset[CodeUnit]
    classes: frozenset[str]
    loaded: frozenset[str]
    dynamic: frozenset[str]

    @classmethod
    def empty(cls) -> ExecutedUnits:
        return cls(
            names=frozenset(),
            imported=frozenset(),
            families=frozenset(),
            units=frozenset(),
            classes=frozenset(),
            loaded=frozenset(),
            dynamic=frozenset(),
        )


def _code_loaded_names(code: types.CodeType) -> frozenset[str]:
    names: set[str] = set()
    for instr in dis.get_instructions(code):
        if instr.opname in _LOAD_OPNAMES and instr.argval is not None:
            names.add(str(instr.argval))
    return frozenset(names)


def _code_has_unbounded_reflection(code: types.CodeType) -> bool:
    return bool(_code_loaded_names(code) & _REFLECTION_NAMES)


class ExecutionWindow:
    """One active observation window collecting executed units, names, classes, and families."""

    def __init__(self, tracker: ExecutedCodeTracker) -> None:
        self._tracker = tracker
        self._closed = False
        self.units: set[CodeUnit] = set()
        self.names: set[str] = set()
        self.classes: set[str] = set()
        self.families: set[str] = set()
        self.loaded: set[str] = set()
        self.imported: set[str] = set()
        self.dynamic: set[str] = set()

    def close(self) -> ExecutedUnits:
        if not self._closed:
            self._closed = True
            self._tracker._close_window(self)
        return ExecutedUnits(
            names=frozenset(self.names),
            imported=frozenset(self.imported),
            families=frozenset(self.families),
            units=frozenset(self.units),
            classes=frozenset(self.classes),
            loaded=frozenset(self.loaded),
            dynamic=frozenset(self.dynamic),
        )

    def __enter__(self) -> ExecutionWindow:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class ExecutedCodeTracker:
    """Zero-monkeypatch Python ``sys.monitoring`` observer scoped to one repository root."""

    _BOUNDED_ATTR: ClassVar[str] = "_nra_bounded_reflection"
    _MEMBERSHIP_ATTR: ClassVar[str] = "_nra_reads_membership"
    _GLOBAL_BOUNDED_CODES: ClassVar[set[types.CodeType]] = set()
    _GLOBAL_MEMBERSHIP_CODES: ClassVar[dict[types.CodeType, tuple[str, ...]]] = {}

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self._lock = threading.RLock()
        self._active = False
        self._windows: list[ExecutionWindow] = []
        self._tool_id: int | None = None
        self._code_names_cache: dict[types.CodeType, frozenset[str]] = {}
        self._code_reflection_cache: dict[types.CodeType, bool] = {}

    @classmethod
    def bounded_reflection(cls, reason: str) -> Callable[[FuncT], FuncT]:
        """Declare that a callable's reflection reads only names/units already tracked."""

        def decorate(func: FuncT) -> FuncT:
            setattr(func, cls._BOUNDED_ATTR, reason)
            code = _callable_code(func)
            if code is not None:
                cls._GLOBAL_BOUNDED_CODES.add(code)
            return func

        return decorate

    @classmethod
    def reads_membership(cls, *family_qualnames: str) -> Callable[[FuncT], FuncT]:
        """Declare that a callable depends on the transitive subclass set of `family_qualnames`."""

        def decorate(func: FuncT) -> FuncT:
            names = tuple(family_qualnames)
            setattr(func, cls._MEMBERSHIP_ATTR, names)
            code = _callable_code(func)
            if code is not None:
                cls._GLOBAL_MEMBERSHIP_CODES[code] = names
            return func

        return decorate

    def owns(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return resolved.is_relative_to(self.repo_root)

    def relative_posix(self, filename: str) -> str | None:
        if not filename or filename.startswith("<"):
            return None
        path = Path(filename)
        if not self.owns(path):
            return None
        return path.resolve().relative_to(self.repo_root).as_posix()

    def open(self) -> ExecutionWindow:
        window = ExecutionWindow(self)
        with self._lock:
            was_empty = not self._windows
            self._windows.append(window)
            if was_empty:
                self._install_monitoring()
            else:
                sys.monitoring.restart_events()
        return window

    def record_class_mro(self, klass: type[object]) -> None:
        """Record every repository class in `klass.__mro__` into every active window."""

        with self._lock:
            if not self._windows:
                return
            for base in klass.__mro__:
                mod = sys.modules.get(base.__module__)
                raw_file = None if mod is None else vars(mod).get("__file__")
                if not raw_file:
                    continue
                rel = self.relative_posix(str(raw_file))
                if rel is None:
                    continue
                for window in self._windows:
                    window.classes.add(base.__qualname__)
                    window.loaded.add(rel)

    def record_family_membership(self, family: type[object]) -> None:
        """Record a family-membership read (`__subclasses__` / registry iteration)."""

        self.record_class_mro(family)
        with self._lock:
            for window in self._windows:
                window.families.add(family.__qualname__)

    def _close_window(self, window: ExecutionWindow) -> None:
        with self._lock:
            if window in self._windows:
                self._windows.remove(window)
            if not self._windows:
                self._uninstall_monitoring()

    def _install_monitoring(self) -> None:
        if self._tool_id is not None:
            return
        for candidate in _DYNAMIC_TOOL_IDS:
            if sys.monitoring.get_tool(candidate) is None:
                sys.monitoring.use_tool_id(candidate, "nra-code-manifest")
                self._tool_id = candidate
                break
        if self._tool_id is None:
            raise RuntimeError("no free sys.monitoring tool id available for ExecutedCodeTracker")
        events = sys.monitoring.events
        sys.monitoring.register_callback(self._tool_id, events.PY_START, self._on_py_start)
        sys.monitoring.register_callback(self._tool_id, events.PY_RESUME, self._on_py_start)
        sys.monitoring.register_callback(self._tool_id, events.CALL, self._on_call)
        self._active = True
        sys.monitoring.set_events(
            self._tool_id, events.PY_START | events.PY_RESUME | events.CALL
        )

    def _uninstall_monitoring(self) -> None:
        self._active = False
        tool_id = self._tool_id
        if tool_id is None:
            return
        self._tool_id = None
        events = sys.monitoring.events
        sys.monitoring.set_events(tool_id, 0)
        sys.monitoring.register_callback(tool_id, events.PY_START, None)
        sys.monitoring.register_callback(tool_id, events.PY_RESUME, None)
        sys.monitoring.register_callback(tool_id, events.CALL, None)
        sys.monitoring.free_tool_id(tool_id)

    def _on_py_start(self, code: types.CodeType, _offset: int) -> object:
        if not self._active:
            return sys.monitoring.DISABLE
        rel = self.relative_posix(code.co_filename)
        if rel is None:
            return sys.monitoring.DISABLE
        loaded_names = self._code_names_cache.get(code)
        if loaded_names is None:
            loaded_names = _code_loaded_names(code)
            self._code_names_cache[code] = loaded_names
        is_dynamic = self._code_reflection_cache.get(code)
        if is_dynamic is None:
            is_dynamic = (
                code not in self._GLOBAL_BOUNDED_CODES
                and _code_has_unbounded_reflection(code)
            )
            self._code_reflection_cache[code] = is_dynamic
        unit = CodeUnit(rel, code.co_qualname)
        is_module_body = code.co_name == "<module>"
        memberships = self._GLOBAL_MEMBERSHIP_CODES.get(code, ())
        with self._lock:
            for window in self._windows:
                window.loaded.add(rel)
                window.names.update(loaded_names)
                if is_module_body:
                    window.imported.add(rel)
                else:
                    window.units.add(unit)
                if is_dynamic:
                    window.dynamic.add(f"{rel}:{code.co_qualname}")
                for fam in memberships:
                    window.families.add(fam)
        return sys.monitoring.DISABLE

    def _on_call(
        self,
        code: types.CodeType,
        _offset: int,
        callable_obj: object,
        arg0: object,
    ) -> object:
        if not self._active:
            return sys.monitoring.DISABLE
        if self.relative_posix(code.co_filename) is None:
            return sys.monitoring.DISABLE
        if callable_obj is type.__subclasses__:
            self.record_family_membership(_as_type(arg0))
            return None
        bound_self = getattr(callable_obj, "__self__", None)
        if bound_self is not None and not isinstance(bound_self, types.ModuleType):
            self.record_class_mro(_as_type(bound_self))
        return None


@dataclass(frozen=True)
class BuildReads(_ObservedReadSurface):
    """Transitive read closure over loaded repository modules for code-manifest invalidation."""

    used: frozenset[str]
    modules: Mapping[str, ModuleDeclarationUnits]
    dynamic: bool
    subclasses: Mapping[str, tuple[tuple[str, str], ...]]
    repo_root: Path

    RESOLVE_DEPTH: ClassVar[int] = 8

    @classmethod
    def of(
        cls,
        repo_root: Path,
        modules: Mapping[str, ModuleDeclarationUnits],
        *,
        names: frozenset[str],
        used: frozenset[str],
        imported: frozenset[str],
        families: frozenset[str],
        dynamic: bool,
    ) -> BuildReads:
        subclasses: dict[str, list[tuple[str, str]]] = {}
        for path, mod in modules.items():
            for qualified, bases in mod.bases.items():
                for base in bases:
                    subclasses.setdefault(base, []).append((path, qualified))
        return cls(
            names=cls._close_names(modules, names),
            imported=imported,
            families=families,
            used=used,
            modules=modules,
            dynamic=dynamic,
            subclasses={base: tuple(found) for base, found in subclasses.items()},
            repo_root=repo_root.resolve(),
        )

    @staticmethod
    def _close_names(
        modules: Mapping[str, ModuleDeclarationUnits],
        names: frozenset[str],
    ) -> frozenset[str]:
        loads_by_name: dict[str, set[str]] = {}
        for mod in modules.values():
            for key, loaded in mod.loads.items():
                target = DeclarationUnit.qualified(key).rsplit(".", 1)[-1]
                loads_by_name.setdefault(target, set()).update(loaded)
        closed = set(names)
        pending = list(names)
        while pending:
            name = pending.pop()
            for target in loads_by_name.get(name, ()):
                if target not in closed:
                    closed.add(target)
                    pending.append(target)
        return frozenset(closed)

    def _module_to_path(self, module_name: str) -> str | None:
        rel = module_name.replace(".", "/")
        for candidate in (f"{rel}.py", f"{rel}/__init__.py"):
            if candidate in self.modules:
                return candidate
        return None

    def _resolve_family_members(self, base_name: str) -> tuple[tuple[str, str], ...]:
        seen: set[tuple[str, str]] = set()
        queue = [base_name]
        while queue:
            current = queue.pop()
            for path, qualified in self.subclasses.get(current, ()):
                entry = (path, qualified)
                if entry in seen:
                    continue
                seen.add(entry)
                queue.append(qualified.rsplit(".", 1)[-1])
        return tuple(sorted(seen))

    def selected_units(
        self,
        path: str,
        mod: ModuleDeclarationUnits,
    ) -> dict[str, str]:
        """Select every declaration unit of `mod` that this build read."""

        selected: dict[str, str] = {}
        for key, digest in mod.units.items():
            kind = DeclarationUnit.of_key(key)
            qualified = DeclarationUnit.qualified(key)
            if kind.is_selected_by_reads(key, qualified, path, self):
                selected[key] = digest
        for family in self.families:
            members = self._resolve_family_members(family)
            if members:
                family_key = FamilyUnit.key(family)
                if any(member_path == path for member_path, _q in members):
                    selected[family_key] = _digest_json(
                        [
                            (member_path, qualified, self.modules[member_path].units.get(ClassHeaderUnit.key(qualified), ""))
                            for member_path, qualified in members
                            if member_path in self.modules
                        ]
                    )
        return selected


def _load_closure_units(
    repo_root: Path,
    initial_paths: Iterable[str],
) -> dict[str, ModuleDeclarationUnits]:
    root = repo_root.resolve()
    modules: dict[str, ModuleDeclarationUnits] = {}
    pending = list(dict.fromkeys(initial_paths))
    while pending:
        rel = pending.pop()
        if rel in modules:
            continue
        file_path = root / rel
        if not file_path.is_file():
            continue
        try:
            source = file_path.read_text(encoding="utf-8")
            mod_name = rel[:-3].replace("/", ".") if rel.endswith(".py") else rel
            if mod_name.endswith(".__init__"):
                mod_name = mod_name[: -len(".__init__")]
            units = ModuleDeclarationUnits.from_source(mod_name, source)
        except (OSError, SyntaxError):
            continue
        modules[rel] = units
        for imported in units.imported:
            base = imported.replace(".", "/")
            for candidate in (f"{base}.py", f"{base}/__init__.py"):
                if candidate not in modules and (root / candidate).is_file():
                    pending.append(candidate)
    return modules


@dataclass(frozen=True)
class CodeManifest:
    """Content-addressed manifest of every code unit a cached build actually read."""

    units: Mapping[str, Mapping[str, str]]
    names: tuple[str, ...]
    loaded: tuple[str, ...]
    dynamic: tuple[str, ...]
    imported: tuple[str, ...]
    families: tuple[str, ...] = ()

    @classmethod
    def from_executed(
        cls,
        repo_root: Path,
        executed: ExecutedUnits,
        *,
        prior: CodeManifest | None = None,
    ) -> CodeManifest:
        names = frozenset((*executed.names, *(prior.names if prior else ())))
        loaded = frozenset((*executed.loaded, *(prior.loaded if prior else ())))
        dynamic = frozenset((*executed.dynamic, *(prior.dynamic if prior else ())))
        imported = frozenset((*executed.imported, *(prior.imported if prior else ())))
        families = frozenset((*executed.families, *(prior.families if prior else ())))
        modules = _load_closure_units(repo_root, loaded)
        used = frozenset(
            (
                *(FunctionUnit.key(unit.name) for unit in executed.units),
                *(ClassHeaderUnit.key(qualname) for qualname in executed.classes),
                *(FamilyUnit.key(qualname) for qualname in families),
                *(prior.used_keys() if prior else ()),
            )
        )
        reads = BuildReads.of(
            repo_root,
            modules,
            names=names,
            used=used,
            imported=imported,
            families=families,
            dynamic=bool(dynamic),
        )
        selected = {
            path: dict(sorted(reads.selected_units(path, mod).items()))
            for path, mod in sorted(modules.items())
        }
        return cls(
            units=selected,
            names=tuple(sorted(names)),
            loaded=tuple(sorted(modules)),
            dynamic=tuple(sorted(dynamic)),
            imported=tuple(sorted(imported)),
            families=tuple(sorted(families)),
        )

    def used_keys(self) -> Iterator[str]:
        collected: list[str] = []
        for selected in self.units.values():
            for key in selected:
                DeclarationUnit.of_key(key).collect_used_key(key, collected)
        return iter(collected)

    @staticmethod
    def content_signature_counter(
        units: Mapping[str, Mapping[str, str]]
    ) -> Counter[tuple[str, str]]:
        counted = Counter(
            (key, digest)
            for selected in units.values()
            for key, digest in selected.items()
        )
        return Counter(
            {
                unit: DeclarationUnit.of_key(unit[0]).signature_multiplicity(count)
                for unit, count in counted.items()
            }
        )

    @property
    def digest(self) -> str:
        return _digest_json(sorted(self.content_signature_counter(self.units).items()))

    def changed_units(self, repo_root: Path) -> tuple[str, ...]:
        """Every unit whose content changed since this manifest was recorded."""

        modules = _load_closure_units(repo_root, self.loaded)
        reads = BuildReads.of(
            repo_root,
            modules,
            names=frozenset(self.names),
            used=frozenset(self.used_keys()),
            imported=frozenset(self.imported),
            families=frozenset(self.families),
            dynamic=bool(self.dynamic),
        )
        current = {
            path: reads.selected_units(path, mod) for path, mod in modules.items()
        }
        before = self.content_signature_counter(self.units)
        after = self.content_signature_counter(current)
        differing = (before - after) + (after - before)
        where: dict[tuple[str, str], set[str]] = {}
        for mapping in (self.units, current):
            for path, selected in mapping.items():
                for unit in self.content_signature_counter({path: selected}):
                    where.setdefault(unit, set()).add(path)
        return tuple(
            sorted(
                {f"{','.join(sorted(where[unit]))}:{unit[0]}" for unit in differing}
            )
        )
