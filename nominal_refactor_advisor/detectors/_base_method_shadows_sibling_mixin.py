"""Detector for C3 MRO shadowing where a base no-op hook hides a sibling mixin's override."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclaredBases
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    ShallowMethodVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.severed_cooperative_super import (
    FunctionNode,
    _is_abstract_method,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class ShadowedSiblingMixinSite:
    """One C3 MRO shadowing site where a base no-op stub hides a sibling mixin method."""

    subclass_file_path: str
    subclass_line: int
    subclass_qualname: str
    method_name: str
    base_file_path: str
    base_method_line: int
    base_qualname: str
    mixin_file_path: str
    mixin_method_line: int
    mixin_qualname: str

    def describe(self) -> str:
        return (
            f"`{self.subclass_qualname}.{self.method_name}` resolves in C3 MRO to "
            f"base default `{self.base_qualname}.{self.method_name}` BEFORE sibling mixin "
            f"`{self.mixin_qualname}.{self.method_name}`, silently disabling the mixin; "
            f"have `{self.mixin_qualname}` inherit from `{self.base_qualname}` (or place "
            f"it ahead of `{self.base_qualname}` in the base list)."
        )


@dataclass(frozen=True)
class FieldShadowedSiblingMixinSite(ShadowedSiblingMixinSite):
    """One MI shadowing site where a dataclass field hides a sibling mixin method at runtime."""

    def describe(self) -> str:
        return (
            f"`{self.subclass_qualname}.{self.method_name}` inherits dataclass field "
            f"`{self.base_qualname}.{self.method_name}` which shadows sibling mixin method "
            f"`{self.mixin_qualname}.{self.method_name}` at runtime (instance attribute "
            f"hides callable); rename the field or the method."
        )


@dataclass(frozen=True)
class AbstractMethodShadowedSiblingMixinSite(ShadowedSiblingMixinSite):
    """One MI shadowing site where an `@abstractmethod` precedes a concrete sibling provider in C3 MRO."""

    def describe(self) -> str:
        return (
            f"`{self.subclass_qualname}.{self.method_name}` resolves in C3 MRO to "
            f"`@abstractmethod` `{self.base_qualname}.{self.method_name}` BEFORE concrete "
            f"sibling provider `{self.mixin_qualname}.{self.method_name}`, leaving "
            f"`{self.method_name}` abstract at runtime (`TypeError: Can't instantiate`); "
            f"place `{self.mixin_qualname}` (or its owning base) ahead of "
            f"`{self.base_qualname}` in `{self.subclass_qualname}`'s base list."
        )


@dataclass(frozen=True)
class ClassMethodStubSite(RestatingSite):
    """Compact per-method summary for C3 MRO shadowing analysis."""

    class_symbol: str
    method_name: str
    is_abstract: bool
    is_noop_stub: bool
    is_raise_only: bool
    is_property: bool = False
    is_default_literal_return: bool = False

    def is_concrete_implementation(self) -> bool:
        """Return True when this method supplies a non-abstract, non-refusal body."""
        return not self.is_abstract and not self.is_raise_only

    def is_shadowing_base_default(self) -> bool:
        """Return True when this method is a no-op, refusal raise, or falsy/empty default return."""
        if self.is_noop_stub or self.is_raise_only:
            return True
        return self.is_default_literal_return

    def is_shadowed_by_base_default(self, winner: ClassMethodStubSite) -> bool:
        """Return True when base default `winner` silently disables sibling mixin method `self`."""
        if winner.is_raise_only:
            return not self.is_raise_only
        return not self.is_shadowing_base_default()


@dataclass(frozen=True)
class ClassMethodStubModule(RestatingSiteModule):
    """All class method stub summaries collected from one module."""

    sites: tuple[ClassMethodStubSite, ...]


def _body_without_docstring(func: FunctionNode) -> tuple[ast.stmt, ...]:
    body = func.body
    if body:
        match body[0]:
            case ast.Expr(value=ast.Constant(value=str())):
                return tuple(body[1:])
    return tuple(body)


_EMPTY_CONTAINER_CALL_NAMES = frozenset({"set", "frozenset", "tuple", "list", "dict"})
_FALSY_DEFAULT_CONSTANTS = frozenset({False, 0, 0.0, "", b""})


class _DefaultReturnExprProbe(ast.NodeVisitor):
    """Classify a `return` expression without AST or builtin type tests."""

    def __init__(self) -> None:
        self.is_none = False
        self.is_falsy_default = False
        self._in_empty_call = False

    def visit_Constant(self, node: ast.Constant) -> None:
        if self._in_empty_call:
            return
        val = node.value
        if val is None:
            self.is_none = True
        elif val in _FALSY_DEFAULT_CONSTANTS:
            self.is_falsy_default = True

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not self._in_empty_call:
            self.is_falsy_default = not node.elts

    def visit_List(self, node: ast.List) -> None:
        if not self._in_empty_call:
            self.is_falsy_default = not node.elts

    def visit_Dict(self, node: ast.Dict) -> None:
        if not self._in_empty_call:
            self.is_falsy_default = not node.keys

    def visit_Call(self, node: ast.Call) -> None:
        if self._in_empty_call:
            return
        if not node.args and not node.keywords:
            self._in_empty_call = True
            self.visit(node.func)
            self._in_empty_call = False

    def visit_Name(self, node: ast.Name) -> None:
        if self._in_empty_call:
            self.is_falsy_default = node.id in _EMPTY_CONTAINER_CALL_NAMES

    def generic_visit(self, node: ast.AST) -> None:
        return


class _MethodBodyDefaultProbe(ast.NodeVisitor):
    """Classify a method body as noop stub, raise-only refusal, or falsy-default return."""

    def __init__(self) -> None:
        self._non_delete_count = 0
        self._all_noop = True
        self._saw_raise = False
        self._saw_falsy_return = False

    def classify(self, func: FunctionNode) -> tuple[bool, bool, bool]:
        for stmt in _body_without_docstring(func):
            self.visit(stmt)
        if self._non_delete_count == 0:
            return (True, False, False)
        is_noop = self._all_noop
        is_raise = self._non_delete_count == 1 and self._saw_raise
        is_falsy = self._non_delete_count == 1 and self._saw_falsy_return
        return (is_noop, is_raise, is_falsy)

    def visit_Delete(self, node: ast.Delete) -> None:
        return

    def visit_Pass(self, node: ast.Pass) -> None:
        self._non_delete_count += 1

    def visit_Expr(self, node: ast.Expr) -> None:
        self._non_delete_count += 1
        ellipsis_probe = _EllipsisExprProbe()
        ellipsis_probe.visit(node.value)
        if not ellipsis_probe.is_ellipsis:
            self._all_noop = False

    def visit_Return(self, node: ast.Return) -> None:
        self._non_delete_count += 1
        value = node.value
        if not value:
            return
        probe = _DefaultReturnExprProbe()
        probe.visit(value)
        if probe.is_none:
            return
        self._all_noop = False
        if probe.is_falsy_default:
            self._saw_falsy_return = True

    def visit_Raise(self, node: ast.Raise) -> None:
        self._non_delete_count += 1
        self._all_noop = False
        self._saw_raise = True

    def generic_visit(self, node: ast.AST) -> None:
        self._non_delete_count += 1
        self._all_noop = False


class _EllipsisExprProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_ellipsis = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_ellipsis = node.value is Ellipsis

    def generic_visit(self, node: ast.AST) -> None:
        return


_PROPERTY_DECORATOR_NAMES = frozenset({"property", "cached_property"})


def _is_property_method(func: FunctionNode) -> bool:
    return any(
        ast.unparse(dec).rsplit(".", 1)[-1] in _PROPERTY_DECORATOR_NAMES
        for dec in func.decorator_list
    )


class _ClassMethodStubCollector(ShallowMethodVisitor):
    """Collect per-method stub flags for all classes in one parsed module."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_stack: list[str] = []
        self.sites: list[ClassMethodStubSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._class_stack:
            return
        qualname = ".".join(self._class_stack)
        class_symbol = f"{self._module.module_name}.{qualname}"
        is_noop_stub, is_raise_only, is_default_literal_return = (
            _MethodBodyDefaultProbe().classify(node)
        )
        self.sites.append(
            ClassMethodStubSite(
                file_path=self._module.file_path,
                lineno=node.lineno,
                symbol=f"{class_symbol}.{node.name}",
                group=class_symbol,
                detail=(node.name,),
                class_symbol=class_symbol,
                method_name=node.name,
                is_abstract=_is_abstract_method(node),
                is_noop_stub=is_noop_stub,
                is_raise_only=is_raise_only,
                is_property=_is_property_method(node),
                is_default_literal_return=is_default_literal_return,
            )
        )


class ClassMethodStubProjectionFamily(RestatingSiteFamily[ClassMethodStubModule]):
    """Per-module compact projection of class method stub flags."""

    item_type = ClassMethodStubModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ClassMethodStubSite]:
        collector = _ClassMethodStubCollector(parsed_module)
        collector.visit(parsed_module.module)
        yield from collector.sites


def _resolved_c3_mros(
    class_index: CompactClassFamilyIndex,
    symbols: Sequence[str] | None = None,
) -> dict[str, tuple[str, ...]]:
    authority = ClassMroAuthority(class_index.classes_by_symbol, DeclaredBases())
    targets = class_index.classes_by_symbol if symbols is None else symbols
    return {
        symbol: tuple(decl.symbol for decl in authority.lookup_prefix(symbol)) or (symbol,)
        for symbol in targets
    }


def _is_overridden_in_subclasses(
    class_index: CompactClassFamilyIndex,
    winner: str,
    method_name: str,
    cache: dict[tuple[str, str], bool],
) -> bool:
    key = (winner, method_name)
    cached = cache.get(key)
    if cached is not None:
        return cached
    classes = class_index.classes_by_symbol
    found = False
    for desc in class_index.descendant_symbols(winner):
        desc_cls = classes.get(desc)
        if (
            desc_cls is not None
            and method_name in desc_cls.method_names
            and method_name not in desc_cls.abstract_method_names
        ):
            found = True
            break
    cache[key] = found
    return found


def _overridden_in_subclasses(
    class_index: CompactClassFamilyIndex,
    c3_mros: dict[str, tuple[str, ...]],
) -> set[tuple[str, str]]:
    overridden: set[tuple[str, str]] = set()
    classes = class_index.classes_by_symbol
    for sym, indexed in classes.items():
        concrete_methods = frozenset(indexed.method_names) - frozenset(
            indexed.abstract_method_names
        )
        if not concrete_methods:
            continue
        mro = c3_mros.get(sym)
        if mro is None:
            continue
        for ancestor in mro[1:]:
            anc_cls = classes.get(ancestor)
            if anc_cls is None or not anc_cls.method_names:
                continue
            for method_name in concrete_methods.intersection(anc_cls.method_names):
                overridden.add((ancestor, method_name))
    return overridden


def _find_shadowed_sites_from_compact(
    class_index: CompactClassFamilyIndex,
    stub_modules: Sequence[ClassMethodStubModule],
    *,
    candidate_symbols: Sequence[str] | None = None,
    precomputed_mros: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[ShadowedSiblingMixinSite, ...]:
    methods_by_symbol: dict[str, dict[str, ClassMethodStubSite]] = defaultdict(dict)
    for mod in stub_modules:
        for site in mod.sites:
            if site.class_symbol in class_index.classes_by_symbol:
                methods_by_symbol[site.class_symbol][site.method_name] = site

    symbols_to_check = (
        sorted(candidate_symbols)
        if candidate_symbols is not None
        else sorted(class_index.classes_by_symbol)
    )
    if precomputed_mros is not None:
        c3_mros: Mapping[str, tuple[str, ...]] = precomputed_mros
    elif candidate_symbols is not None:
        c3_mros = _resolved_c3_mros(class_index, symbols_to_check)
    else:
        c3_mros = _resolved_c3_mros(class_index)

    overridden_in_subclasses: set[tuple[str, str]] | None = (
        None
        if candidate_symbols is not None
        else _overridden_in_subclasses(class_index, dict(c3_mros))
    )
    overridden_cache: dict[tuple[str, str], bool] = {}

    sites: list[ShadowedSiblingMixinSite] = []
    for sym in symbols_to_check:
        indexed_sub = class_index.classes_by_symbol[sym]
        direct_bases = indexed_sub.resolved_base_symbols
        if len(direct_bases) < 2:
            continue
        mro = c3_mros.get(sym, (sym,))
        ancestors = mro[1:]
        if len(ancestors) < 2:
            continue
        own_methods = methods_by_symbol.get(sym, {})
        own_bindings = indexed_sub.member_binding_names
        providers_by_method: dict[str, list[str]] = {}
        all_providers_by_method: dict[str, list[tuple[int, str, ClassMethodStubSite]]] = {}
        first_non_method_binding_idx: dict[str, int] = {}
        for anc_idx, ancestor in enumerate(ancestors):
            anc_cls = class_index.classes_by_symbol.get(ancestor)
            ancestor_methods = methods_by_symbol.get(ancestor, {})
            for method_name, method_site in ancestor_methods.items():
                if method_name.startswith("__") and method_name.endswith("__"):
                    continue
                all_providers_by_method.setdefault(method_name, []).append(
                    (anc_idx, ancestor, method_site)
                )
                if method_site.is_abstract:
                    continue
                providers_by_method.setdefault(method_name, []).append(ancestor)
            if anc_cls is not None:
                for binding_name in anc_cls.member_binding_names:
                    if binding_name not in ancestor_methods:
                        first_non_method_binding_idx.setdefault(binding_name, anc_idx)

        own_member_names = frozenset(own_methods) | own_bindings
        is_genuinely_abstract = (
            indexed_sub.is_abstract
            or bool(indexed_sub.abstract_method_names)
            or "affix" in indexed_sub.class_keyword_names
            or any(
                method_name not in own_member_names
                and method_name not in first_non_method_binding_idx
                and all(site.is_abstract for _, _, site in all_providers)
                for method_name, all_providers in all_providers_by_method.items()
            )
        )
        if not is_genuinely_abstract:
            for method_name, all_providers in sorted(all_providers_by_method.items()):
                if method_name in own_member_names or len(all_providers) < 2:
                    continue
                first_idx, first_anc, first_site = all_providers[0]
                if not first_site.is_abstract:
                    continue
                earlier_binding = first_non_method_binding_idx.get(method_name)
                if earlier_binding is not None and earlier_binding < first_idx:
                    continue
                first_cls = class_index.classes_by_symbol.get(first_anc)
                if first_cls is None:
                    continue
                first_mro = frozenset(c3_mros.get(first_anc, (first_anc,)))
                for _, later_anc, later_site in all_providers[1:]:
                    if not later_site.is_concrete_implementation() or later_anc in first_mro:
                        continue
                    later_cls = class_index.classes_by_symbol.get(later_anc)
                    if later_cls is None:
                        continue
                    sites.append(
                        AbstractMethodShadowedSiblingMixinSite(
                            subclass_file_path=indexed_sub.file_path,
                            subclass_line=indexed_sub.line,
                            subclass_qualname=indexed_sub.qualname,
                            method_name=method_name,
                            base_file_path=first_cls.file_path,
                            base_method_line=first_site.lineno,
                            base_qualname=first_cls.qualname,
                            mixin_file_path=later_cls.file_path,
                            mixin_method_line=later_site.lineno,
                            mixin_qualname=later_cls.qualname,
                        )
                    )
                    break

        direct_base_set = frozenset(direct_bases)
        direct_base_mros = tuple(
            frozenset(c3_mros.get(base, (base,))) for base in direct_bases
        )
        for method_name, providers in sorted(providers_by_method.items()):
            if method_name in own_methods or len(providers) < 2:
                continue
            winner = providers[0]
            winner_cls = class_index.classes_by_symbol.get(winner)
            if winner_cls is None:
                continue
            winner_methods = methods_by_symbol.get(winner, {})
            winner_site = winner_methods[method_name]
            if not winner_site.is_shadowing_base_default():
                continue
            winner_is_base = winner_cls.is_abstract or (
                (winner, method_name) in overridden_in_subclasses
                if overridden_in_subclasses is not None
                else _is_overridden_in_subclasses(
                    class_index, winner, method_name, overridden_cache
                )
            )
            if not winner_is_base:
                continue
            winner_mro = frozenset(c3_mros.get(winner, (winner,)))
            winner_is_indirect = winner not in direct_base_set
            winner_is_family_root = "affix" in winner_cls.class_keyword_names
            for shadowed in providers[1:]:
                if shadowed in winner_mro:
                    continue
                if any(winner in base_mro and shadowed in base_mro for base_mro in direct_base_mros):
                    continue
                shadowed_cls = class_index.classes_by_symbol.get(shadowed)
                if shadowed_cls is None:
                    continue
                if shadowed not in direct_base_set:
                    continue
                if not winner_is_indirect:
                    if not winner_is_family_root or "affix" in shadowed_cls.class_keyword_names:
                        continue
                shadowed_site = methods_by_symbol[shadowed][method_name]
                if not shadowed_site.is_shadowed_by_base_default(winner_site):
                    continue
                sites.append(
                    ShadowedSiblingMixinSite(
                        subclass_file_path=indexed_sub.file_path,
                        subclass_line=indexed_sub.line,
                        subclass_qualname=indexed_sub.qualname,
                        method_name=method_name,
                        base_file_path=winner_cls.file_path,
                        base_method_line=winner_site.lineno,
                        base_qualname=winner_cls.qualname,
                        mixin_file_path=shadowed_cls.file_path,
                        mixin_method_line=shadowed_site.lineno,
                        mixin_qualname=shadowed_cls.qualname,
                    )
                )
                break

        field_providers: dict[str, list[str]] = {}
        for ancestor in ancestors:
            anc_cls = class_index.classes_by_symbol.get(ancestor)
            if anc_cls is None:
                continue
            dc_decl = anc_cls.dataclass_declaration
            if not dc_decl:
                continue
            for field_decl in dc_decl.fields:
                field_name = field_decl.name
                if field_name.startswith("__") and field_name.endswith("__"):
                    continue
                field_providers.setdefault(field_name, []).append(ancestor)
        for field_name, field_ancestors in sorted(field_providers.items()):
            if field_name in own_methods:
                continue
            method_providers = providers_by_method.get(field_name)
            if not method_providers:
                continue
            matched = False
            for field_anc in field_ancestors:
                field_cls = class_index.classes_by_symbol.get(field_anc)
                if field_cls is None:
                    continue
                field_mro = frozenset(c3_mros.get(field_anc, (field_anc,)))
                for method_anc in method_providers:
                    if method_anc == field_anc:
                        continue
                    method_mro = frozenset(c3_mros.get(method_anc, (method_anc,)))
                    if method_anc in field_mro or field_anc in method_mro:
                        continue
                    method_site = methods_by_symbol[method_anc][field_name]
                    if method_site.is_property or method_site.is_abstract:
                        continue
                    method_cls = class_index.classes_by_symbol.get(method_anc)
                    if method_cls is None:
                        continue
                    sites.append(
                        FieldShadowedSiblingMixinSite(
                            subclass_file_path=indexed_sub.file_path,
                            subclass_line=indexed_sub.line,
                            subclass_qualname=indexed_sub.qualname,
                            method_name=field_name,
                            base_file_path=field_cls.file_path,
                            base_method_line=field_cls.line,
                            base_qualname=field_cls.qualname,
                            mixin_file_path=method_cls.file_path,
                            mixin_method_line=method_site.lineno,
                            mixin_qualname=method_cls.qualname,
                        )
                    )
                    matched = True
                    break
                if matched:
                    break
    return tuple(sites)


def find_base_methods_shadowing_sibling_mixins(
    modules: Sequence[ParsedModule],
) -> tuple[ShadowedSiblingMixinSite, ...]:
    """Find MI classes where a base no-op hook appears before a sibling mixin's override in C3 MRO."""

    class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
    stub_modules = tuple(
        ClassMethodStubModule(
            module_name=mod.module_name,
            sites=tuple(ClassMethodStubProjectionFamily.sites(mod)),
        )
        for mod in modules
    )
    return _find_shadowed_sites_from_compact(class_index, stub_modules)


class BaseMethodShadowsSiblingMixinDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Detect C3 MRO shadowing where a base no-op hook hides a sibling mixin's override."""

    detector_id = "base_method_shadows_sibling_mixin"
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        in_scope_paths = scope_context.target_file_paths
        authority = class_index.declared_mro_authority
        needed_symbols: set[str] = set()
        for sym, indexed in classes.items():
            if len(indexed.resolved_base_symbols) < 2:
                continue
            if indexed.file_path not in in_scope_paths and not any(
                anc in classes and classes[anc].file_path in in_scope_paths
                for anc in class_index.ancestor_symbols(sym)
            ):
                continue
            mro_syms = tuple(decl.symbol for decl in authority.lookup_prefix(sym)) or (sym,)
            if len(mro_syms) < 3:
                continue
            if any(
                anc in classes and classes[anc].file_path in in_scope_paths
                for anc in mro_syms
            ):
                needed_symbols.update(mro_syms)
        if not needed_symbols:
            return {}
        return {
            ClassMethodStubProjectionFamily: scope_context.module_names_for_symbols(
                needed_symbols
            )
        }
    module_projection_families = (
        ClassMethodStubProjectionFamily,
        CompactModuleClassProjectionFamily,
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        classes = class_index.classes_by_symbol
        mi_symbols = [
            sym
            for sym, cls in classes.items()
            if len(cls.resolved_base_symbols) >= 2
        ]
        if not mi_symbols:
            return []
        authority = ClassMroAuthority(classes, DeclaredBases())
        relevant_mi: list[str] = []
        precomputed_mros: dict[str, tuple[str, ...]] = {}
        needed_paths: set[str] = set()
        for sym in mi_symbols:
            if (
                classes[sym].file_path not in in_scope_paths
                and not any(
                    anc in classes and classes[anc].file_path in in_scope_paths
                    for anc in class_index.ancestor_symbols(sym)
                )
            ):
                continue
            mro_decls = authority.lookup_prefix(sym)
            mro_syms = tuple(decl.symbol for decl in mro_decls) or (sym,)
            if len(mro_syms) < 3:
                continue
            mro_paths = {
                classes[anc].file_path
                for anc in mro_syms
                if anc in classes
            }
            if mro_paths & in_scope_paths:
                relevant_mi.append(sym)
                precomputed_mros[sym] = mro_syms
                needed_paths.update(mro_paths)
        if not relevant_mi:
            return []
        stub_modules = tuple(
            item
            for module in modules
            if module.file_path in needed_paths
            for item in collect_family_items(module, ClassMethodStubProjectionFamily)
        )
        return self._findings_from_sites(
            _find_shadowed_sites_from_compact(
                class_index,
                stub_modules,
                candidate_symbols=relevant_mi,
                precomputed_mros=precomputed_mros,
            )
        )
    finding_spec = finding_spec_template(
        PatternId.BASE_METHOD_SHADOWS_SIBLING_MIXIN,
        "Base no-op hook shadows sibling mixin override in C3 MRO (IMPL-12)",
        "A multiple-inheritance class inherits a concrete no-op base method earlier in C3 MRO "
        "than a sibling mixin's real implementation, where the base does not inherit from the "
        "mixin or call `super()` — silently turning the sibling mixin's override into dead code.",
        "have the sibling mixin inherit from the base class (or place the mixin before the base) "
        "so C3 MRO resolves the mixin's override first",
        "MI class whose C3 MRO resolves a concrete method to a base no-op stub ahead of a sibling mixin",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_sites(
        self, sites: Sequence[ShadowedSiblingMixinSite]
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for site in sites:
            findings.append(
                self.build_finding(
                    site.describe(),
                    (
                        SourceLocation(
                            site.subclass_file_path,
                            site.subclass_line,
                            f"{site.subclass_qualname}.{site.method_name}",
                        ),
                        SourceLocation(
                            site.base_file_path,
                            site.base_method_line,
                            f"{site.base_qualname}.{site.method_name}",
                        ),
                        SourceLocation(
                            site.mixin_file_path,
                            site.mixin_method_line,
                            f"{site.mixin_qualname}.{site.method_name}",
                        ),
                    ),
                )
            )
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        stub_modules = ClassMethodStubProjectionFamily.modules_in(projections_by_family)
        return self._findings_from_sites(
            _find_shadowed_sites_from_compact(class_index, stub_modules)
        )


__all__ = (
    "AbstractMethodShadowedSiblingMixinSite",
    "BaseMethodShadowsSiblingMixinDetector",
    "ClassMethodStubModule",
    "ClassMethodStubProjectionFamily",
    "ClassMethodStubSite",
    "FieldShadowedSiblingMixinSite",
    "ShadowedSiblingMixinSite",
    "find_base_methods_shadowing_sibling_mixins",
)
