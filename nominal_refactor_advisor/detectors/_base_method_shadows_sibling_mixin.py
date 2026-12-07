"""Detector for C3 MRO shadowing where a base no-op hook hides a sibling mixin's override."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query import _c3_merge
from nominal_refactor_advisor.refactors.severed_cooperative_super import (
    FunctionNode,
    _collect_class_methods_by_symbol,
    _is_abstract_method,
    _method_calls_super_or_mixin,
)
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


def _body_without_docstring(func: FunctionNode) -> tuple[ast.stmt, ...]:
    body = func.body
    if body:
        match body[0]:
            case ast.Expr(value=ast.Constant(value=str())):
                return tuple(body[1:])
    return tuple(body)


def _is_noop_stub_body(func: FunctionNode) -> bool:
    """Return True when a method body (ignoring docstring) performs no work."""

    body = _body_without_docstring(func)
    if not body:
        return True
    for stmt in body:
        match stmt:
            case ast.Pass() | ast.Delete():
                continue
            case ast.Expr(value=ast.Constant(value=val)) if val is Ellipsis:
                continue
            case ast.Return(value=None):
                continue
            case ast.Return(value=ast.Constant(value=None)):
                continue
            case _:
                return False
    return True


def _is_raise_only_body(func: FunctionNode) -> bool:
    body = _body_without_docstring(func)
    return len(body) == 1 and isinstance(body[0], ast.Raise)


def _compute_c3_mros(
    class_index: CompactClassFamilyIndex,
) -> dict[str, tuple[str, ...]]:
    memo: dict[str, tuple[str, ...]] = {}
    visiting: set[str] = set()

    def _mro_of(symbol: str) -> tuple[str, ...]:
        if symbol in memo:
            return memo[symbol]
        if symbol in visiting:
            return (symbol,)
        visiting.add(symbol)
        indexed = class_index.classes_by_symbol.get(symbol)
        if indexed is None or not indexed.resolved_base_symbols:
            visiting.discard(symbol)
            memo[symbol] = (symbol,)
            return (symbol,)
        base_mros = [list(_mro_of(base)) for base in indexed.resolved_base_symbols]
        merged = _c3_merge([*base_mros, list(indexed.resolved_base_symbols)])
        linearization = (symbol, *merged) if merged is not None else (symbol,)
        visiting.discard(symbol)
        memo[symbol] = linearization
        return linearization

    for symbol in class_index.classes_by_symbol:
        _mro_of(symbol)
    return memo


def find_base_methods_shadowing_sibling_mixins(
    modules: Sequence[ParsedModule],
) -> tuple[ShadowedSiblingMixinSite, ...]:
    """Find MI classes where a base no-op hook appears before a sibling mixin's override in C3 MRO."""

    class_index = CompactClassFamilyIndex.from_modules(modules)
    methods_by_symbol, _ = _collect_class_methods_by_symbol(modules, class_index)
    c3_mros = _compute_c3_mros(class_index)

    overridden_in_subclasses: set[tuple[str, str]] = set()
    for sym, mro in c3_mros.items():
        own_methods = methods_by_symbol.get(sym, {})
        for method_name, func in own_methods.items():
            if _is_abstract_method(func):
                continue
            for ancestor in mro[1:]:
                if method_name in methods_by_symbol.get(ancestor, {}):
                    overridden_in_subclasses.add((ancestor, method_name))

    sites: list[ShadowedSiblingMixinSite] = []
    for sym, indexed_sub in sorted(class_index.classes_by_symbol.items()):
        direct_bases = indexed_sub.resolved_base_symbols
        if len(direct_bases) < 2:
            continue
        mro = c3_mros.get(sym, (sym,))
        ancestors = mro[1:]
        if len(ancestors) < 2:
            continue
        own_methods = methods_by_symbol.get(sym, {})
        providers_by_method: dict[str, list[str]] = {}
        for ancestor in ancestors:
            ancestor_methods = methods_by_symbol.get(ancestor, {})
            for method_name, func in ancestor_methods.items():
                if method_name.startswith("__") and method_name.endswith("__"):
                    continue
                if _is_abstract_method(func):
                    continue
                providers_by_method.setdefault(method_name, []).append(ancestor)

        direct_base_set = frozenset(direct_bases)
        for method_name, providers in sorted(providers_by_method.items()):
            if method_name in own_methods or len(providers) < 2:
                continue
            winner = providers[0]
            winner_cls = class_index.classes_by_symbol.get(winner)
            if winner_cls is None:
                continue
            winner_methods = methods_by_symbol.get(winner, {})
            winner_func = winner_methods[method_name]
            if not _is_noop_stub_body(winner_func):
                continue
            winner_is_base = (
                winner_cls.is_abstract or (winner, method_name) in overridden_in_subclasses
            )
            if not winner_is_base:
                continue
            winner_mro = frozenset(c3_mros.get(winner, (winner,)))
            winner_is_indirect = winner not in direct_base_set
            for shadowed in providers[1:]:
                if shadowed in winner_mro:
                    continue
                shadowed_cls = class_index.classes_by_symbol.get(shadowed)
                if shadowed_cls is None:
                    continue
                if not winner_is_indirect and shadowed not in direct_base_set:
                    continue
                if _method_calls_super_or_mixin(
                    winner_methods,
                    method_name,
                    method_name,
                    frozenset({shadowed_cls.simple_name}),
                ):
                    continue
                shadowed_func = methods_by_symbol[shadowed][method_name]
                if _is_noop_stub_body(shadowed_func) or _is_raise_only_body(
                    shadowed_func
                ):
                    continue
                sites.append(
                    ShadowedSiblingMixinSite(
                        subclass_file_path=indexed_sub.file_path,
                        subclass_line=indexed_sub.line,
                        subclass_qualname=indexed_sub.qualname,
                        method_name=method_name,
                        base_file_path=winner_cls.file_path,
                        base_method_line=winner_func.lineno,
                        base_qualname=winner_cls.qualname,
                        mixin_file_path=shadowed_cls.file_path,
                        mixin_method_line=shadowed_func.lineno,
                        mixin_qualname=shadowed_cls.qualname,
                    )
                )
                break
    return tuple(sites)


class BaseMethodShadowsSiblingMixinDetector(IssueDetector):
    """Detect C3 MRO shadowing where a base no-op hook hides a sibling mixin's override."""

    detector_id = "base_method_shadows_sibling_mixin"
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

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        findings: list[RefactorFinding] = []
        for site in find_base_methods_shadowing_sibling_mixins(tuple(modules)):
            findings.append(
                self.build_finding(
                    f"`{site.subclass_qualname}.{site.method_name}` resolves in C3 MRO to "
                    f"no-op stub `{site.base_qualname}.{site.method_name}` BEFORE sibling mixin "
                    f"`{site.mixin_qualname}.{site.method_name}`, silently disabling the mixin; "
                    f"have `{site.mixin_qualname}` inherit from `{site.base_qualname}` (or place "
                    f"it ahead of `{site.base_qualname}` in the base list).",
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


__all__ = (
    "BaseMethodShadowsSiblingMixinDetector",
    "ShadowedSiblingMixinSite",
    "find_base_methods_shadowing_sibling_mixins",
)
