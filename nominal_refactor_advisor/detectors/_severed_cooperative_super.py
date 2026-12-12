"""Detector for subclass overrides that silently sever an inherited cooperative mixin `super()` chain."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    IssueDetector,
    ShallowMethodVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.severed_cooperative_super import (
    SeveredCooperativeSuperFindingRecipeSynthesizer,
    SeveredCooperativeSuperSite,
    SeveredCooperativeSuperSpec,
    _body_non_nested_nodes,
    _called_own_helpers,
    _is_abstract_method,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class CompactMethodSuperSite(RestatingSite):
    """Per-method compact summary of `super()` calls, direct class calls, and own helper calls."""

    class_qualname: str
    method_name: str
    is_abstract: bool
    is_multi_parent: bool
    super_called_methods: frozenset[str]
    direct_class_calls: tuple[tuple[str, str], ...]
    called_own_helpers: frozenset[str]


@dataclass(frozen=True)
class CompactMethodSuperModule(RestatingSiteModule):
    """All class method super-chain summaries collected from one module."""

    sites: tuple[CompactMethodSuperSite, ...]


class _NameIdProbe(ast.NodeVisitor):
    """Extract `ast.Name.id` without AST type tests."""

    def __init__(self) -> None:
        self.name = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id


class _AttrReceiverClassifier(ast.NodeVisitor):
    """Classify receiver of `receiver.attr(...)` as `super()` or a bare `Name`."""

    def __init__(self) -> None:
        self.is_super = False
        self.owner_name = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Call(self, node: ast.Call) -> None:
        probe = _NameIdProbe()
        probe.visit(node.func)
        if probe.name == "super":
            self.is_super = True

    def visit_Name(self, node: ast.Name) -> None:
        self.owner_name = node.id


class _CallFuncClassifier(ast.NodeVisitor):
    """Record `super().m(...)` and `Mixin.m(...)` attribute calls."""

    def __init__(
        self,
        super_methods: set[str],
        direct_calls: set[tuple[str, str]],
    ) -> None:
        self._super_methods = super_methods
        self._direct_calls = direct_calls

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        receiver = _AttrReceiverClassifier()
        receiver.visit(node.value)
        if receiver.is_super:
            self._super_methods.add(node.attr)
        elif receiver.owner_name:
            self._direct_calls.add((receiver.owner_name, node.attr))


class _MethodCallExtractor(ast.NodeVisitor):
    """Inspect non-nested call nodes in one method body."""

    def __init__(self) -> None:
        self.super_methods: set[str] = set()
        self.direct_calls: set[tuple[str, str]] = set()
        self._func_classifier = _CallFuncClassifier(
            self.super_methods, self.direct_calls
        )

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Call(self, node: ast.Call) -> None:
        self._func_classifier.visit(node.func)


def _extract_method_calls(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[frozenset[str], tuple[tuple[str, str], ...]]:
    extractor = _MethodCallExtractor()
    for node in _body_non_nested_nodes(func):
        extractor.visit(node)
    return frozenset(extractor.super_methods), tuple(sorted(extractor.direct_calls))


class _SeveredSuperModuleCollector(ShallowMethodVisitor):
    """Collect class method super-chain summaries without AST type switches."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_stack: list[tuple[str, bool]] = []
        self.sites: list[CompactMethodSuperSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append((node.name, len(node.bases) >= 2))
        for item in node.body:
            self.visit(item)
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._class_stack:
            return
        qual = ".".join(name for name, _ in self._class_stack)
        is_multi_parent = self._class_stack[-1][1]
        super_methods, direct_calls = _extract_method_calls(node)
        self.sites.append(
            CompactMethodSuperSite(
                file_path=self._module.file_path,
                lineno=node.lineno,
                symbol=f"{self._module.module_name}.{qual}.{node.name}",
                group=f"{self._module.module_name}.{qual}",
                detail=(node.name,),
                class_qualname=qual,
                method_name=node.name,
                is_abstract=_is_abstract_method(node),
                is_multi_parent=is_multi_parent,
                super_called_methods=super_methods,
                direct_class_calls=direct_calls,
                called_own_helpers=_called_own_helpers(node),
            )
        )


class SeveredCooperativeSuperProjectionFamily(
    RestatingSiteFamily[CompactMethodSuperModule]
):
    """Per-module compact projection of class methods for cooperative `super()` analysis."""

    item_type = CompactMethodSuperModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactMethodSuperSite]:
        collector = _SeveredSuperModuleCollector(parsed_module)
        collector.visit(parsed_module.module)
        yield from collector.sites


def _compact_method_calls_super_or_mixin(
    methods: dict[str, CompactMethodSuperSite],
    resolvable: dict[str, CompactMethodSuperSite],
    start_method: str,
    target_method_name: str,
    mixin_names: frozenset[str],
) -> bool:
    """Whether the override reaches the chain: a `super()` call in a method the overriding
    class owns, or an explicit mixin call, through own-class helpers resolved along the MRO.

    `methods` are the overriding class's own; `resolvable` is every method name it reaches
    through its MRO, nearest owner first. A helper on a base can call back into an own method
    that calls `super()` (toad `ToadApp._close_all` -> `close_client` -> `close_native_views`),
    while a `super()` inside a base's method continues that base's chain, not this one."""

    visited: set[str] = set()
    stack: list[str] = [start_method]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        method_site = resolvable.get(current)
        if not method_site:
            continue
        if methods.get(current) is method_site and target_method_name in method_site.super_called_methods:
            return True
        if any(
            owner_name in mixin_names and attr_name == target_method_name
            for owner_name, attr_name in method_site.direct_class_calls
        ):
            return True
        for helper in method_site.called_own_helpers:
            if helper in resolvable and helper not in visited:
                stack.append(helper)
    return False


def _find_severed_supers_from_compact(
    class_index: CompactClassFamilyIndex,
    method_modules: Sequence[CompactMethodSuperModule],
) -> tuple[SeveredCooperativeSuperSite, ...]:
    methods_by_symbol: dict[str, dict[str, CompactMethodSuperSite]] = defaultdict(dict)
    multi_parent_by_symbol: dict[str, bool] = {}
    for mod in method_modules:
        for site in mod.sites:
            sym = class_index.symbol_for(
                file_path=site.file_path,
                qualname=site.class_qualname,
            )
            if sym:
                methods_by_symbol[sym][site.method_name] = site
                multi_parent_by_symbol[sym] = site.is_multi_parent

    cooperative_methods: dict[tuple[str, str], tuple[CompactMethodSuperSite, bool]] = {}
    for sym, methods in methods_by_symbol.items():
        ancestors = class_index.ancestor_symbols(sym)
        for method_name, method_site in methods.items():
            if method_name.startswith("__") or method_site.is_abstract:
                continue
            if method_name not in method_site.super_called_methods:
                continue
            is_pure_mixin = not any(
                method_name in (anc_methods := methods_by_symbol.get(anc, {}))
                and not anc_methods[method_name].is_abstract
                for anc in ancestors
            )
            cooperative_methods[(sym, method_name)] = (method_site, is_pure_mixin)

    sites: list[SeveredCooperativeSuperSite] = []
    for sym, methods in sorted(methods_by_symbol.items()):
        indexed_sub = class_index.class_for(sym)
        if not indexed_sub:
            continue
        is_multi_parent = multi_parent_by_symbol.get(sym, False)
        ancestors = class_index.ancestor_symbols(sym)
        ancestor_simple_names = frozenset(
            anc_cls.simple_name
            for anc_sym in ancestors
            if (anc_cls := class_index.class_for(anc_sym))
        )
        for method_name, method_site in sorted(methods.items()):
            if method_name.startswith("__") or method_site.is_abstract:
                continue
            coop_ancestors: list[tuple[CompactIndexedClass, CompactMethodSuperSite]] = []
            for anc_sym in ancestors:
                entry = cooperative_methods.get((anc_sym, method_name))
                if not entry:
                    continue
                mixin_site, is_pure_mixin = entry
                if not is_pure_mixin and not is_multi_parent:
                    continue
                indexed_mixin = class_index.class_for(anc_sym)
                if indexed_mixin:
                    coop_ancestors.append((indexed_mixin, mixin_site))
            if not coop_ancestors:
                continue
            resolvable = {
                **{
                    name: site
                    for owner in reversed(ancestors)
                    for name, site in methods_by_symbol.get(owner, {}).items()
                },
                **methods,
            }
            if _compact_method_calls_super_or_mixin(
                methods, resolvable, method_name, method_name, ancestor_simple_names
            ):
                continue
            primary_mixin, primary_mixin_site = coop_ancestors[0]
            sites.append(
                SeveredCooperativeSuperSite(
                    spec=SeveredCooperativeSuperSpec(
                        file_path=indexed_sub.file_path,
                        line=method_site.lineno,
                        subclass_qualname=indexed_sub.qualname,
                        method_name=method_name,
                        mixin_qualname=primary_mixin.qualname,
                    ),
                    mixin_file_path=primary_mixin.file_path,
                    mixin_method_line=primary_mixin_site.lineno,
                )
            )
    sites.sort(key=lambda s: (s.spec.file_path, s.spec.line, s.spec.method_name))
    return tuple(sites)


class SeveredCooperativeSuperDetector(
    SeveredCooperativeSuperFindingRecipeSynthesizer,
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Detect concrete subclass overrides that sever an inherited pure cooperative mixin `super()` chain."""

    module_projection_families = (
        SeveredCooperativeSuperProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.SEVERED_COOPERATIVE_SUPER,
        "Subclass override severs inherited cooperative mixin `super()` chain (IMPL-12)",
        "A class inherits a pure cooperative capability mixin whose method chains through `super()`, "
        "yet overrides that method without invoking `super()` (directly or through a helper) or "
        "delegating to the mixin — silently turning the inherited mixin method into dead code in C3 MRO.",
        "restore cooperative `super()` chaining or move the subclass specialization to a dedicated hook",
        "concrete subclass overriding a method implemented by an inherited cooperative MI mixin without reaching `super()`",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        method_modules = SeveredCooperativeSuperProjectionFamily.modules_in(
            projections_by_family
        )
        findings: list[RefactorFinding] = []
        for site in _find_severed_supers_from_compact(class_index, method_modules):
            spec = site.spec
            findings.append(
                self.build_finding(
                    f"`{spec.subclass_qualname}.{spec.method_name}` overrides `{spec.method_name}` "
                    f"without calling `super().{spec.method_name}()` or `{spec.mixin_qualname}.{spec.method_name}()`, "
                    f"silently severing inherited cooperative mixin `{spec.mixin_qualname}` from C3 MRO (IMPL-12).",
                    (
                        SourceLocation(
                            spec.file_path,
                            spec.line,
                            f"{spec.subclass_qualname}.{spec.method_name}",
                        ),
                        SourceLocation(
                            site.mixin_file_path,
                            site.mixin_method_line,
                            f"{spec.mixin_qualname}.{spec.method_name}",
                        ),
                    ),
                )
            )
        return findings


__all__ = (
    "CompactMethodSuperModule",
    "CompactMethodSuperSite",
    "SeveredCooperativeSuperDetector",
    "SeveredCooperativeSuperProjectionFamily",
)
