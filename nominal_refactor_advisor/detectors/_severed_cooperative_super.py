"""Detector for subclass overrides that silently sever an inherited cooperative mixin `super()` chain."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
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
    SeveredCooperativeSuperSite,
    SeveredCooperativeSuperSpec,
    _is_abstract_method,
    _receiver_name,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeActionKey
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.refactors.severed_cooperative_super import RestoreCooperativeSuperOperation
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.refactor_concepts import SeveredCooperativeSuperConcept
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget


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


_SUPER_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset(
    (
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.Import,
        ast.ImportFrom,
        ast.alias,
        ast.arg,
    )
)


def _extract_method_super_facts(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[frozenset[str], tuple[tuple[str, str], ...], frozenset[str]]:
    """Single-pass extraction of `super().m()`, `Owner.m()`, and own-receiver attribute reads."""

    receiver = _receiver_name(func)
    func_name = func.name
    super_methods: set[str] = set()
    direct_calls: set[tuple[str, str]] = set()
    called_own_helpers: set[str] = set()
    skip_types = _SUPER_SKIP_TYPES
    iter_children = ast.iter_child_nodes
    stack: list[ast.AST] = list(func.body)
    while stack:
        node = stack.pop()
        node_type = type(node)
        if node_type in skip_types:
            continue
        if node_type is ast.Call:
            match node:
                case ast.Call(
                    func=ast.Attribute(
                        value=ast.Call(func=ast.Name(id="super")),
                        attr=attr_name,
                    )
                ):
                    super_methods.add(attr_name)
                case ast.Call(
                    func=ast.Attribute(value=ast.Name(id=owner_name), attr=attr_name)
                ):
                    direct_calls.add((owner_name, attr_name))
        elif node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            if receiver and node.attr != func_name:
                value = node.value
                if type(value) is ast.Name and value.id == receiver:
                    if type(node.ctx) is ast.Load:
                        called_own_helpers.add(node.attr)
        stack.extend(iter_children(node))
    return (
        frozenset(super_methods),
        tuple(sorted(direct_calls)),
        frozenset(called_own_helpers),
    )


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
        super_methods, direct_calls, called_own_helpers = _extract_method_super_facts(
            node
        )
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
                called_own_helpers=called_own_helpers,
            )
        )


class SeveredCooperativeSuperProjectionFamily(
    RestatingSiteFamily[CompactMethodSuperModule]
):
    """Per-module compact projection of class methods for cooperative `super()` analysis."""

    item_type = CompactMethodSuperModule
    focused_report_local_only = False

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
    candidate_symbols: frozenset[str] | None = None,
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
        ancestors: tuple[str, ...] | None = None
        for method_name, method_site in methods.items():
            if method_name.startswith("__") or method_site.is_abstract:
                continue
            if method_name not in method_site.super_called_methods:
                continue
            if ancestors is None:
                ancestors = class_index.ancestor_symbols(sym)
            is_pure_mixin = not any(
                method_name in (anc_methods := methods_by_symbol.get(anc, {}))
                and not anc_methods[method_name].is_abstract
                for anc in ancestors
            )
            cooperative_methods[(sym, method_name)] = (method_site, is_pure_mixin)

    if not cooperative_methods:
        return ()
    coop_method_names = frozenset(name for _, name in cooperative_methods)

    sites: list[SeveredCooperativeSuperSite] = []
    for sym, methods in sorted(methods_by_symbol.items()):
        if candidate_symbols is not None and sym not in candidate_symbols:
            continue
        if not any(
            name in coop_method_names and not m.is_abstract
            for name, m in methods.items()
        ):
            continue
        indexed_sub = class_index.class_for(sym)
        if not indexed_sub:
            continue
        is_multi_parent = multi_parent_by_symbol.get(sym, False)
        ancestors = class_index.ancestor_symbols(sym)
        ancestor_simple_names: frozenset[str] | None = None
        resolvable: dict[str, CompactMethodSuperSite] | None = None
        for method_name, method_site in sorted(methods.items()):
            if method_name not in coop_method_names:
                continue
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
            if ancestor_simple_names is None:
                ancestor_simple_names = frozenset(
                    anc_cls.simple_name
                    for anc_sym in ancestors
                    if (anc_cls := class_index.class_for(anc_sym))
                )
            if resolvable is None:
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
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
    FindingRecipeSynthesizer,
    SeveredCooperativeSuperConcept,
):
    """Detect concrete subclass overrides that sever an inherited pure cooperative mixin `super()` chain."""

    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        target_paths = scope_context.target_file_paths
        target_symbols = frozenset(
            sym for sym, indexed in classes.items() if indexed.file_path in target_paths
        )
        if not target_symbols:
            return {}
        candidate_subs: set[str] = set(target_symbols)
        for sym in target_symbols:
            candidate_subs.update(class_index.descendant_symbols(sym))
        ancestor_symbols: set[str] = set()
        for sub in candidate_subs:
            ancestor_symbols.update(class_index.ancestor_symbols(sub))
        if not ancestor_symbols:
            return {}
        needed_mods = scope_context.module_names_for_symbols(
            candidate_subs | ancestor_symbols
        )
        return {SeveredCooperativeSuperProjectionFamily: needed_mods}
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

    def _findings_from_sites(
        self,
        sites: Sequence[SeveredCooperativeSuperSite],
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for site in sites:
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

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        classes = class_index.classes_by_symbol
        target_symbols = frozenset(
            sym
            for sym, indexed in classes.items()
            if includes_path(Path(indexed.file_path))
        )
        if not target_symbols:
            return []
        candidate_subs: set[str] = set(target_symbols)
        for sym in target_symbols:
            candidate_subs.update(class_index.descendant_symbols(sym))
        ancestor_symbols: set[str] = set()
        for sub in candidate_subs:
            ancestor_symbols.update(class_index.ancestor_symbols(sub))
        ancestor_files = frozenset(
            classes[sym].file_path
            for sym in ancestor_symbols
            if sym in classes
        )
        if not ancestor_files:
            return []
        modules_by_path = {m.file_path: m for m in modules}
        with suspend_cyclic_gc():
            collected_by_path: dict[str, tuple[CompactMethodSuperModule, ...]] = {}
            coop_methods_by_anc: dict[str, set[str]] = {}
            for file_path in ancestor_files:
                mod = modules_by_path.get(file_path)
                if mod is None or "super" not in mod.source:
                    continue
                items = tuple(
                    collect_family_items(mod, SeveredCooperativeSuperProjectionFamily)
                )
                collected_by_path[file_path] = items
                for proj in items:
                    for site in proj.sites:
                        if site.method_name.startswith("__") or site.is_abstract:
                            continue
                        if site.method_name not in site.super_called_methods:
                            continue
                        site_sym = class_index.symbol_for(
                            file_path=site.file_path,
                            qualname=site.class_qualname,
                        )
                        if site_sym:
                            coop_methods_by_anc.setdefault(site_sym, set()).add(site.method_name)
            if not coop_methods_by_anc:
                return []
            overriding_subs: set[str] = set()
            for sub in candidate_subs:
                indexed_sub = classes.get(sub)
                if indexed_sub is None or not indexed_sub.method_names:
                    continue
                sub_concrete = frozenset(indexed_sub.method_names) - frozenset(
                    indexed_sub.abstract_method_names
                )
                if not sub_concrete:
                    continue
                for anc in class_index.ancestor_symbols(sub):
                    anc_methods = coop_methods_by_anc.get(anc)
                    if anc_methods and not sub_concrete.isdisjoint(anc_methods):
                        overriding_subs.add(sub)
                        break
            if not overriding_subs:
                return []
            needed_symbols: set[str] = set(overriding_subs)
            for sub in overriding_subs:
                needed_symbols.update(class_index.ancestor_symbols(sub))
            needed_files = frozenset(
                classes[sym].file_path
                for sym in needed_symbols
                if sym in classes
            )
            method_modules_list: list[CompactMethodSuperModule] = []
            for file_path in needed_files:
                cached = collected_by_path.get(file_path)
                if cached is not None:
                    method_modules_list.extend(cached)
                    continue
                mod = modules_by_path.get(file_path)
                if mod is not None:
                    method_modules_list.extend(
                        collect_family_items(mod, SeveredCooperativeSuperProjectionFamily)
                    )
        sites = _find_severed_supers_from_compact(
            class_index,
            tuple(method_modules_list),
            candidate_symbols=frozenset(overriding_subs),
        )
        return self._normalize_findings(self._findings_from_sites(sites), config)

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
        return self._findings_from_sites(
            _find_severed_supers_from_compact(class_index, method_modules)
        )

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        primary = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((primary.file_path, f"{primary.symbol}@{primary.line}"),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "restoring cooperative super() requires subclass and mixin evidence locations",
                (NeededInput.PROOF,),
            )
        sub_loc = finding.evidence[0]
        mixin_loc = finding.evidence[1]
        if "." not in sub_loc.symbol or "." not in mixin_loc.symbol:
            return self.rejected_evaluation(
                "evidence symbols must name `Class.method` for subclass and mixin",
                (NeededInput.PROOF,),
            )
        subclass_qualname, method_name = sub_loc.symbol.rsplit(".", 1)
        mixin_qualname, _ = mixin_loc.symbol.rsplit(".", 1)
        snapshot = context.execution_snapshot()
        try:
            sub_resolved = context.resolve_source_paths((sub_loc.file_path,))
            mixin_resolved = context.resolve_source_paths((mixin_loc.file_path,))
        except ValueError:
            return self.rejected_evaluation(
                "source paths for subclass or mixin could not be resolved",
                (NeededInput.PROOF,),
            )
        if len(sub_resolved) != 1 or len(mixin_resolved) != 1:
            return self.rejected_evaluation(
                "source paths did not resolve uniquely",
                (NeededInput.PROOF,),
            )
        sub_path = next(iter(sub_resolved))
        mixin_path = next(iter(mixin_resolved))
        mixin_target = SourceRewriteTarget.for_symbol(mixin_path, mixin_qualname)
        site_spec = SeveredCooperativeSuperSpec(
            file_path=sub_path,
            line=sub_loc.line,
            subclass_qualname=subclass_qualname,
            method_name=method_name,
            mixin_qualname=mixin_qualname,
        )
        operation = RestoreCooperativeSuperOperation(target=mixin_target, site=site_spec)
        try:
            resolved_mixin = ResolvedClassTarget.from_rewrite_target(snapshot, mixin_target)
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Restore cooperative `super().{method_name}()` in `{subclass_qualname}` "
                        f"to preserve `{mixin_qualname}` in C3 MRO."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        resolved_mixin,
                        authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                    )
                )
                .with_proved_operation(operation, snapshot)
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "CompactMethodSuperModule",
    "CompactMethodSuperSite",
    "SeveredCooperativeSuperDetector",
    "SeveredCooperativeSuperProjectionFamily",
)
