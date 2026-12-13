"""Detector for a call into a no-op hook that no class anywhere overrides.

arraypipe's `ArtifactKind._preserve_declared_output_axis` is a docstring, a `del` and
`return None`, and `contextualize_projected_output` calls it where a direct call to the real
projection used to be. No class defines the hook again, so the call always gets `None`: per-plane
ROI provenance was lost for weeks while every test passed. A hook nothing overrides is a deleted
call with a better name."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._sibling_family_duplication import (
    external_base_qualified_names,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind
from nominal_refactor_advisor.refactors.type_test_dispatch import DispatchKind
from nominal_refactor_advisor.restated_fact_observations import (
    ModuleBuiltSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_OWN_RECEIVERS = frozenset(kind.receiver for kind in DispatchKind.__subclasses__())
_BINDING_DECORATORS = frozenset(kind.decorator_name for kind in MethodBindingKind.__subclasses__())
_EMPTY_RESULTS: tuple[object, ...] = (None, False, 0, "", ())


def _inert(statement: ast.stmt) -> bool:
    """A statement that does nothing a caller can observe: a docstring, `...`, `pass`, `del`."""

    match statement:
        case ast.Pass() | ast.Delete():
            return True
        case ast.Expr(value=ast.Constant()):
            return True
    return False


def _empty_result(statement: ast.stmt) -> bool:
    match statement:
        case ast.Return(value=None):
            return True
        case ast.Return(value=ast.Constant(value=value)):
            return value in _EMPTY_RESULTS and type(value) in {type(None), bool, int, str}
        case ast.Return(value=ast.Tuple(elts=[]) | ast.List(elts=[]) | ast.Dict(keys=[])):
            return True
    return False


def _no_op(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    *head, last = function.body
    return all(_inert(statement) for statement in head) and (_inert(last) or _empty_result(last))


@dataclass(frozen=True)
class MethodDefinitionSite(DetailNamedSite, RestatingSite):
    """A method `name` that class `class_symbol` defines, and whether it is a no-op hook: a
    private, undecorated method that does nothing. A public method is an extension point whose
    overrides may live outside any scan; a decorated one (`singledispatchmethod`, `property`,
    `abstractmethod`) is answered by registration or its decorator, not by redefinition."""

    class_symbol: str
    no_op_hook: bool


@dataclass(frozen=True)
class HookCallSite(DetailNamedSite, RestatingSite):
    """`cls.name(...)`, `self.name(...)` or `super().name(...)` inside a method of `class_symbol`."""

    class_symbol: str


@dataclass(frozen=True)
class MethodDefinitionModule(RestatingSiteModule):
    sites: tuple[MethodDefinitionSite, ...]
    calls: tuple[HookCallSite, ...]


def _own_call(node: ast.Call) -> str:
    """The method a call reaches through its own class: `cls.m`, `self.m` or `super().m`."""

    match node:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=receiver), attr=method)) if receiver in _OWN_RECEIVERS:
            return method
        case ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id="super")), attr=method)):
            return method
    return ""


def _method_definition_items_have_sites_or_calls(
    items: tuple[object, ...],
    config: object,
) -> bool:
    del config
    return any(
        isinstance(item, MethodDefinitionModule) and (bool(item.sites) or bool(item.calls))
        for item in items
    )


class MethodDefinitionProjectionFamily(ModuleBuiltSiteFamily[MethodDefinitionModule]):
    """Per-module projection of method definitions and the own-class calls into them."""

    report_presence_predicate = staticmethod(
        _method_definition_items_have_sites_or_calls
    )

    item_type = MethodDefinitionModule
    focused_report_local_only = False

    @classmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[RestatingSite, ...]
    ) -> MethodDefinitionModule:
        del sites
        definitions: list[MethodDefinitionSite] = []
        calls: list[HookCallSite] = []
        for class_symbol, node in cls._classes(parsed_module, parsed_module.module.body, ()):
            for statement in node.body:
                match statement:
                    case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                        symbol = f"{class_symbol}.{name}"
                        definitions.append(MethodDefinitionSite(
                            parsed_module.file_path, statement.lineno, symbol, class_symbol, (name,),
                            class_symbol,
                            name.startswith("_")
                            and not name.startswith("__")
                            and _no_op(statement)
                            and all(
                                ExpressionReference.decoded(decorator).called_name in _BINDING_DECORATORS
                                for decorator in statement.decorator_list
                            ),
                        ))
                        calls.extend(
                            HookCallSite(parsed_module.file_path, inner.lineno, symbol, class_symbol, (method,), class_symbol)
                            for inner in ast.walk(statement)
                            if isinstance(inner, ast.Call) and (method := _own_call(inner))
                        )
        return MethodDefinitionModule(
            module_name=parsed_module.module_name, sites=tuple(definitions), calls=tuple(calls)
        )


    @classmethod
    def _classes(
        cls, parsed_module: ParsedModule, body: Sequence[ast.stmt], outer: tuple[str, ...]
    ) -> Iterator[tuple[str, ast.ClassDef]]:
        for statement in body:
            if isinstance(statement, ast.ClassDef):
                qualname = (*outer, statement.name)
                yield f"{parsed_module.module_name}.{'.'.join(qualname)}", statement
                yield from cls._classes(parsed_module, statement.body, qualname)


@dataclass(frozen=True)
class OrphanedHookCall:
    """A call into `hook`, a no-op that only its own class defines."""

    call: HookCallSite
    hook: MethodDefinitionSite


def _readable_family(class_index: CompactClassFamilyIndex, class_symbol: str) -> bool:
    """Whether every base of the class's family is in the scan: no external class or Protocol
    could declare or dispatch the hook by name."""

    decl = class_index.classes_by_symbol.get(class_symbol)
    if decl is None or external_base_qualified_names(decl, class_index):
        return False
    family = (class_symbol, *class_index.ancestor_symbols(class_symbol))
    return not any(
        base.rsplit(".", 1)[-1] == "Protocol"
        for symbol in family
        if (member := class_index.classes_by_symbol.get(symbol)) is not None
        for base in member.declared_base_names
    )


def _orphaned_calls(
    class_index: CompactClassFamilyIndex, modules: Sequence[MethodDefinitionModule]
) -> Iterator[OrphanedHookCall]:
    definers: dict[str, set[str]] = defaultdict(set)
    for module in modules:
        for site in module.sites:
            definers[site.name].add(site.class_symbol)
    calls: dict[str, list[HookCallSite]] = defaultdict(list)
    for module in modules:
        for call in module.calls:
            calls[call.name].append(call)
    for module in modules:
        for hook in module.sites:
            if (
                not hook.no_op_hook
                or definers[hook.name] != {hook.class_symbol}
                or not _readable_family(class_index, hook.class_symbol)
            ):
                continue
            family = {
                hook.class_symbol,
                *class_index.ancestor_symbols(hook.class_symbol),
                *class_index.descendant_symbols(hook.class_symbol),
            }
            for call in calls[hook.name]:
                if call.class_symbol in family:
                    yield OrphanedHookCall(call, hook)


class OrphanedNoOpHookDetector(CompactClassIndexMultiProjectionDetector):
    """Detect a call into a no-op hook method that no class in the scan overrides."""

    detector_id = "orphaned_noop_hook"
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_mods = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                MethodDefinitionProjectionFamily, ()
            )
            if isinstance(item, MethodDefinitionModule)
        )
        target_sites = tuple(site for mod in target_mods for site in mod.sites)
        target_calls = tuple(call for mod in target_mods for call in mod.calls)
        if not target_sites and not target_calls:
            return {}

        watch_names = {
            hook.name for hook in target_sites if hook.no_op_hook
        } | {
            call.name
            for call in target_calls
            if call.name.startswith("_") and not call.name.startswith("__")
        }
        if not watch_names:
            return {}

        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        definers_by_name: dict[str, set[str]] = defaultdict(set)
        for sym, indexed in classes.items():
            for method_name in indexed.method_names:
                if method_name in watch_names:
                    definers_by_name[method_name].add(sym)

        needed_symbols: set[str] = set()
        for hook in target_sites:
            if (
                hook.no_op_hook
                and definers_by_name.get(hook.name, set()) <= {hook.class_symbol}
                and _readable_family(class_index, hook.class_symbol)
            ):
                needed_symbols.add(hook.class_symbol)
                needed_symbols.update(class_index.ancestor_symbols(hook.class_symbol))
                needed_symbols.update(class_index.descendant_symbols(hook.class_symbol))

        for call in target_calls:
            if not call.name.startswith("_") or call.name.startswith("__"):
                continue
            defs = definers_by_name.get(call.name)
            if not defs or len(defs) != 1:
                continue
            definer = next(iter(defs))
            if not _readable_family(class_index, definer):
                continue
            family = {
                definer,
                *class_index.ancestor_symbols(definer),
                *class_index.descendant_symbols(definer),
            }
            if call.class_symbol in family:
                needed_symbols.update(family)

        if not needed_symbols:
            return {}
        req_mods = set(scope_context.target_module_names) | (
            scope_context.module_names_for_symbols(needed_symbols)
        )
        return {MethodDefinitionProjectionFamily: frozenset(req_mods)}
    module_projection_families = (
        MethodDefinitionProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.ORPHANED_NOOP_HOOK,
        "Call into a no-op hook nothing overrides (FAIL-LOUD)",
        "A method whose whole body is a docstring, `del`, `pass` or an empty `return` is called "
        "through its own class, and no class anywhere in the scan defines it again: the call "
        "always gets the empty answer, so whatever the call site used to compute is silently gone.",
        "call the implementation the hook stands in for, or make the hook abstract so every "
        "member must supply it; delete a hook no member needs",
        "own-class call into a no-op hook with no override anywhere",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_orphans(
        self, orphans: Iterable[OrphanedHookCall]
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(
                f"`{orphan.call.symbol}` calls `{orphan.hook.symbol}`, a no-op that no class in "
                "the scan overrides, so the call always gets the empty answer.",
                (orphan.call.location, orphan.hook.location),
            )
            for orphan in orphans
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        modules = MethodDefinitionProjectionFamily.modules_in(projections_by_family)
        return self._findings_from_orphans(_orphaned_calls(class_index, modules))

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        classes = class_index.classes_by_symbol
        target_symbols = {
            sym
            for sym, indexed in classes.items()
            if includes_path(Path(indexed.file_path))
        }
        if not target_symbols:
            return []
        family_symbols: set[str] = set(target_symbols)
        for sym in target_symbols:
            family_symbols.update(class_index.ancestor_symbols(sym))
            family_symbols.update(class_index.descendant_symbols(sym))
        family_paths = {
            classes[sym].file_path for sym in family_symbols if sym in classes
        }
        family_modules = tuple(
            module for module in modules if module.file_path in family_paths
        )
        CollectedFamilyCacheContext.preload_family_batches(
            family_modules, MethodDefinitionProjectionFamily
        )
        family_method_mods = [
            item
            for module in family_modules
            for item in collect_family_items(module, MethodDefinitionProjectionFamily)
        ]
        local_orphans = [
            orphan
            for orphan in _orphaned_calls(class_index, family_method_mods)
            if includes_path(Path(orphan.call.file_path))
            or includes_path(Path(orphan.hook.file_path))
        ]
        if not local_orphans:
            return []
        candidate_names = frozenset(orphan.hook.name for orphan in local_orphans)
        name_pattern = re.compile(
            "|".join(re.escape(name) for name in sorted(candidate_names))
        )
        external_modules = tuple(
            module
            for module in modules
            if module.file_path not in family_paths
            and "class " in module.source
            and name_pattern.search(module.source) is not None
        )
        if external_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                external_modules, MethodDefinitionProjectionFamily
            )
        externally_defined: set[str] = set()
        for module in external_modules:
            for item in collect_family_items(module, MethodDefinitionProjectionFamily):
                for site in item.sites:
                    if site.name in candidate_names:
                        externally_defined.add(site.name)
        surviving = [
            orphan
            for orphan in local_orphans
            if orphan.hook.name not in externally_defined
        ]
        return self._normalize_findings(self._findings_from_orphans(surviving), config)
