"""Detector and recipe synthesizer for dead and single-owner Protocols (P165).

Shares one `AstFreeCollectedFamily` per-module projection (`RedundantProtocolModuleFamily`):
1. Dead `Protocol` classes with zero references and zero subclasses across the repository
   (and thin contract modules emptied by deleting them).
2. Single-owner acyclic `Protocol` classes whose required methods/attributes are supplied by
   exactly one minimal inheritance root owner in scanned production code and whose owner
   module is acyclically importable from every referencing module.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    AstFreeCollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _CollapseAstProbe,
    _SingleValueAstProbe,
    _base_simple_name,
    _declares_open_extension_attr,
)
from nominal_refactor_advisor.refactors.collapse_protocol import (
    _AllExportFinder,
    _AnyReferenceFinder,
    _ContractBodyInspector,
    _ThinModuleStatementProbe,
    _StructuralSatisfierIndex,
    _TopLevelClassCollector,
    _is_protocol_class,
    _minimal_inheritance_roots,
    _mro_member_sets_for_class,
    _structural_satisfiers,
    evaluate_collapse_protocol_finding,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_protocol import CollapseProtocolOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_PROTOCOL_BASE_NAME = "Protocol"
_PROTECTED_FILENAMES = frozenset({"__init__.py", "__main__.py"})


@dataclass(frozen=True, slots=True)
class ProtocolDeclRecord(FastSlottedState):
    """Per-class facts for a top-level `Protocol` declaration."""

    qualname: str
    simple_name: str
    line: int
    required_methods: frozenset[str]
    required_attrs: frozenset[str]
    is_generic: bool
    has_same_module_ref: bool
    is_thin_contract_module: bool


@dataclass(frozen=True, slots=True)
class RedundantProtocolModuleProjection(FastSlottedState):
    """AST-free per-module projection for P165 redundant-protocol detection."""

    file_path: str
    module_name: str
    is_test: bool
    imported_modules: frozenset[str]
    imported_names_by_module: tuple[tuple[str, frozenset[str]], ...]
    bare_imported_modules: frozenset[str]
    referenced_names: frozenset[str]
    protocols: tuple[ProtocolDeclRecord, ...]


class _ModuleNameAndImportCollector(ast.NodeVisitor):
    """Collect imported modules, imported symbol names per source module, and referenced names."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self.imported_modules: set[str] = set()
        self.bare_imported_modules: set[str] = set()
        self.imported_names: dict[str, set[str]] = {}
        self.referenced_names: set[str] = set()

    def _resolve_relative(self, node: ast.ImportFrom) -> str:
        if node.level == 0:
            return node.module or ""
        parts = self._module_name.split(".")
        prefix = parts[: -node.level] if node.level <= len(parts) else []
        if node.module:
            return ".".join([*prefix, node.module])
        return ".".join(prefix)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imported_modules.add(alias.name)
            self.bare_imported_modules.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base_mod = self._resolve_relative(node)
        if not base_mod:
            return
        self.imported_modules.add(base_mod)
        names_bucket = self.imported_names.setdefault(base_mod, set())
        for alias in node.names:
            names_bucket.add(alias.name)
            self.imported_modules.add(f"{base_mod}.{alias.name}")

    def visit_Name(self, node: ast.Name) -> None:
        self.referenced_names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.referenced_names.add(node.attr)
        self.visit(node.value)


class _SubscriptBaseNameProbe(_SingleValueAstProbe[str]):
    """Extract the base name from a subscripted base expression such as `Protocol[T]`."""

    def __init__(self) -> None:
        self.value = ""

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.value = _base_simple_name(node.value)


def _class_is_direct_protocol(node: ast.ClassDef) -> bool:
    return any(_base_simple_name(base) == _PROTOCOL_BASE_NAME for base in node.bases)


def _class_is_generic_protocol(node: ast.ClassDef) -> bool:
    if node.type_params:
        return True
    return any(
        _SubscriptBaseNameProbe.of(base) in {_PROTOCOL_BASE_NAME, "Generic"}
        for base in node.bases
    )


def _module_only_declares_protocols(tree_mod: ast.Module, file_path: str) -> bool:
    if Path(file_path).name in _PROTECTED_FILENAMES:
        return False
    top_classes = _TopLevelClassCollector.in_module(tree_mod)
    if not top_classes or not all(_class_is_direct_protocol(c) for c in top_classes):
        return False
    class_ids = frozenset(id(c) for c in top_classes)
    for stmt in tree_mod.body:
        if id(stmt) in class_ids:
            continue
        if not _ThinModuleStatementProbe.is_boilerplate(stmt):
            return False
    return True


class RedundantProtocolModuleFamily(
    AstFreeCollectedFamily[RedundantProtocolModuleProjection]
):
    """Per-module AST-free facts for `RedundantProtocolDetector`."""

    item_type = RedundantProtocolModuleProjection

    @classmethod
    def collect(
        cls,
        parsed_module: ParsedModule,
    ) -> list[RedundantProtocolModuleProjection]:
        tree_mod = _CollapseAstProbe().as_module(parsed_module.module)
        if tree_mod is None:
            return []
        collector = _ModuleNameAndImportCollector(parsed_module.module_name)
        collector.visit(tree_mod)

        all_excluded = _AllExportFinder.in_module(tree_mod).excluded_ids()
        thin_module = _module_only_declares_protocols(tree_mod, parsed_module.file_path)

        protocols: list[ProtocolDeclRecord] = []
        for cls_node in _TopLevelClassCollector.in_module(tree_mod):
            if not _class_is_direct_protocol(cls_node):
                continue
            inspector = _ContractBodyInspector.inspect(cls_node)
            ref_finder = _AnyReferenceFinder(cls_node.name, all_excluded | {id(cls_node)})
            ref_finder.visit(tree_mod)
            protocols.append(
                ProtocolDeclRecord(
                    qualname=cls_node.name,
                    simple_name=cls_node.name,
                    line=cls_node.lineno,
                    required_methods=frozenset(inspector.required_methods),
                    required_attrs=frozenset(inspector.required_attrs),
                    is_generic=_class_is_generic_protocol(cls_node),
                    has_same_module_ref=ref_finder.found,
                    is_thin_contract_module=thin_module,
                )
            )

        return [
            RedundantProtocolModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                is_test=is_test_module_path(parsed_module.file_path),
                imported_modules=frozenset(collector.imported_modules),
                imported_names_by_module=tuple(
                    (mod, frozenset(names))
                    for mod, names in sorted(collector.imported_names.items())
                ),
                bare_imported_modules=frozenset(collector.bare_imported_modules),
                referenced_names=frozenset(collector.referenced_names),
                protocols=tuple(protocols),
            )
        ]


def _has_open_extension_lineage(
    cls: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    for sym in (cls.symbol, *class_index.ancestor_symbols(cls.symbol)):
        anc = class_index.classes_by_symbol.get(sym)
        if anc is not None and _declares_open_extension_attr(anc):
            return True
    return False


def _path_outside_scope(paths: tuple[str, ...], in_scope_paths: frozenset[str]) -> bool:
    return bool(in_scope_paths) and not any(path in in_scope_paths for path in paths)


class RedundantProtocolDetector(
    CompactClassIndexMultiProjectionDetector,
    ClassTargetFindingRecipeSynthesizer,
):
    """Flag dead unreferenced Protocols and single-owner acyclic Protocols (P165)."""

    detector_id = "redundant_protocol"
    recipe_reason = (
        "Collapse dead or single-owner Protocol directly onto its real owner."
    )

    collapse_operation_type = CollapseProtocolOperation
    supports_focused_report_scope = True
    module_projection_families = (
        RedundantProtocolModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    finding_spec = finding_spec_template(
        PatternId.REDUNDANT_PROTOCOL,
        "Dead or single-owner Protocol / thin contract class",
        "A Protocol with zero references (dead) or exactly one minimal covering concrete/"
        "parent owner that is acyclically importable adds contract ceremony without polymorphism. "
        "Rewrite annotations directly to the real owner and delete the Protocol (and its emptied "
        "thin contract module) via `CollapseProtocolOperation`.",
        "annotations rewritten to the real owner and ceremony Protocol / thin module deleted",
        "a dead or single-owner acyclic Protocol class",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[RedundantProtocolModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        proto_projs = [
            proj for proj in projections if not proj.is_test and proj.protocols
        ]
        if not proto_projs:
            return []
        candidate_pairs: list[tuple[RedundantProtocolModuleProjection, ProtocolDeclRecord, str]] = []
        if in_scope_paths:
            in_scope_ancestors: set[str] = set()
            in_scope_member_sets: list[tuple[frozenset[str], frozenset[str]]] = []
            for sym, cls_decl in class_index.classes_by_symbol.items():
                if cls_decl.file_path not in in_scope_paths or is_test_module_path(cls_decl.file_path):
                    continue
                in_scope_ancestors.update(class_index.ancestor_symbols(sym))
                if not _is_protocol_class(cls_decl, class_index):
                    all_m, call_m = _mro_member_sets_for_class(class_index, sym)
                    if call_m:
                        in_scope_member_sets.append((all_m, call_m))
            for proj in proto_projs:
                proj_in_scope = proj.file_path in in_scope_paths
                for proto in proj.protocols:
                    proto_sym = class_index.symbol_for(
                        file_path=proj.file_path, qualname=proto.qualname
                    )
                    if proto_sym is None:
                        continue
                    if proj_in_scope or proto_sym in in_scope_ancestors:
                        candidate_pairs.append((proj, proto, proto_sym))
                        continue
                    if proto.is_generic or not proto.required_methods:
                        continue
                    req_all = proto.required_methods | proto.required_attrs
                    if len(req_all) < 2:
                        continue
                    if any(
                        proto.required_methods.issubset(call_m)
                        and req_all.issubset(all_m)
                        for all_m, call_m in in_scope_member_sets
                    ):
                        candidate_pairs.append((proj, proto, proto_sym))
            if not candidate_pairs:
                return []
        else:
            for proj in proto_projs:
                for proto in proj.protocols:
                    proto_sym = class_index.symbol_for(
                        file_path=proj.file_path, qualname=proto.qualname
                    )
                    if proto_sym is not None:
                        candidate_pairs.append((proj, proto, proto_sym))
            if not candidate_pairs:
                return []

        known_modules = frozenset(proj.module_name for proj in projections)
        match_cache: dict[str, str] = {}

        def _match_known_mod(raw: str) -> str:
            cached = match_cache.get(raw)
            if cached is not None:
                return cached
            if raw in known_modules:
                match_cache[raw] = raw
                return raw
            dot = raw.find(".")
            while dot != -1:
                suffix = raw[dot + 1 :]
                if suffix in known_modules:
                    match_cache[raw] = suffix
                    return suffix
                dot = raw.find(".", dot + 1)
            match_cache[raw] = ""
            return ""

        adjacency: dict[str, frozenset[str]] = {
            proj.module_name: frozenset(
                matched for m in proj.imported_modules if (matched := _match_known_mod(m))
            )
            for proj in projections
        }
        reach_cache: dict[str, frozenset[str]] = {}

        def _reaches(start: str, target: str) -> bool:
            if start == target:
                return True
            reachable = reach_cache.get(start)
            if reachable is None:
                visited: set[str] = set()
                stack = list(adjacency.get(start, ()))
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    stack.extend(adjacency.get(cur, ()))
                reachable = frozenset(visited)
                reach_cache[start] = reachable
            return target in reachable
        # Map (source_module, symbol_name) -> referencing module names (prod and all)
        importers_all: dict[tuple[str, str], set[str]] = {}
        importers_prod: dict[tuple[str, str], set[str]] = {}
        bare_importers: dict[str, set[str]] = {}
        for proj in projections:
            for src_mod, names in proj.imported_names_by_module:
                resolved_src = _match_known_mod(src_mod) or src_mod
                for name in names:
                    key = (resolved_src, name)
                    importers_all.setdefault(key, set()).add(proj.module_name)
                    if not proj.is_test:
                        importers_prod.setdefault(key, set()).add(proj.module_name)
            for bare_mod in proj.bare_imported_modules:
                resolved_bare = _match_known_mod(bare_mod) or bare_mod
                bare_importers.setdefault(resolved_bare, set()).add(proj.module_name)

        proj_by_module = {proj.module_name: proj for proj in projections}
        satisfier_index_box: list[_StructuralSatisfierIndex] = []

        def _get_satisfier_index() -> _StructuralSatisfierIndex:
            if not satisfier_index_box:
                satisfier_index_box.append(_StructuralSatisfierIndex(class_index))
            return satisfier_index_box[0]

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []

        for proj, proto, proto_sym in candidate_pairs:
            proto_cls = class_index.classes_by_symbol.get(proto_sym)
            if proto_cls is None or _has_open_extension_lineage(proto_cls, class_index):
                continue

            ref_mods_all: set[str] = set(
                importers_all.get((proj.module_name, proto.simple_name), ())
            )
            for bare_mod_name in bare_importers.get(proj.module_name, ()):
                bare_proj = proj_by_module.get(bare_mod_name)
                if bare_proj is not None and proto.simple_name in bare_proj.referenced_names:
                    ref_mods_all.add(bare_mod_name)
            if proto.has_same_module_ref:
                ref_mods_all.add(proj.module_name)

            explicit_descendants = [
                desc_sym
                for desc_sym in class_index.descendant_symbols(proto_sym)
                if (desc_cls := class_index.classes_by_symbol.get(desc_sym)) is not None
                and not is_test_module_path(desc_cls.file_path)
            ]

            # Mode 1: Dead unreferenced Protocol (0 refs anywhere, 0 subclasses)
            if not ref_mods_all and not explicit_descendants:
                if _path_outside_scope((proj.file_path,), in_scope_paths):
                    continue
                thin_note = (
                    " (deletes emptied thin contract module)"
                    if proto.is_thin_contract_module
                    else ""
                )
                summary = (
                    f"`{proto.qualname}` is an unreferenced dead Protocol with 0 references "
                    f"and 0 subclasses across scanned sources; delete it via "
                    f"`CollapseProtocolOperation`{thin_note}."
                )
                matches.append(
                    (summary, (SourceLocation(proj.file_path, proto.line, proto.qualname),))
                )
                continue

            # Mode 2: Single-owner acyclic Protocol
            if proto.is_generic:
                continue

            owner_sym = self._unique_owner_symbol(
                class_index,
                proto_sym,
                proto,
                explicit_descendants,
                _get_satisfier_index,
            )
            if owner_sym is None:
                continue
            owner_cls = class_index.classes_by_symbol[owner_sym]
            if _path_outside_scope((proj.file_path, owner_cls.file_path), in_scope_paths):
                continue

            # Acyclicity: owner's module must not transitively import any referencing module
            owner_mod = owner_cls.module_name
            prod_ref_mods = set(
                importers_prod.get((proj.module_name, proto.simple_name), ())
            )
            if proto.has_same_module_ref:
                prod_ref_mods.add(proj.module_name)
            if any(
                ref_mod != owner_mod and _reaches(owner_mod, ref_mod)
                for ref_mod in prod_ref_mods
            ):
                continue

            thin_note = (
                " and deletes the emptied thin contract module"
                if proto.is_thin_contract_module and not proto.has_same_module_ref
                else ""
            )
            summary = (
                f"`{proto.qualname}` is a single-owner Protocol whose sole covering owner is "
                f"`{owner_cls.qualname}` (`{owner_cls.module_name}`); rewrite annotations "
                f"directly to `{owner_cls.simple_name}` and delete `{proto.qualname}` via "
                f"`CollapseProtocolOperation`{thin_note}."
            )
            evidence = (
                SourceLocation(proj.file_path, proto.line, proto.qualname),
                SourceLocation(owner_cls.file_path, owner_cls.line, owner_cls.qualname),
            )
            matches.append((summary, evidence))

        return matches

    @staticmethod
    def _unique_owner_symbol(
        class_index: CompactClassFamilyIndex,
        proto_sym: str,
        proto: ProtocolDeclRecord,
        explicit_descendants: Sequence[str],
        get_satisfier_index: Callable[[], _StructuralSatisfierIndex],
    ) -> str | None:
        if explicit_descendants:
            roots = _minimal_inheritance_roots(class_index, explicit_descendants)
            if len(roots) != 1:
                return None
            owner_sym = roots[0]
            owner_lineage = frozenset((owner_sym, *class_index.descendant_symbols(owner_sym)))
            req_all = proto.required_methods | proto.required_attrs
            if len(req_all) >= 2 and proto.required_methods:
                other_sats = [
                    s
                    for s in _structural_satisfiers(
                        class_index,
                        proto_sym,
                        proto.required_methods,
                        proto.required_attrs,
                        satisfier_index=get_satisfier_index(),
                    )
                    if s not in owner_lineage
                ]
                if other_sats:
                    return None
            return owner_sym

        req_all = proto.required_methods | proto.required_attrs
        if len(req_all) < 2 or not proto.required_methods:
            return None
        satisfiers = _structural_satisfiers(
            class_index,
            proto_sym,
            proto.required_methods,
            proto.required_attrs,
            satisfier_index=get_satisfier_index(),
        )
        roots = _minimal_inheritance_roots(class_index, satisfiers)
        if len(roots) != 1:
            return None
        return roots[0]

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[RedundantProtocolModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(
                class_index, projections, in_scope_paths
            )
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = RedundantProtocolModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path
            for module in modules.modules
            if includes_path(Path(module.file_path))
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            RedundantProtocolModuleFamily,
        )
        projections = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(module, RedundantProtocolModuleFamily)
        )
        return self._build_all(class_index, projections, in_scope_paths)


class RedundantProtocolFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
):
    """Standalone proof-bearing synthesizer for P165 dead/single-owner Protocols."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[RedundantProtocolDetector], ...]:
        return (RedundantProtocolDetector,)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "collapsing a redundant protocol requires source context",
                (NeededInput.PROOF,),
            )
        return evaluate_collapse_protocol_finding(self, finding, context)
