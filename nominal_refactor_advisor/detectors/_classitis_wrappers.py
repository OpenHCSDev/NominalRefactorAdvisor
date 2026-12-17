"""Detect stateless namespace-bag classes (P171) and single-caller wrapper classes (P172).

Both detectors share one cached single-pass AST projection (`ClassitisWrapperModuleFamily`)
and delegate final structural verification directly to the existing codemod authorities
(`inspect_namespace_class_node` / `namespace_class_refs_are_safe` in
`refactors/collapse_namespace_class.py`, and `screen_single_caller_wrapper_candidate` in
`refactors/collapse_wrapper.py`) so every emitted finding maps 1:1 to a proved codemod.
"""

from __future__ import annotations

import ast
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import (
    AstNodeVisitor,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    CompactModuleIdentity,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.compound_classitis import (
    WrapperTowerCandidate,
    find_wrapper_tower_candidates,
)
from nominal_refactor_advisor.detectors._class_overlap import (
    FocusedClassOverlapDetectorBase,
)
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryContext,
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_mixin import _base_simple_name, _is_dataclass_decorator
from nominal_refactor_advisor.refactors.collapse_namespace_class import (
    collect_module_namespace_class_bindings,
    inspect_namespace_class_node,
    namespace_class_refs_are_safe,
    top_level_class_defs_by_line,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    CollapseWrapperTowerOperation,
    WrapperCollapseMode,
    screen_single_caller_wrapper_candidate,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_namespace_class import CollapseNamespaceClassOperation
from nominal_refactor_advisor.refactors.collapse_wrapper import CollapseSingleCallerWrapperOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


_TRIVIAL_WRAPPER_BASES: frozenset[str] = frozenset({"object", "Generic"})
_LIFECYCLE_ONLY_METHODS: frozenset[str] = frozenset(
    {"__init__", "__post_init__", "__repr__", "__eq__", "__hash__"}
)
_OPEN_EXTENSION_NAME_MARKERS: tuple[str, ...] = ("Extension", "Plugin", "Hook")
_EXCLUDED_BASE_NAMES: frozenset[str] = frozenset(
    {
        DeclaredFamily.__name__,
        "Protocol",
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "Exception",
        "BaseException",
        "NamedTuple",
        "TypedDict",
    }
)


@dataclass(frozen=True)
class SingleCallerWrapperCandidate:
    """One top-level zero-base concrete class with >= 1 non-lifecycle method."""

    class_name: str
    line: int
    method_count: int


@dataclass(frozen=True)
class NamespaceClassCandidate(SingleCallerWrapperCandidate):
    """One top-level stateless namespace-bag class candidate in a module."""

    constant_count: int
    own_member_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UppercaseCallSite:
    """One call expression targeting an uppercase class-like name."""

    called_name: str
    line: int
    enclosing_scope: str


@dataclass(frozen=True)
class ClassitisWrapperModuleProjection(CompactModuleIdentity):
    """Compact cached per-module facts for P171 (`stateless_namespace_class`) and P172 (`single_caller_wrapper`)."""

    is_test_module: bool
    namespace_candidates: tuple[NamespaceClassCandidate, ...]
    wrapper_candidates: tuple[SingleCallerWrapperCandidate, ...]
    imported_symbols: tuple[tuple[str, str], ...]
    imported_modules: tuple[str, ...]
    uppercase_calls: tuple[UppercaseCallSite, ...]
    non_import_upper_refs: tuple[tuple[str, str], ...]
    accessed_attrs: frozenset[str]


class _MethodDefProbe(ShallowAstNodeProbe):
    """Return method name when a class body statement is a sync or async def."""

    def __init__(self) -> None:
        self.method_name = ""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.method_name = node.name

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.method_name = node.name


class _AnnotationNameCollector(ast.NodeVisitor):
    """Collect uppercase identifier leaves inside type annotations."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if _looks_like_class_name(node.id):
            self.names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _looks_like_class_name(node.attr):
            self.names.add(node.attr)
        self.visit(node.value)


def _looks_like_class_name(name: str) -> bool:
    stripped = name.lstrip("_")
    return bool(stripped) and stripped[0].isupper()


def _resolve_relative_import_module(
    current_module: str,
    file_path: str,
    module: str | None,
    level: int,
) -> str:
    if level <= 0:
        return module or ""
    parts = current_module.split(".") if current_module else []
    is_pkg_init = Path(file_path).name == "__init__.py"
    pkg_parts = parts if is_pkg_init else parts[:-1]
    drop = level - 1
    if drop > len(pkg_parts):
        return module or ""
    base = pkg_parts[: len(pkg_parts) - drop] if drop else pkg_parts
    if module:
        return ".".join((*base, module))
    return ".".join(base)


def _count_non_lifecycle_methods(cls_node: ast.ClassDef) -> int:
    count = 0
    for stmt in cls_node.body:
        probe = _MethodDefProbe()
        probe.visit(stmt)
        if probe.method_name and probe.method_name not in _LIFECYCLE_ONLY_METHODS:
            count += 1
    return count


def _called_uppercase_name(call_node: ast.Call) -> str:
    name = ExpressionReference.decoded(call_node.func).terminal_name or ""
    return name if _looks_like_class_name(name) else ""


class _ModuleFactsVisitor(AstNodeVisitor):
    """Single-pass AST visitor gathering imports, uppercase calls, refs, and attribute reads."""

    def __init__(self, module_name: str, file_path: str) -> None:
        self.module_name = module_name
        self.file_path = file_path
        self.imported_symbols: set[tuple[str, str]] = set()
        self.imported_modules: set[str] = set()
        self.uppercase_calls: list[UppercaseCallSite] = []
        self.non_import_upper_refs: set[tuple[str, str]] = set()
        self.accessed_attrs: set[str] = set()
        self._scope_stack: list[str] = []

    def _enclosing_scope(self) -> str:
        if not self._scope_stack:
            return self.module_name
        return f"{self.module_name}.{'.'.join(self._scope_stack)}"

    def _record_annotation(self, expr: ast.expr | None) -> None:
        if not expr:
            return
        collector = _AnnotationNameCollector()
        collector.visit(expr)
        scope = self._enclosing_scope()
        for name in collector.names:
            self.non_import_upper_refs.add((name, scope))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imported_modules.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved = _resolve_relative_import_module(
            self.module_name,
            self.file_path,
            node.module,
            node.level,
        )
        if resolved:
            self.imported_modules.add(resolved)
        for alias in node.names:
            if alias.name == "*":
                continue
            self.imported_symbols.add((alias.name, resolved))
            if resolved:
                self.imported_modules.add(f"{resolved}.{alias.name}")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        self._scope_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            self._record_annotation(arg.annotation)
        if node.args.vararg:
            self._record_annotation(node.args.vararg.annotation)
        if node.args.kwarg:
            self._record_annotation(node.args.kwarg.annotation)
        self._record_annotation(node.returns)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        self._scope_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_annotation(node.annotation)
        self.visit(node.target)
        if node.value:
            self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        called = _called_uppercase_name(node)
        if called:
            self.uppercase_calls.append(
                UppercaseCallSite(
                    called_name=called,
                    line=node.lineno,
                    enclosing_scope=self._enclosing_scope(),
                )
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if _looks_like_class_name(node.id):
            self.non_import_upper_refs.add((node.id, self._enclosing_scope()))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.accessed_attrs.add(node.attr)
        if _looks_like_class_name(node.attr):
            self.non_import_upper_refs.add((node.attr, self._enclosing_scope()))
        self.visit(node.value)


def _is_zero_base_wrapper_shape(cls_node: ast.ClassDef) -> bool:
    if cls_node.keywords:
        return False
    if any(_base_simple_name(base) not in _TRIVIAL_WRAPPER_BASES for base in cls_node.bases):
        return False
    return all(_is_dataclass_decorator(dec) for dec in cls_node.decorator_list)


def _scope_inside_class(scope: str, class_fqn: str) -> bool:
    return scope == class_fqn or scope.startswith(f"{class_fqn}.")


class ClassitisWrapperModuleFamily(CollectedFamily[ClassitisWrapperModuleProjection]):
    """Single cached AST projection shared by P171 (`stateless_namespace_class`) and P172 (`single_caller_wrapper`)."""

    item_type = ClassitisWrapperModuleProjection

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ClassitisWrapperModuleProjection]:
        file_path = parsed_module.file_path
        module_name = parsed_module.module_name
        is_test = is_test_module_path(file_path)

        exported_names: frozenset[str] = (
            frozenset()
            if is_test
            else frozenset(_AllExportFinder.in_module(parsed_module.module).all_names)
        )

        ns_candidates: list[NamespaceClassCandidate] = []
        wrapper_candidates: list[SingleCallerWrapperCandidate] = []
        if not is_test:
            for cls_node in top_level_class_defs_by_line(parsed_module.module).values():
                if cls_node.name in exported_names:
                    continue
                if _is_zero_base_wrapper_shape(cls_node):
                    method_count = _count_non_lifecycle_methods(cls_node)
                    if method_count >= 1:
                        wrapper_candidates.append(
                            SingleCallerWrapperCandidate(
                                class_name=cls_node.name,
                                line=cls_node.lineno,
                                method_count=method_count,
                            )
                        )
                inspection = inspect_namespace_class_node(cls_node)
                if not inspection.ok:
                    continue
                own_names = tuple(m.name for m in inspection.members)
                if not namespace_class_refs_are_safe(
                    parsed_module.module,
                    parsed_module.source,
                    class_name=cls_node.name,
                    local_names=frozenset({cls_node.name}),
                    module_aliases=frozenset(),
                    own_member_names=frozenset(own_names),
                    excluded_node_ids=frozenset({id(cls_node)}),
                ):
                    continue
                ns_candidates.append(
                    NamespaceClassCandidate(
                        class_name=cls_node.name,
                        line=cls_node.lineno,
                        method_count=inspection.method_count,
                        constant_count=inspection.constant_count,
                        own_member_names=own_names,
                    )
                )

        visitor = _ModuleFactsVisitor(module_name, file_path)
        visitor.visit(parsed_module.module)
        return [
            ClassitisWrapperModuleProjection(
                file_path=file_path,
                module_name=module_name,
                is_test_module=is_test,
                namespace_candidates=tuple(ns_candidates),
                wrapper_candidates=tuple(wrapper_candidates),
                imported_symbols=tuple(sorted(visitor.imported_symbols)),
                imported_modules=tuple(sorted(visitor.imported_modules)),
                uppercase_calls=tuple(visitor.uppercase_calls),
                non_import_upper_refs=tuple(sorted(visitor.non_import_upper_refs)),
                accessed_attrs=frozenset(visitor.accessed_attrs),
            )
        ]


def _load_parsed_file(
    file_path: str,
    cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None],
) -> tuple[str, ast.Module, dict[int, ast.ClassDef]] | None:
    if file_path in cache:
        return cache[file_path]
    try:
        src_text = Path(file_path).read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=file_path)
    except (OSError, SyntaxError, UnicodeDecodeError):
        cache[file_path] = None
        return None
    by_line = top_level_class_defs_by_line(tree)
    loaded = (src_text, tree, by_line)
    cache[file_path] = loaded
    return loaded


def _has_excluded_base_or_ancestry(
    cls_symbol: str,
    class_index: CompactClassFamilyIndex,
) -> bool:
    indexed = class_index.class_for(cls_symbol)
    if indexed is not None:
        if _class_is_excluded(indexed):
            return True
    for anc_sym in class_index.ancestor_symbols(cls_symbol):
        if anc_sym.rsplit(".", 1)[-1] in _EXCLUDED_BASE_NAMES:
            return True
        anc = class_index.class_for(anc_sym)
        if anc is not None and _class_is_excluded(anc):
            return True
    return False


def _class_is_excluded(indexed: CompactIndexedClass) -> bool:
    if indexed.simple_name in _EXCLUDED_BASE_NAMES:
        return True
    if any(base.rsplit(".", 1)[-1] in _EXCLUDED_BASE_NAMES for base in indexed.declared_base_names):
        return True
    return any(
        ref.source_parts and ref.source_parts[-1] in _EXCLUDED_BASE_NAMES
        for ref in indexed.base_references
    )


def _outside_scope(paths: Sequence[str], in_scope_paths: frozenset[str]) -> bool:
    return bool(in_scope_paths) and not any(path in in_scope_paths for path in paths)


class _ClassitisWrapperDetector(CompactClassIndexMultiProjectionDetector):
    """Shared compact-index multi-projection substrate for P171 and P172."""

    module_projection_families = (
        ClassitisWrapperModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[ClassitisWrapperModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[ClassitisWrapperModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(class_index, projections, in_scope_paths)
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = ClassitisWrapperModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules.modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            ClassitisWrapperModuleFamily,
        )
        projections = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(module, ClassitisWrapperModuleFamily)
        )
        return self._build_all(class_index, projections, in_scope_paths)


class StatelessNamespaceClassDetector(
    _ClassitisWrapperDetector,
    ClassTargetFindingRecipeSynthesizer,
):
    """P171: Stateless namespace-bag class collapsible into module-level functions and constants."""

    detector_id = "stateless_namespace_class"
    recipe_reason = (
        "Un-nest stateless namespace-bag class into module-level functions and constants."
    )

    collapse_operation_type = CollapseNamespaceClassOperation

    finding_spec = finding_spec_template(
        PatternId.STATELESS_NAMESPACE_CLASS,
        "Stateless namespace-bag class restates module scope without inheritance",
        "A top-level class with zero bases, zero subclasses, and zero instance state that only "
        "groups `@staticmethod`/`@classmethod` methods and constants supplies no inheritance edge. "
        "Un-nest it into module-level functions and constants with "
        "`nra codemod collapse-namespace-class` (Paper1 Thm 4.6).",
        "module-level functions and constants (`nra codemod collapse-namespace-class`)",
        "a top-level zero-base stateless namespace-bag class with zero subclasses",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[ClassitisWrapperModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        proj_by_mod = {proj.module_name: proj for proj in projections}
        importers_by_symbol: dict[tuple[str, str], set[str]] = defaultdict(set)
        importers_by_module: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            for sym_name, src_mod in proj.imported_symbols:
                if src_mod:
                    importers_by_symbol[(src_mod, sym_name)].add(proj.module_name)
            for imp_mod in proj.imported_modules:
                importers_by_module[imp_mod].add(proj.module_name)

        parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None] = {}
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []

        for proj in sorted(projections, key=lambda p: (p.file_path, p.module_name)):
            if proj.is_test_module or not proj.namespace_candidates:
                continue
            for cand in proj.namespace_candidates:
                cls_sym = f"{proj.module_name}.{cand.class_name}"
                if class_index.descendant_symbols(cls_sym):
                    continue
                if _has_excluded_base_or_ancestry(cls_sym, class_index):
                    continue
                candidate_importers = (
                    set(importers_by_symbol.get((proj.module_name, cand.class_name), ()))
                    | set(importers_by_module.get(proj.module_name, ()))
                )
                candidate_importers.discard(proj.module_name)
                involved_paths = [proj.file_path]
                for imp_mod_name in candidate_importers:
                    imp_proj = proj_by_mod.get(imp_mod_name)
                    if imp_proj is not None:
                        involved_paths.append(imp_proj.file_path)
                if _outside_scope(involved_paths, in_scope_paths):
                    continue
                if not _namespace_importers_are_safe(
                    source_module=proj.module_name,
                    cand=cand,
                    candidate_importers=candidate_importers,
                    proj_by_mod=proj_by_mod,
                    importers_by_symbol=importers_by_symbol,
                    parsed_cache=parsed_cache,
                ):
                    continue
                const_note = (
                    f" and {cand.constant_count} constant(s)" if cand.constant_count else ""
                )
                summary = (
                    f"`{cand.class_name}` is a stateless namespace-bag class "
                    f"({cand.method_count} method(s){const_note}, zero bases, zero subclasses): "
                    "un-nest it into module-level functions and constants via "
                    f"`nra codemod collapse-namespace-class {proj.file_path} {cand.class_name}`."
                )
                evidence = (SourceLocation(proj.file_path, cand.line, cand.class_name),)
                matches.append((summary, evidence))
        return matches


def _namespace_importers_are_safe(
    *,
    source_module: str,
    cand: NamespaceClassCandidate,
    candidate_importers: set[str],
    proj_by_mod: dict[str, ClassitisWrapperModuleProjection],
    importers_by_symbol: dict[tuple[str, str], set[str]],
    parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None],
) -> bool:
    own_names = frozenset(cand.own_member_names)
    reexported_by: set[str] = set()
    for imp_mod_name in sorted(candidate_importers):
        imp_proj = proj_by_mod.get(imp_mod_name)
        if imp_proj is None:
            continue
        loaded = _load_parsed_file(imp_proj.file_path, parsed_cache)
        if loaded is None:
            return False
        imp_src, imp_tree, _imp_classes = loaded
        if cand.class_name not in imp_src:
            continue
        bindings = collect_module_namespace_class_bindings(
            imp_tree,
            module_name=imp_proj.module_name,
            file_path=imp_proj.file_path,
            source_module=source_module,
            class_name=cand.class_name,
        )
        if bindings.refusal:
            return False
        if bindings.local_names:
            reexported_by.add(imp_proj.module_name)
        if bindings.local_names or bindings.module_aliases:
            if not namespace_class_refs_are_safe(
                imp_tree,
                imp_src,
                class_name=cand.class_name,
                local_names=bindings.local_names,
                module_aliases=bindings.module_aliases,
                own_member_names=own_names,
            ):
                return False
    return not any(
        importers_by_symbol.get((reexp_mod, cand.class_name))
        for reexp_mod in reexported_by
    )


class SingleCallerWrapperDetector(
    _ClassitisWrapperDetector,
    ClassTargetFindingRecipeSynthesizer,
):
    """P172: Single-caller zero-base wrapper class collapsible onto its owner or module functions."""

    detector_id = "single_caller_wrapper"
    recipe_reason = (
        "Fold single-caller wrapper class onto its sole owner or module-level functions."
    )

    collapse_operation_type = CollapseSingleCallerWrapperOperation

    finding_spec = finding_spec_template(
        PatternId.SINGLE_CALLER_WRAPPER,
        "Single-caller wrapper class adds indirection without shared inheritance",
        "A zero-base, zero-subclass wrapper class instantiated from only one caller scope "
        "(either an owner-bound delegate attribute or an ephemeral single-caller helper) "
        "adds class boilerplate without shared inheritance. Fold it onto its sole owner or "
        "module functions with `nra codemod collapse-single-caller-wrapper` (Paper1 Thm 4.6).",
        "methods folded onto the sole owner or module-level functions (`nra codemod collapse-single-caller-wrapper`)",
        "a zero-base, zero-subclass class instantiated from a single caller scope",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[ClassitisWrapperModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        proj_by_mod = {proj.module_name: proj for proj in projections}
        importers_by_symbol: dict[tuple[str, str], set[str]] = defaultdict(set)
        calls_by_name: dict[str, list[tuple[str, UppercaseCallSite]]] = defaultdict(list)
        refs_by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)

        for proj in projections:
            for sym_name, src_mod in proj.imported_symbols:
                if src_mod:
                    importers_by_symbol[(src_mod, sym_name)].add(proj.module_name)
            for call in proj.uppercase_calls:
                calls_by_name[call.called_name].append((proj.module_name, call))
            for ref_name, scope in proj.non_import_upper_refs:
                refs_by_name[ref_name].append((proj.module_name, scope))

        parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None] = {}
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []

        for proj in sorted(projections, key=lambda p: (p.file_path, p.module_name)):
            if proj.is_test_module or not proj.wrapper_candidates:
                continue
            for cand in proj.wrapper_candidates:
                cls_sym = f"{proj.module_name}.{cand.class_name}"
                if not _is_wrapper_index_eligible(cls_sym, cand.class_name, class_index):
                    continue
                importers = importers_by_symbol.get((proj.module_name, cand.class_name), set())
                allowed_mods = importers | {proj.module_name}
                ctors = [
                    (mod_name, call)
                    for mod_name, call in calls_by_name.get(cand.class_name, ())
                    if mod_name in allowed_mods
                    and not _scope_inside_class(call.enclosing_scope, cls_sym)
                ]
                if not ctors:
                    continue
                caller_scopes = {(mod_name, call.enclosing_scope) for mod_name, call in ctors}
                if len(caller_scopes) != 1:
                    continue
                caller_mod, caller_scope = next(iter(caller_scopes))
                caller_proj = proj_by_mod.get(caller_mod)
                if caller_proj is None or caller_proj.is_test_module:
                    continue
                if any(imp_mod != caller_mod for imp_mod in importers):
                    continue
                if _has_external_wrapper_refs(
                    cand.class_name,
                    cls_sym=cls_sym,
                    caller_mod=caller_mod,
                    allowed_mods=allowed_mods,
                    refs_by_name=refs_by_name,
                ):
                    continue
                if _outside_scope((proj.file_path, caller_proj.file_path), in_scope_paths):
                    continue
                call_lines = tuple(sorted({call.line for _m, call in ctors}))
                mode = _screen_wrapper_pair(
                    wrapper_path=proj.file_path,
                    wrapper_line=cand.line,
                    wrapper_name=cand.class_name,
                    caller_path=caller_proj.file_path,
                    call_lines=call_lines,
                    parsed_cache=parsed_cache,
                )
                if mode is None:
                    continue
                needle = mode.external_attr_needle()
                if needle and any(
                    other.file_path not in {proj.file_path, caller_proj.file_path}
                    and needle in other.accessed_attrs
                    for other in projections
                ):
                    continue
                summary = (
                    f"`{cand.class_name}` is a single-caller wrapper "
                    f"({mode.summary_label(caller_scope)}; {cand.method_count} method(s)): "
                    "fold it onto its sole owner or module functions via "
                    f"`nra codemod collapse-single-caller-wrapper {proj.file_path} {cand.class_name}`."
                )
                evidence = (
                    SourceLocation(proj.file_path, cand.line, cand.class_name),
                    SourceLocation(caller_proj.file_path, call_lines[0], caller_scope),
                )
                matches.append((summary, evidence))
        return matches


def _is_wrapper_index_eligible(
    cls_sym: str,
    class_name: str,
    class_index: CompactClassFamilyIndex,
) -> bool:
    if any(marker in class_name for marker in _OPEN_EXTENSION_NAME_MARKERS):
        return False
    indexed = class_index.class_for(cls_sym)
    if indexed is not None and indexed.is_abstract:
        return False
    if class_index.descendant_symbols(cls_sym):
        return False
    return not _has_excluded_base_or_ancestry(cls_sym, class_index)


def _has_external_wrapper_refs(
    class_name: str,
    *,
    cls_sym: str,
    caller_mod: str,
    allowed_mods: set[str],
    refs_by_name: dict[str, list[tuple[str, str]]],
) -> bool:
    for ref_mod, ref_scope in refs_by_name.get(class_name, ()):
        if ref_mod not in allowed_mods:
            continue
        if _scope_inside_class(ref_scope, cls_sym):
            continue
        if ref_mod != caller_mod:
            return True
    return False


def _screen_wrapper_pair(
    *,
    wrapper_path: str,
    wrapper_line: int,
    wrapper_name: str,
    caller_path: str,
    call_lines: tuple[int, ...],
    parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None],
) -> WrapperCollapseMode | None:
    wrapper_loaded = _load_parsed_file(wrapper_path, parsed_cache)
    caller_loaded = _load_parsed_file(caller_path, parsed_cache)
    if wrapper_loaded is None or caller_loaded is None:
        return None
    _w_src, wrapper_tree, wrapper_classes = wrapper_loaded
    _c_src, caller_tree, _caller_classes = caller_loaded
    wrapper_node = wrapper_classes.get(wrapper_line)
    if wrapper_node is None:
        return None
    return screen_single_caller_wrapper_candidate(
        wrapper_node=wrapper_node,
        wrapper_module_tree=wrapper_tree,
        caller_tree=caller_tree,
        caller_lines_of_calls=call_lines,
        wrapper_simple=wrapper_name,
    )




def _tower_finding_summary(cand: WrapperTowerCandidate) -> str:
    flat_sig = ", ".join(
        rec.simple_name for rec in (cand.base, *cand.matched_providers)
    )
    inter_names = ", ".join(inter.simple_name for inter in cand.intermediate_wrappers)
    return (
        f"Wrapper tower `{cand.base.simple_name} -> {inter_names} -> "
        f"{cand.leaf.simple_name}` (score={cand.combined_score:.2f}, "
        f"est -{cand.estimated_loc_saved} LOC) collapses to flat MI "
        f"`class {cand.leaf.simple_name}({flat_sig})`."
    )


def _tower_finding_evidence(cand: WrapperTowerCandidate) -> tuple[SourceLocation, ...]:
    return (
        SourceLocation(file_path=cand.leaf.file_path, line=cand.leaf.line, symbol=cand.leaf.qualname),
        *(
            SourceLocation(file_path=inter.file_path, line=inter.line, symbol=inter.qualname)
            for inter in cand.intermediate_wrappers
        ),
        *(
            SourceLocation(file_path=prov.file_path, line=prov.line, symbol=prov.qualname)
            for prov in cand.matched_providers
        ),
    )


class CompoundWrapperTowerDetector(
    FocusedClassOverlapDetectorBase[WrapperTowerCandidate],
    ClassTargetFindingRecipeSynthesizer,
):
    """P174: Stacked compound-named single-inheritance forwarding wrapper tower (Paper 1 Fig. 10)."""

    detector_id = "compound_wrapper_tower"
    recipe_reason = (
        "Collapse compound-named single-inheritance wrapper tower into one flat multiple-inheritance "
        "class and delete intermediate wrappers (Paper 1 Fig. 10, Thm 4.6)."
    )
    collapse_operation_type = CollapseWrapperTowerOperation

    finding_spec = finding_spec_template(
        PatternId.COMPOUND_WRAPPER_TOWER,
        "Compound-named single-inheritance wrapper tower can collapse to flat multiple inheritance",
        "A linear single-inheritance chain of compound-named forwarding wrappers whose added "
        "constituents match existing orthogonal providers inflates class count without lowering "
        "the outside-pair floor. Collapse the tower into one flat multiple-inheritance class with "
        "`nra codemod collapse-wrapper-tower` (Paper1 Fig. 10, Thm 4.6, Prop 4.2).",
        "wrapper tower collapsed into flat multiple inheritance (`nra codemod collapse-wrapper-tower`)",
        "two or more monotonically compound-named single-inheritance forwarding wrappers over orthogonal providers",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=_tower_finding_summary,
        evidence=_tower_finding_evidence,
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[WrapperTowerCandidate, ...]:
        del config
        verdicts = self._verdicts_for_compact_context(context)
        candidates = find_wrapper_tower_candidates(
            verdicts.class_index,
            class_uses=verdicts.uses,
            declared_c3=verdicts,
        )
        target_symbols = context.focused_class_symbols
        if target_symbols is None:
            return candidates
        return tuple(
            cand
            for cand in candidates
            if cand.leaf.symbol in target_symbols
            or any(layer.symbol in target_symbols for layer in cand.layers)
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_symbols = self._focused_target_symbols(modules, includes_path)
        if not target_symbols:
            return []
        projections = tuple(
            CompactModuleClassProjectionFamily._required_module_projection(mod)
            if mod.has_family_batch(CompactModuleClassProjectionFamily)
            else CompactModuleClassProjectionFamily.collect(mod)[0]
            for mod in modules
        )
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        verdicts = ClassOverlapVerdicts(projections, class_index)
        candidates = find_wrapper_tower_candidates(
            class_index,
            class_uses=verdicts.uses,
            declared_c3=verdicts,
        )
        return [
            self._finding_for_candidate(cand)
            for cand in candidates
            if cand.leaf.symbol in target_symbols
            or any(layer.symbol in target_symbols for layer in cand.layers)
        ]

__all__ = (
    "CompoundWrapperTowerDetector",
    "ClassitisWrapperModuleFamily",
    "ClassitisWrapperModuleProjection",
    "NamespaceClassCandidate",
    "SingleCallerWrapperCandidate",
    "SingleCallerWrapperDetector",
    "StatelessNamespaceClassDetector",
    "UppercaseCallSite",
)
