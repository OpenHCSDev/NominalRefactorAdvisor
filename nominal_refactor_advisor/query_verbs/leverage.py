from __future__ import annotations

import shlex

import argparse
import ast
import builtins
from abc import abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import json
from pathlib import Path
import re
import sys
import time

from nominal_refactor_advisor.query import QueryProgress
from typing import TypeVar, ClassVar

from nominal_refactor_advisor.analysis_scope import AnalysisContextRootResolver
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
)
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    build_compact_class_family_index,
    repository_settled_projections,
)
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.compound_classitis import (
    find_wrapper_tower_candidates,
    split_camel_tokens,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.registration_facets import PackageWalkRoot
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _REGISTERING_FAMILY_BASE_NAMES,
)
from nominal_refactor_advisor.refactors.collapse_namespace_class import (
    collect_module_namespace_class_bindings,
    inspect_namespace_class_node,
    namespace_class_refs_are_safe,
    top_level_class_defs_by_line,
)
from nominal_refactor_advisor.refactors.collapse_protocol import (
    _ContractBodyInspector,
    _has_dataclass_decorator,
)
from nominal_refactor_advisor.refactors.collapse_shadow_enum import (
    _ClassDefCollector,
    _module_all_exported_names,
    extract_enum_key_bindings_from_class_node,
)
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    _ExternalAttrScanner,
    screen_single_caller_wrapper_candidate,
)
from nominal_refactor_advisor.refactors.enum_switch_push import (
    _EnumMembersCollector,
    discover_pushable_enum_switches_in_module,
)
from nominal_refactor_advisor.refactors.hollow_enum_collapse import (
    is_stateless_hollow_enum_candidate_ast,
)
from nominal_refactor_advisor.refactors.classitis_codemods import (
    partition_stateful_thin_leaf_candidates_ast,
    select_schema_superset_dto_pairs,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _BOILERPLATE_DUNDER_MEMBERS,
    _node_accesses_subclasses_dunder,
    is_hollow_subclass_ast_compatible,
    normalize_type_annotation_text,
)
from nominal_refactor_advisor.refactors.module_collapse import (
    CLASS_MODULE_IDENTITY_HOOKS,
    MODULE_IDENTITY_BOUND_BASES,
    _TopLevelStatementClassifier,
    _is_type_checking_guard,
    class_def_module_identity_hook,
    declarations_module_global_dependency,
    is_file_path_reached,
    is_package_entry_path,
)
from nominal_refactor_advisor.restated_fact_observations import (
    ModuleReferenceFamily,
    ProjectEntryPoints,
    TestCollection,
)
from nominal_refactor_advisor.foreign_family import NameExpression
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import FirstRows, ResultLimit
from nominal_refactor_advisor.query_verbs.family_shared_work import (
    SingledispatchMatrixRow,
    find_singledispatch_matrices,
)
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    QueryModuleRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryPayload
from nominal_refactor_advisor.query_verbs.analysis import (
    ParallelPathsQueryVerb,
    _ParallelMethodCluster,
    _MotifClusterRow,
    _AnyModuleEdgeScope,
    _find_parallel_method_contracts,
    _find_parallel_motif_clusters,
)
from nominal_refactor_advisor.query_verbs.audit import (
    AdoptionCells,
    AdoptionMatrixQueryVerb,
    ZeroCallerCapabilityMethod,
)
from nominal_refactor_advisor.query_verbs.base import (
    PlanEmittingQueryMixin,
    SubtreeScoped,
    _RootOnlyQueryVerb,
)
from nominal_refactor_advisor.query_verbs.mro import MroQueryVerb
from nominal_refactor_advisor.query_verbs.shared_members import (
    MemberKind,
    MethodKind,
    SharedDeclarations,
)
from nominal_refactor_advisor.query_verbs.slice import (
    ModuleDeclarationGraph,
    SliceQueryVerb,
)
from nominal_refactor_advisor.query_verbs.state_shapes import (
    ConverterChainRow,
    DtoOverlapCluster,
    converter_chain_step,
    dto_overlap_hoist_steps,
    find_converter_chains,
    find_dto_overlap_clusters,
    index_has_project_dataclass,
)


_OPEN_COLLAPSE_EXCLUSION_MARKERS: tuple[str, ...] = (
    "Protocol",
    "Interface",
    "Plugin",
    "Hook",
    "Extension",
    "Contract",
    "API",
)
_WRAPPER_COLLAPSE_MARKERS: tuple[str, ...] = (
    "Mixin",
    "Wrapper",
    "Helper",
    "Bridge",
    "Adapter",
    "Shim",
    "Facade",
)
_BUILTIN_EXCEPTION_NAMES: frozenset[str] = frozenset(
    name
    for name, obj in vars(builtins).items()
    if isinstance(obj, type) and issubclass(obj, BaseException)
)
_NON_COLLAPSIBLE_BASE_NAMES: frozenset[str] = (
    frozenset(
        {
            "Protocol",
            "Enum",
            "IntEnum",
            "StrEnum",
            "Flag",
            "IntFlag",
            "ReprEnum",
            "TypedDict",
            "NamedTuple",
            "ValidatedScalar",
            "WireValue",
            DeclaredFamily.__name__,
            "DeclaredChoice",
            "LifecycleState",
        }
    )
    | _REGISTERING_FAMILY_BASE_NAMES
    | _BUILTIN_EXCEPTION_NAMES
)
_REGISTRATION_AUTHORITY_MEMBERS: frozenset[str] = frozenset(
    {
        "__init_subclass__",
        "__registry_key__",
        "__registry_family__",
        "__registry__",
        "validate_module_name",
    }
)
_DEAD_CLASS_SAFE_DECORATORS: frozenset[str] = frozenset(
    {
        "dataclass",
        "final",
        "total_ordering",
        "runtime_checkable",
    }
)


@dataclass(frozen=True)
class CollapseImpactRow(QueryPayload):
    """Shared location and net LOC / class-count delta for net-negative collapse candidates."""

    location: str
    estimated_net_loc: int
    net_classes: int


@dataclass(frozen=True)
class ExecutableCollapseRow(CollapseImpactRow):
    """Executable collapse row emitting one `nra codemod chain` step."""

    file_path: str
    command: str

    @abstractmethod
    def chain_step(self) -> tuple[str, ...]:
        """Codemod chain argv tuple for this collapse target."""


@dataclass(frozen=True)
class ClassCollapseRow(ExecutableCollapseRow):
    """Executable class-scoped collapse row that emits one `nra codemod chain` step."""

    cls_fqn: str
    local_qualname: str


_DATACLASS_GENERATED_DUNDERS: frozenset[str] = frozenset(
    {
        "__init__",
        "__repr__",
        "__eq__",
        "__hash__",
        "__setattr__",
        "__delattr__",
        "__match_args__",
    }
)


@dataclass(frozen=True)
class SingleConsumerCollapseRow(ClassCollapseRow):
    """Uninstantiated base/mixin/wrapper with one concrete owner (`-1` class when collapsed)."""

    sole_child_fqn: str
    class_loc: int
    same_file: bool = True
    external_ref_count: int = 0

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-mixin", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class SingleConsumerCollapseExclusion(QueryPayload):
    """A single-owner lead withheld by existing indexed references or preflight."""

    location: str
    cls_fqn: str
    known_child_fqns: tuple[str, ...]
    external_ref_count: int
    base_ref_count: int
    reason: str

    def line(self) -> str:
        return (
            f"    {self.location} {self.cls_fqn}: {self.reason} "
            f"(external refs={self.external_ref_count}, base refs={self.base_ref_count}, "
            f"resolved children={len(self.known_child_fqns)})"
        )


@dataclass(frozen=True)
class SingleConsumerCollapseMap(QueryPayload):
    """Eligible collapse leads and the indexed evidence withholding other leads."""

    candidates: tuple[SingleConsumerCollapseRow, ...]
    excluded: tuple[SingleConsumerCollapseExclusion, ...]


@dataclass(frozen=True)
class PhantomAbcCollapseRow(ClassCollapseRow):
    """Dead, single-implementer, or 0-subclass typing-only ABC/Protocol husk (`-1` class)."""

    resolution_kind: str
    owner_fqn: str
    class_loc: int
    same_file: bool = True

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-phantom-abc", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class SingleCallerWrapperCollapseRow(ClassCollapseRow):
    """Single-caller delegate/stage/helper wrapper collapsible into its sole owner or module functions (`-1` class)."""

    caller_scope: str
    collapse_mode: str
    class_loc: int
    confidence_bonus: int
    same_file: bool = True

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-single-caller-wrapper", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class DeadPrivateMethodCollapseRow(ClassCollapseRow):
    """Unreferenced private method collapsible via `delete-member` (`0` classes, `-N` LOC)."""

    member_name: str
    method_loc: int

    def chain_step(self) -> tuple[str, ...]:
        return ("delete-member", self.file_path, self.local_qualname, self.member_name)


class _RuntimeValueRefCollector(ast.NodeVisitor):
    """Collect identifier names loaded in runtime value expressions (skipping annotations/bases)."""

    def __init__(self) -> None:
        self.found: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        self.found.add(node.id)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            self.visit(node.value)


type _LeverageAstCache = tuple[
    dict[str, tuple[str, ast.Module] | None],
    dict[str, tuple[str, dict[int, ast.ClassDef]]],
    dict[str, frozenset[str]],
]

_ACTIVE_LEVERAGE_AST_SESSION: ContextVar[_LeverageAstCache | None] = ContextVar(
    "_ACTIVE_LEVERAGE_AST_SESSION", default=None
)


@contextmanager
def _leverage_ast_session() -> Iterator[_LeverageAstCache]:
    existing = _ACTIVE_LEVERAGE_AST_SESSION.get()
    if existing is not None:
        yield existing
        return
    session: _LeverageAstCache = ({}, {}, {})
    token = _ACTIVE_LEVERAGE_AST_SESSION.set(session)
    try:
        yield session
    finally:
        _ACTIVE_LEVERAGE_AST_SESSION.reset(token)


def _with_leverage_ast_session[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def _wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        with _leverage_ast_session():
            return fn(*args, **kwargs)
    return _wrapped


def _class_defs_by_line(tree: ast.Module) -> dict[int, ast.ClassDef]:
    """Index all ClassDef nodes by 1-based start line."""
    by_line: dict[int, ast.ClassDef] = {}
    for node in ast.walk(tree):
        match node:
            case ast.ClassDef() as cls_node:
                by_line[cls_node.lineno] = cls_node
    return by_line


def _collect_runtime_value_refs(tree: ast.AST) -> frozenset[str]:
    """Collect identifier names loaded in runtime value expressions (skipping annotations/bases)."""
    collector = _RuntimeValueRefCollector()
    collector.visit(tree)
    return frozenset(collector.found)


from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind

_PRIVATE_METHOD_MEMBER_KINDS: frozenset[str] = frozenset(
    {"method", *(sub.decorator_name for sub in MethodBindingKind.__subclasses__() if sub.decorator_name)}
)


def _safe_method_binding_decorators() -> frozenset[str]:
    return frozenset(
        sub.decorator_name
        for sub in MethodBindingKind.__subclasses__()
        if sub.decorator_name
    )


def _method_has_only_safe_decorators(decorators: Sequence[ast.expr]) -> bool:
    allowed = _safe_method_binding_decorators()
    for dec in decorators:
        names = tuple(NameExpression.within((dec,)))
        if len(names) != 1 or names[0].id not in allowed:
            return False
    return True


def _module_runtime_value_names(
    abs_path: str,
    cache: dict[str, frozenset[str]],
) -> frozenset[str]:
    cached = cache.get(abs_path)
    if cached is not None:
        return cached
    session = _ACTIVE_LEVERAGE_AST_SESSION.get()
    if session is not None:
        runtime_cache = session[2]
        session_hit = runtime_cache.get(abs_path)
        if session_hit is not None:
            cache[abs_path] = session_hit
            return session_hit
        parsed = _parse_module_source_safe(abs_path)
        result = _collect_runtime_value_refs(parsed[1]) if parsed is not None else frozenset()
        runtime_cache[abs_path] = result
        cache[abs_path] = result
        return result
    parsed = _parse_module_source_safe(abs_path)
    result = _collect_runtime_value_refs(parsed[1]) if parsed is not None else frozenset()
    cache[abs_path] = result
    return result


@dataclass(frozen=True)
class ShadowEnumStrategyCollapseRow(ClassCollapseRow):
    """Stateless shadow-enum strategy hierarchy collapsible onto its mirrored Enum (`-(N+1)` classes)."""

    enum_qualname: str
    key_attribute: str
    leaf_count: int
    total_enum_members: int
    deleted_class_specs: tuple[str, ...]

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-shadow-enum-strategy", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class WrapperTowerCollapseRow(ClassCollapseRow):
    """Linear compound-name wrapper tower collapsible to flat multiple inheritance (`-N` classes)."""

    root_base_name: str
    intermediate_names: tuple[str, ...]
    flat_base_names: tuple[str, ...]
    deleted_class_specs: tuple[str, ...]

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-wrapper-tower", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class PureForwarderRow(ClassCollapseRow):
    """Non-overriding alias method whose entire body forwards one call to a sibling method."""

    method_name: str
    target_method: str

    def chain_step(self) -> tuple[str, ...]:
        return ("inline-forwarder", self.file_path, self.local_qualname, self.method_name)


@dataclass(frozen=True)
class HollowSubclassCollapseRow(ClassCollapseRow):
    """Base class with >= 2 hollow leaf subclasses collapsible into parameterized `Base(...)` calls."""

    target_specs: tuple[str, ...]
    subclass_count: int

    def chain_step(self) -> tuple[str, ...]:
        return (
            "collapse-hollow-subclasses",
            self.file_path,
            self.local_qualname,
            "--targets",
            *self.target_specs,
        )


@dataclass(frozen=True)
class HollowEnumCollapseRow(ClassCollapseRow):
    """Stateless hollow subclass hierarchy collapsible into a single `Enum` owner (P158)."""

    target_specs: tuple[str, ...]
    subclass_count: int

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-hollow-to-enum", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class StatefulLeafEnumCollapseRow(ClassCollapseRow):
    """Stateful thin-leaf dataclass hierarchy collapsible into one parameterized owner + `Enum` tag."""

    target_specs: tuple[str, ...]
    subclass_count: int
    total_subclass_count: int = 0
    executable: bool = True

    def chain_step(self) -> tuple[str, ...]:
        if not self.executable:
            return ()
        if self.total_subclass_count > self.subclass_count and self.target_specs:
            return (
                "collapse-stateful-leaves-to-enum",
                self.file_path,
                self.local_qualname,
                "--targets",
                *self.target_specs,
            )
        return ("collapse-stateful-leaves-to-enum", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class EnumSwitchPushRow(CollapseImpactRow):
    """External enum switch (`if`/`elif`/`match`/dict facade) pushable onto its `Enum` owner (IMPL-2)."""

    command: str
    enum_fqn: str
    enum_local_qualname: str
    enum_file_path: str
    consumer_file_path: str
    switch_line: int
    mode: str
    enclosing_name: str

    def chain_step(self) -> tuple[str, ...]:
        return (
            "push-enum-switch",
            self.enum_file_path,
            self.enum_local_qualname,
            self.consumer_file_path,
            str(self.switch_line),
        )


@dataclass(frozen=True)
class NamespaceClassCollapseRow(ClassCollapseRow):
    """Stateless namespace-bag class un-nested into module-level functions (`-1` class)."""

    method_count: int
    constant_count: int

    def chain_step(self) -> tuple[str, ...]:
        return ("collapse-namespace-class", self.file_path, self.local_qualname)


@dataclass(frozen=True)
class ParallelClassMergeRow(ClassCollapseRow):
    """Canonical owner class absorbing >= 1 structurally duplicate twin classes."""

    drop_specs: tuple[str, ...]
    drop_short_names: tuple[str, ...]
    jaccard: float

    def chain_step(self) -> tuple[str, ...]:
        return (
            "merge-parallel-classes",
            "--keep",
            f"{self.file_path}:{self.local_qualname}",
            "--drop",
            *self.drop_specs,
        )


@dataclass(frozen=True)
class ModuleCollapseRow(ExecutableCollapseRow):
    """Executable whole-module collapse row emitting one `nra codemod chain` step."""

    module_name: str


@dataclass(frozen=True)
class DeadModuleCollapseRow(ModuleCollapseRow):
    """Unreached dead module or pure re-export stub removable in one step."""

    verb: str

    def chain_step(self) -> tuple[str, ...]:
        return (self.verb, self.file_path)


@dataclass(frozen=True)
class ThinModuleInlineRow(ModuleCollapseRow):
    """Single-importer thin module atomically inlined into its sole owner."""

    dest_module: str
    dest_path: str
    symbol_count: int
    allow_internal: bool = False

    def chain_step(self) -> tuple[str, ...]:
        base = ("inline-thin-module", self.file_path, "--into", self.dest_path)
        return (*base, "--allow-internal") if self.allow_internal else base


@dataclass(frozen=True)
class LeverageChainPlan(QueryPayload):
    """Unified dependency-ordered net-negative collapse chain plan."""

    root: str
    in_subtrees: tuple[str, ...]
    min_net_loc: int
    steps: tuple[tuple[str, ...], ...]
    step_breakdown: dict[str, int]
    estimated_net_loc: int
    estimated_classes_delta: int
    with_roots: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, object]:
        with_flags = "".join(f" --with {sibling}" for sibling in self.with_roots)
        return super().to_payload() | {
            "step_count": len(self.steps),
            "steps": [list(step) for step in self.steps],
            "chain_command": (
                f"nra codemod chain --root {self.root}{with_flags} --skip-unproved --fixpoint --plan -"
            ),
        }


@dataclass(frozen=True)
class DispatchSwitchRow(QueryPayload):
    """Fast AST IMPL-1/IMPL-2/IMPL-3 dispatch switch (`>= 3` arms on one subject)."""

    pattern_id: str
    location: str
    enclosing_scope: str
    subject: str
    arm_count: int
    span_lines: int
    next_command: str

    def chain_step(self, root: Path) -> tuple[str, ...] | None:
        if self.pattern_id != "IMPL-3" or ":" not in self.location:
            return None
        scope = self.enclosing_scope
        if not scope or scope == "<module>":
            return None
        if "<locals>" in scope:
            return None
        rel_path, line_str = self.location.rsplit(":", 1)
        return (
            "push-type-switch",
            str((root / rel_path).resolve()),
            self.enclosing_scope,
            line_str,
        )


@dataclass(frozen=True)
class DesignProposal(QueryPayload):
    """Heuristic, graph-backed target design suggestion for a needs-design leverage row."""

    move: str
    confidence: float
    summary: str

    def format_line(self) -> str:
        return f"Proposed design (p={self.confidence:.2f}, uncalibrated): {self.summary}"

    @classmethod
    def for_template_fallback(
        cls,
        *,
        executable: bool,
        common_owner: str,
        differing_hooks: tuple[str, ...],
        caller_count: int,
    ) -> DesignProposal | None:
        if executable:
            return None
        if not common_owner and not differing_hooks:
            return None
        score = round(
            min(
                0.88,
                0.45
                + (0.15 if common_owner else 0.0)
                + 0.08 * min(len(differing_hooks), 3)
                + 0.04 * min(caller_count, 3),
            ),
            2,
        )
        owner_part = f" onto {common_owner}" if common_owner else " into a shared template"
        hooks_part = (
            f" parameterizing {', '.join(differing_hooks[:3])}"
            if differing_hooks
            else ""
        )
        return cls(
            move="hoist_template_to_common_owner",
            confidence=score,
            summary=f"hoist shared logic{owner_part}{hooks_part}",
        )


@dataclass(frozen=True, kw_only=True)
class _ProposedDesignMixin(QueryPayload):
    """Shared optional design-proposal carrier for leverage rows."""

    proposed_design: DesignProposal | None = None

    def append_proposal_line(self, lines: list[str]) -> None:
        if self.proposed_design is not None:
            lines.append(f"      {self.proposed_design.format_line()}")


def _propose_family_design(
    base_fqn: str,
    *,
    subclass_count: int,
    thin_leaf_count: int,
    zero_nominal_leaf_count: int,
    zero_nominal_leaf_loc: int,
    nominal_contract_leaf_count: int,
    dup_method_copies: int,
    bypass_pair_count: int = 0,
    strict_nominal_leaf_count: int = 0,
    zero_method_count: int = 0,
    single_field_count: int = 0,
    unique_shape_count: int = 0,
    is_registry_generator: bool = False,
) -> DesignProposal:
    """Compute a heuristic, graph-backed target design and uncalibrated confidence for a class family."""
    short_base = base_fqn.rsplit(".", 1)[-1]
    total = max(subclass_count, 1)
    thin_total = max(thin_leaf_count, 1)
    zero_ratio = zero_nominal_leaf_count / thin_total
    thin_ratio = thin_leaf_count / total
    dup_pressure = min(1.0, dup_method_copies / 20.0)
    bypass_pressure = min(1.0, bypass_pair_count / 15.0)
    zero_method_ratio = zero_method_count / total
    single_field_ratio = single_field_count / total
    compression_ratio = (
        max(0.0, 1.0 - (unique_shape_count / total)) if unique_shape_count > 0 else 0.0
    )
    erasure_safe_ratio = max(0.0, (total - strict_nominal_leaf_count) / total)
    dup_tail = f"; hoist {dup_method_copies} dup method copies" if dup_method_copies >= 4 else ""

    # Pass #5: Generator-side subclass-per-entry registry/config replacement
    high_zero_methods = zero_method_count >= 10 and zero_method_ratio >= 0.45
    is_registry_candidate = subclass_count >= 12 and high_zero_methods
    registry_signal = is_registry_generator or compression_ratio >= 0.35
    if is_registry_candidate and registry_signal:
        score = round(
            min(0.95, 0.52 + 0.20 * zero_method_ratio + 0.15 * compression_ratio + 0.08 * erasure_safe_ratio),
            2,
        )
        return DesignProposal(
            move="replace_subclass_registry_with_spec_table",
            confidence=score,
            summary=(
                f"replace subclass-per-entry registration on {short_base} with declarative spec/data table: "
                f"{zero_method_count}/{subclass_count} zero-method classes ({unique_shape_count} unique shapes, "
                f"{strict_nominal_leaf_count} strict type-tested/subclassed){dup_tail}"
            ),
        )

    # Pass #1a: Single-field wrapper / NewType collapse
    dominant_single_field = single_field_ratio >= 0.50 or (single_field_count >= 15 and compression_ratio >= 0.40)
    enough_single_fields = subclass_count >= 8 and single_field_count >= 6
    if enough_single_fields and dominant_single_field:
        score = round(
            min(0.94, 0.50 + 0.25 * single_field_ratio + 0.15 * compression_ratio + 0.04 * erasure_safe_ratio),
            2,
        )
        return DesignProposal(
            move="collapse_single_field_wrappers_to_newtype",
            confidence=score,
            summary=(
                f"replace {single_field_count}/{subclass_count} single-field wrapper subclasses of {short_base} "
                f"({unique_shape_count} unique shapes) with NewType or parameterized validator/codec; "
                f"only {strict_nominal_leaf_count} need runtime class identity{dup_tail}"
            ),
        )

    # Pass #1b: Quotient-class collapse when many subclasses share identical (field, method) shapes
    enough_zero_methods = subclass_count >= 10 and zero_method_count >= 6
    if enough_zero_methods and compression_ratio >= 0.45:
        score = round(
            min(0.93, 0.48 + 0.25 * compression_ratio + 0.15 * zero_method_ratio + 0.05 * erasure_safe_ratio),
            2,
        )
        return DesignProposal(
            move="collapse_quotient_shapes_to_data",
            confidence=score,
            summary=(
                f"collapse {subclass_count} subclasses of {short_base} ({unique_shape_count} unique shapes, "
                f"{zero_method_count} zero-method) into parameterized data/enum; "
                f"only {strict_nominal_leaf_count} need runtime class identity{dup_tail}"
            ),
        )

    zero_use_dominant = zero_nominal_leaf_count >= 6 and zero_ratio >= 0.55
    if zero_use_dominant and zero_nominal_leaf_loc >= dup_method_copies * 8:
        score = round(
            min(0.95, 0.50 + 0.25 * zero_ratio + 0.10 * thin_ratio + 0.10 * erasure_safe_ratio),
            2,
        )
        keep_detail = (
            f"; keep {strict_nominal_leaf_count} strict type-tested/subclassed "
            f"({nominal_contract_leaf_count} ext refs)"
            if strict_nominal_leaf_count
            else (f"; keep {nominal_contract_leaf_count} ext refs" if nominal_contract_leaf_count else "")
        )
        return DesignProposal(
            move="collapse_zero_use_leaves_to_data_or_enum",
            confidence=score,
            summary=(
                f"collapse {zero_nominal_leaf_count} zero-use leaves (~{zero_nominal_leaf_loc}L) "
                f"into data/enum/factory on {short_base}{keep_detail}{dup_tail}"
            ),
        )
    if dup_method_copies >= 8 and dup_method_copies * 8 >= zero_nominal_leaf_loc:
        score = round(min(0.92, 0.45 + 0.35 * dup_pressure + 0.12 * erasure_safe_ratio), 2)
        leaf_tail = (
            f", then collapse {zero_nominal_leaf_count} zero-use thin leaves (~{zero_nominal_leaf_loc}L)"
            if zero_nominal_leaf_count >= 6
            else ""
        )
        return DesignProposal(
            move="hoist_shared_methods_to_base",
            confidence=score,
            summary=f"hoist {dup_method_copies} duplicated method copies onto {short_base}{leaf_tail}",
        )
    if zero_nominal_leaf_count >= 6:
        score = round(
            min(0.90, 0.40 + 0.28 * zero_ratio + 0.12 * thin_ratio + 0.10 * erasure_safe_ratio),
            2,
        )
        return DesignProposal(
            move="split_nominal_contracts_from_data_leaves",
            confidence=score,
            summary=(
                f"split {short_base}: collapse {zero_nominal_leaf_count} zero-use leaves "
                f"(~{zero_nominal_leaf_loc}L) into data/registry while keeping "
                f"{strict_nominal_leaf_count} strict type-tested/subclassed "
                f"({nominal_contract_leaf_count} ext refs){dup_tail}"
            ),
        )
    score = round(min(0.85, 0.40 + 0.35 * bypass_pressure + 0.10 * dup_pressure), 2)
    return DesignProposal(
        move="route_bypass_leaves_through_base",
        confidence=score,
        summary=(
            f"route {bypass_pair_count} IMPL-13 bypass leaf pairs through {short_base} "
            f"template/hooks instead of overriding ancestor methods directly"
        ),
    )

@dataclass(frozen=True)
class NetNegativeCollapseItem(CollapseImpactRow, _ProposedDesignMixin):
    """One ranked net-negative collapse or shared-work family target (`classes < 0` or `LOC << 0`)."""

    kind: str
    title: str
    detail: str
    next_command: str
    sibling_refs: int = 0
    sibling_repos: tuple[str, ...] = ()
    executable: bool = False
    repeated_statements: int = 0
    source_spans: tuple[str, ...] = ()
    common_owner: str = ""
    differing_hooks: tuple[str, ...] = ()
    caller_count: int = 0

    @property
    def readiness_label(self) -> str:
        return "native preview available" if self.executable else "needs design"

    def rank_key(self) -> tuple[bool, int, int, bool, str]:
        return (
            bool(self.sibling_refs),
            self.estimated_net_loc,
            self.net_classes,
            self.executable,
            self.title,
        )

    def to_payload(self) -> dict[str, object]:
        base = super().to_payload()
        base["readiness"] = self.readiness_label
        base["measured_net_loc"] = None
        base["write_paths"] = None
        base["estimated_net_loc"] = self.estimated_net_loc
        base["shared_work_loc"] = -self.estimated_net_loc
        if not self.executable:
            base["gross_shared_work_loc"] = -self.estimated_net_loc
        if self.repeated_statements:
            base["repeated_statements"] = self.repeated_statements
        if self.source_spans:
            base["source_spans"] = list(self.source_spans)
        if self.common_owner:
            base["common_owner"] = self.common_owner
        if self.differing_hooks:
            base["differing_hooks"] = list(self.differing_hooks)
        if self.caller_count:
            base["caller_count"] = self.caller_count
        return base


def _module_reaches(
    imports_by_module: dict[str, frozenset[str]],
    start: str,
    target: str,
    cache: dict[str, frozenset[str]],
) -> bool:
    """True when `start` transitively imports `target` in `imports_by_module`."""
    if start == target:
        return True
    reachable = cache.get(start)
    if reachable is None:
        visited: set[str] = set()
        stack: list[str] = list(imports_by_module.get(start, ()))
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(imports_by_module.get(cur, ()))
        reachable = frozenset(visited)
        cache[start] = reachable
    return target in reachable


def _earlier_dataclass_base_blocks_inline(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
    sole_child: QueryClassRecord,
) -> bool:
    """True when `sole_child` inherits a dataclass with fields ahead of `cls_rec` (reordering fields)."""
    if not any(member[1] in ("field", "attr") for member in cls_rec.members) and not cls_rec.dataclass_fields:
        return False
    child_is_dc = bool(sole_child.dataclass_flags and sole_child.dataclass_flags[0])
    mixin_is_dc = bool(cls_rec.dataclass_flags and cls_rec.dataclass_flags[0])
    if not (child_is_dc or mixin_is_dc):
        return False
    for base_fqn in sole_child.resolved_bases:
        if base_fqn == cls_rec.fqn:
            break
        for anc_fqn in index.c3_mro(base_fqn):
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is not None and anc.dataclass_flags and anc.dataclass_flags[0] and anc.dataclass_fields:
                return True
    return False


def _single_consumer_preflight_incompatible(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
    sole_child: QueryClassRecord,
    *,
    super_methods_by_class: dict[str, set[str]],
    imports_by_module: dict[str, frozenset[str]],
    importers_by_fqn: dict[str, set[str]],
    reach_cache: dict[str, frozenset[str]],
) -> bool:
    """Fast indexed mirror of `CollapseSingleConsumerMixinOperation` preflight blockers."""
    mixin_members = cls_rec.members
    child_members = sole_child.members
    mixin_has_init = any(member[0] == "__init__" and member[5] for member in mixin_members)
    child_has_init = any(member[0] == "__init__" and member[5] for member in child_members)
    if mixin_has_init and child_has_init:
        return True
    mixin_method_names = {member[0] for member in mixin_members if member[5]}
    child_method_names = {member[0] for member in child_members if member[5]}
    child_all_member_names = {member[0] for member in child_members}
    other_concrete_methods: set[str] = set()
    for base_fqn in sole_child.resolved_bases:
        if base_fqn == cls_rec.fqn:
            continue
        for anc_fqn in index.c3_mro(base_fqn):
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is None:
                continue
            for m in anc.members:
                if m[5] and not m[4]:
                    other_concrete_methods.add(m[0])
    folded_member_names = {
        member[0]
        for member in mixin_members
        if member[0] != "__slots__"
        and member[0] not in child_all_member_names
        and not (member[4] and member[0] in other_concrete_methods)
    }

    # MRO precedence & cooperative super() inversion across `sole_child` and all its descendants.
    mixin_pos = next(
        (
            idx
            for idx, raw_base in enumerate(sole_child.raw_bases)
            if raw_base.rsplit(".", 1)[-1].split("[", 1)[0] == cls_rec.short_name
        ),
        0,
    )
    if mixin_pos > 0 and folded_member_names:
        resolved_tails = {b.rsplit(".", 1)[-1] for b in sole_child.resolved_bases}
        for raw_base in sole_child.raw_bases[:mixin_pos]:
            tail = raw_base.rsplit(".", 1)[-1].split("[", 1)[0]
            if tail and tail not in resolved_tails and tail not in ("object", "ABC", "Generic", "Protocol"):
                return True
    family_fqns = (sole_child.fqn, *(sub.fqn for sub in index.all_subclasses(sole_child.fqn)))
    seen_intervening: set[str] = set()
    for fam_fqn in family_fqns:
        mro = index.c3_mro(fam_fqn)
        if sole_child.fqn not in mro or cls_rec.fqn not in mro:
            continue
        child_idx = mro.index(sole_child.fqn)
        mix_idx = mro.index(cls_rec.fqn)
        if mix_idx <= child_idx + 1:
            continue
        for anc_fqn in mro[child_idx + 1 : mix_idx]:
            if anc_fqn in seen_intervening:
                continue
            seen_intervening.add(anc_fqn)
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is None:
                if folded_member_names:
                    return True
                continue
            anc_members = {m[0] for m in anc.members}
            if anc.is_dataclass_class:
                anc_members.update(_DATACLASS_GENERATED_DUNDERS)
            if folded_member_names & anc_members:
                return True

    # Cooperative super() in child, in mixin itself, or in sibling bases of child targeting mixin methods
    if cls_rec.fqn in super_methods_by_class:
        return True
    child_super_attrs = super_methods_by_class.get(sole_child.fqn, ())
    if child_super_attrs and (mixin_method_names & set(child_super_attrs)):
        return True
    for base_fqn in sole_child.resolved_bases:
        if base_fqn == cls_rec.fqn:
            continue
        for anc_fqn in index.c3_mro(base_fqn):
            sib_super = super_methods_by_class.get(anc_fqn, ())
            if sib_super and (mixin_method_names & set(sib_super)):
                return True
    if any(
        member[0] in child_method_names and member[1] not in ("method", "classmethod", "staticmethod", "property")
        for member in mixin_members
        if member[5]
    ):
        return True

    mixin_is_dc = bool(cls_rec.dataclass_flags and cls_rec.dataclass_flags[0])
    child_is_dc = bool(sole_child.dataclass_flags and sole_child.dataclass_flags[0])
    if mixin_is_dc and child_is_dc and cls_rec.dataclass_flags != sole_child.dataclass_flags:
        return True
    if child_is_dc and not mixin_is_dc:
        if any(member[1] in ("field", "classvar") for member in mixin_members):
            return True
    if mixin_is_dc and not child_is_dc:
        if any(member[1] in ("field", "classvar") for member in child_members):
            return True
        if any(member[0] in _DATACLASS_GENERATED_DUNDERS for member in child_members):
            return True
    if _earlier_dataclass_base_blocks_inline(index, cls_rec, sole_child):
        return True

    child_decs = frozenset(sole_child.decorator_names)
    for dec in cls_rec.decorator_names:
        dec_leaf = dec.rsplit(".", 1)[-1]
        if dec_leaf == "dataclass":
            continue
        if dec not in child_decs:
            return True

    if cls_rec.owner_module != sole_child.owner_module:
        if _module_reaches(imports_by_module, cls_rec.owner_module, sole_child.owner_module, reach_cache):
            return True
        for importer_mod in importers_by_fqn.get(cls_rec.fqn, ()):
            if importer_mod == sole_child.owner_module:
                continue
            if _module_reaches(imports_by_module, sole_child.owner_module, importer_mod, reach_cache):
                return True
    return False


def _sibling_repo_label(sibling_root: Path) -> str:
    """Short human-readable repo label for an explicit `--with` sibling root."""
    if sibling_root.name in ("src", "lib") and sibling_root.parent.name:
        return sibling_root.parent.name
    return sibling_root.name


@dataclass(frozen=True)
class _SiblingReferenceCatalog:
    """Exact cross-repo reference counts per class/module across explicit `--with` siblings."""

    class_counts_by_fqn: dict[str, dict[str, int]]
    class_counts_by_short: dict[str, dict[str, int]]
    module_counts: dict[str, dict[str, int]]
    has_explicit_siblings: bool

    @classmethod
    def from_siblings(
        cls,
        explicit_siblings: Sequence[RepositoryQueryIndex],
    ) -> _SiblingReferenceCatalog:
        if not explicit_siblings:
            return cls({}, {}, {}, False)
        by_fqn: dict[str, dict[str, int]] = {}
        by_short: dict[str, dict[str, int]] = {}
        by_mod: dict[str, dict[str, int]] = {}

        def _bump(bucket: dict[str, dict[str, int]], key: str, label: str) -> None:
            if not key:
                return
            per_repo = bucket.setdefault(key, {})
            per_repo[label] = per_repo.get(label, 0) + 1

        for sib in explicit_siblings:
            label = _sibling_repo_label(sib.root)
            for mod in sib.modules:
                seen_mods: set[str] = set()
                for edge in mod.import_edges:
                    seen_mods.add(edge[0])
                for _local_name, target_fqn in mod.top_import_bindings:
                    _bump(by_fqn, target_fqn, label)
                    _bump(by_short, target_fqn.rsplit(".", 1)[-1], label)
                    if "." in target_fqn:
                        seen_mods.add(target_fqn.rsplit(".", 1)[0])
                for imported_mod in seen_mods:
                    _bump(by_mod, imported_mod, label)
                for constructed_fqn, *_rest in mod.constructions:
                    _bump(by_fqn, constructed_fqn, label)
                for base_fqn in mod.runtime_class_bases:
                    _bump(by_fqn, base_fqn, label)
            for sib_cls in sib.classes_by_fqn.values():
                for base_fqn in sib_cls.resolved_bases:
                    _bump(by_fqn, base_fqn, label)
                for raw_base in sib_cls.raw_bases:
                    _bump(by_short, raw_base.rsplit(".", 1)[-1].split("[", 1)[0], label)
            for _path, refs in sib.references_by_path.items():
                for sym_fqn, _line, _scope, _kind, _ctx in refs:
                    _bump(by_fqn, sym_fqn, label)
                    _bump(by_short, sym_fqn.rsplit(".", 1)[-1], label)
        return cls(by_fqn, by_short, by_mod, True)

    def for_class(self, cls_fqn: str, short_name: str) -> tuple[int, tuple[str, ...]]:
        if not self.has_explicit_siblings:
            return 0, ()
        per_repo = self.class_counts_by_fqn.get(cls_fqn) or self.class_counts_by_short.get(short_name)
        if not per_repo:
            return 0, ()
        return sum(per_repo.values()), tuple(sorted(per_repo))

    def for_module(self, module_name: str) -> tuple[int, tuple[str, ...]]:
        if not self.has_explicit_siblings:
            return 0, ()
        per_repo = self.module_counts.get(module_name)
        if not per_repo:
            return 0, ()
        return sum(per_repo.values()), tuple(sorted(per_repo))


def _class_has_dynamic_registration_hook(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
) -> bool:
    """True when `cls_rec` or any ancestor hooks subclass registration or module validation."""
    if _class_has_non_collapsible_ancestor(index, cls_rec):
        return True
    if cls_rec.subclass_hook_computes:
        return True
    if any(member[0] == "__init_subclass__" for member in cls_rec.members):
        return True
    for dec in cls_rec.decorator_names:
        dec_leaf = dec.rsplit(".", 1)[-1]
        if dec_leaf not in _DEAD_CLASS_SAFE_DECORATORS:
            return True
    for anc_fqn in index.c3_mro(cls_rec.fqn)[1:]:
        anc_rec = index.classes_by_fqn.get(anc_fqn)
        if anc_rec is None:
            for ext_rec, _ext_path in index.external_mro(anc_fqn):
                if ext_rec.subclass_hook_computes or any(
                    member[0] == "__init_subclass__" for member in ext_rec.members
                ):
                    return True
            continue
        if anc_rec.subclass_hook_computes or any(
            member[0] == "__init_subclass__" for member in anc_rec.members
        ):
            return True
    return False


def _classes_using_subclasses_dunder(
    index: RepositoryQueryIndex,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(class_fqns, short_names)` whose hierarchy discovers leaves via `__subclasses__()`."""
    fqns: set[str] = set()
    short_names: set[str] = set()
    for calls in index.call_sites_by_path.values():
        for callee_leaf, dotted, _line, scope, _depth, _expr in calls:
            if callee_leaf != "__subclasses__":
                continue
            if dotted and "." in dotted:
                head = dotted.split(".", 1)[0]
                if head and head[0].isupper():
                    short_names.add(head)
            if scope:
                parts = scope.split(".")
                for cut in range(len(parts), 0, -1):
                    candidate = ".".join(parts[:cut])
                    if candidate in index.classes_by_fqn:
                        fqns.add(candidate)
                        short_names.add(index.classes_by_fqn[candidate].short_name)
                        break
    return frozenset(fqns), frozenset(short_names)


def _find_dead_classes(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
    *,
    sibling_catalog: _SiblingReferenceCatalog,
    dead_module_names: frozenset[str],
    excluded_specs: frozenset[str],
) -> list[NetNegativeCollapseItem]:
    """Find unreferenced non-registered concrete classes with 0 subclasses and 0 callers."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    subclasses_dunder_fqns, subclasses_dunder_names = _classes_using_subclasses_dunder(index)
    referenced_fqns: set[str] = set()
    referenced_names_outside_module: dict[str, set[str]] = {}
    same_module_ref_scopes: dict[str, set[str]] = {}
    called_names_by_module: dict[str, set[str]] = {}
    all_raw_base_owners: dict[str, set[str]] = {}

    for mod in index.modules:
        for local_name, target_fqn in mod.top_import_bindings:
            referenced_fqns.add(target_fqn)
            referenced_names_outside_module.setdefault(target_fqn.rsplit(".", 1)[-1], set()).add(
                mod.import_name
            )
            referenced_names_outside_module.setdefault(local_name, set()).add(mod.import_name)
        for constructed_fqn, *_rest in mod.constructions:
            referenced_fqns.add(constructed_fqn)
        for _scope, _line, enclosing_fqn in mod.receiver_constructions:
            referenced_fqns.add(enclosing_fqn)
        referenced_fqns.update(mod.runtime_class_bases)
        for _local_sym, imported_target in mod.symbol_local_imports:
            referenced_fqns.add(imported_target)
            referenced_names_outside_module.setdefault(imported_target.rsplit(".", 1)[-1], set()).add(
                mod.import_name
            )
    for cls_item in index.classes_by_fqn.values():
        for raw_base in cls_item.raw_bases:
            tail = raw_base.rsplit(".", 1)[-1].split("[", 1)[0]
            all_raw_base_owners.setdefault(tail, set()).add(cls_item.fqn)
    mod_name_by_path = {str(mod.source_path): mod.import_name for mod in index.modules}
    for path, calls in index.call_sites_by_path.items():
        mod_name = mod_name_by_path.get(str(path), "")
        bucket = called_names_by_module.setdefault(mod_name, set())
        for callee_leaf, dotted, _line, scope, _depth, _expr in calls:
            if callee_leaf:
                bucket.add(callee_leaf)
                same_module_ref_scopes.setdefault(f"{mod_name}.{callee_leaf}", set()).add(scope)
            if dotted and "." in dotted:
                head = dotted.split(".", 1)[0]
                if head:
                    bucket.add(head)
                    same_module_ref_scopes.setdefault(f"{mod_name}.{head}", set()).add(scope)
    for _path, refs in index.references_by_path.items():
        for sym_fqn, _line, scope, _kind, _ctx in refs:
            same_module_ref_scopes.setdefault(sym_fqn, set()).add(scope)
            if "." in sym_fqn:
                same_module_ref_scopes.setdefault(sym_fqn.rsplit(".", 1)[0], set()).add(scope)
    dynamic_attr_read_names: set[str] = set()
    for path, accesses in index.field_accesses_by_path.items():
        mod_name = mod_name_by_path.get(str(path), "")
        for attr_name, _line, scope, mode, hint, _loop, _receiver, chain in accesses:
            if mode != "read" or not attr_name:
                continue
            if "import_module" in hint or "import_module" in chain:
                dynamic_attr_read_names.add(attr_name)
                continue
            stripped = attr_name.lstrip("_")
            if stripped and stripped[0].isupper():
                referenced_names_outside_module.setdefault(attr_name, set()).add(mod_name)
                same_module_ref_scopes.setdefault(f"{mod_name}.{attr_name}", set()).add(scope)

    all_exports_cache: dict[str, frozenset[str]] = {}
    rows: list[NetNegativeCollapseItem] = []
    for cls_rec in index.classes_by_fqn.values():
        if "." in cls_rec.local_qualname:
            continue
        if cls_rec.owner_module in dead_module_names:
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        if f"{abs_path}:{cls_rec.local_qualname}" in excluded_specs:
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        if index.all_subclasses(cls_rec.fqn):
            continue
        if cls_rec.fqn in sibling_used_fqns or cls_rec.short_name in sibling_used_names:
            continue
        if cls_rec.fqn in referenced_fqns or cls_rec.short_name in dynamic_attr_read_names:
            continue
        if any(owner != cls_rec.fqn for owner in all_raw_base_owners.get(cls_rec.short_name, ())):
            continue
        if any(
            mod_name != cls_rec.owner_module
            for mod_name in referenced_names_outside_module.get(cls_rec.short_name, ())
        ):
            continue
        own_prefix = cls_rec.fqn
        external_scopes = [
            scope
            for scope in same_module_ref_scopes.get(cls_rec.fqn, ())
            if scope != own_prefix and not scope.startswith(f"{own_prefix}.")
        ]
        if external_scopes:
            continue
        if _class_has_dynamic_registration_hook(index, cls_rec):
            continue
        if _class_has_opaque_external_base(index, cls_rec):
            continue
        mro_ancestors = index.c3_mro(cls_rec.fqn)[1:]
        if any(
            anc in subclasses_dunder_fqns or anc.rsplit(".", 1)[-1] in subclasses_dunder_names
            for anc in (*mro_ancestors, *cls_rec.resolved_bases, *cls_rec.raw_bases)
        ):
            continue
        if abs_path not in all_exports_cache:
            parsed_pair = _parse_module_source_safe(abs_path)
            all_exports_cache[abs_path] = (
                _module_all_exported_names(parsed_pair[1]) if parsed_pair is not None else frozenset()
            )
        if cls_rec.short_name in all_exports_cache[abs_path]:
            continue
        class_loc = max(cls_rec.stop_line - cls_rec.start_line + 1, 1)
        sib_refs, sib_repos = sibling_catalog.for_class(cls_rec.fqn, cls_rec.short_name)
        rows.append(
            NetNegativeCollapseItem(
                location=f"{rel}:{cls_rec.start_line}",
                estimated_net_loc=-class_loc,
                net_classes=-1,
                kind="dead_class",
                title=cls_rec.local_qualname,
                detail=f"unreferenced non-registered class (0 subclasses, 0 callers, {class_loc}L)",
                next_command=f"nra query symbol {cls_rec.fqn} --root {index.root} --include-tests",
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        )
    rows.sort(key=lambda row: (row.estimated_net_loc, row.location))
    return rows


class _DispatchExprProbe(ShallowAstNodeProbe):
    """Shallow AST visitor classifying one dispatch expression/pattern without foreign type switches."""

    def __init__(self, enum_names: frozenset[str]) -> None:
        self._enum_names = enum_names
        self.literal_kind = ""
        self.is_eq_or_is = False
        self.is_in = False
        self.is_or = False
        self.name_id = ""
        self.seq_elts: tuple[ast.expr, ...] = ()
        self.next_if: ast.If | None = None
        self.if_dispatch: tuple[str, str] | None = None
        self.match_kind = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.name_id = node.id

    def visit_Eq(self, node: ast.Eq) -> None:
        del node
        self.is_eq_or_is = True

    def visit_Is(self, node: ast.Is) -> None:
        del node
        self.is_eq_or_is = True

    def visit_In(self, node: ast.In) -> None:
        del node
        self.is_in = True

    def visit_Or(self, node: ast.Or) -> None:
        del node
        self.is_or = True

    def visit_If(self, node: ast.If) -> None:
        self.next_if = node

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.seq_elts = tuple(node.elts)

    def visit_Set(self, node: ast.Set) -> None:
        self.seq_elts = tuple(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self.seq_elts = tuple(node.elts)

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            _ = "" + node.value  # type: ignore[operator]
        except TypeError:
            return
        self.literal_kind = "IMPL-1"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_probe = _DispatchExprProbe(self._enum_names)
        owner_probe.visit(node.value)
        owner = owner_probe.name_id
        if owner and (owner in self._enum_names or (owner[:1].isupper() and node.attr.isupper())):
            self.literal_kind = "IMPL-2"

    def visit_Call(self, node: ast.Call) -> None:
        if len(node.args) != 2 or node.keywords:
            return
        fn_probe = _DispatchExprProbe(self._enum_names)
        fn_probe.visit(node.func)
        if fn_probe.name_id == "isinstance":
            self.if_dispatch = ("IMPL-3", ast.unparse(node.args[0]))

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return
        op_probe = _DispatchExprProbe(self._enum_names)
        op_probe.visit(node.ops[0])
        comp = node.comparators[0]
        if op_probe.is_eq_or_is:
            lit_probe = _DispatchExprProbe(self._enum_names)
            lit_probe.visit(comp)
            if lit_probe.literal_kind:
                self.if_dispatch = (lit_probe.literal_kind, ast.unparse(node.left))
            return
        if op_probe.is_in:
            seq_probe = _DispatchExprProbe(self._enum_names)
            seq_probe.visit(comp)
            if not seq_probe.seq_elts:
                return
            kinds: set[str] = set()
            for elt in seq_probe.seq_elts:
                elt_probe = _DispatchExprProbe(self._enum_names)
                elt_probe.visit(elt)
                if not elt_probe.literal_kind:
                    return
                kinds.add(elt_probe.literal_kind)
            if len(kinds) == 1:
                self.if_dispatch = (next(iter(kinds)), ast.unparse(node.left))

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        op_probe = _DispatchExprProbe(self._enum_names)
        op_probe.visit(node.op)
        if not op_probe.is_or or not node.values:
            return
        first = _DispatchExprProbe.classify_if_test(node.values[0], self._enum_names)
        if first is not None and all(
            _DispatchExprProbe.classify_if_test(val, self._enum_names) == first
            for val in node.values[1:]
        ):
            self.if_dispatch = first

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        del node
        self.match_kind = "IMPL-3"

    def visit_MatchValue(self, node: ast.MatchValue) -> None:
        lit_probe = _DispatchExprProbe(self._enum_names)
        lit_probe.visit(node.value)
        self.match_kind = lit_probe.literal_kind

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.pattern:
            self.match_kind = _DispatchExprProbe.classify_match_pattern(
                node.pattern, self._enum_names
            )

    def visit_MatchOr(self, node: ast.MatchOr) -> None:
        if not node.patterns:
            return
        first = _DispatchExprProbe.classify_match_pattern(node.patterns[0], self._enum_names)
        if first and all(
            _DispatchExprProbe.classify_match_pattern(pat, self._enum_names) == first
            for pat in node.patterns[1:]
        ):
            self.match_kind = first

    @classmethod
    def classify_if_test(
        cls,
        test: ast.expr,
        enum_names: frozenset[str],
    ) -> tuple[str, str] | None:
        probe = cls(enum_names)
        probe.visit(test)
        return probe.if_dispatch

    @classmethod
    def classify_match_pattern(
        cls,
        pattern: ast.pattern,
        enum_names: frozenset[str],
    ) -> str:
        probe = cls(enum_names)
        probe.visit(pattern)
        return probe.match_kind

    @classmethod
    def sole_elif(cls, orelse: Sequence[ast.stmt], enum_names: frozenset[str]) -> ast.If | None:
        if len(orelse) != 1:
            return None
        probe = cls(enum_names)
        probe.visit(orelse[0])
        return probe.next_if


class _DispatchSwitchScanner(ast.NodeVisitor):
    """Single-pass AST collector for IMPL-1/IMPL-2/IMPL-3 dispatch switches (`>= 3` arms)."""

    def __init__(
        self,
        *,
        rel_path: str,
        root_str: str,
        enum_names: frozenset[str],
        scope_spans: tuple[tuple[int, int, str], ...],
    ) -> None:
        self._rel_path = rel_path
        self._root_str = root_str
        self._enum_names = enum_names
        self._scope_spans = scope_spans
        self._consumed_if_ids: set[int] = set()
        self.rows: list[DispatchSwitchRow] = []

    def _scope_for_line(self, lineno: int) -> str:
        best_scope = "<module>"
        best_width = 10**9
        for start_ln, end_ln, scope_name in self._scope_spans:
            if start_ln <= lineno <= end_ln:
                width = end_ln - start_ln
                if width <= best_width:
                    best_width = width
                    best_scope = scope_name
        return best_scope

    def _record_switch(
        self,
        *,
        pattern_id: str,
        start_line: int,
        end_line: int,
        subject: str,
        arm_count: int,
    ) -> None:
        scope = self._scope_for_line(start_line)
        next_cmd = (
            f"nra codemod push-type-switch --root {self._root_str} {self._rel_path} {scope} {start_line}"
            if (
                pattern_id == "IMPL-3"
                and scope
                and scope != "<module>"
                and "<locals>" not in scope
            )
            else f"nra query symbol {scope} --root {self._root_str} --source"
        )
        self.rows.append(
            DispatchSwitchRow(
                pattern_id=pattern_id,
                location=f"{self._rel_path}:{start_line}",
                enclosing_scope=scope,
                subject=subject,
                arm_count=arm_count,
                span_lines=max(end_line - start_line + 1, 1),
                next_command=next_cmd,
            )
        )

    def visit_If(self, node: ast.If) -> None:
        if id(node) not in self._consumed_if_ids:
            counts: dict[tuple[str, str], int] = {}
            cur: ast.If | None = node
            end_line = node.end_lineno or node.lineno
            while cur is not None:
                if cur.end_lineno and cur.end_lineno > end_line:
                    end_line = cur.end_lineno
                classified = _DispatchExprProbe.classify_if_test(cur.test, self._enum_names)
                if classified is not None:
                    counts[classified] = counts.get(classified, 0) + 1
                nxt = _DispatchExprProbe.sole_elif(cur.orelse, self._enum_names)
                if nxt is not None:
                    self._consumed_if_ids.add(id(nxt))
                cur = nxt
            if counts:
                best_key, best_arms = max(counts.items(), key=lambda kv: kv[1])
                if best_arms >= 3:
                    pattern_id, subject = best_key
                    self._record_switch(
                        pattern_id=pattern_id,
                        start_line=node.lineno,
                        end_line=end_line,
                        subject=subject,
                        arm_count=best_arms,
                    )
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        counts: dict[str, int] = {}
        for case_node in node.cases:
            pid = _DispatchExprProbe.classify_match_pattern(case_node.pattern, self._enum_names)
            if pid:
                counts[pid] = counts.get(pid, 0) + 1
        if counts:
            best_pid, best_arms = max(counts.items(), key=lambda kv: kv[1])
            if best_arms >= 3:
                self._record_switch(
                    pattern_id=best_pid,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    subject=ast.unparse(node.subject),
                    arm_count=best_arms,
                )
        self.generic_visit(node)



def _collect_private_name_refs(tree: ast.AST, targets: frozenset[str]) -> set[str]:
    """Collect bare name or string-literal references matching a target name set."""
    found: set[str] = set()
    for node in ast.walk(tree):
        for name_node in NameExpression.within((node,)):
            if name_node.id in targets:
                found.add(name_node.id)
        value = _string_constant(node)
        if value is not None and value in targets:
            found.add(value)
    return found


def _find_dead_private_methods(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
    *,
    dead_module_names: frozenset[str],
    excluded_specs: frozenset[str],
) -> list[DeadPrivateMethodCollapseRow]:
    """Find non-dunder private methods (`_*`) with 0 callers/reads/overrides across the repo & siblings."""
    referenced_private_names: set[str] = set()

    def _record_private_from_index(repo_index: RepositoryQueryIndex) -> None:
        for mod in repo_index.modules:
            for local_name, target_fqn in mod.top_import_bindings:
                if local_name.startswith("_"):
                    referenced_private_names.add(local_name)
                leaf = target_fqn.rsplit(".", 1)[-1]
                if leaf.startswith("_"):
                    referenced_private_names.add(leaf)
            for _local_sym, imported_target in mod.symbol_local_imports:
                leaf = imported_target.rsplit(".", 1)[-1]
                if leaf.startswith("_"):
                    referenced_private_names.add(leaf)
        for accesses in repo_index.field_accesses_by_path.values():
            for attr_name, *_rest in accesses:
                if attr_name and attr_name.startswith("_"):
                    referenced_private_names.add(attr_name)
        for calls in repo_index.call_sites_by_path.values():
            for callee_leaf, dotted, *_rest in calls:
                if callee_leaf and callee_leaf.startswith("_"):
                    referenced_private_names.add(callee_leaf)
                if dotted and "." in dotted:
                    tail = dotted.rsplit(".", 1)[-1]
                    if tail.startswith("_"):
                        referenced_private_names.add(tail)
        for refs in repo_index.references_by_path.values():
            for sym_fqn, *_rest in refs:
                leaf = sym_fqn.rsplit(".", 1)[-1]
                if leaf.startswith("_"):
                    referenced_private_names.add(leaf)

    _record_private_from_index(index)
    for sib in siblings:
        _record_private_from_index(sib)

    raw_candidates: list[tuple[QueryClassRecord, str, str, int]] = []
    for cls_rec in index.classes_by_fqn.values():
        if cls_rec.owner_module in dead_module_names:
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        if f"{abs_path}:{cls_rec.local_qualname}" in excluded_specs:
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        if any(
            raw.split("[", 1)[0].rsplit(".", 1)[-1] == "Protocol"
            for raw in cls_rec.raw_bases
        ):
            continue
        ancestor_members: set[str] = set()
        for anc_fqn in index.c3_mro(cls_rec.fqn)[1:]:
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is not None:
                ancestor_members.update(m[0] for m in anc.members)
        descendant_members: set[str] = set()
        for sub_rec in index.all_subclasses(cls_rec.fqn):
            descendant_members.update(m[0] for m in sub_rec.members)
        for m_name, m_kind, m_line, *_rest in cls_rec.members:
            if m_kind not in _PRIVATE_METHOD_MEMBER_KINDS:
                continue
            if not m_name.startswith("_") or m_name.startswith("__"):
                continue
            if m_name in referenced_private_names:
                continue
            if m_name in ancestor_members or m_name in descendant_members:
                continue
            raw_candidates.append((cls_rec, rel, m_name, m_line))

    if not raw_candidates:
        return []

    candidate_names = frozenset(item[2] for item in raw_candidates)
    string_referenced: set[str] = set()
    all_source_paths = [
        *(str(mod.source_path) for mod in index.modules),
        *(str(mod.source_path) for sib in siblings for mod in sib.modules),
    ]
    for src_path in all_source_paths:
        parsed = _parse_module_source_safe(src_path)
        if parsed is None:
            continue
        src_text, tree = parsed
        if not any(name in src_text for name in candidate_names):
            continue
        string_referenced.update(_collect_private_name_refs(tree, candidate_names))

    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[DeadPrivateMethodCollapseRow] = []
    for cls_rec, rel, m_name, m_line in raw_candidates:
        if m_name in string_referenced:
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        _src_text, by_line = _load_class_nodes_by_line(abs_path, ast_cache)
        cls_node = by_line.get(cls_rec.start_line)
        if cls_node is None:
            continue
        method_loc = 0
        safe_method = False
        for fn in FunctionDefinition.within(cls_node.body):
            if fn.name == m_name:
                if _method_has_only_safe_decorators(fn.decorator_list):
                    end_line = fn.end_lineno or fn.lineno
                    method_loc = max(end_line - fn.lineno + 1, 1)
                    safe_method = True
                break
        if not safe_method:
            continue
        rows.append(
            DeadPrivateMethodCollapseRow(
                location=f"{rel}:{m_line}",
                estimated_net_loc=-method_loc,
                net_classes=0,
                cls_fqn=cls_rec.fqn,
                local_qualname=cls_rec.local_qualname,
                file_path=abs_path,
                command=(
                    f"nra codemod delete-member --root {index.root} "
                    f"{rel} {cls_rec.local_qualname} {m_name}"
                ),
                member_name=m_name,
                method_loc=method_loc,
            )
        )
    rows.sort(key=lambda row: (row.estimated_net_loc, row.location))
    return rows

def _module_scope_spans(mod: QueryModuleRecord) -> tuple[tuple[int, int, str], ...]:
    spans: list[tuple[int, int, str]] = []
    for sym in mod.symbols:
        spans.append((sym.start_line, sym.stop_line, sym.local_qualname))
    for cls_rec in mod.classes:
        spans.append((cls_rec.start_line, cls_rec.stop_line, cls_rec.local_qualname))
    return tuple(spans)


def _find_dispatch_switches(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
) -> list[DispatchSwitchRow]:
    """Fast single-pass AST scan for IMPL-1/IMPL-2/IMPL-3 dispatch switches (`>= 3` arms)."""
    enum_names = frozenset(
        cls_rec.short_name
        for cls_rec in index.classes_by_fqn.values()
        if cls_rec.enum_member_values
    )
    root_str = str(index.root)
    rows: list[DispatchSwitchRow] = []
    for mod in index.modules:
        rel = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        parsed_pair = _parse_module_source_safe(mod.source_path)
        if parsed_pair is None:
            continue
        scanner = _DispatchSwitchScanner(
            rel_path=rel,
            root_str=root_str,
            enum_names=enum_names,
            scope_spans=_module_scope_spans(mod),
        )
        scanner.visit(parsed_pair[1])
        rows.extend(scanner.rows)
    rows.sort(key=lambda row: (-row.arm_count, -row.span_lines, row.location))
    return rows


def _collect_sibling_referenced_symbols(
    siblings: Sequence[RepositoryQueryIndex],
) -> tuple[frozenset[str], frozenset[str]]:
    """Collect every FQN and simple name imported, subclassed, called, or referenced in `--with` sibling repos."""
    used_fqns: set[str] = set()
    used_names: set[str] = set()
    for sib in siblings:
        for mod in sib.modules:
            for local_name, target_fqn in mod.top_import_bindings:
                used_names.add(local_name)
                used_fqns.add(target_fqn)
                used_names.add(target_fqn.rsplit(".", 1)[-1])
            for constructed_fqn, *_rest in mod.constructions:
                used_fqns.add(constructed_fqn)
                used_names.add(constructed_fqn.rsplit(".", 1)[-1])
            used_fqns.update(mod.runtime_class_bases)
            used_names.update(b.rsplit(".", 1)[-1] for b in mod.runtime_class_bases)
        for sib_cls in sib.classes_by_fqn.values():
            for base in sib_cls.resolved_bases:
                used_fqns.add(base)
                used_names.add(base.rsplit(".", 1)[-1])
            for raw_base in sib_cls.raw_bases:
                used_names.add(raw_base.rsplit(".", 1)[-1].split("[", 1)[0])
        for _path, refs in sib.references_by_path.items():
            for sym_fqn, _line, _scope, _kind, _ctx in refs:
                used_fqns.add(sym_fqn)
                used_names.add(sym_fqn.rsplit(".", 1)[-1])
        for calls in sib.call_sites_by_path.values():
            for callee_leaf, dotted, _line, _scope, _depth, _expr in calls:
                if callee_leaf and callee_leaf[0].isupper():
                    used_names.add(callee_leaf)
                if dotted and "." in dotted:
                    head = dotted.split(".", 1)[0]
                    if head and head[0].isupper():
                        used_names.add(head)
    return frozenset(used_fqns), frozenset(used_names)


def _find_single_consumer_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> SingleConsumerCollapseMap:
    """Find single-owner collapse leads without losing indexed class/member references."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    constructed_fqns: set[str] = set()
    importers_by_fqn: dict[str, set[str]] = {}
    super_methods_by_class: dict[str, set[str]] = {}
    imports_by_module: dict[str, frozenset[str]] = {}
    reach_cache: dict[str, frozenset[str]] = {}

    for mod in index.modules:
        for constructed_fqn, *_rest in mod.constructions:
            constructed_fqns.add(constructed_fqn)
        for _scope, _line, enclosing_fqn in mod.receiver_constructions:
            constructed_fqns.add(enclosing_fqn)
        constructed_fqns.update(mod.runtime_class_bases)
        imports_by_module[mod.import_name] = frozenset(mod.all_internal_imports)
        for _method_scope, _line, cls_fqn, attr_name in mod.super_calls:
            super_methods_by_class.setdefault(cls_fqn, set()).add(attr_name)
        for _local_name, target_fqn in mod.top_import_bindings:
            importers_by_fqn.setdefault(target_fqn, set()).add(mod.import_name)
    rows: list[SingleConsumerCollapseRow] = []
    excluded: list[SingleConsumerCollapseExclusion] = []
    for cls_rec in index.classes_by_fqn.values():
        if _class_has_non_collapsible_ancestor(index, cls_rec):
            continue
        if any(member[0] in ("__init_subclass__", "__registry__") for member in cls_rec.members):
            continue
        if cls_rec.fqn in constructed_fqns:
            continue
        if any(marker in cls_rec.short_name for marker in _OPEN_COLLAPSE_EXCLUSION_MARKERS):
            continue
        if cls_rec.fqn in sibling_used_fqns or cls_rec.short_name in sibling_used_names:
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        direct_subclasses = index.direct_subclasses.get(cls_rec.fqn, ())
        if not direct_subclasses:
            continue
        # Report the multi-owner leads that the old raw-spelling filter mistook
        # for single-owner. Other ordinary multi-owner classes were never leads.
        if len(direct_subclasses) > 1 and sum(
            cls_rec.fqn in child.resolved_bases for child in direct_subclasses
        ) != 1:
            continue
        sole_child = direct_subclasses[0]
        is_collapsible_shape = (
            len(sole_child.raw_bases) >= 2
            or any(base in index.classes_by_fqn for base in cls_rec.resolved_bases)
            or any(marker in cls_rec.short_name for marker in _WRAPPER_COLLAPSE_MARKERS)
        )
        if not is_collapsible_shape:
            continue
        # Reuse the symbol index's dotted-member, re-export and script-local import
        # evidence. Exact raw keys lose inherited factories and prefixed base uses.
        references = index.references_to(cls_rec.fqn, short_name="")
        own_class_prefixes = (cls_rec.fqn, *(child.fqn for child in direct_subclasses))
        non_base_refs = sum(
            1
            for _path, _line, scope, kind, _expr in references
            if kind != "base"
            and not any(scope == prefix or scope.startswith(f"{prefix}.") for prefix in own_class_prefixes)
        )
        base_ref_count = sum(kind == "base" for _path, _line, _scope, kind, _expr in references)
        reason = ""
        if len(direct_subclasses) != 1:
            reason = "multiple indexed direct owners; base spelling is not consumer identity"
        elif non_base_refs:
            reason = "external class/member references need a native rewrite proof"
        elif base_ref_count > len(direct_subclasses):
            reason = "additional indexed base uses; single-owner import/base coverage is unproved"
        elif _single_consumer_preflight_incompatible(
            index,
            cls_rec,
            sole_child,
            super_methods_by_class=super_methods_by_class,
            imports_by_module=imports_by_module,
            importers_by_fqn=importers_by_fqn,
            reach_cache=reach_cache,
        ):
            reason = "existing indexed collapse preflight excludes this lead"
        if reason:
            excluded.append(SingleConsumerCollapseExclusion(
                location=f"{rel}:{cls_rec.start_line}", cls_fqn=cls_rec.fqn,
                known_child_fqns=tuple(child.fqn for child in direct_subclasses),
                external_ref_count=non_base_refs, base_ref_count=base_ref_count,
                reason=reason,
            ))
            continue
        same_file = cls_rec.owner_module == sole_child.owner_module
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        class_loc = max(cls_rec.stop_line - cls_rec.start_line + 1, 1)
        est_deleted_loc = min(max(class_loc, 2), 12)
        rows.append(
            SingleConsumerCollapseRow(
                location=f"{rel}:{cls_rec.start_line}",
                estimated_net_loc=-est_deleted_loc,
                net_classes=-1,
                cls_fqn=cls_rec.fqn,
                local_qualname=cls_rec.local_qualname,
                file_path=abs_path,
                command=f"nra codemod collapse-mixin --root {index.root} {rel} {cls_rec.local_qualname}",
                sole_child_fqn=sole_child.fqn,
                class_loc=class_loc,
                same_file=same_file,
                external_ref_count=non_base_refs,
            )
        )
    rows.sort(
        key=lambda row: (
            0 if row.same_file else 1,
            row.external_ref_count,
            row.estimated_net_loc,
            -row.class_loc,
            row.cls_fqn,
        )
    )
    excluded.sort(key=lambda row: row.cls_fqn)
    return SingleConsumerCollapseMap(tuple(rows), tuple(excluded))


def _with_same_repo_sibling_indexes(
    index: RepositoryQueryIndex,
    siblings: Sequence[RepositoryQueryIndex],
) -> tuple[RepositoryQueryIndex, ...]:
    """Auto-load disjoint sibling packages in the same repo so scoped `leverage` matches `codemod`."""
    resolved_root = index.root.resolve()
    covered_roots = [resolved_root, *(sib.root.resolve() for sib in siblings)]
    merged: list[RepositoryQueryIndex] = list(siblings)
    for candidate in AnalysisContextRootResolver.context_roots_for_path(resolved_root):
        resolved = candidate.resolve()
        if not resolved.is_dir():
            continue
        is_covered = False
        for existing in covered_roots:
            if resolved.is_relative_to(existing) or existing.is_relative_to(resolved):
                is_covered = True
                break
        if is_covered:
            continue
        try:
            sib_index = RepositoryQueryIndex.load(resolved)
        except (OSError, ValueError):
            continue
        if sib_index.modules:
            merged.append(sib_index)
            covered_roots.append(resolved)
    return tuple(merged)


def _class_has_non_collapsible_ancestor(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
    *,
    allow_protocol: bool = False,
) -> bool:
    if cls_rec.is_nominal_family:
        return True
    if any(member[0] in _REGISTRATION_AUTHORITY_MEMBERS for member in cls_rec.members):
        return True
    mro_ancestors = index.c3_mro(cls_rec.fqn)[1:]
    base_names: list[str] = [*cls_rec.resolved_bases, *cls_rec.raw_bases, *mro_ancestors]
    for anc_fqn in mro_ancestors:
        anc_rec = index.classes_by_fqn.get(anc_fqn)
        if anc_rec is None:
            for ext_rec, _ext_path in index.external_mro(anc_fqn):
                if ext_rec.is_nominal_family:
                    return True
                if any(
                    member[0] in _REGISTRATION_AUTHORITY_MEMBERS
                    for member in ext_rec.members
                ):
                    return True
                base_names.append(ext_rec.fqn)
                base_names.extend(ext_rec.raw_bases)
            continue
        if anc_rec.is_nominal_family:
            return True
        if any(member[0] in _REGISTRATION_AUTHORITY_MEMBERS for member in anc_rec.members):
            return True
        base_names.extend(anc_rec.raw_bases)
        base_names.extend(anc_rec.resolved_bases)
    blocked = (
        _NON_COLLAPSIBLE_BASE_NAMES - {"Protocol"}
        if allow_protocol
        else _NON_COLLAPSIBLE_BASE_NAMES
    )
    for base in base_names:
        tail = base.split("[", 1)[0].rsplit(".", 1)[-1]
        if tail in blocked:
            return True
    return False


def _is_protocol_or_abc_candidate(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
) -> tuple[bool, bool]:
    """Return `(is_protocol, is_abc_like)` matching `CompactIndexedClass.is_abstract`."""
    del index
    direct_tails = tuple(
        raw.split("[", 1)[0].rsplit(".", 1)[-1] for raw in cls_rec.raw_bases
    )
    if "Protocol" in direct_tails:
        return True, False
    if "ABC" in direct_tails or "ABCMeta" in direct_tails:
        return False, True
    if any(member[4] for member in cls_rec.members):
        return False, True
    return False, False


def _module_reaches_ignoring_edge(
    imports_by_module: dict[str, frozenset[str]],
    start: str,
    target: str,
    *,
    ignored_source: str,
    ignored_dest: str,
) -> bool:
    if start == target:
        return True
    visited: set[str] = {start}
    stack: list[str] = [
        nxt
        for nxt in imports_by_module.get(start, ())
        if not (start == ignored_source and nxt == ignored_dest)
    ]
    while stack:
        cur = stack.pop()
        if cur == target:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in imports_by_module.get(cur, ()):
            if cur == ignored_source and nxt == ignored_dest:
                continue
            if nxt not in visited:
                stack.append(nxt)
    return False


def _owner_wraps_protocol(
    index: RepositoryQueryIndex,
    owner_fqn: str,
    proto_short_name: str,
) -> bool:
    """True when `owner_fqn` (or an ancestor) holds a field or `__init__` parameter typed with `proto_short_name`."""
    word_re = re.compile(rf"\b{re.escape(proto_short_name)}\b")
    for anc_fqn in index.c3_mro(owner_fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        for _mname, type_expr, _resolved in anc.member_types:
            if type_expr and word_re.search(type_expr):
                return True
        for _fname, ftype, _default in anc.dataclass_fields:
            if ftype and word_re.search(ftype):
                return True
        for sig in anc.member_signatures("__init__"):
            if word_re.search(sig):
                return True
    return False


def _find_phantom_abc_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[PhantomAbcCollapseRow]:
    """Find dead, single-implementer, or 0-subclass typing-only ABC/Protocol husks (`-1` class)."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    entry_points = ProjectEntryPoints.declared_for(
        Path(mod.source_path) for mod in index.modules
    )

    constructed_fqns: set[str] = set()
    called_class_names: set[str] = set()
    importers_by_fqn: dict[str, set[str]] = {}
    init_reexported_fqns: set[str] = set()
    imported_module_counts: dict[tuple[str, str], int] = {}
    imports_by_module: dict[str, frozenset[str]] = {}
    bound_names_by_module: dict[str, set[str]] = {}
    aliased_fqns: set[str] = set()

    for mod in index.modules:
        for constructed_fqn, *_rest in mod.constructions:
            constructed_fqns.add(constructed_fqn)
        for _scope, _line, enclosing_fqn in mod.receiver_constructions:
            constructed_fqns.add(enclosing_fqn)
        constructed_fqns.update(mod.runtime_class_bases)
        imports_by_module[mod.import_name] = frozenset(mod.all_internal_imports)
        bound = bound_names_by_module.setdefault(mod.import_name, set())
        for sym in mod.symbols:
            if "." not in sym.local_qualname:
                bound.add(sym.local_qualname)
        is_init_file = Path(mod.source_path).name == "__init__.py"
        for local_name, target_fqn in mod.top_import_bindings:
            bound.add(local_name)
            importers_by_fqn.setdefault(target_fqn, set()).add(mod.import_name)
            if is_init_file:
                init_reexported_fqns.add(target_fqn)
            target_short = target_fqn.rsplit(".", 1)[-1]
            if local_name != target_short:
                aliased_fqns.add(target_fqn)
            target_mod = target_fqn.rsplit(".", 1)[0] if "." in target_fqn else ""
            if target_mod:
                key = (mod.import_name, target_mod)
                imported_module_counts[key] = imported_module_counts.get(key, 0) + 1

    for calls in index.call_sites_by_path.values():
        for callee_leaf, dotted, _line, _scope, _depth, _expr in calls:
            if callee_leaf and callee_leaf[0].isupper():
                called_class_names.add(callee_leaf)
            if dotted and "." in dotted:
                head = dotted.split(".", 1)[0]
                if head and head[0].isupper():
                    called_class_names.add(head)

    ref_kinds_by_fqn: dict[str, set[str]] = {}
    non_base_ref_count: dict[str, int] = {}
    non_base_ref_paths: dict[str, set[str]] = {}
    for ref_path, refs in index.references_by_path.items():
        ref_path_str = str(ref_path)
        for sym_fqn, _line, _scope, kind, _ctx in refs:
            ref_kinds_by_fqn.setdefault(sym_fqn, set()).add(kind)
            if kind != "base":
                non_base_ref_count[sym_fqn] = non_base_ref_count.get(sym_fqn, 0) + 1
                non_base_ref_paths.setdefault(sym_fqn, set()).add(ref_path_str)
    runtime_refs_cache: dict[str, frozenset[str]] = {}

    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    contract_cache: dict[str, tuple[bool, bool, frozenset[str], frozenset[str]]] = {}

    def _inspect_contract(
        rec: QueryClassRecord,
    ) -> tuple[bool, bool, frozenset[str], frozenset[str]]:
        """Return `(is_eligible_phantom, is_proto, req_methods, req_attrs)`."""
        cached = contract_cache.get(rec.fqn)
        if cached is not None:
            return cached
        is_proto, is_abc = _is_protocol_or_abc_candidate(index, rec)
        if not (is_proto or is_abc):
            res: tuple[bool, bool, frozenset[str], frozenset[str]] = (
                False,
                False,
                frozenset(),
                frozenset(),
            )
            contract_cache[rec.fqn] = res
            return res
        if _class_has_non_collapsible_ancestor(index, rec, allow_protocol=True):
            res = (False, is_proto, frozenset(), frozenset())
            contract_cache[rec.fqn] = res
            return res
        if any(
            member[0] in ("__init_subclass__", "__registry__", "__subclasshook__")
            for member in rec.members
        ):
            res = (False, is_proto, frozenset(), frozenset())
            contract_cache[rec.fqn] = res
            return res
        if any(
            raw.split("[", 1)[0].rsplit(".", 1)[-1] in MODULE_IDENTITY_BOUND_BASES
            for raw in rec.raw_bases
        ):
            res = (False, is_proto, frozenset(), frozenset())
            contract_cache[rec.fqn] = res
            return res
        abs_path = str(index.module_source_path(rec.owner_module))
        _src_text, by_line = _load_class_nodes_by_line(abs_path, ast_cache)
        cls_node = by_line.get(rec.start_line)
        if cls_node is None or _has_dataclass_decorator(cls_node):
            res = (False, is_proto, frozenset(), frozenset())
            contract_cache[rec.fqn] = res
            return res
        insp = _ContractBodyInspector.inspect(cls_node)
        if not is_proto and (insp.has_concrete_method or insp.has_concrete_state):
            res = (False, False, frozenset(), frozenset())
            contract_cache[rec.fqn] = res
            return res
        res = (True, is_proto, frozenset(insp.required_methods), frozenset(insp.required_attrs))
        contract_cache[rec.fqn] = res
        return res

    # Build lightweight member-set lookup only when structural matching is needed.
    mro_members_cache: dict[str, tuple[frozenset[str], frozenset[str]]] = {}

    def _mro_members(fqn: str) -> tuple[frozenset[str], frozenset[str]]:
        cached = mro_members_cache.get(fqn)
        if cached is not None:
            return cached
        all_m: set[str] = set()
        methods: set[str] = set()
        for anc_fqn in index.c3_mro(fqn):
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is None:
                continue
            for m_name, m_kind, *_rest in anc.members:
                all_m.add(m_name)
                if m_kind in ("method", "classmethod", "staticmethod"):
                    methods.add(m_name)
            for dc_field in anc.dataclass_fields:
                all_m.add(dc_field[0])
        res = (frozenset(all_m), frozenset(methods))
        mro_members_cache[fqn] = res
        return res

    rows: list[PhantomAbcCollapseRow] = []
    for cls_rec in index.classes_by_fqn.values():
        if "." in cls_rec.local_qualname:
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        if entry_points.protects(cls_rec.owner_module):
            continue
        if cls_rec.fqn in sibling_used_fqns or cls_rec.short_name in sibling_used_names:
            continue
        if cls_rec.fqn in constructed_fqns or cls_rec.short_name in called_class_names:
            continue
        if cls_rec.fqn in aliased_fqns:
            continue
        eligible, is_proto, req_methods, req_attrs = _inspect_contract(cls_rec)
        if not eligible:
            continue

        all_subs = index.all_subclasses(cls_rec.fqn)
        ref_kinds = ref_kinds_by_fqn.get(cls_rec.fqn, set())
        if "call" in ref_kinds:
            continue
        # Never collapse an ABC/Protocol passed as a runtime value (e.g. `member_or_default(..., Placed)`,
        # `issubclass(..., Marker)`, `isinstance(..., Cap)` — Paper 4 Thm 2.6).
        if any(
            cls_rec.short_name in _module_runtime_value_names(ref_p, runtime_refs_cache)
            for ref_p in non_base_ref_paths.get(cls_rec.fqn, ())
        ):
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        class_loc = max(cls_rec.stop_line - cls_rec.start_line + 1, 1)

        def _append_phantom_row(
            resolution_kind: str,
            owner_fqn: str,
            *,
            same_file: bool,
        ) -> None:
            rows.append(
                PhantomAbcCollapseRow(
                    location=f"{rel}:{cls_rec.start_line}",
                    estimated_net_loc=-class_loc,
                    net_classes=-1,
                    cls_fqn=cls_rec.fqn,
                    local_qualname=cls_rec.local_qualname,
                    file_path=abs_path,
                    command=(
                        f"nra codemod collapse-phantom-abc --root {index.root} "
                        f"{rel} {cls_rec.local_qualname}"
                    ),
                    resolution_kind=resolution_kind,
                    owner_fqn=owner_fqn,
                    class_loc=class_loc,
                    same_file=same_file,
                )
            )

        if all_subs:
            sub_fqns = frozenset(sub.fqn for sub in all_subs)
            roots = [
                sub
                for sub in all_subs
                if not any(anc in sub_fqns for anc in index.c3_mro(sub.fqn)[1:])
            ]
            if len(roots) != 1:
                continue
            owner_rec = roots[0]
            if is_proto and _owner_wraps_protocol(index, owner_rec.fqn, cls_rec.short_name):
                continue
            # Skip abstract-only phantom trees so leaf phantoms collapse first in Round 1.
            subtree_recs = (owner_rec, *index.all_subclasses(owner_rec.fqn))
            if all(_inspect_contract(sub)[0] for sub in subtree_recs):
                continue
            # Check post-edit import cycles and name shadowing at every importing module.
            owner_mod = owner_rec.owner_module
            contract_mod = cls_rec.owner_module
            drop_owner_edge = (
                owner_mod != contract_mod
                and imported_module_counts.get((owner_mod, contract_mod), 0) == 1
                and owner_mod in importers_by_fqn.get(cls_rec.fqn, ())
            )
            importers = set(importers_by_fqn.get(cls_rec.fqn, ()))
            if non_base_ref_count.get(cls_rec.fqn, 0) > 0:
                importers.add(contract_mod)
            blocked = False
            for imp_mod in importers:
                if imp_mod == owner_mod:
                    continue
                if owner_rec.short_name in bound_names_by_module.get(imp_mod, ()):
                    if imp_mod not in importers_by_fqn.get(owner_rec.fqn, ()):
                        blocked = True
                        break
                elif _module_reaches_ignoring_edge(
                    imports_by_module,
                    owner_mod,
                    imp_mod,
                    ignored_source=owner_mod if drop_owner_edge else "",
                    ignored_dest=contract_mod if drop_owner_edge else "",
                ):
                    blocked = True
                    break
            if blocked:
                continue
            _append_phantom_row("single_owner", owner_rec.fqn, same_file=(owner_mod == contract_mod))
            continue

        # Zero top-level explicit subclasses: skip if subclassed in a nested/local scope.
        if "base" in ref_kinds:
            continue
        # Dead, unique structural owner, or 0-subclass phantom handle.
        if non_base_ref_count.get(cls_rec.fqn, 0) == 0 and not importers_by_fqn.get(cls_rec.fqn):
            _append_phantom_row("dead", "", same_file=True)
            continue

        req_all = req_methods | req_attrs
        can_structural = (len(req_all) >= 2 and bool(req_methods)) or len(req_attrs) >= 3
        structural_roots: list[QueryClassRecord] = []
        if can_structural:
            sat_recs: list[QueryClassRecord] = []
            for cand in index.classes_by_fqn.values():
                if cand.fqn == cls_rec.fqn:
                    continue
                if any(raw.split("[", 1)[0].rsplit(".", 1)[-1] == "Protocol" for raw in cand.raw_bases):
                    continue
                cand_all, cand_methods = _mro_members(cand.fqn)
                if req_all.issubset(cand_all) and req_methods.issubset(cand_methods):
                    sat_recs.append(cand)
            sat_fqns = frozenset(r.fqn for r in sat_recs)
            structural_roots = [
                r
                for r in sat_recs
                if not any(anc in sat_fqns for anc in index.c3_mro(r.fqn)[1:])
            ]

        if len(structural_roots) > 1:
            continue
        if len(structural_roots) == 1:
            owner_rec = structural_roots[0]
            if is_proto and _owner_wraps_protocol(index, owner_rec.fqn, cls_rec.short_name):
                continue
            owner_mod = owner_rec.owner_module
            contract_mod = cls_rec.owner_module
            drop_owner_edge = (
                owner_mod != contract_mod
                and imported_module_counts.get((owner_mod, contract_mod), 0) == 1
                and owner_mod in importers_by_fqn.get(cls_rec.fqn, ())
            )
            importers = set(importers_by_fqn.get(cls_rec.fqn, ()))
            importers.add(contract_mod)
            blocked = False
            for imp_mod in importers:
                if imp_mod == owner_mod:
                    continue
                if owner_rec.short_name in bound_names_by_module.get(imp_mod, ()):
                    if imp_mod not in importers_by_fqn.get(owner_rec.fqn, ()):
                        blocked = True
                        break
                elif _module_reaches_ignoring_edge(
                    imports_by_module,
                    owner_mod,
                    imp_mod,
                    ignored_source=owner_mod if drop_owner_edge else "",
                    ignored_dest=contract_mod if drop_owner_edge else "",
                ):
                    blocked = True
                    break
            if blocked:
                continue
            _append_phantom_row("single_owner", owner_rec.fqn, same_file=(owner_mod == contract_mod))
            continue

        # 0-subclass, 0-satisfier typing-only phantom handle -> `Any` + `cast()` unwrap.
        # Never emit 0-subclass referenced Protocol/ABC handles that lack a concrete
        # covering owner: those include foreign-boundary Protocols (torch/vLLM/HF), and
        # collapsing them would erase nominal contracts into `typing.Any` (76951).
        continue

    rows.sort(
        key=lambda row: (
            0 if row.resolution_kind == "dead" else (1 if row.resolution_kind == "single_owner" else 2),
            row.estimated_net_loc,
            row.cls_fqn,
        )
    )
    return rows


def _mro_dataclass_field_map(
    index: RepositoryQueryIndex,
    fqn: str,
) -> dict[str, tuple[bool, str]]:
    """Return `{field_name: (has_default, normalized_type)}` along `fqn`'s MRO."""
    fields_map: dict[str, tuple[bool, str]] = {}
    for anc_fqn in reversed(index.c3_mro(fqn)):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        for fname, ftype, default_text in anc.dataclass_fields:
            fields_map[fname] = (bool(default_text), normalize_type_annotation_text(ftype))
    return fields_map


def _mro_member_names(index: RepositoryQueryIndex, fqn: str) -> frozenset[str]:
    names: set[str] = set()
    for anc_fqn in index.c3_mro(fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        for member in anc.members:
            names.add(member[0])
    return frozenset(names)


def _mro_non_init_callable_names(index: RepositoryQueryIndex, fqn: str) -> frozenset[str]:
    names: set[str] = set()
    for anc_fqn in index.c3_mro(fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        for member in anc.members:
            if member[5] and member[0] not in _BOILERPLATE_DUNDER_MEMBERS:
                names.add(member[0])
    return frozenset(names)


def _hollow_subclass_config_signature(
    sub_rec: QueryClassRecord,
) -> tuple[str, ...] | None:
    """Return sorted config-override names when `sub_rec` is a hollow config-only leaf, else None."""
    if sub_rec.is_dataclass_class or sub_rec.is_abstract or sub_rec.decorator_names:
        return None
    if not sub_rec.members:
        return None
    keys: list[str] = []
    method_count = 0
    for name, kind, _line, decl_text, is_abs, is_callable in sub_rec.members:
        if is_abs:
            return None
        if is_callable:
            if kind not in ("property", "method") or name.startswith("__"):
                return None
            method_count += 1
            if method_count > 1:
                return None
            keys.append(name)
        else:
            if kind not in ("attr", "classvar") or "=" not in decl_text:
                return None
            keys.append(name)
    if not keys:
        return None
    return tuple(sorted(keys))


def _load_class_nodes_by_line(
    file_path: Path | str,
    cache: dict[str, tuple[str, dict[int, ast.ClassDef]]],
) -> tuple[str, dict[int, ast.ClassDef]]:
    key = str(file_path)
    cached = cache.get(key)
    if cached is not None:
        return cached
    session = _ACTIVE_LEVERAGE_AST_SESSION.get()
    if session is not None:
        class_cache = session[1]
        session_hit = class_cache.get(key)
        if session_hit is not None:
            cache[key] = session_hit
            return session_hit
    parsed = _parse_module_source_safe(file_path)
    if parsed is None:
        result: tuple[str, dict[int, ast.ClassDef]] = ("", {})
    else:
        source, tree = parsed
        result = (source, _class_defs_by_line(tree))
    if session is not None:
        session[1][key] = result
    cache[key] = result
    return result


def _load_parsed_module_with_classes(
    file_path: Path | str,
    cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None],
) -> tuple[str, ast.Module, dict[int, ast.ClassDef]] | None:
    key = str(file_path)
    if key in cache:
        return cache[key]
    parsed = _parse_module_source_safe(file_path)
    if parsed is None:
        cache[key] = None
        return None
    source, tree = parsed
    by_line = top_level_class_defs_by_line(tree)
    result = (source, tree, by_line)
    cache[key] = result
    return result


def _find_namespace_class_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[NamespaceClassCollapseRow]:
    """Find preflight-viable stateless namespace-bag classes collapsible into module functions."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)

    mod_by_name: dict[str, QueryModuleRecord] = {mod.import_name: mod for mod in index.modules}
    importers_by_module: dict[str, set[str]] = {}
    importers_by_symbol_fqn: dict[str, set[str]] = {}
    for mod in index.modules:
        for imported_mod in mod.all_internal_imports:
            importers_by_module.setdefault(imported_mod, set()).add(mod.import_name)
        for _local_name, target_fqn in mod.top_import_bindings:
            importers_by_symbol_fqn.setdefault(target_fqn, set()).add(mod.import_name)

    parsed_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None] = {}
    rows: list[NamespaceClassCollapseRow] = []

    for cls_rec in index.classes_by_fqn.values():
        if "." in cls_rec.local_qualname:
            continue
        if cls_rec.resolved_bases or any(base != "object" for base in cls_rec.raw_bases):
            continue
        if index.all_subclasses(cls_rec.fqn):
            continue
        if cls_rec.fqn in sibling_used_fqns or cls_rec.short_name in sibling_used_names:
            continue
        if _class_has_non_collapsible_ancestor(index, cls_rec):
            continue
        if cls_rec.is_dataclass_class and cls_rec.dataclass_fields:
            continue
        if any(dec.rsplit(".", 1)[-1] != "dataclass" for dec in cls_rec.decorator_names):
            continue
        if not any(m[5] for m in cls_rec.members):
            continue
        if any(m[0].startswith("__") and m[0].endswith("__") and m[5] for m in cls_rec.members):
            continue

        abs_path = str(index.module_source_path(cls_rec.owner_module))
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue

        loaded = _load_parsed_module_with_classes(abs_path, parsed_cache)
        if loaded is None:
            continue
        src_text, tree, by_line = loaded
        cls_node = by_line.get(cls_rec.start_line)
        if cls_node is None:
            continue

        inspection = inspect_namespace_class_node(cls_node)
        if not inspection.ok:
            continue
        own_names = frozenset(m.name for m in inspection.members)
        if not namespace_class_refs_are_safe(
            tree,
            src_text,
            class_name=cls_rec.short_name,
            local_names=frozenset({cls_rec.short_name}),
            module_aliases=frozenset(),
            own_member_names=own_names,
            excluded_node_ids=frozenset({id(cls_node)}),
        ):
            continue

        # Check all in-repo modules that import this class or its defining module.
        candidate_importers = set(importers_by_symbol_fqn.get(cls_rec.fqn, ())) | set(
            importers_by_module.get(cls_rec.owner_module, ())
        )
        candidate_importers.discard(cls_rec.owner_module)
        safe = True
        reexported_by: set[str] = set()
        for imp_mod_name in candidate_importers:
            imp_mod = mod_by_name.get(imp_mod_name)
            if imp_mod is None:
                continue
            imp_loaded = _load_parsed_module_with_classes(imp_mod.source_path, parsed_cache)
            if imp_loaded is None:
                safe = False
                break
            imp_src, imp_tree, _imp_classes = imp_loaded
            if cls_rec.short_name not in imp_src:
                continue
            mod_bindings = collect_module_namespace_class_bindings(
                imp_tree,
                module_name=imp_mod.import_name,
                file_path=imp_mod.source_path,
                source_module=cls_rec.owner_module,
                class_name=cls_rec.short_name,
            )
            if mod_bindings.refusal:
                safe = False
                break
            if mod_bindings.local_names:
                reexported_by.add(imp_mod.import_name)
            if mod_bindings.local_names or mod_bindings.module_aliases:
                if not namespace_class_refs_are_safe(
                    imp_tree,
                    imp_src,
                    class_name=cls_rec.short_name,
                    local_names=mod_bindings.local_names,
                    module_aliases=mod_bindings.module_aliases,
                    own_member_names=own_names,
                ):
                    safe = False
                    break
        if not safe:
            continue
        if any(
            importers_by_symbol_fqn.get(f"{reexp_mod}.{cls_rec.short_name}")
            for reexp_mod in reexported_by
        ):
            continue

        stripped_decorators = sum(len(m.strip_decorator_lines) for m in inspection.members)
        est_deleted_loc = max(2 + stripped_decorators + (1 if inspection.is_dataclass else 0), 3)
        rows.append(
            NamespaceClassCollapseRow(
                location=f"{rel}:{cls_rec.start_line}",
                estimated_net_loc=-est_deleted_loc,
                net_classes=-1,
                cls_fqn=cls_rec.fqn,
                local_qualname=cls_rec.local_qualname,
                file_path=abs_path,
                command=(
                    f"nra codemod collapse-namespace-class --root {index.root} "
                    f"{rel} {cls_rec.local_qualname}"
                ),
                method_count=inspection.method_count,
                constant_count=inspection.constant_count,
            )
        )
    rows.sort(key=lambda row: (row.estimated_net_loc, -row.method_count, row.cls_fqn))
    return rows


def _find_hollow_subclass_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[HollowSubclassCollapseRow]:
    """Find non-family, non-dataclass bases with >= 2 preflight-viable hollow leaf subclasses."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)

    # Track FQNs appearing in non-call contexts (type annotations / bare runtime refs / bases),
    # direct instantiation calls, and `__subclasses__()` introspection receivers.
    non_call_ref_fqns: set[str] = set()
    for _path, refs in index.references_by_path.items():
        for sym_fqn, _line, _scope, kind, _ctx in refs:
            if kind != "call":
                non_call_ref_fqns.add(sym_fqn)

    constructed_fqns: set[str] = set()
    for mod in index.modules:
        for constructed_fqn, *_rest in mod.constructions:
            constructed_fqns.add(constructed_fqn)
    direct_called_names: set[str] = set()
    subclasses_dunder_receivers: set[str] = set()
    for calls in index.call_sites_by_path.values():
        for callee_leaf, dotted, _line, scope, _depth, _expr in calls:
            if callee_leaf == "__subclasses__" or dotted.endswith(".__subclasses__"):
                if dotted and "." in dotted:
                    subclasses_dunder_receivers.add(dotted.split(".", 1)[0])
                if scope:
                    subclasses_dunder_receivers.add(scope.rsplit(".", 1)[0])
                    subclasses_dunder_receivers.add(scope.rsplit(".", 1)[-1])
            elif callee_leaf:
                direct_called_names.add(callee_leaf)

    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[HollowSubclassCollapseRow] = []
    for base_rec in index.classes_by_fqn.values():
        if base_rec.is_dataclass_class or _class_has_non_collapsible_ancestor(index, base_rec):
            continue
        if any(member[0] in ("__init__", "__init_subclass__") and member[5] for member in base_rec.members):
            continue
        # Classmethod/staticmethod-only namespaces are never instantiated.
        base_callables = [m for m in base_rec.members if m[5]]
        if base_callables and all(m[1] in ("classmethod", "staticmethod") for m in base_callables):
            continue
        base_mro = index.c3_mro(base_rec.fqn)
        if any(
            (anc := index.classes_by_fqn.get(anc_fqn)) is not None
            and (
                any(m[0] == "__init_subclass__" and m[5] for m in anc.members)
                or anc.short_name in subclasses_dunder_receivers
                or anc.fqn in subclasses_dunder_receivers
            )
            for anc_fqn in base_mro
        ):
            continue
        base_rel = index.relpath(index.module_source_path(base_rec.owner_module))
        if subtrees and not matches_subtrees(base_rel, subtrees):
            continue
        by_signature: dict[tuple[str, ...], list[QueryClassRecord]] = {}
        for sub_rec in index.all_subclasses(base_rec.fqn):
            if (
                len(sub_rec.raw_bases) != 1
                or len(sub_rec.resolved_bases) != 1
                or sub_rec.resolved_bases[0] != base_rec.fqn
            ):
                continue
            if (
                index.all_subclasses(sub_rec.fqn)
                or sub_rec.fqn in sibling_used_fqns
                or sub_rec.short_name in sibling_used_names
            ):
                continue
            if _class_has_non_collapsible_ancestor(index, sub_rec):
                continue
            if sub_rec.fqn in non_call_ref_fqns:
                continue
            if sub_rec.fqn not in constructed_fqns and sub_rec.short_name not in direct_called_names:
                continue
            sig = _hollow_subclass_config_signature(sub_rec)
            if sig is None:
                continue
            sub_path = index.module_source_path(sub_rec.owner_module)
            src_text, by_line = _load_class_nodes_by_line(sub_path, ast_cache)
            cls_node = by_line.get(sub_rec.start_line)
            if cls_node is None or not is_hollow_subclass_ast_compatible(cls_node, src_text):
                continue
            by_signature.setdefault(sig, []).append(sub_rec)
        if not any(len(subs) >= 2 for subs in by_signature.values()):
            continue
        # Confirm no class body in `base_rec`'s MRO calls `.__subclasses__()`.
        uses_subclasses = False
        for anc_fqn in base_mro:
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is None:
                continue
            anc_path = index.module_source_path(anc.owner_module)
            _anc_src, anc_nodes = _load_class_nodes_by_line(anc_path, ast_cache)
            anc_cls_node = anc_nodes.get(anc.start_line)
            if anc_cls_node is not None and _node_accesses_subclasses_dunder(anc_cls_node):
                uses_subclasses = True
                break
        if uses_subclasses:
            continue
        for _sig, hollow_subs in by_signature.items():
            if len(hollow_subs) < 2:
                continue
            hollow_subs.sort(key=lambda r: r.fqn)
            base_abs = str(index.module_source_path(base_rec.owner_module))
            target_specs = tuple(
                f"{index.module_source_path(sub.owner_module)}:{sub.local_qualname}"
                for sub in hollow_subs
            )
            est_deleted_loc = sum(max(sub.stop_line - sub.start_line + 1, 2) for sub in hollow_subs)
            rel_targets = " ".join(
                f"{index.relpath(index.module_source_path(sub.owner_module))}:{sub.local_qualname}"
                for sub in hollow_subs[:4]
            )
            rows.append(
                HollowSubclassCollapseRow(
                    location=f"{base_rel}:{base_rec.start_line}",
                    estimated_net_loc=-max(est_deleted_loc - 3, 2),
                    net_classes=-len(hollow_subs),
                    cls_fqn=base_rec.fqn,
                    local_qualname=base_rec.local_qualname,
                    file_path=base_abs,
                    command=(
                        f"nra codemod collapse-hollow-subclasses --root {index.root} "
                        f"{base_rel} {base_rec.local_qualname} --targets {rel_targets}"
                    ),
                    target_specs=target_specs,
                    subclass_count=len(hollow_subs),
                )
            )
    rows.sort(key=lambda row: (row.net_classes, row.estimated_net_loc, row.cls_fqn))
    return rows


_ENUM_PUSH_BASE_NAMES: frozenset[str] = frozenset(
    {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag", "ReprEnum"}
)
_HOLLOW_ENUM_EXCLUDED_BASES: frozenset[str] = (
    _NON_COLLAPSIBLE_BASE_NAMES - {DeclaredFamily.__name__}
)
_DECLARED_FAMILY_BLOCKING_CALLS: frozenset[str] = frozenset(
    {
        "member_named",
        "members",
        "members_with",
        "declared_name",
        "declared_names",
        "decode",
        "encode",
        "lookup",
        "by_name",
    }
)


def _find_hollow_enum_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[HollowEnumCollapseRow]:
    """Find stateless hollow subclass hierarchies collapsible into one `Enum` owner (P158)."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    subclasses_dunder_receivers: set[str] = set()
    df_api_receivers: set[str] = set()
    for calls in index.call_sites_by_path.values():
        for callee_leaf, dotted, _line, scope, _depth, _expr in calls:
            if callee_leaf == "__subclasses__" or dotted.endswith(".__subclasses__"):
                if dotted and "." in dotted:
                    subclasses_dunder_receivers.add(dotted.split(".", 1)[0])
                if scope:
                    subclasses_dunder_receivers.add(scope.rsplit(".", 1)[0])
                    subclasses_dunder_receivers.add(scope.rsplit(".", 1)[-1])
            elif callee_leaf in _DECLARED_FAMILY_BLOCKING_CALLS:
                if "." in dotted:
                    df_api_receivers.add(dotted.split(".", 1)[0])

    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[HollowEnumCollapseRow] = []
    for base_rec in index.classes_by_fqn.values():
        if base_rec.is_dataclass_class:
            continue
        base_rel = index.relpath(index.module_source_path(base_rec.owner_module))
        if subtrees and not matches_subtrees(base_rel, subtrees):
            continue
        base_mro = index.c3_mro(base_rec.fqn)
        uses_df = False
        blocked_anc = False
        for anc_fqn in base_mro:
            anc_leaf = anc_fqn.rsplit(".", 1)[-1]
            if anc_leaf == DeclaredFamily.__name__:
                uses_df = True
                continue
            if anc_leaf in _HOLLOW_ENUM_EXCLUDED_BASES:
                blocked_anc = True
                break
            anc_rec = index.classes_by_fqn.get(anc_fqn)
            if anc_rec is not None:
                if any(
                    m[0] in ("__init_subclass__", *(_REGISTRATION_AUTHORITY_MEMBERS)) and m[5]
                    for m in anc_rec.members
                ):
                    blocked_anc = True
                    break
                if anc_rec.short_name in subclasses_dunder_receivers or anc_rec.fqn in subclasses_dunder_receivers:
                    blocked_anc = True
                    break
                for raw_base in anc_rec.raw_bases:
                    rleaf = raw_base.rsplit(".", 1)[-1]
                    if rleaf == DeclaredFamily.__name__:
                        uses_df = True
                    elif rleaf in _HOLLOW_ENUM_EXCLUDED_BASES:
                        blocked_anc = True
                        break
                if blocked_anc:
                    break
        if blocked_anc:
            continue
        if base_rec.is_nominal_family and not uses_df:
            continue
        if uses_df and base_rec.short_name in df_api_receivers:
            continue
        if base_rec.short_name in subclasses_dunder_receivers or base_rec.fqn in subclasses_dunder_receivers:
            continue
        direct_subs = sorted(
            index.direct_subclasses.get(base_rec.fqn, ()),
            key=lambda r: r.fqn,
        )
        if len(direct_subs) < 2:
            continue
        leaf_recs: list[QueryClassRecord] = []
        all_leaves_ok = True
        for sub_rec in direct_subs:
            sub_fqn = sub_rec.fqn
            if sub_rec.is_dataclass_class:
                all_leaves_ok = False
                break
            if index.direct_subclasses.get(sub_fqn):
                all_leaves_ok = False
                break
            if sub_fqn in sibling_used_fqns or sub_rec.short_name in sibling_used_names:
                all_leaves_ok = False
                break
            if uses_df and sub_rec.short_name in df_api_receivers:
                all_leaves_ok = False
                break
            leaf_recs.append(sub_rec)
        if not all_leaves_ok or len(leaf_recs) < 2:
            continue

        base_abs = str(index.module_source_path(base_rec.owner_module))
        base_src, base_nodes = _load_class_nodes_by_line(Path(base_abs), ast_cache)
        base_node = base_nodes.get(base_rec.start_line)
        if base_node is None:
            continue
        leaf_pairs: list[tuple[ast.ClassDef, str]] = []
        for sub_rec in leaf_recs:
            sub_abs = str(index.module_source_path(sub_rec.owner_module))
            sub_src, sub_nodes = _load_class_nodes_by_line(Path(sub_abs), ast_cache)
            sub_node = sub_nodes.get(sub_rec.start_line)
            if sub_node is None:
                all_leaves_ok = False
                break
            leaf_pairs.append((sub_node, sub_src))
        if not all_leaves_ok:
            continue
        if not is_stateless_hollow_enum_candidate_ast(base_node, base_src, leaf_pairs):
            continue

        target_specs = tuple(
            f"{index.module_source_path(sub.owner_module)}:{sub.local_qualname}"
            for sub in leaf_recs
        )
        est_deleted_loc = sum(max(sub.stop_line - sub.start_line + 1, 2) for sub in leaf_recs)
        rows.append(
            HollowEnumCollapseRow(
                location=f"{base_rel}:{base_rec.start_line}",
                estimated_net_loc=-max(est_deleted_loc + len(leaf_recs) - 4, 2),
                net_classes=-len(leaf_recs),
                cls_fqn=base_rec.fqn,
                local_qualname=base_rec.local_qualname,
                file_path=base_abs,
                command=(
                    f"nra codemod collapse-hollow-to-enum --root {index.root} "
                    f"{base_rel} {base_rec.local_qualname}"
                ),
                target_specs=target_specs,
                subclass_count=len(leaf_recs),
            )
        )
    rows.sort(key=lambda row: (row.net_classes, row.estimated_net_loc, row.cls_fqn))
    return rows


def _find_stateful_leaf_enum_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
    *,
    excluded_base_fqns: frozenset[str] = frozenset(),
) -> list[StatefulLeafEnumCollapseRow]:
    """Find stateful thin-leaf dataclass hierarchies collapsible into one owner + `Enum` tag."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    subclasses_dunder_receivers: set[str] = set()
    df_api_receivers: set[str] = set()
    for calls in index.call_sites_by_path.values():
        for callee_leaf, dotted, _line, scope, _depth, _expr in calls:
            if callee_leaf == "__subclasses__" or dotted.endswith(".__subclasses__"):
                if dotted and "." in dotted:
                    subclasses_dunder_receivers.add(dotted.split(".", 1)[0])
                if scope:
                    subclasses_dunder_receivers.add(scope.rsplit(".", 1)[0])
                    subclasses_dunder_receivers.add(scope.rsplit(".", 1)[-1])
            elif callee_leaf in _DECLARED_FAMILY_BLOCKING_CALLS:
                if "." in dotted:
                    df_api_receivers.add(dotted.split(".", 1)[0])

    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[StatefulLeafEnumCollapseRow] = []
    for base_rec in index.classes_by_fqn.values():
        if base_rec.fqn in excluded_base_fqns:
            continue
        base_rel = index.relpath(index.module_source_path(base_rec.owner_module))
        if subtrees and not matches_subtrees(base_rel, subtrees):
            continue
        base_mro = index.c3_mro(base_rec.fqn)
        uses_df = False
        blocked_anc = False
        for anc_fqn in base_mro:
            anc_leaf = anc_fqn.rsplit(".", 1)[-1]
            if anc_leaf == DeclaredFamily.__name__:
                uses_df = True
                continue
            if anc_leaf in _HOLLOW_ENUM_EXCLUDED_BASES:
                blocked_anc = True
                break
            anc_rec = index.classes_by_fqn.get(anc_fqn)
            if anc_rec is not None:
                anc_is_df = anc_rec.short_name == DeclaredFamily.__name__ or any(
                    rb.rsplit(".", 1)[-1] == DeclaredFamily.__name__ for rb in anc_rec.raw_bases
                )
                if anc_is_df:
                    uses_df = True
                elif any(
                    m[0] in ("__init_subclass__", *(_REGISTRATION_AUTHORITY_MEMBERS)) and m[5]
                    for m in anc_rec.members
                ):
                    blocked_anc = True
                    break
                for raw_base in anc_rec.raw_bases:
                    rleaf = raw_base.rsplit(".", 1)[-1]
                    if rleaf == DeclaredFamily.__name__:
                        uses_df = True
                    elif rleaf in _HOLLOW_ENUM_EXCLUDED_BASES:
                        blocked_anc = True
                        break
                if blocked_anc:
                    break
        if blocked_anc:
            continue
        if base_rec.fqn in subclasses_dunder_receivers or base_rec.short_name in subclasses_dunder_receivers:
            continue
        direct_subs = sorted(
            index.direct_subclasses.get(base_rec.fqn, ()),
            key=lambda r: r.fqn,
        )
        if len(direct_subs) < 2:
            continue
        base_uses_df_api = uses_df and (
            base_rec.short_name in df_api_receivers or base_rec.fqn in df_api_receivers
        )
        candidate_recs: list[QueryClassRecord] = []
        has_df_api_leaf = False
        for sub_rec in direct_subs:
            if index.direct_subclasses.get(sub_rec.fqn):
                continue
            if sub_rec.fqn in sibling_used_fqns:
                continue
            if uses_df and sub_rec.short_name in df_api_receivers:
                has_df_api_leaf = True
            candidate_recs.append(sub_rec)
        if len(candidate_recs) < 2:
            continue

        base_abs = str(index.module_source_path(base_rec.owner_module))
        base_src, base_nodes = _load_class_nodes_by_line(Path(base_abs), ast_cache)
        base_node = base_nodes.get(base_rec.start_line)
        if base_node is None:
            continue
        loaded_recs: list[QueryClassRecord] = []
        leaf_pairs: list[tuple[ast.ClassDef, str]] = []
        for sub_rec in candidate_recs:
            sub_abs = str(index.module_source_path(sub_rec.owner_module))
            sub_src, sub_nodes = _load_class_nodes_by_line(Path(sub_abs), ast_cache)
            sub_node = sub_nodes.get(sub_rec.start_line)
            if sub_node is None:
                continue
            loaded_recs.append(sub_rec)
            leaf_pairs.append((sub_node, sub_src))
        qualifying_indices, has_trivial_methods = partition_stateful_thin_leaf_candidates_ast(
            base_node, base_src, leaf_pairs
        )
        if len(qualifying_indices) < 2:
            continue
        leaf_recs = [loaded_recs[i] for i in qualifying_indices]
        is_full_family = len(leaf_recs) == len(direct_subs)
        uses_df_api = base_uses_df_api or has_df_api_leaf
        is_executable = not uses_df_api
        rel_target_specs = tuple(
            f"{index.relpath(index.module_source_path(sub.owner_module))}:{sub.local_qualname}"
            for sub in leaf_recs
        )
        if is_executable:
            if is_full_family:
                cmd = (
                    f"nra codemod collapse-stateful-leaves-to-enum --root {index.root} "
                    f"{base_rel} {base_rec.local_qualname}"
                )
            else:
                targets_arg = " ".join(rel_target_specs)
                cmd = (
                    f"nra codemod collapse-stateful-leaves-to-enum --root {index.root} "
                    f"{base_rel} {base_rec.local_qualname} --targets {targets_arg}"
                )
        else:
            retained = len(direct_subs) - len(leaf_recs)
            suffix = f" (retaining {retained} rich/external subclass(es))" if retained else ""
            cmd = (
                f"# [needs design] collapse {len(leaf_recs)}/{len(direct_subs)} thin leaves under "
                f"{base_rec.local_qualname} into Enum-tagged owner{suffix}"
            )

        target_specs = tuple(
            f"{index.module_source_path(sub.owner_module)}:{sub.local_qualname}"
            for sub in leaf_recs
        )
        est_deleted_loc = sum(max(sub.stop_line - sub.start_line + 1, 2) for sub in leaf_recs)
        added_variant = 0 if is_full_family else 1
        rows.append(
            StatefulLeafEnumCollapseRow(
                location=f"{base_rel}:{base_rec.start_line}",
                estimated_net_loc=-max(est_deleted_loc - (4 if is_full_family else 8), 2),
                net_classes=-(len(leaf_recs) - added_variant),
                cls_fqn=base_rec.fqn,
                local_qualname=base_rec.local_qualname,
                file_path=base_abs,
                command=cmd,
                target_specs=target_specs,
                subclass_count=len(leaf_recs),
                total_subclass_count=len(direct_subs),
                executable=is_executable,
            )
        )
    rows.sort(key=lambda row: (row.net_classes, row.estimated_net_loc, row.cls_fqn))
    return rows


def _find_enum_switch_pushes(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[EnumSwitchPushRow]:
    """Find external enum switches (`if`/`elif`/`match`/dict facades) pushable onto their `Enum` owner."""
    del siblings
    enum_records: dict[str, tuple[QueryClassRecord, frozenset[str], str]] = {}
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    for cls_rec in index.classes_by_fqn.values():
        mro = index.c3_mro(cls_rec.fqn)
        is_enum = any(anc.rsplit(".", 1)[-1] in _ENUM_PUSH_BASE_NAMES for anc in mro) or any(
            b.rsplit(".", 1)[-1] in _ENUM_PUSH_BASE_NAMES for b in cls_rec.raw_bases
        )
        if not is_enum:
            continue
        enum_abs = str(index.module_source_path(cls_rec.owner_module))
        _src, nodes_by_line = _load_class_nodes_by_line(Path(enum_abs), ast_cache)
        enum_node = nodes_by_line.get(cls_rec.start_line)
        if enum_node is None:
            continue
        members = frozenset(_EnumMembersCollector().collect(enum_node))
        if len(members) < 2:
            continue
        enum_records[cls_rec.fqn] = (cls_rec, members, enum_abs)

    if not enum_records:
        return []

    # Map each referenced Enum FQN to consumer module paths mentioning it.
    consumers_by_enum: dict[str, set[str]] = {}
    for rel_path, refs in index.references_by_path.items():
        if subtrees and not matches_subtrees(rel_path, subtrees):
            continue
        for sym_fqn, _line, _scope, _kind, _ctx in refs:
            if sym_fqn in enum_records:
                consumers_by_enum.setdefault(sym_fqn, set()).add(rel_path)

    # Also include same-file consumers of enums whose file matches `subtrees`.
    for enum_fqn, (enum_rec, _members, _enum_abs) in enum_records.items():
        enum_rel = index.relpath(index.module_source_path(enum_rec.owner_module))
        if not subtrees or matches_subtrees(enum_rel, subtrees):
            consumers_by_enum.setdefault(enum_fqn, set()).add(enum_rel)

    parsed_tree_cache: dict[str, tuple[str, ast.Module]] = {}
    rows: list[EnumSwitchPushRow] = []
    seen_keys: set[tuple[str, str, int]] = set()
    for enum_fqn, consumer_rels in sorted(consumers_by_enum.items()):
        enum_rec, valid_members, enum_abs = enum_records[enum_fqn]
        enum_rel = index.relpath(index.module_source_path(enum_rec.owner_module))
        enum_short = enum_rec.short_name
        for rel_path in sorted(consumer_rels):
            consumer_abs = str((index.root / rel_path).resolve())
            cached = parsed_tree_cache.get(consumer_abs)
            if cached is None:
                parsed_pair = _parse_module_source_safe(consumer_abs)
                if parsed_pair is None:
                    continue
                cached = parsed_pair
                parsed_tree_cache[consumer_abs] = cached
            c_src, c_tree = cached
            if enum_short not in c_src:
                continue
            skip_range = (
                (enum_rec.start_line, enum_rec.stop_line)
                if consumer_abs == enum_abs
                else None
            )
            leads = discover_pushable_enum_switches_in_module(
                c_tree,
                c_src,
                consumer_abs,
                enum_short,
                valid_members,
                skip_line_range=skip_range,
            )
            for lead in leads:
                key = (enum_fqn, consumer_abs, lead.start_line)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                rows.append(
                    EnumSwitchPushRow(
                        location=f"{rel_path}:{lead.start_line}",
                        estimated_net_loc=lead.estimated_net_loc,
                        net_classes=0,
                        command=(
                            f"nra codemod push-enum-switch --root {index.root} "
                            f"{enum_rel} {enum_rec.local_qualname} {rel_path} {lead.start_line}"
                        ),
                        enum_fqn=enum_fqn,
                        enum_local_qualname=enum_rec.local_qualname,
                        enum_file_path=enum_abs,
                        consumer_file_path=consumer_abs,
                        switch_line=lead.start_line,
                        mode=lead.switch_mode.label,
                        enclosing_name=f"{Path(rel_path).stem}:{lead.start_line}",
                    )
                )
    rows.sort(key=lambda row: (row.estimated_net_loc, row.enum_fqn, row.location))
    return rows




def _is_parallel_merge_subsumed(
    index: RepositoryQueryIndex,
    keep_rec: QueryClassRecord,
    dup_rec: QueryClassRecord,
    sibling_subclasses: frozenset[str],
) -> bool:
    if dup_rec.fqn == keep_rec.fqn:
        return False
    if index.all_subclasses(dup_rec.fqn) or dup_rec.fqn in sibling_subclasses:
        return False
    if _class_has_non_collapsible_ancestor(index, dup_rec):
        return False
    if keep_rec.is_dataclass_class != dup_rec.is_dataclass_class:
        return False
    keep_fields = _mro_dataclass_field_map(index, keep_rec.fqn)
    dup_fields = _mro_dataclass_field_map(index, dup_rec.fqn)
    if not keep_fields or not dup_fields:
        return False
    extra_on_dup = [fname for fname in dup_fields if fname not in keep_fields]
    if extra_on_dup:
        # Matches `MergeParallelClassesOperation._extract_absorbable_optional_fields`:
        # at most 2 defaulted optional fields on a dataclass duplicate can be absorbed onto `keep`.
        if not keep_rec.is_dataclass_class or len(extra_on_dup) > 2:
            return False
        if any(not dup_fields[fname][0] for fname in extra_on_dup):
            return False
    if any(
        not has_def and fname not in dup_fields
        for fname, (has_def, _keep_type) in keep_fields.items()
    ):
        return False
    for fname, (_dup_def, dup_type) in dup_fields.items():
        keep_entry = keep_fields.get(fname)
        if keep_entry is None:
            continue
        _keep_def, keep_type = keep_entry
        if dup_type and keep_type and dup_type != keep_type:
            return False
    keep_members = _mro_member_names(index, keep_rec.fqn)
    dup_methods = _mro_non_init_callable_names(index, dup_rec.fqn)
    return dup_methods.issubset(keep_members)



def _find_parallel_class_merges(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
    dto_overlaps: Sequence[DtoOverlapCluster],
    converter_chains: Sequence[ConverterChainRow],
) -> list[ParallelClassMergeRow]:
    """Find preflight-viable twin DTO / converter-chain parallel classes to merge."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)

    ref_counts: dict[str, int] = {}
    for _path, refs in index.references_by_path.items():
        for sym_name, *_rest in refs:
            ref_counts[sym_name] = ref_counts.get(sym_name, 0) + 1

    candidate_groups: list[tuple[float, tuple[str, ...]]] = []
    for dto in dto_overlaps:
        if len(dto.classes) >= 2:
            candidate_groups.append((dto.jaccard, dto.classes))
    for conv in converter_chains:
        src_rec = index.classes_by_fqn.get(conv.source_type)
        tgt_rec = index.classes_by_fqn.get(conv.target_type)
        if src_rec is not None and tgt_rec is not None:
            strict_subsumed = _is_parallel_merge_subsumed(index, tgt_rec, src_rec, sibling_used_fqns)
            candidate_groups.append((1.0 if strict_subsumed else 0.90, (conv.target_type, conv.source_type)))

    rows: list[ParallelClassMergeRow] = []
    claimed_drops: set[str] = set()
    for jaccard, group_fqns in candidate_groups:
        recs = [
            rec
            for fqn in group_fqns
            if (rec := index.classes_by_fqn.get(fqn)) is not None
        ]
        if len(recs) < 2:
            continue
        field_maps = {r.fqn: _mro_dataclass_field_map(index, r.fqn) for r in recs}
        # Rank potential canonical owners: most fields, then most references, then deterministic FQN
        recs.sort(
            key=lambda r: (
                -len(field_maps[r.fqn]),
                -ref_counts.get(r.short_name, 0),
                r.fqn,
            )
        )
        member_maps = {r.fqn: _mro_member_names(index, r.fqn) for r in recs}
        method_maps = {r.fqn: _mro_non_init_callable_names(index, r.fqn) for r in recs}
        non_collapsible = frozenset(
            r.fqn for r in recs if _class_has_non_collapsible_ancestor(index, r)
        )
        selected_pairs = select_schema_superset_dto_pairs(
            index=index,
            recs=recs,
            jaccard=jaccard,
            claimed_drops=claimed_drops,
            sibling_used_fqns=sibling_used_fqns,
            sibling_used_names=sibling_used_names,
            field_map_fn=field_maps,
            member_names_fn=member_maps,
            method_names_fn=method_maps,
            non_collapsible_fqns=non_collapsible,
        )
        for pair in selected_pairs:
            keep_rec = pair.keep_rec
            keep_rel = index.relpath(index.module_source_path(keep_rec.owner_module))
            if subtrees and not matches_subtrees(keep_rel, subtrees):
                continue
            drops = pair.drop_recs
            keep_abs = str(index.module_source_path(keep_rec.owner_module))
            drop_specs = tuple(
                f"{index.module_source_path(d.owner_module)}:{d.local_qualname}" for d in drops
            )
            rel_drops = " ".join(
                f"{index.relpath(index.module_source_path(d.owner_module))}:{d.local_qualname}"
                for d in drops
            )
            est_deleted_loc = sum(max(d.stop_line - d.start_line + 1, 3) for d in drops)
            rows.append(
                ParallelClassMergeRow(
                    location=f"{keep_rel}:{keep_rec.start_line}",
                    estimated_net_loc=-est_deleted_loc,
                    net_classes=-len(drops),
                    cls_fqn=keep_rec.fqn,
                    local_qualname=keep_rec.local_qualname,
                    file_path=keep_abs,
                    command=(
                        f"nra codemod merge-parallel-classes --root {index.root} "
                        f"--keep {keep_rel}:{keep_rec.local_qualname} --drop {rel_drops}"
                    ),
                    drop_specs=drop_specs,
                    drop_short_names=tuple(d.short_name for d in drops),
                    jaccard=pair.jaccard,
                )
            )
    rows.sort(key=lambda row: (row.estimated_net_loc, row.net_classes, row.cls_fqn))
    return rows


_SAFE_EXTERNAL_MARKER_BASES: frozenset[str] = frozenset(
    {"object", "ABC", "Generic", "Protocol"}
)


def _class_has_opaque_external_base(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
) -> bool:
    """True when `cls_rec` or a scanned ancestor inherits an unscanned external base (e.g. `nn.Module`)."""
    for anc_fqn in index.c3_mro(cls_rec.fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            tail = anc_fqn.rsplit(".", 1)[-1].split("[", 1)[0]
            if tail and tail not in _SAFE_EXTERNAL_MARKER_BASES:
                return True
            continue
        for raw_base, res_base in zip(anc.raw_bases, anc.resolved_bases):
            if res_base in index.classes_by_fqn:
                continue
            tail = raw_base.rsplit(".", 1)[-1].split("[", 1)[0]
            if tail and tail not in _SAFE_EXTERNAL_MARKER_BASES:
                return True
        if len(anc.raw_bases) > len(anc.resolved_bases):
            for raw_base in anc.raw_bases[len(anc.resolved_bases) :]:
                tail = raw_base.rsplit(".", 1)[-1].split("[", 1)[0]
                if tail and tail not in _SAFE_EXTERNAL_MARKER_BASES:
                    return True
    return False


def _is_plain_alias_forwarder_ast(
    cls_node: ast.ClassDef,
    method_name: str,
    target_method: str,
) -> bool:
    """True only when `method_name` is a 1:1 pass-through forwarder to `self.<target_method>`."""
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == method_name:
            fn_node = stmt
            break
    if fn_node is None:
        return False
    is_classmethod = False
    is_property = False
    for dec in fn_node.decorator_list:
        dec_name = dec.id if isinstance(dec, ast.Name) else (dec.attr if isinstance(dec, ast.Attribute) else "")
        if dec_name == "classmethod":
            is_classmethod = True
        elif dec_name == "property":
            is_property = True
        else:
            return False
    if is_classmethod and is_property:
        return False
    args = fn_node.args
    if args.vararg or args.kwarg or args.posonlyargs or not args.args:
        return False
    body = [
        stmt
        for stmt in fn_node.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    if len(body) != 1:
        return False
    stmt = body[0]
    value = stmt.value if isinstance(stmt, (ast.Return, ast.Expr)) else None
    if isinstance(fn_node, ast.AsyncFunctionDef):
        value = value.value if isinstance(value, ast.Await) else None
    if value is None:
        return False
    self_name = args.args[0].arg
    if is_property:
        if len(args.args) != 1 or args.kwonlyargs:
            return False
        match value:
            case ast.Attribute(value=ast.Name(id=recv), attr=attr) if (
                recv == self_name and attr == target_method
            ):
                return True
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=recv), attr=attr),
                args=[],
                keywords=[],
            ) if recv == self_name and attr == target_method:
                return True
        return False
    if not isinstance(value, ast.Call):
        return False
    match value.func:
        case ast.Attribute(value=ast.Name(id=recv), attr=attr) if (
            recv == self_name and attr == target_method
        ):
            pass
        case _:
            return False
    param_names = [a.arg for a in (*args.args[1:], *args.kwonlyargs)]
    param_set = set(param_names)
    forwarded_names: list[str] = []
    for call_arg in value.args:
        if not isinstance(call_arg, ast.Name) or call_arg.id not in param_set:
            return False
        forwarded_names.append(call_arg.id)
    for kw in value.keywords:
        if kw.arg is None or not isinstance(kw.value, ast.Name) or kw.value.id not in param_set:
            return False
        forwarded_names.append(kw.value.id)
    # Require strict 1:1 parameter pass-through (no extra computed args, no repeated or dropped params).
    return len(forwarded_names) == len(param_names) and len(set(forwarded_names)) == len(param_names)


def _find_pure_forwarders(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[PureForwarderRow]:
    """Find non-overriding pure 1:1 alias forwarding methods eligible for `inline-forwarder`."""
    symbol_loc_by_key: dict[tuple[str, str], tuple[int, int]] = {}
    for mod in index.modules:
        for sym in mod.symbols:
            symbol_loc_by_key[(mod.import_name, sym.local_qualname)] = (
                sym.start_line,
                max(sym.stop_line - sym.start_line + 1, 2),
            )
    sibling_overridden: dict[tuple[str, str], bool] = {}
    for sib in siblings:
        for sib_cls in sib.classes_by_fqn.values():
            sib_mro = sib.c3_mro(sib_cls.fqn)
            mro_member_owners: dict[str, set[str]] = {}
            for mro_fqn in sib_mro:
                mro_rec = sib.classes_by_fqn.get(mro_fqn)
                if mro_rec is None:
                    continue
                for member in mro_rec.members:
                    mro_member_owners.setdefault(member[0], set()).add(mro_fqn)
            for base in sib_cls.resolved_bases:
                for name, owners in mro_member_owners.items():
                    if any(owner != base for owner in owners):
                        sibling_overridden[(base, name)] = True

    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[PureForwarderRow] = []
    for func_fqn, (target_method, fallback) in index.answered_from.items():
        if fallback != "no fallback (an alias)" or "." not in func_fqn:
            continue
        cls_fqn, method_name = func_fqn.rsplit(".", 1)
        if method_name.startswith("__"):
            continue
        cls_rec = index.classes_by_fqn.get(cls_fqn)
        if cls_rec is None:
            continue
        if index.method_owner(cls_fqn, method_name, skip_self=True) is not None:
            continue
        if _class_has_opaque_external_base(index, cls_rec):
            continue
        if sibling_overridden.get((cls_fqn, method_name), False):
            continue
        has_competing_mro_decl = False
        for sub in index.all_subclasses(cls_fqn):
            for anc_fqn in index.c3_mro(sub.fqn):
                if anc_fqn == cls_fqn:
                    continue
                anc_rec = index.classes_by_fqn.get(anc_fqn)
                if anc_rec is not None and any(
                    member[0] == method_name for member in anc_rec.members
                ):
                    has_competing_mro_decl = True
                    break
            if has_competing_mro_decl:
                break
        if has_competing_mro_decl:
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        _src_text, by_line = _load_class_nodes_by_line(abs_path, ast_cache)
        cls_node = by_line.get(cls_rec.start_line)
        if cls_node is None or not _is_plain_alias_forwarder_ast(cls_node, method_name, target_method):
            continue
        method_qual = f"{cls_rec.local_qualname}.{method_name}"
        start_line, method_loc = symbol_loc_by_key.get(
            (cls_rec.owner_module, method_qual), (cls_rec.start_line, 3)
        )
        rows.append(
            PureForwarderRow(
                location=f"{rel}:{start_line}",
                estimated_net_loc=-method_loc,
                net_classes=0,
                cls_fqn=cls_fqn,
                local_qualname=cls_rec.local_qualname,
                file_path=abs_path,
                command=(
                    f"nra codemod inline-forwarder --root {index.root} "
                    f"{rel} {cls_rec.local_qualname} {method_name}"
                ),
                method_name=method_name,
                target_method=target_method,
            )
        )
    rows.sort(key=lambda row: (row.estimated_net_loc, row.cls_fqn, row.method_name))
    return rows


@dataclass(frozen=True)
class BypassLeaf(QueryPayload):
    leaf: str
    location: str
    bypasses: tuple[str, ...]


_THIN_LEAF_MAX_LOC = 15
_CLASS_DENSE_MIN_CLASSES = 25
_CLASS_DENSE_MAX_AVG_LOC = 35.0
_ARCH_GENERATOR_MIN_LOC = 150
_ARCH_CROSS_LAYER_MIN_LOC = 100
_ARCH_FAMILY_MIN_THIN_LEAVES = 6
_ARCH_FAMILY_MIN_THIN_LOC = 120
_ARCH_FAMILY_MIN_DUP_METHODS = 4


@dataclass(frozen=True, kw_only=True)
class _NominalLeafSplit(QueryPayload):
    """Thin-leaf nominal-use split shared by class-family generators and bypass roots."""

    zero_nominal_leaf_count: int = 0
    zero_nominal_leaf_loc: int = 0
    nominal_contract_leaf_count: int = 0
    strict_nominal_leaf_count: int = 0


@dataclass(frozen=True)
class ArchitecturalGeneratorRow(_NominalLeafSplit, _ProposedDesignMixin):
    """Rolled-up high-LOC architectural lever across a subsystem, cross-layer axis, or class family."""

    axis: str
    label: str
    estimated_loc: int
    item_count: int
    class_count: int
    breakdown: str
    next_command: str


@dataclass(frozen=True)
class BypassRoot(_NominalLeafSplit):
    base: str
    leaves: tuple[BypassLeaf, ...]
    subclass_count: int = 0
    total_subclass_loc: int = 0
    thin_leaf_count: int = 0
    thin_leaf_loc: int = 0
    dup_method_copies: int = 0

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {"leaf_pairs": len(self.leaves)}


_PARALLEL_CONCEPT_SUFFIXES: tuple[str, ...] = (
    "CliCommand",
    "Command",
    "Options",
    "Result",
    "Tool",
    "Wire",
    "Payload",
    "Record",
    "Request",
    "Response",
    "Member",
    "Args",
    "Event",
    "Spec",
    "Config",
    "State",
    "Entry",
    "Row",
    "Model",
)
_PARALLEL_HIERARCHY_MIN_PAIRS = 5
_PARALLEL_HIERARCHY_MIN_LOC = 60
_MRO_SPINE_MIN_INTERMEDIATES = 3
_MRO_SPINE_MIN_LOC = 40


_STRICT_NOMINAL_REF_ROLES: frozenset[str] = frozenset({"type_test", "base"})
_PASS_THROUGH_BLOCKING_ROLES: frozenset[str] = frozenset({"type_test", "call"})


def _is_external_ref_site(role: str, ref_path: str, own_path: str) -> bool:
    return ref_path != own_path and role == "reference"


def _classify_leaf_nominal_use(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
    cache: dict[str, tuple[bool, bool]],
) -> tuple[bool, bool]:
    """Classify a class as (strict_nominal, external_ref): type_test/base vs soft cross-module ref."""
    cached = cache.get(cls_rec.fqn)
    if cached is not None:
        return cached
    strict_nominal = bool(index.all_subclasses(cls_rec.fqn))
    external_ref = strict_nominal
    sub_path = str(index.module_source_path(cls_rec.owner_module))
    for ref_path, ref_line, _scope, role, _expr in index.references_to(cls_rec.fqn, short_name=""):
        if ref_path == sub_path and cls_rec.start_line <= ref_line <= cls_rec.stop_line:
            continue
        if role in _STRICT_NOMINAL_REF_ROLES:
            strict_nominal = True
            external_ref = True
            break
        if _is_external_ref_site(role, ref_path, sub_path):
            external_ref = True
    result = (strict_nominal, external_ref)
    cache[cls_rec.fqn] = result
    return result


def _concept_stem(short_name: str) -> str:
    for suffix in _PARALLEL_CONCEPT_SUFFIXES:
        if short_name.endswith(suffix) and len(short_name) - len(suffix) >= 4:
            return short_name[: -len(suffix)]
    return short_name


def _is_non_dunder_method(member: tuple[object, ...]) -> bool:
    name = str(member[0])
    return bool(member[5]) and not (name.startswith("__") and name.endswith("__"))


def _is_public_field(member: tuple[object, ...]) -> bool:
    name = str(member[0])
    return not bool(member[5]) and not name.startswith("_")

def _subpackage_key(rel_path: str) -> str:
    clean = rel_path.split(":", 1)[0].strip().lstrip("./")
    if not clean or clean.startswith("/"):
        return ""
    parts = [p for p in Path(clean).parts if p not in ("", ".")]
    if not parts:
        return ""
    if parts[-1].endswith(".py"):
        parts = parts[:-1]
    if not parts:
        return Path(clean).stem
    if parts[0] == "src" and len(parts) >= 3:
        return "/".join(parts[:3])
    if len(parts) >= 2:
        return "/".join(parts[:2])
    return parts[0]


def _collect_family_tax_and_bypasses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
) -> tuple[list[BypassRoot], list[ArchitecturalGeneratorRow]]:
    """Measure per-base nominal tax, quotient shapes, and IMPL-13 bypasses in one indexed pass."""
    roots: list[BypassRoot] = []
    family_generators: list[ArchitecturalGeneratorRow] = []
    nominal_use_cache: dict[str, tuple[bool, bool]] = {}
    for cls_rec in index.classes_by_fqn.values():
        subclasses = index.all_subclasses(cls_rec.fqn)
        if len(subclasses) < 3:
            continue
        scoped_subs: list[QueryClassRecord] = []
        for sub in subclasses:
            rel = index.relpath(index.module_source_path(sub.owner_module))
            if subtrees and not matches_subtrees(rel, subtrees):
                continue
            scoped_subs.append(sub)
        if len(scoped_subs) < 3:
            continue

        total_loc = 0
        thin_count = 0
        thin_loc = 0
        zero_nominal_count = 0
        zero_nominal_loc = 0
        nominal_contract_count = 0
        strict_nominal_count = 0
        zero_method_count = 0
        single_field_count = 0
        shape_counts: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
        digest_counts: Counter[tuple[str, str]] = Counter()
        for sub in scoped_subs:
            sub_loc = max(sub.stop_line - sub.start_line + 1, 1)
            total_loc += sub_loc
            pub_fields = tuple(sorted(str(m[0]) for m in sub.members if _is_public_field(m)))
            non_dunder_methods = tuple(
                sorted(str(m[0]) for m in sub.members if _is_non_dunder_method(m))
            )
            shape_counts[(pub_fields, non_dunder_methods)] += 1
            if not non_dunder_methods:
                zero_method_count += 1
                if len(pub_fields) == 1:
                    single_field_count += 1
            strict_nom, ext_ref = _classify_leaf_nominal_use(index, sub, nominal_use_cache)
            if strict_nom:
                strict_nominal_count += 1
            if sub_loc <= _THIN_LEAF_MAX_LOC and len(non_dunder_methods) <= 1:
                thin_count += 1
                thin_loc += sub_loc
                if ext_ref:
                    nominal_contract_count += 1
                else:
                    zero_nominal_count += 1
                    zero_nominal_loc += sub_loc
            for mname, digest in sub.method_digests:
                digest_counts[(mname, digest)] += 1
        dup_copies = sum(count - 1 for count in digest_counts.values() if count > 1)
        unique_shapes = len(shape_counts)
        is_registry_gen = bool(
            cls_rec.is_nominal_family or cls_rec.subclass_hook_computes or cls_rec.family_key_spec
        )
        qualifies_thin = (
            zero_nominal_count >= _ARCH_FAMILY_MIN_THIN_LEAVES
            and zero_nominal_loc >= _ARCH_FAMILY_MIN_THIN_LOC
        )
        qualifies_quotient = (
            len(scoped_subs) >= 10
            and zero_method_count >= 6
            and unique_shapes <= int(len(scoped_subs) * 0.55)
        )
        qualifies_single_field = len(scoped_subs) >= 8 and single_field_count >= 6
        qualifies = any((
            qualifies_thin,
            dup_copies >= _ARCH_FAMILY_MIN_DUP_METHODS,
            qualifies_quotient,
            qualifies_single_field,
        ))
        if qualifies:
            pct_zero = (100 * zero_nominal_count // thin_count) if thin_count else 0
            thin_detail = (
                f"{thin_count} thin <={_THIN_LEAF_MAX_LOC}L = {thin_loc}L "
                f"({zero_nominal_count} = {zero_nominal_loc}L w/ 0 ext nominal use [{pct_zero}%], "
                f"{strict_nominal_count} strict type-tested/subclassed)"
                if thin_count
                else f"0 thin <={_THIN_LEAF_MAX_LOC}L ({strict_nominal_count} strict type-tested/subclassed)"
            )
            parts = [
                f"{len(scoped_subs)} subclasses",
                f"{total_loc}L total",
                f"{unique_shapes} shapes",
                f"{zero_method_count} zero-method",
                thin_detail,
            ]
            if dup_copies:
                parts.append(f"{dup_copies} dup method copies")
            est_loc = max(zero_nominal_loc, dup_copies * 8, (zero_method_count * 6 if qualifies_quotient else 0))
            family_generators.append(
                ArchitecturalGeneratorRow(
                    axis="class_family",
                    label=cls_rec.fqn,
                    estimated_loc=est_loc,
                    item_count=max(zero_nominal_count, zero_method_count),
                    class_count=len(scoped_subs),
                    breakdown=", ".join(parts),
                    next_command=MroQueryVerb.example_command(
                        targets=(cls_rec.fqn,), root_override=str(index.root),
                    ),
                    zero_nominal_leaf_count=zero_nominal_count,
                    zero_nominal_leaf_loc=zero_nominal_loc,
                    nominal_contract_leaf_count=nominal_contract_count,
                    strict_nominal_leaf_count=strict_nominal_count,
                    proposed_design=_propose_family_design(
                        cls_rec.fqn,
                        subclass_count=len(scoped_subs),
                        thin_leaf_count=thin_count,
                        zero_nominal_leaf_count=zero_nominal_count,
                        zero_nominal_leaf_loc=zero_nominal_loc,
                        nominal_contract_leaf_count=nominal_contract_count,
                        dup_method_copies=dup_copies,
                        strict_nominal_leaf_count=strict_nominal_count,
                        zero_method_count=zero_method_count,
                        single_field_count=single_field_count,
                        unique_shape_count=unique_shapes,
                        is_registry_generator=is_registry_gen,
                    ),
                )
            )

        rows = MroQueryVerb._build_subclass_tree_rows(index, cls_rec.fqn, subclasses)
        leaves: list[BypassLeaf] = []
        for sub, _depth, _parent, _desc, bypasses in rows:
            if not bypasses:
                continue
            rel = index.relpath(index.module_source_path(sub.owner_module))
            if subtrees and not matches_subtrees(rel, subtrees):
                continue
            leaves.append(BypassLeaf(sub.fqn, f"{rel}:{sub.start_line}", bypasses))
        if leaves:
            roots.append(
                BypassRoot(
                    cls_rec.fqn,
                    tuple(leaves),
                    subclass_count=len(scoped_subs),
                    total_subclass_loc=total_loc,
                    thin_leaf_count=thin_count,
                    thin_leaf_loc=thin_loc,
                    dup_method_copies=dup_copies,
                    zero_nominal_leaf_count=zero_nominal_count,
                    zero_nominal_leaf_loc=zero_nominal_loc,
                    nominal_contract_leaf_count=nominal_contract_count,
                    strict_nominal_leaf_count=strict_nominal_count,
                )
            )
    roots.sort(key=lambda root: (-len(root.leaves), -root.zero_nominal_leaf_loc, root.base))
    family_generators.sort(key=lambda row: (-row.estimated_loc, -row.class_count, row.label))
    # Suppress near-identical intermediate bases along the same MRO spine (>=85% overlapping subclasses).
    deduped_families: list[ArchitecturalGeneratorRow] = []
    kept_sub_sets: list[frozenset[str]] = []
    for row in family_generators:
        sub_fqns = frozenset(sub.fqn for sub in index.all_subclasses(row.label))
        if any(
            len(sub_fqns & existing) >= 0.85 * min(len(sub_fqns), len(existing))
            for existing in kept_sub_sets
            if sub_fqns and existing
        ):
            continue
        deduped_families.append(row)
        kept_sub_sets.append(sub_fqns)
    return roots, deduped_families


def _find_parallel_hierarchy_generators(
    index: RepositoryQueryIndex,
    family_generators: Sequence[ArchitecturalGeneratorRow],
) -> list[ArchitecturalGeneratorRow]:
    """Pass #2: Detect disjoint parallel class hierarchies mirroring the same concepts across layers."""
    eligible: list[tuple[str, frozenset[str], tuple[QueryClassRecord, ...]]] = []
    for gen in family_generators:
        subs = index.all_subclasses(gen.label)
        if len(subs) >= _PARALLEL_HIERARCHY_MIN_PAIRS:
            eligible.append((gen.label, frozenset(s.fqn for s in subs), subs))

    rows: list[ArchitecturalGeneratorRow] = []
    for i in range(len(eligible)):
        fqn_a, set_a, subs_a = eligible[i]
        for j in range(i + 1, len(eligible)):
            fqn_b, set_b, subs_b = eligible[j]
            only_a = [s for s in subs_a if s.fqn not in set_b]
            only_b = [s for s in subs_b if s.fqn not in set_a]
            stems_a = {_concept_stem(s.short_name): s for s in only_a}
            stems_b = {_concept_stem(s.short_name): s for s in only_b}
            shared = sorted(set(stems_a) & set(stems_b))
            if len(shared) < _PARALLEL_HIERARCHY_MIN_PAIRS:
                continue
            loc_a = sum(max(stems_a[st].stop_line - stems_a[st].start_line + 1, 1) for st in shared)
            loc_b = sum(max(stems_b[st].stop_line - stems_b[st].start_line + 1, 1) for st in shared)
            mirror_loc = min(loc_a, loc_b)
            if mirror_loc < _PARALLEL_HIERARCHY_MIN_LOC:
                continue
            short_a = fqn_a.rsplit(".", 1)[-1]
            short_b = fqn_b.rsplit(".", 1)[-1]
            density = len(shared) / max(min(len(only_a), len(only_b)), 1)
            score = round(min(0.92, 0.50 + 0.30 * min(1.0, density) + 0.12 * min(1.0, len(shared) / 20.0)), 2)
            examples = ", ".join(shared[:4])
            rows.append(
                ArchitecturalGeneratorRow(
                    axis="parallel_hierarchy",
                    label=f"{fqn_a} <-> {fqn_b}",
                    estimated_loc=mirror_loc,
                    item_count=len(shared),
                    class_count=len(shared) * 2,
                    breakdown=f"{len(shared)} paired concepts across disjoint families (examples: {examples})",
                    next_command=MroQueryVerb.example_command(
                        targets=(fqn_a, fqn_b), root_override=str(index.root),
                    ),
                    proposed_design=DesignProposal(
                        move="collapse_parallel_hierarchy",
                        confidence=score,
                        summary=(
                            f"unify {len(shared)} parallel concepts mirrored across {short_a} and {short_b} "
                            f"(~{mirror_loc}L) into one declarative spec"
                        ),
                    ),
                )
            )
    rows.sort(key=lambda row: (-row.estimated_loc, -row.item_count, row.label))
    return rows


def _is_unreferenced_pass_through(
    index: RepositoryQueryIndex,
    rec: QueryClassRecord,
) -> bool:
    own_path = str(index.module_source_path(rec.owner_module))
    for ref_path, ref_line, _scope, role, _expr in index.references_to(rec.fqn, short_name=""):
        if ref_path == own_path and rec.start_line <= ref_line <= rec.stop_line:
            continue
        if role in _PASS_THROUGH_BLOCKING_ROLES or _is_external_ref_site(role, ref_path, own_path):
            return False
    return True


def _top_local_ancestor(index: RepositoryQueryIndex, start_fqn: str, exclude_fqn: str) -> str:
    cur = start_fqn
    seen: set[str] = {exclude_fqn}
    while cur in index.classes_by_fqn and cur not in seen:
        seen.add(cur)
        local_bases = [b for b in index.classes_by_fqn[cur].resolved_bases if b in index.classes_by_fqn]
        if not local_bases:
            break
        cur = local_bases[0]
    return cur


def _find_mro_spine_generators(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
) -> list[ArchitecturalGeneratorRow]:
    """Pass #4: Detect unreferenced pass-through or single-child intermediate MRO layers."""
    direct_map = index.direct_subclasses
    by_root: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for fqn, rec in index.classes_by_fqn.items():
        rel = index.relpath(index.module_source_path(rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        local_bases = [b for b in rec.resolved_bases if b in index.classes_by_fqn]
        dsubs = direct_map.get(fqn, ())
        if not local_bases or not dsubs:
            continue
        has_methods = any(_is_non_dunder_method(m) for m in rec.members)
        has_fields = any(_is_public_field(m) for m in rec.members)
        is_empty_layer = not has_methods and not has_fields
        if not is_empty_layer and len(dsubs) != 1:
            continue
        if not _is_unreferenced_pass_through(index, rec):
            continue
        loc = max(rec.stop_line - rec.start_line + 1, 1)
        root_fqn = _top_local_ancestor(index, local_bases[0], fqn)
        by_root[root_fqn].append((fqn, loc))

    rows: list[ArchitecturalGeneratorRow] = []
    for root_fqn, items in by_root.items():
        total_loc = sum(loc for _fqn, loc in items)
        if len(items) < _MRO_SPINE_MIN_INTERMEDIATES or total_loc < _MRO_SPINE_MIN_LOC:
            continue
        short_root = root_fqn.rsplit(".", 1)[-1]
        examples = ", ".join(fqn.rsplit(".", 1)[-1] for fqn, _loc in items[:4])
        score = round(min(0.92, 0.55 + 0.25 * min(1.0, len(items) / 15.0) + 0.12 * min(1.0, total_loc / 300.0)), 2)
        rows.append(
            ArchitecturalGeneratorRow(
                axis="mro_spine",
                label=root_fqn,
                estimated_loc=total_loc,
                item_count=len(items),
                class_count=len(items),
                breakdown=f"{len(items)} pass-through/single-child intermediate bases (~{total_loc}L; examples: {examples})",
                next_command=MroQueryVerb.example_command(
                    targets=(root_fqn,), root_override=str(index.root),
                ),
                proposed_design=DesignProposal(
                    move="contract_mro_spine",
                    confidence=score,
                    summary=(
                        f"contract {len(items)} unreferenced pass-through intermediate bases under "
                        f"{short_root} (~{total_loc}L) into direct inheritance"
                    ),
                ),
            )
        )
    rows.sort(key=lambda row: (-row.estimated_loc, -row.item_count, row.label))
    return rows

_SUBSYSTEM_ROLLUP_KINDS: frozenset[str] = frozenset(
    {
        "dto_overlap",
        "converter_chain",
        "motif",
        "unrooted_contract",
        "shared_members",
        "collapse_hollow_to_enum",
        "collapse_stateful_leaves_to_enum",
        "collapse_hollow_subclasses",
        "collapse_mixin",
        "collapse_phantom_abc",
        "collapse_wrapper_tower",
        "collapse_shadow_enum_strategy",
    }
)


def _build_architectural_generators(
    index: RepositoryQueryIndex,
    collapse_items: Sequence[NetNegativeCollapseItem],
    dto_overlaps: Sequence[DtoOverlapCluster],
    method_clusters: Sequence[_ParallelMethodCluster],
    motif_clusters: Sequence[_MotifClusterRow],
    family_generators: Sequence[ArchitecturalGeneratorRow],
    subtrees: Sequence[str] = (),
) -> list[ArchitecturalGeneratorRow]:
    """Roll up local leverage findings into subsystem, cross-layer, and class-family generators."""
    sub_loc: Counter[str] = Counter()
    sub_items: Counter[str] = Counter()
    sub_cls: Counter[str] = Counter()
    sub_kinds: dict[str, Counter[str]] = defaultdict(Counter)

    for item in collapse_items:
        if item.kind not in _SUBSYSTEM_ROLLUP_KINDS:
            continue
        pkg = _subpackage_key(item.location)
        if not pkg:
            continue
        loc = max(-item.estimated_net_loc, 0)
        if loc <= 0:
            continue
        sub_loc[pkg] += loc
        sub_items[pkg] += 1
        sub_cls[pkg] += max(-item.net_classes, 0)
        sub_kinds[pkg][item.kind] += 1

    pair_loc: Counter[tuple[str, str]] = Counter()
    pair_items: Counter[tuple[str, str]] = Counter()
    pair_kinds: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    def _record_cross_layer(kind: str, loc: int, paths: Sequence[str]) -> None:
        if loc <= 0:
            return
        pkgs = sorted({pk for p in paths if (pk := _subpackage_key(p))})
        if len(pkgs) < 2:
            return
        capped = pkgs[:3]
        for i in range(len(capped)):
            for j in range(i + 1, len(capped)):
                pair = (capped[i], capped[j])
                pair_loc[pair] += loc
                pair_items[pair] += 1
                pair_kinds[pair][kind] += 1

    for dto in dto_overlaps:
        dto_paths = []
        for fqn in dto.classes:
            rec = index.classes_by_fqn.get(fqn)
            if rec is not None:
                dto_paths.append(index.relpath(index.module_source_path(rec.owner_module)))
        _record_cross_layer("dto_overlap", dto.estimated_removable_loc, dto_paths)

    for contract in method_clusters:
        _record_cross_layer(
            "unrooted_contract",
            contract.estimated_removable_loc,
            [loc for _fqn, loc in contract.members],
        )

    for motif in motif_clusters:
        _record_cross_layer(
            "motif",
            motif.estimated_removable_loc,
            [loc for _fqn, loc, _callers in motif.members],
        )

    rows: list[ArchitecturalGeneratorRow] = list(family_generators)
    rows.extend(_find_parallel_hierarchy_generators(index, family_generators))
    rows.extend(_find_mro_spine_generators(index, subtrees))
    for pkg, loc in sub_loc.items():
        if loc < _ARCH_GENERATOR_MIN_LOC or (sub_items[pkg] < 2 and loc < 200):
            continue
        kind_summary = ", ".join(
            f"{cnt} {kind}" for kind, cnt in sub_kinds[pkg].most_common(4)
        )
        rows.append(
            ArchitecturalGeneratorRow(
                axis="subsystem",
                label=pkg,
                estimated_loc=loc,
                item_count=sub_items[pkg],
                class_count=sub_cls[pkg],
                breakdown=f"{sub_items[pkg]} targets: {kind_summary}",
                next_command=ParallelPathsQueryVerb.example_command(
                    root_override=str(index.root), in_subtrees=(pkg,),
                ),
            )
        )

    for (pkg_a, pkg_b), loc in pair_loc.items():
        if loc < _ARCH_CROSS_LAYER_MIN_LOC or pair_items[(pkg_a, pkg_b)] < 2:
            continue
        kind_summary = ", ".join(
            f"{cnt} {kind}" for kind, cnt in pair_kinds[(pkg_a, pkg_b)].most_common(4)
        )
        rows.append(
            ArchitecturalGeneratorRow(
                axis="cross_layer",
                label=f"{pkg_a} <-> {pkg_b}",
                estimated_loc=loc,
                item_count=pair_items[(pkg_a, pkg_b)],
                class_count=0,
                breakdown=f"{pair_items[(pkg_a, pkg_b)]} clusters: {kind_summary}",
                next_command=ParallelPathsQueryVerb.example_command(
                    root_override=str(index.root), in_subtrees=(pkg_a, pkg_b),
                ),
            )
        )

    rows.sort(key=lambda row: (-row.estimated_loc, -row.class_count, row.label))
    return rows


@dataclass(frozen=True)
class LargeModuleRow(QueryPayload):
    """One measured large module; its subtype owns the useful next action."""

    lines: int
    declarations: int
    module: str
    file: str
    scc_count: int
    class_names: tuple[str, ...]
    heading: ClassVar[str]

    def next_command(self, root: Path) -> str:
        return SliceQueryVerb.example_command(targets=(self.module,), root_override=str(root), min_lines=40)

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {
            "class_count": len(self.class_names), "shape": type(self).__name__,
        }

    @staticmethod
    def measured(mod: QueryModuleRecord, rel_file: str, lines: int) -> LargeModuleRow:
        graph = ModuleDeclarationGraph.of(mod)
        values = (lines, sum(1 for sym in mod.symbols if "." not in sym.local_qualname),
                  mod.import_name, rel_file, len(graph.sccs), graph.class_names)
        if (
            len(graph.class_names) >= _CLASS_DENSE_MIN_CLASSES
            and (lines / len(graph.class_names)) <= _CLASS_DENSE_MAX_AVG_LOC
        ):
            return ClassDenseModule(*values)
        if len(graph.sccs) > 1:
            return MultiSccModule(*values)
        if not graph.sccs:
            return NoSliceRootsModule(*values)
        if graph.class_names:
            return SingleSccClassModule(*values)
        return SingleSccModule(*values)


class ClassDenseModule(LargeModuleRow):
    heading = "CLASS-DENSE MODULES: collapse nominal class families before slicing"

    def next_command(self, root: Path) -> str:
        return ParallelPathsQueryVerb.example_command(
            root_override=str(root), in_subtrees=(self.file,),
        )


class MultiSccModule(LargeModuleRow):
    heading = "MULTI-SCC MODULES: slice candidates"


class SingleSccClassModule(LargeModuleRow):
    heading = "SINGLE-SCC CLASS MODULES: inspect the class family"

    def next_command(self, root: Path) -> str:
        return MroQueryVerb.example_command(targets=(self.class_names[0],), root_override=str(root))


class SingleSccModule(LargeModuleRow):
    heading = "SINGLE-SCC MODULES: no separate local declaration component"


class NoSliceRootsModule(LargeModuleRow):
    heading = "MODULES WITHOUT LOCAL SLICE ROOTS"


def _suggest_zoom_out_root(root: Path, subtrees: Sequence[str]) -> Path | None:
    """When scoped to a subpackage or `--in` subtree, return the enclosing source root to zoom out to."""
    resolved = root.resolve()
    if subtrees:
        return resolved
    # Walk up while the parent still looks like a Python source tree inside the same repository.
    candidate: Path | None = None
    cur = resolved
    for _ in range(4):
        parent = cur.parent
        if parent == cur:
            break
        has_repo_marker = (parent / ".git").exists() or (parent / "pyproject.toml").exists()
        is_src_dir = parent.name == "src"
        is_pkg_dir = (parent / "__init__.py").is_file()
        if is_pkg_dir or is_src_dir:
            candidate = parent
        if has_repo_marker:
            src_dir = parent / "src"
            if candidate is None and src_dir.is_dir():
                if src_dir != resolved:
                    candidate = src_dir
            break
        if not (is_pkg_dir or is_src_dir):
            break
        cur = parent
    return candidate


def _find_top_monoliths(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    min_lines: int,
) -> list[LargeModuleRow]:
    """Rank large modules and reuse slice's local graph to classify the next action."""
    ranked = []
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel_file, subtrees):
            continue
        max_line = max((sym.stop_line for sym in mod.symbols), default=0)
        if max_line >= min_lines:
            ranked.append(LargeModuleRow.measured(mod, rel_file, max_line))
    ranked.sort(key=lambda row: (-row.lines, -row.declarations, row.file))
    return ranked


_THIN_MODULE_MAX_LINES = 120
_THIN_MODULE_MAX_SYMBOLS = 6


def _parse_module_source_safe(path: str | Path) -> tuple[str, ast.Module] | None:
    key = str(path)
    session = _ACTIVE_LEVERAGE_AST_SESSION.get()
    if session is not None and key in session[0]:
        return session[0][key]
    try:
        text = Path(path).read_text(encoding="utf-8")
        tree = ast.parse(text, filename=key)
    except (OSError, SyntaxError, UnicodeDecodeError):
        if session is not None:
            session[0][key] = None
        return None
    result = (text, tree)
    if session is not None:
        session[0][key] = result
    return result


def _classify_module_tree(tree: ast.Module) -> _TopLevelStatementClassifier:
    classifier = _TopLevelStatementClassifier(allow_docstring=True)
    for idx, stmt in enumerate(tree.body):
        classifier.classify(stmt, is_first=(idx == 0))
    return classifier


class _TopLevelImportIdCollector(ast.NodeVisitor):
    """Collect AST node ids of top-level and `TYPE_CHECKING` import statements."""

    def __init__(self) -> None:
        self.ids: set[int] = set()

    def visit_Import(self, node: ast.Import) -> None:
        self.ids.add(id(node))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.ids.add(id(node))

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_guard(node):
            for child in node.body:
                self.visit(child)


class _DestSourceImportValidator(ast.NodeVisitor):
    """Verify `dest_tree` only top-level-imports moved names from `source_module` cleanly."""

    def __init__(
        self,
        *,
        top_level_ids: frozenset[int],
        dest_pkg_parts: tuple[str, ...],
        source_module: str,
        moved_names: frozenset[str],
    ) -> None:
        self.top_level_ids = top_level_ids
        self.dest_pkg_parts = dest_pkg_parts
        self.source_module = source_module
        self.source_pkg, _, self.source_leaf = source_module.rpartition(".")
        self.moved_names = moved_names
        self.saw_import = False
        self.ok = True

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == self.source_module or alias.name.startswith(f"{self.source_module}."):
                self.ok = False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0:
            resolved = node.module or ""
        else:
            up = node.level - 1
            if up > len(self.dest_pkg_parts):
                return
            base = self.dest_pkg_parts[: len(self.dest_pkg_parts) - up] if up else self.dest_pkg_parts
            resolved = ".".join((*base, node.module)) if node.module else ".".join(base)
        if resolved == self.source_pkg and any(a.name == self.source_leaf for a in node.names):
            self.ok = False
            return
        if resolved != self.source_module:
            return
        if id(node) not in self.top_level_ids:
            self.ok = False
            return
        self.saw_import = True
        for alias in node.names:
            if alias.name == "*" or alias.name not in self.moved_names:
                self.ok = False
                return
            if bool(alias.asname) and alias.asname != alias.name:
                self.ok = False
                return


def _dest_imports_source_cleanly(
    dest_tree: ast.Module,
    *,
    dest_module: str,
    dest_is_package_init: bool,
    source_module: str,
    moved_names: frozenset[str],
) -> bool:
    top_collector = _TopLevelImportIdCollector()
    for stmt in dest_tree.body:
        top_collector.visit(stmt)
    parts = tuple(dest_module.split("."))
    dest_pkg_parts = parts if dest_is_package_init else parts[:-1]
    validator = _DestSourceImportValidator(
        top_level_ids=frozenset(top_collector.ids),
        dest_pkg_parts=dest_pkg_parts,
        source_module=source_module,
        moved_names=moved_names,
    )
    validator.visit(dest_tree)
    return validator.ok and validator.saw_import


def _module_reaches_without_deleted(
    imports_by_module: dict[str, frozenset[str]],
    start: str,
    target: str,
    *,
    deleted: str,
) -> bool:
    if start == target:
        return True
    visited: set[str] = {start, deleted}
    stack: list[str] = [start]
    while stack:
        cur = stack.pop()
        for nxt in imports_by_module.get(cur, ()):
            if nxt == deleted:
                continue
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return False


def _candidate_path_needles(
    candidates: Sequence[QueryModuleRecord],
    root: Path,
) -> tuple[tuple[str, ...], tuple[tuple[str, str, str, str], ...]]:
    """Cheap substring markers for `.py` file or directory paths referencing `candidates`."""
    file_needles: set[str] = set()
    dir_needles: dict[str, tuple[str, str, str]] = {}
    for mod in candidates:
        path = Path(mod.source_path)
        if path.name:
            file_needles.add(path.name)
        for parent in path.parents:
            if parent == root or not parent.is_relative_to(root):
                break
            if parent.name:
                parent_str = str(parent)
                if parent_str not in dir_needles:
                    dir_needles[parent_str] = (
                        f"{parent_str}/",
                        f"{parent.name}/",
                        f"/{parent.name}",
                    )
    ordered_dirs = tuple(
        (parent_str, parent_slash, slash_after, slash_before)
        for parent_str, (parent_slash, slash_after, slash_before) in sorted(dir_needles.items())
    )
    return tuple(sorted(file_needles)), ordered_dirs


def _all_consumer_modules(
    index: RepositoryQueryIndex,
    siblings: Sequence[RepositoryQueryIndex],
) -> tuple[QueryModuleRecord, ...]:
    """All modules in `index` plus every `--with`/auto-discovered sibling, deduped by path."""
    seen: set[str] = set()
    out: list[QueryModuleRecord] = []
    for mod in index.modules:
        if mod.source_path not in seen:
            seen.add(mod.source_path)
            out.append(mod)
    for sib in siblings:
        for mod in sib.modules:
            if mod.source_path not in seen:
                seen.add(mod.source_path)
                out.append(mod)
    return tuple(out)


_DEFAULT_DEAD_MODULE_BUILD_HOOKS: frozenset[str] = frozenset(
    {"hatch_build.py", "setup.py", "conftest.py"}
)
_DEFAULT_DEAD_MODULE_NON_PROD_DIRS: frozenset[str] = frozenset(
    {"docs", "examples", "benchmarks", "tools"}
)


def _is_default_excluded_dead_module(rel_path: str, subtrees: Sequence[str]) -> bool:
    """Skip build hooks and non-prod trees by default unless explicitly targeted in `subtrees`."""
    normalized = rel_path.replace("\\", "/").lstrip("./")
    parts = normalized.split("/")
    filename = parts[-1] if parts else normalized
    top_dir = parts[0] if len(parts) > 1 else ""
    is_build_hook = filename in _DEFAULT_DEAD_MODULE_BUILD_HOOKS
    is_non_prod_dir = top_dir in _DEFAULT_DEAD_MODULE_NON_PROD_DIRS
    if not is_build_hook and not is_non_prod_dir:
        return False
    if subtrees:
        for raw_sub in subtrees:
            sub = raw_sub.replace("\\", "/").strip("./")
            if not sub:
                continue
            if normalized == sub or normalized.startswith(f"{sub}/"):
                return False
    return True


def _find_dead_and_thin_modules(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
    *,
    want_dead: bool,
    want_thin: bool,
    max_thin_lines: int = _THIN_MODULE_MAX_LINES,
    max_thin_symbols: int = _THIN_MODULE_MAX_SYMBOLS,
    allow_internal: bool = False,
) -> tuple[list[DeadModuleCollapseRow], list[ThinModuleInlineRow]]:
    """Fast O(M) indexed discovery of unreached dead modules and single-importer thin modules."""
    if not want_dead and not want_thin:
        return [], []
    modules_by_name = {mod.import_name: mod for mod in index.modules}
    imports_by_module: dict[str, frozenset[str]] = {
        mod.import_name: frozenset(imp for imp in mod.internal_imports if imp != mod.import_name)
        for mod in index.modules
    }
    importers_by_module: dict[str, set[str]] = {mod.import_name: set() for mod in index.modules}
    for mod in index.modules:
        for imp in mod.all_internal_imports:
            if imp != mod.import_name and imp in importers_by_module:
                importers_by_module[imp].add(mod.import_name)
        for edge_mod, edge_names, _line, _tc in mod.import_edges:
            if edge_mod != mod.import_name and edge_mod in importers_by_module:
                importers_by_module[edge_mod].add(mod.import_name)
            for name in edge_names:
                candidate = f"{edge_mod}.{name}" if edge_mod else name
                if candidate != mod.import_name and candidate in importers_by_module:
                    importers_by_module[candidate].add(mod.import_name)
    sibling_imported: set[str] = set()
    for sib in siblings:
        for sib_mod in sib.modules:
            for edge_mod, edge_names, _line, _tc in sib_mod.import_edges:
                sibling_imported.add(edge_mod)
                for name in edge_names:
                    if edge_mod:
                        sibling_imported.add(f"{edge_mod}.{name}")

    entry_points = ProjectEntryPoints.declared_for(Path(mod.source_path) for mod in index.modules)
    test_collection = TestCollection.declared_for(index.root)

    dead_pre_candidates: list[QueryModuleRecord] = []
    thin_pre_candidates: list[tuple[QueryModuleRecord, QueryModuleRecord]] = []
    for mod in index.modules:
        if mod.import_name in sibling_imported:
            continue
        rel = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        if is_package_entry_path(mod.source_path) or test_collection.collects(mod.source_path):
            continue
        importers = importers_by_module.get(mod.import_name, set())
        if want_dead and not importers:
            if not entry_points.protects(mod.import_name) and not _is_default_excluded_dead_module(
                rel, subtrees
            ):
                dead_pre_candidates.append(mod)
        elif want_thin and len(importers) == 1:
            is_protected = (
                entry_points.protects_entry_point(mod.import_name)
                if allow_internal
                else entry_points.protects(mod.import_name)
            )
            if is_protected:
                continue
            dest_name = next(iter(importers))
            dest_mod = modules_by_name.get(dest_name)
            if dest_mod is None or is_package_entry_path(dest_mod.source_path):
                continue
            top_syms = [s for s in mod.symbols if "." not in s.local_qualname]
            within_sym_limit = max_thin_symbols <= 0 or len(top_syms) <= max_thin_symbols
            if top_syms and within_sym_limit:
                thin_pre_candidates.append((mod, dest_mod))

    walk_roots: set[PackageWalkRoot] = set()
    dead_names = {mod.import_name for mod in dead_pre_candidates}
    root_prefix = index.root.name
    root_dot_prefix = f"{root_prefix}."
    prefixed_to_dead: dict[str, str] = {
        f"{root_dot_prefix}{name}": name
        for name in dead_names
        if root_prefix and not name.startswith(root_dot_prefix)
    }
    mentioned_or_walked: set[str] = set()
    dynamically_named: set[str] = set()
    reached_paths: set[str] = set()
    if dead_pre_candidates or thin_pre_candidates:
        all_candidates = (
            *dead_pre_candidates,
            *(mod for mod, _dest in thin_pre_candidates),
        )
        file_needles, dir_needles = _candidate_path_needles(all_candidates, index.root)
        family_cache_dir = InstalledModule.current_family_cache_dir()
        consumer_modules = _all_consumer_modules(index, siblings)
        for other in consumer_modules:
            try:
                other_text = Path(other.source_path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if dead_names:
                for cand_name in tuple(dead_names - mentioned_or_walked):
                    if other.import_name != cand_name and cand_name in other_text:
                        mentioned_or_walked.add(cand_name)
                for prefixed_name, cand_name in prefixed_to_dead.items():
                    if cand_name not in mentioned_or_walked and prefixed_name in other_text:
                        mentioned_or_walked.add(cand_name)
            has_walk_marker = (
                "discovery_package" in other_text
                or "walk_packages" in other_text
                or "iter_modules" in other_text
            )
            has_dynamic_marker = ModuleReferenceFamily.has_dynamic_import_marker(other_text)
            has_path_marker = ".py" in other_text and any(
                name in other_text for name in file_needles
            )
            if not has_path_marker and "/" in other_text:
                other_dir_str = other.source_path.rpartition("/")[0]
                has_path_marker = any(
                    other_dir_str != parent_str
                    and not other_dir_str.startswith(parent_slash)
                    and (slash_after in other_text or slash_before in other_text)
                    for parent_str, parent_slash, slash_after, slash_before in dir_needles
                )
            needs_reference_parse = has_walk_marker or has_dynamic_marker or has_path_marker
            if needs_reference_parse:
                other_path = Path(other.source_path)
                cache_context = CollectedFamilyCacheContext.from_source(
                    path=other_path,
                    module_name=other.import_name,
                    source=other_text,
                    family_cache_dir=family_cache_dir,
                )
                ref_facts = cache_context.load_items(ModuleReferenceFamily)
                if ref_facts is None:
                    parsed_pair = _parse_module_source_safe(other.source_path)
                    if parsed_pair is None:
                        continue
                    _cached_src, other_tree = parsed_pair
                    parsed_other = ParsedModule(
                        path=other_path,
                        module_name=other.import_name,
                        module=other_tree,
                        source=other_text,
                    )
                    ref_facts = tuple(ModuleReferenceFamily.collect(parsed_other))
                    cache_context.store_items(ModuleReferenceFamily, ref_facts)
                for facts in ref_facts:
                    if has_dynamic_marker:
                        for named_mod in facts.named:
                            if named_mod != other.import_name:
                                dynamically_named.add(named_mod)
                                mentioned_or_walked.add(named_mod)
                                if root_prefix and named_mod.startswith(root_dot_prefix):
                                    unprefixed = named_mod[len(root_dot_prefix) :]
                                    dynamically_named.add(unprefixed)
                                    mentioned_or_walked.add(unprefixed)
                    if has_path_marker and facts.paths:
                        reached_paths.update(facts.reached_files())
                    for root in facts.enumerated:
                        walk_roots.add(root)
                        stripped = root.package.lstrip(".")
                        if stripped and stripped != root.package:
                            walk_roots.add(
                                PackageWalkRoot(package=stripped, recursive=root.recursive)
                            )
        if (walk_roots or reached_paths) and dead_pre_candidates:
            for cand in dead_pre_candidates:
                if cand.import_name in mentioned_or_walked:
                    continue
                if is_file_path_reached(cand.source_path, reached_paths, stop_at=index.root):
                    mentioned_or_walked.add(cand.import_name)
                    continue
                if any(
                    walk_root.walks(cand.import_name)
                    or walk_root.walks_file_path(cand.source_path)
                    for walk_root in walk_roots
                ):
                    mentioned_or_walked.add(cand.import_name)

    dead_rows: list[DeadModuleCollapseRow] = []
    if dead_pre_candidates:
        for mod in dead_pre_candidates:
            if mod.import_name in mentioned_or_walked:
                continue
            parsed_pair = _parse_module_source_safe(mod.source_path)
            if parsed_pair is None:
                continue
            src_text, tree = parsed_pair
            if any(ModuleReferenceFamily.is_main_guard(stmt) for stmt in tree.body):
                continue
            classifier = _classify_module_tree(tree)
            if classifier.side_effect_lines:
                continue
            line_count = max(len(src_text.splitlines()), 2)
            rel = index.relpath(mod.source_path)
            verb = "dissolve" if not classifier.declarations else "delete-dead-module"
            dead_rows.append(
                DeadModuleCollapseRow(
                    location=f"{rel}:1",
                    estimated_net_loc=-line_count,
                    net_classes=-len(mod.classes),
                    module_name=mod.import_name,
                    file_path=mod.source_path,
                    command=f"nra codemod {verb} --root {index.root} {rel}",
                    verb=verb,
                )
            )
    dead_rows.sort(key=lambda row: (row.estimated_net_loc, row.net_classes, row.module_name))

    thin_rows: list[ThinModuleInlineRow] = []
    module_identity_hook_fqns: set[str] = set()
    if thin_pre_candidates:
        hook_ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
        for cls_rec in index.classes_by_fqn.values():
            if not any(
                m[0] in CLASS_MODULE_IDENTITY_HOOKS and m[5]
                for m in cls_rec.members
            ):
                continue
            cls_path = index.module_source_path(cls_rec.owner_module)
            _src_text, by_line = _load_class_nodes_by_line(cls_path, hook_ast_cache)
            cls_node = by_line.get(cls_rec.start_line)
            if cls_node is not None and class_def_module_identity_hook(cls_node) is not None:
                module_identity_hook_fqns.add(cls_rec.fqn)

    dest_ast_cache: dict[str, tuple[str, ast.Module, _TopLevelStatementClassifier] | None] = {}
    for mod, dest_mod in thin_pre_candidates:
        if mod.import_name in dynamically_named:
            continue
        if is_file_path_reached(mod.source_path, reached_paths, stop_at=index.root):
            continue
        if walk_roots and any(
            walk_root.leaving_reason(mod.import_name, dest_mod.import_name) is not None
            for walk_root in walk_roots
        ):
            continue
        has_module_bound_class = False
        for cls_rec in mod.classes:
            for anc_fqn in index.c3_mro(cls_rec.fqn):
                if (
                    anc_fqn.rsplit(".", 1)[-1] in MODULE_IDENTITY_BOUND_BASES
                    or anc_fqn in module_identity_hook_fqns
                ):
                    has_module_bound_class = True
                    break
                anc_rec = index.classes_by_fqn.get(anc_fqn)
                if anc_rec is not None and any(
                    raw_base.split("[", 1)[0].rsplit(".", 1)[-1] in MODULE_IDENTITY_BOUND_BASES
                    for raw_base in anc_rec.raw_bases
                ):
                    has_module_bound_class = True
                    break
            if has_module_bound_class:
                break
        if has_module_bound_class:
            continue
        parsed_src = _parse_module_source_safe(mod.source_path)
        if parsed_src is None:
            continue
        src_text, src_tree = parsed_src
        if max_thin_lines > 0 and len(src_text.splitlines()) > max_thin_lines:
            continue
        if any(ModuleReferenceFamily.is_main_guard(stmt) for stmt in src_tree.body):
            continue
        src_cls = _classify_module_tree(src_tree)
        if src_cls.side_effect_lines or not src_cls.declarations:
            continue
        same_package = (
            mod.import_name.rpartition(".")[0] == dest_mod.import_name.rpartition(".")[0]
        )
        if (
            declarations_module_global_dependency(
                src_cls.declarations, same_package=same_package
            )
            is not None
        ):
            continue
        if dest_mod.import_name in mod.internal_imports:
            continue
        if dest_mod.source_path not in dest_ast_cache:
            parsed_dest = _parse_module_source_safe(dest_mod.source_path)
            dest_ast_cache[dest_mod.source_path] = (
                None
                if parsed_dest is None
                else (parsed_dest[0], parsed_dest[1], _classify_module_tree(parsed_dest[1]))
            )
        dest_entry = dest_ast_cache[dest_mod.source_path]
        if dest_entry is None:
            continue
        _dest_text, dest_tree, dest_cls = dest_entry
        if "annotations" in src_cls.future_names and "annotations" not in dest_cls.future_names:
            continue
        moved_names = frozenset(src_cls.declared_names)
        if moved_names & frozenset(dest_cls.declared_names):
            continue
        if not _dest_imports_source_cleanly(
            dest_tree,
            dest_module=dest_mod.import_name,
            dest_is_package_init=is_package_entry_path(dest_mod.source_path),
            source_module=mod.import_name,
            moved_names=moved_names,
        ):
            continue
        if any(
            _module_reaches_without_deleted(
                imports_by_module, imp, dest_mod.import_name, deleted=mod.import_name
            )
            for imp in imports_by_module.get(mod.import_name, ())
            if imp != dest_mod.import_name
        ):
            continue
        rel_src = index.relpath(mod.source_path)
        rel_dest = index.relpath(dest_mod.source_path)
        est_saved = max(len(src_cls.runtime_imports) + 3, 4)
        internal_flag = " --allow-internal" if allow_internal else ""
        thin_rows.append(
            ThinModuleInlineRow(
                location=f"{rel_src}:1",
                estimated_net_loc=-est_saved,
                net_classes=0,
                module_name=mod.import_name,
                file_path=mod.source_path,
                command=(
                    f"nra codemod inline-thin-module --root {index.root} "
                    f"{rel_src} --into {rel_dest}{internal_flag}"
                ),
                dest_module=dest_mod.import_name,
                dest_path=dest_mod.source_path,
                symbol_count=len(moved_names),
                allow_internal=allow_internal,
            )
        )
    thin_rows.sort(key=lambda row: (row.estimated_net_loc, row.symbol_count, row.module_name))
    return dead_rows, thin_rows


def _lexical_added_span(
    base_tokens: tuple[str, ...],
    child_tokens: tuple[str, ...],
) -> tuple[str, ...] | None:
    if not base_tokens or len(child_tokens) <= len(base_tokens):
        return None
    if child_tokens[-len(base_tokens) :] == base_tokens:
        return child_tokens[: len(child_tokens) - len(base_tokens)]
    if child_tokens[: len(base_tokens)] == base_tokens:
        return child_tokens[len(base_tokens) :]
    return None


def _wrapper_tower_candidate_modules(index: RepositoryQueryIndex) -> set[str]:
    """Zero-parse lexical pre-screen returning only modules in candidate wrapper-tower neighborhoods."""
    tokens_by_fqn: dict[str, tuple[str, ...]] = {}
    by_norm_tokens: dict[tuple[str, ...], list[str]] = {}
    for fqn, rec in index.classes_by_fqn.items():
        toks = tuple(t.lower() for t in split_camel_tokens(rec.short_name))
        if not toks:
            continue
        tokens_by_fqn[fqn] = toks
        by_norm_tokens.setdefault(toks, []).append(fqn)

    def _next_parent(fqn: str, visited: set[str]) -> tuple[str, tuple[str, ...]] | None:
        rec = index.classes_by_fqn.get(fqn)
        curr_toks = tokens_by_fqn.get(fqn, ())
        if rec is None or len(curr_toks) < 2:
            return None
        if len(rec.resolved_bases) == 1:
            parent_fqn = rec.resolved_bases[0]
            if parent_fqn in visited or parent_fqn not in tokens_by_fqn:
                return None
            added = _lexical_added_span(tokens_by_fqn[parent_fqn], curr_toks)
            if added is None or added not in by_norm_tokens:
                return None
            return parent_fqn, added
        if rec.raw_bases:
            return None
        for split_len in range(len(curr_toks) - 1, 0, -1):
            for parent_toks, added in (
                (curr_toks[-split_len:], curr_toks[:-split_len]),
                (curr_toks[:split_len], curr_toks[split_len:]),
            ):
                if added not in by_norm_tokens:
                    continue
                for parent_fqn in by_norm_tokens.get(parent_toks, ()):
                    if parent_fqn not in visited:
                        return parent_fqn, added
        return None

    candidate_modules: set[str] = set()
    intermediate_fqns: set[str] = set()
    for leaf_fqn in tokens_by_fqn:
        curr = leaf_fqn
        visited = {leaf_fqn}
        chain: list[tuple[str, tuple[str, ...]]] = []
        base_fqn: str | None = None
        while True:
            step = _next_parent(curr, visited)
            if step is None:
                break
            parent_fqn, added = step
            chain.append((curr, added))
            visited.add(parent_fqn)
            base_fqn = parent_fqn
            curr = parent_fqn
        if base_fqn is None or len(chain) < 2:
            continue
        base_rec = index.classes_by_fqn.get(base_fqn)
        if base_rec is not None:
            candidate_modules.add(base_rec.owner_module)
        for idx, (layer_fqn, added) in enumerate(chain):
            layer_rec = index.classes_by_fqn.get(layer_fqn)
            if layer_rec is not None:
                candidate_modules.add(layer_rec.owner_module)
            if idx > 0:
                intermediate_fqns.add(layer_fqn)
            for prov_fqn in by_norm_tokens.get(added, ()):
                prov_rec = index.classes_by_fqn.get(prov_fqn)
                if prov_rec is not None:
                    candidate_modules.add(prov_rec.owner_module)

    if not candidate_modules:
        return set()
    mod_by_path = {
        str(index.module_source_path(mod.import_name)): mod.import_name for mod in index.modules
    }
    for path, refs in index.references_by_path.items():
        mod_name = mod_by_path.get(str(path), "")
        if not mod_name or mod_name in candidate_modules:
            continue
        if any(sym_fqn in intermediate_fqns for sym_fqn, _line, _scope, _kind, _ctx in refs):
            candidate_modules.add(mod_name)
    return candidate_modules


def _find_wrapper_tower_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[WrapperTowerCollapseRow]:
    """Find linear compound-name wrapper towers collapsible to flat multiple inheritance."""
    candidate_modules = _wrapper_tower_candidate_modules(index)
    if not candidate_modules:
        return []
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    projs: list[CompactModuleClassProjection] = []
    family_cache_dir = InstalledModule.current_family_cache_dir()
    for mod in index.modules:
        if mod.import_name not in candidate_modules:
            continue
        src_path = Path(index.module_source_path(mod.import_name))
        source = index.module_source_snapshot(mod.import_name).source_text.text
        cache_context = CollectedFamilyCacheContext.from_source(
            path=src_path,
            module_name=mod.import_name,
            source=source,
            family_cache_dir=family_cache_dir,
        )
        module_projections = cache_context.load_items(CompactModuleClassProjectionFamily)
        if module_projections is None:
            parsed_pair = _parse_module_source_safe(src_path)
            if parsed_pair is None:
                continue
            _cached_src, parsed_tree = parsed_pair
            parsed = ParsedModule(
                path=src_path,
                module_name=mod.import_name,
                module=parsed_tree,
                source=source,
            )
            module_projections = tuple(CompactModuleClassProjectionFamily.collect(parsed))
            cache_context.store_items(CompactModuleClassProjectionFamily, module_projections)
        projs.extend(module_projections)
    if not projs:
        return []
    class_index = build_compact_class_family_index(repository_settled_projections(tuple(projs)))
    verdicts = ClassOverlapVerdicts(tuple(projs), class_index)
    candidates = find_wrapper_tower_candidates(
        class_index,
        class_uses=verdicts.uses,
        declared_c3=verdicts,
    )
    rows: list[WrapperTowerCollapseRow] = []
    for cand in candidates:
        rel = index.relpath(cand.leaf.file_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        if any(
            inter.symbol in sibling_used_fqns or inter.simple_name in sibling_used_names
            for inter in cand.intermediate_wrappers
        ):
            continue
        deleted_specs = tuple(
            f"{index.relpath(inter.file_path)}:{inter.qualname}"
            for inter in cand.intermediate_wrappers
        )
        flat_base_names = tuple(sym.rsplit(".", 1)[-1] for sym in cand.flat_base_symbols)
        rows.append(
            WrapperTowerCollapseRow(
                location=f"{rel}:{cand.leaf.line}",
                estimated_net_loc=-cand.estimated_loc_saved,
                net_classes=-len(cand.intermediate_wrappers),
                file_path=rel,
                command=(
                    f"nra codemod collapse-wrapper-tower --root {index.root} "
                    f"{rel} {cand.leaf.qualname}"
                ),
                cls_fqn=cand.leaf.symbol,
                local_qualname=cand.leaf.qualname,
                root_base_name=cand.base.simple_name,
                intermediate_names=tuple(inter.simple_name for inter in cand.intermediate_wrappers),
                flat_base_names=flat_base_names,
                deleted_class_specs=deleted_specs,
            )
        )
    rows.sort(key=lambda row: (row.estimated_net_loc, row.net_classes, row.location))
    return rows


def _find_single_caller_wrapper_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[SingleCallerWrapperCollapseRow]:
    """Find single-caller delegate/stage/helper wrappers collapsible onto their sole owner or functions."""
    sibling_used_fqns, sibling_used_names = _collect_sibling_referenced_symbols(siblings)
    mod_by_path: dict[str, str] = {
        str(index.module_source_path(mod.import_name)): mod.import_name for mod in index.modules
    }
    importers_by_fqn: dict[str, set[str]] = {}
    ctors_by_fqn: dict[str, list[tuple[str, str, int]]] = {}
    for mod in index.modules:
        for _local_name, target_fqn in mod.top_import_bindings:
            importers_by_fqn.setdefault(target_fqn, set()).add(mod.import_name)
        for row in mod.constructions:
            ctors_by_fqn.setdefault(row[0], []).append((mod.import_name, row[1], row[2]))

    # Index direct uppercase call sites (`Cls(...)`) across all files so chained calls
    # (`return CropRequest(...).execute()`) omitted from `mod.constructions` are discovered too.
    calls_by_short_name: dict[str, list[tuple[str, str, int]]] = {}
    for path, calls in index.call_sites_by_path.items():
        path_str = str(path)
        mod_name = mod_by_path.get(path_str, "")
        if not mod_name:
            continue
        for callee_leaf, _dotted, line, scope, _depth, _expr in calls:
            if callee_leaf and callee_leaf[0].isupper():
                calls_by_short_name.setdefault(callee_leaf, []).append((mod_name, scope, line))

    refs_by_fqn: dict[str, list[tuple[str, int, str, str]]] = {}
    for path, refs in index.references_by_path.items():
        for sym_fqn, line, scope, kind, _ctx in refs:
            if kind != "import":
                refs_by_fqn.setdefault(sym_fqn, []).append((str(path), line, scope, kind))

    parsed_trees: dict[str, tuple[ast.Module, dict[int, ast.ClassDef]]] = {}

    def _parsed_file(path_str: str) -> tuple[ast.Module, dict[int, ast.ClassDef]] | None:
        cached = parsed_trees.get(path_str)
        if cached is not None:
            return cached
        parsed_pair = _parse_module_source_safe(path_str)
        if parsed_pair is None:
            return None
        tree = parsed_pair[1]
        by_line = top_level_class_defs_by_line(tree)
        parsed_trees[path_str] = (tree, by_line)
        return tree, by_line

    rows: list[SingleCallerWrapperCollapseRow] = []
    for cls_rec in index.classes_by_fqn.values():
        if _class_has_non_collapsible_ancestor(index, cls_rec) or cls_rec.is_abstract:
            continue
        if index.all_subclasses(cls_rec.fqn):
            continue
        if any(
            base.split("[", 1)[0].rsplit(".", 1)[-1] not in ("object", "Generic")
            for base in cls_rec.raw_bases
        ):
            continue
        if cls_rec.fqn in sibling_used_fqns or cls_rec.short_name in sibling_used_names:
            continue
        if any(marker in cls_rec.short_name for marker in _OPEN_COLLAPSE_EXCLUSION_MARKERS):
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        non_init_methods = [
            m
            for m in cls_rec.members
            if m[5] and m[0] not in ("__init__", "__post_init__", "__repr__", "__eq__", "__hash__")
        ]
        if not non_init_methods:
            continue

        importers = importers_by_fqn.get(cls_rec.fqn, set())
        allowed_caller_mods = importers | {cls_rec.owner_module}
        ctor_map: dict[tuple[str, str, int], None] = {}
        for item in ctors_by_fqn.get(cls_rec.fqn, ()):
            ctor_map[item] = None
        for mod_name, scope, line in calls_by_short_name.get(cls_rec.short_name, ()):
            if mod_name in allowed_caller_mods and not (scope == cls_rec.fqn or scope.startswith(f"{cls_rec.fqn}.")):
                ctor_map[(mod_name, scope, line)] = None
        ctors = list(ctor_map)
        if not ctors:
            continue
        caller_scopes = {(m, s) for m, s, _l in ctors}
        if len(caller_scopes) != 1:
            continue
        caller_mod, caller_scope = next(iter(caller_scopes))
        # Reject if any module other than `caller_mod` imports `cls_rec` (e.g. barrel `__init__.py`).
        if any(imp_mod != caller_mod for imp_mod in importers):
            continue
        ext_refs = [
            r
            for r in refs_by_fqn.get(cls_rec.fqn, [])
            if not (r[2] == cls_rec.fqn or r[2].startswith(f"{cls_rec.fqn}."))
        ]
        caller_path = str(index.module_source_path(caller_mod))
        if any(r[0] != caller_path for r in ext_refs):
            continue

        wrapper_path = str(index.module_source_path(cls_rec.owner_module))
        wrapper_parsed = _parsed_file(wrapper_path)
        caller_parsed = _parsed_file(caller_path)
        if wrapper_parsed is None or caller_parsed is None:
            continue
        wrapper_tree, wrapper_classes = wrapper_parsed
        caller_tree, _caller_classes = caller_parsed
        wrapper_node = wrapper_classes.get(cls_rec.start_line)
        if wrapper_node is None:
            continue
        call_lines = tuple(sorted({ln for _m, _s, ln in ctors}))
        screened = screen_single_caller_wrapper_candidate(
            wrapper_node=wrapper_node,
            wrapper_module_tree=wrapper_tree,
            caller_tree=caller_tree,
            caller_lines_of_calls=call_lines,
            wrapper_simple=cls_rec.short_name,
        )
        if screened is None:
            continue
        attr_needle = screened.external_attr_needle()
        if attr_needle:
            if any(r[1] not in call_lines for r in ext_refs):
                continue
            needle = f".{attr_needle}"
            has_external_attr = False
            for mod in index.modules:
                mp = str(index.module_source_path(mod.import_name))
                if mp == caller_path:
                    continue
                try:
                    mod_text = Path(mp).read_text(encoding="utf-8")
                except OSError:
                    continue
                if needle not in mod_text:
                    continue
                parsed_other = _parsed_file(mp)
                if parsed_other is None:
                    continue
                scanner = _ExternalAttrScanner(attr_needle, ())
                scanner.visit(parsed_other[0])
                if scanner.hit_line:
                    has_external_attr = True
                    break
            if has_external_attr:
                continue

        same_file = cls_rec.owner_module == caller_mod
        class_loc = max(cls_rec.stop_line - cls_rec.start_line + 1, 1)
        est_deleted_loc = min(max(class_loc // 6, 4), 18)
        rows.append(
            SingleCallerWrapperCollapseRow(
                location=f"{rel}:{cls_rec.start_line}",
                estimated_net_loc=-est_deleted_loc,
                net_classes=-1,
                cls_fqn=cls_rec.fqn,
                local_qualname=cls_rec.local_qualname,
                file_path=wrapper_path,
                command=(
                    f"nra codemod collapse-single-caller-wrapper --root {index.root} "
                    f"{rel} {cls_rec.local_qualname}"
                ),
                caller_scope=caller_scope,
                collapse_mode=screened.mode_name,
                class_loc=class_loc,
                confidence_bonus=screened.confidence_bonus(same_file=same_file),
                same_file=same_file,
            )
        )
    rows.sort(
        key=lambda row: (
            0 if row.same_file else 1,
            row.estimated_net_loc,
            -row.class_loc,
            row.cls_fqn,
        )
    )
    return rows


_SHADOW_ENUM_BASE_NAMES: frozenset[str] = frozenset(
    {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
)
_SHADOW_ENUM_ALLOWED_ROOT_BASES: frozenset[str] = frozenset(
    {"ABC", "Generic", "EnumKeyedStrategyMixin", "KeyedAutoRegistry", "object"}
)


def _find_shadow_enum_strategy_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[ShadowEnumStrategyCollapseRow]:
    """Fast indexed discovery of same-file stateless shadow-enum strategies collapsible onto their Enum."""
    del siblings
    enums_by_module: dict[str, dict[str, tuple[QueryClassRecord, frozenset[str]]]] = {}
    for cls_rec in index.classes_by_fqn.values():
        if not any(
            raw_base.split("[", 1)[0].rsplit(".", 1)[-1] in _SHADOW_ENUM_BASE_NAMES
            for raw_base in cls_rec.raw_bases
        ):
            continue
        member_names = frozenset(
            m[0] for m in cls_rec.members if m[1] in ("attr", "field") and not m[0].startswith("_")
        )
        if len(member_names) < 2:
            continue
        enums_by_module.setdefault(cls_rec.owner_module, {})[cls_rec.local_qualname] = (
            cls_rec,
            member_names,
        )
    if not enums_by_module:
        return []

    descendants: dict[str, list[QueryClassRecord]] = {}
    for cls_rec in index.classes_by_fqn.values():
        for anc_fqn in index.c3_mro(cls_rec.fqn)[1:]:
            if anc_fqn in index.classes_by_fqn:
                descendants.setdefault(anc_fqn, []).append(cls_rec)

    parsed_cache: dict[str, tuple[str, ast.Module] | None] = {}
    candidates: list[tuple[ShadowEnumStrategyCollapseRow, frozenset[str], int]] = []

    for base_fqn, desc_list in descendants.items():
        base_rec = index.classes_by_fqn[base_fqn]
        if "." in base_rec.local_qualname:
            continue
        mod_enums = enums_by_module.get(base_rec.owner_module)
        if not mod_enums or base_rec.local_qualname in mod_enums:
            continue
        src_path = index.module_source_path(base_rec.owner_module)
        rel_path = index.relpath(src_path)
        if subtrees and not matches_subtrees(rel_path, subtrees):
            continue
        if any(
            raw_base.split("[", 1)[0].rsplit(".", 1)[-1] not in _SHADOW_ENUM_ALLOWED_ROOT_BASES
            for raw_base in base_rec.raw_bases
        ):
            continue
        if any(desc.owner_module != base_rec.owner_module for desc in desc_list):
            continue
        leaves = [
            desc for desc in desc_list
            if not descendants.get(desc.fqn) and not desc.is_abstract
        ]
        if len(leaves) < 2:
            continue
        if any(
            bool(rec.dataclass_fields)
            or any(m[0] in ("__init__", "__new__", "__post_init__") for m in rec.members)
            for rec in (base_rec, *desc_list)
        ):
            continue

        if src_path not in parsed_cache:
            parsed_cache[src_path] = _parse_module_source_safe(src_path)
        parsed = parsed_cache[src_path]
        if parsed is None:
            continue
        _src_text, tree = parsed
        exported_all = _module_all_exported_names(tree)
        if exported_all and any(
            rec.local_qualname in exported_all for rec in (base_rec, *desc_list)
        ):
            continue
        nodes_by_line = {
            node.lineno: node for node in _ClassDefCollector.collect(tree)
        }
        enum_lookup = {q: q for q in mod_enums}
        for q in list(mod_enums):
            if "." not in q:
                enum_lookup[q] = q

        bindings: dict[tuple[str, str], set[str]] = {}
        for leaf in leaves:
            leaf_node = nodes_by_line.get(leaf.start_line)
            if leaf_node is None:
                continue
            for attr_name, enum_q, member_name in extract_enum_key_bindings_from_class_node(
                leaf_node, enum_lookup
            ):
                if member_name in mod_enums[enum_q][1]:
                    bindings.setdefault((attr_name, enum_q), set()).add(member_name)

        leaf_fqn_set = frozenset(leaf.fqn for leaf in leaves)
        for (attr_name, enum_q), members in bindings.items():
            if len(members) != len(leaves):
                continue
            total_enum_members = len(mod_enums[enum_q][1])
            if len(leaves) != total_enum_members and not (
                total_enum_members >= 3 and len(leaves) == total_enum_members - 1
            ):
                continue
            deleted_recs = (base_rec, *desc_list)
            deleted_count = len(deleted_recs)
            total_hierarchy_loc = sum(
                max(rec.line_span[1] - rec.line_span[0] + 1, 3) for rec in deleted_recs
            )
            est_saved = max(total_hierarchy_loc // 2, deleted_count * 6)
            deleted_specs = tuple(f"{src_path}:{rec.local_qualname}" for rec in deleted_recs)
            row = ShadowEnumStrategyCollapseRow(
                location=f"{rel_path}:{base_rec.start_line}",
                estimated_net_loc=-est_saved,
                net_classes=-deleted_count,
                cls_fqn=base_rec.fqn,
                file_path=src_path,
                local_qualname=base_rec.local_qualname,
                command=(
                    f"nra codemod collapse-shadow-enum-strategy --root {index.root} "
                    f"{rel_path} {base_rec.local_qualname}"
                ),
                enum_qualname=enum_q,
                key_attribute=attr_name,
                leaf_count=len(leaves),
                total_enum_members=total_enum_members,
                deleted_class_specs=deleted_specs,
            )
            candidates.append((row, leaf_fqn_set, len(index.c3_mro(base_fqn))))

    if not candidates:
        return []
    by_exact: dict[tuple[frozenset[str], str, str], list[tuple[ShadowEnumStrategyCollapseRow, frozenset[str], int]]] = {}
    for item in candidates:
        row, leaf_set, _depth = item
        by_exact.setdefault((leaf_set, row.key_attribute, row.enum_qualname), []).append(item)
    deduped = [
        min(group, key=lambda item: (item[2], item[0].cls_fqn))
        for group in by_exact.values()
    ]
    rows = [
        row
        for row, leaf_set, _depth in deduped
        if not any(
            other_row is not row
            and other_row.key_attribute == row.key_attribute
            and other_row.enum_qualname == row.enum_qualname
            and leaf_set < other_leaf_set
            for other_row, other_leaf_set, _other_depth in deduped
        )
    ]
    rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    return rows


_FAST_CHAIN_VERBS: frozenset[str] = frozenset(
    {
        "delete-dead-module",
        "dissolve",
        "inline-thin-module",
        "collapse-phantom-abc",
        "collapse-mixin",
        "collapse-namespace-class",
        "collapse-single-caller-wrapper",
        "collapse-wrapper-tower",
        "collapse-shadow-enum-strategy",
        "collapse-hollow-to-enum",
        "collapse-stateful-leaves-to-enum",
        "collapse-hollow-subclasses",
        "push-enum-switch",
        "merge-parallel-classes",
        "collapse-converter-chain",
    }
)
_ALL_CHAIN_VERBS: frozenset[str] = _FAST_CHAIN_VERBS | frozenset(
    {
        "delete-member",
        "inline-forwarder",
        "adopt-mixin",
        "extract-mixin",
    }
)


def _parse_chain_verbs(
    raw_verbs: str,
    *,
    fast_only: bool,
    raw_exclude_verbs: str = "",
) -> frozenset[str] | None:
    if fast_only:
        selected = set(_FAST_CHAIN_VERBS)
    elif raw_verbs.strip():
        requested = frozenset(part.strip() for part in raw_verbs.split(",") if part.strip())
        unknown = sorted(requested - _ALL_CHAIN_VERBS)
        if unknown:
            raise ValueError(
                f"unknown --verbs value(s): {', '.join(unknown)} "
                f"(valid: {', '.join(sorted(_ALL_CHAIN_VERBS))})"
            )
        selected = set(requested)
    elif not raw_exclude_verbs.strip():
        return None
    else:
        selected = set(_ALL_CHAIN_VERBS)

    if raw_exclude_verbs.strip():
        excluded = frozenset(part.strip() for part in raw_exclude_verbs.split(",") if part.strip())
        unknown_excl = sorted(excluded - _ALL_CHAIN_VERBS)
        if unknown_excl:
            raise ValueError(
                f"unknown --exclude-verbs/--exclude-ops value(s): {', '.join(unknown_excl)} "
                f"(valid: {', '.join(sorted(_ALL_CHAIN_VERBS))})"
            )
        selected.difference_update(excluded)
    return frozenset(selected)


_DEFAULT_FULL_MAX_MODULES = 400
_PhaseT = TypeVar("_PhaseT")


@dataclass(frozen=True)
class LeveragePhaseTiming:
    """Recorded wall-clock duration for one leverage query phase."""

    phase: str
    elapsed_ms: float


class _LeveragePhaseTimer:
    """Measure and rank wall-clock phase timings during a leverage query run."""

    def __init__(self) -> None:
        self._timings: list[LeveragePhaseTiming] = []

    def measure(self, phase: str, fn: Callable[[], _PhaseT]) -> _PhaseT:
        QueryProgress.phase(f"Resolving leverage: {phase}")
        started = time.perf_counter()
        result = fn()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._timings.append(LeveragePhaseTiming(phase=phase, elapsed_ms=elapsed_ms))
        return result

    def ranked(self) -> tuple[LeveragePhaseTiming, ...]:
        return tuple(sorted(self._timings, key=lambda item: (-item.elapsed_ms, item.phase)))

    def total_ms(self) -> float:
        return sum(item.elapsed_ms for item in self._timings)


class LeverageQueryVerb(PlanEmittingQueryMixin, SubtreeScoped, _RootOnlyQueryVerb):
    verb_name = "leverage"
    help_text = (
        "First-contact meta-query ranking net-negative code/class deletion levers "
        "(bounded fast map by default on large repos >400 modules; pass --full for deep "
        "cross-module analyses, --fast-only to force fast mode, --timing for ranked phase timings)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict leverage report to relative subtree prefix (repeatable)")
        parser.add_argument(
            "--min-lines",
            type=int,
            default=400,
            help="Minimum line count for monolith candidates (default: 400)",
        )
        parser.add_argument(
            "--min-motif-loc",
            type=int,
            default=30,
            help="Minimum estimated removable prod LOC for cross-module motif clusters (default: 30)",
        )
        parser.add_argument(
            "--min-net-loc",
            type=int,
            default=0,
            help="Minimum estimated LOC reduction for net-negative targets / --emit-chain (default: 0)",
        )
        parser.add_argument(
            "--emit-chain",
            "--emit-plan",
            dest="emit_plan",
            action="store_true",
            help=(
                "Emit one unified dependency-ordered JSON plan (`{'steps': [...]}`) combining "
                "all executable net-negative targets (fast zero-mypy class collapses first, then "
                "extract-mixin, delete-member, inline-forwarder) pipeable into "
                "`nra codemod chain --skip-unproved --plan -`"
            ),
        )
        parser.add_argument(
            "--verbs",
            default="",
            help=(
                "Comma-separated subset of chain verbs for --emit-chain "
                "(delete-dead-module,dissolve,inline-thin-module,collapse-phantom-abc,"
                "collapse-mixin,collapse-namespace-class,collapse-single-caller-wrapper,collapse-wrapper-tower,"
                "collapse-shadow-enum-strategy,collapse-hollow-to-enum,collapse-stateful-leaves-to-enum,collapse-hollow-subclasses,"
                "push-enum-switch,push-type-switch,merge-parallel-classes,"
                "extract-mixin,delete-member,inline-forwarder)"
            ),
        )
        parser.add_argument(
            "--exclude-verbs",
            "--exclude-ops",
            dest="exclude_verbs",
            default="",
            help=(
                "Comma-separated chain verbs to omit from --emit-chain "
                "(e.g. --exclude-ops inline-forwarder)"
            ),
        )
        parser.add_argument(
            "--full",
            action="store_true",
            help=(
                f"Run all deep cross-module leverage phases even on large repos "
                f"(> {_DEFAULT_FULL_MAX_MODULES} modules)"
            ),
        )
        parser.add_argument(
            "--fast-only",
            action="store_true",
            help=(
                "Restrict report and --emit-chain to fast zero-mypy classitis/module collapse "
                "targets + IMPL-1/2/3 dispatch switches (skips slow adoption/parallel/monolith scans; "
                "default --limit 40 in report mode)"
            ),
        )
        parser.add_argument(
            "--max-thin-lines",
            type=int,
            default=_THIN_MODULE_MAX_LINES,
            help=(
                f"Maximum line count for inline-thin-module candidates "
                f"(default: {_THIN_MODULE_MAX_LINES}; 0 = unlimited)"
            ),
        )
        parser.add_argument(
            "--max-thin-symbols",
            type=int,
            default=_THIN_MODULE_MAX_SYMBOLS,
            help=(
                f"Maximum top-level declarations for inline-thin-module candidates "
                f"(default: {_THIN_MODULE_MAX_SYMBOLS}; 0 = unlimited)"
            ),
        )
        parser.add_argument(
            "--allow-internal",
            action="store_true",
            help=(
                "Allow inline-thin-module to emit modules under [tool.nominal-refactor-advisor] "
                "public-modules prefixes when verified against --with sibling repos "
                "(console/gui/manifest entry points stay protected)"
            ),
        )
        parser.add_argument(
            "--limit",
            type=ResultLimit.parse,
            default=None,
            metavar="N",
            help="Max items per lever section (default: 8 for full report, 40 for --fast-only report, 60 for --emit-chain; 0 = all)",
        )

    @classmethod
    @_with_leverage_ast_session
    def collect_chain_plan(
        cls,
        index: RepositoryQueryIndex,
        *,
        subtrees: Sequence[str] = (),
        siblings: Sequence[RepositoryQueryIndex] = (),
        min_net_loc: int = 0,
        limit: ResultLimit = FirstRows(60),
        exclude_step_keys: frozenset[tuple[str, ...]] = frozenset(),
        verbs: frozenset[str] | None = None,
        max_thin_lines: int = _THIN_MODULE_MAX_LINES,
        max_thin_symbols: int = _THIN_MODULE_MAX_SYMBOLS,
        allow_internal: bool = False,
        explicit_with_roots: tuple[str, ...] = (),
    ) -> LeverageChainPlan:
        """Collect executable net-negative collapse steps (fast zero-mypy collapses first)."""
        normalized_subtrees = normalize_subtree_prefixes(subtrees)
        with_roots = explicit_with_roots or tuple(str(sib.root) for sib in siblings)
        siblings = _with_same_repo_sibling_indexes(index, siblings)
        min_loc = max(int(min_net_loc), 0)
        allowed_verbs = verbs if verbs is not None else _ALL_CHAIN_VERBS

        dead_modules, thin_module_inlines = _find_dead_and_thin_modules(
            index,
            normalized_subtrees,
            siblings,
            want_dead=bool({"delete-dead-module", "dissolve"} & allowed_verbs),
            want_thin="inline-thin-module" in allowed_verbs,
            max_thin_lines=max_thin_lines,
            max_thin_symbols=max_thin_symbols,
            allow_internal=allow_internal,
        )
        zero_caller_list: tuple[ZeroCallerCapabilityMethod, ...] = ()
        if "delete-member" in allowed_verbs:
            adopt_ns = argparse.Namespace(
                root=str(index.root),
                consumer_subtrees=list(normalized_subtrees),
                capabilities="*Capability,*Policy,*Mixin,*Controller",
                consumer_bases=[],
                consumer_entries=[],
                hops=2,
                html_path="",
                limit=FirstRows(200),
            )
            adopt_snap = AdoptionMatrixQueryVerb.analyze(index, adopt_ns, siblings=siblings)
            zero_caller_list = (
                tuple(
                    row
                    for row in adopt_snap.zero_caller_rows
                    if matches_subtrees(row.location.rsplit(":", 1)[0], normalized_subtrees)
                )
                if normalized_subtrees
                else adopt_snap.zero_caller_rows
            )
        pure_forwarders = (
            _find_pure_forwarders(index, normalized_subtrees, siblings)
            if "inline-forwarder" in allowed_verbs
            else []
        )
        phantom_abc_collapses = (
            _find_phantom_abc_collapses(index, normalized_subtrees, siblings)
            if "collapse-phantom-abc" in allowed_verbs
            else []
        )
        single_consumer_collapses = (
            _find_single_consumer_collapses(index, normalized_subtrees, siblings).candidates
            if "collapse-mixin" in allowed_verbs
            else []
        )
        namespace_class_collapses = (
            _find_namespace_class_collapses(index, normalized_subtrees, siblings)
            if "collapse-namespace-class" in allowed_verbs
            else []
        )
        single_caller_wrappers = (
            _find_single_caller_wrapper_collapses(index, normalized_subtrees, siblings)
            if "collapse-single-caller-wrapper" in allowed_verbs
            else []
        )
        wrapper_tower_collapses = (
            _find_wrapper_tower_collapses(index, normalized_subtrees, siblings)
            if "collapse-wrapper-tower" in allowed_verbs
            else []
        )
        shadow_enum_strategies = (
            _find_shadow_enum_strategy_collapses(index, normalized_subtrees, siblings)
            if "collapse-shadow-enum-strategy" in allowed_verbs
            else []
        )
        hollow_enum_collapses = (
            _find_hollow_enum_collapses(index, normalized_subtrees, siblings)
            if "collapse-hollow-to-enum" in allowed_verbs
            else []
        )
        stateful_leaf_enum_collapses = (
            _find_stateful_leaf_enum_collapses(
                index,
                normalized_subtrees,
                siblings,
                excluded_base_fqns=frozenset(he.cls_fqn for he in hollow_enum_collapses),
            )
            if "collapse-stateful-leaves-to-enum" in allowed_verbs
            else []
        )
        hollow_subclass_collapses = (
            _find_hollow_subclass_collapses(index, normalized_subtrees, siblings)
            if "collapse-hollow-subclasses" in allowed_verbs
            else []
        )
        dead_private_methods = (
            _find_dead_private_methods(
                index,
                normalized_subtrees,
                siblings,
                dead_module_names=frozenset(d.module_name for d in dead_modules),
                excluded_specs=frozenset(),
            )
            if "delete-member" in allowed_verbs
            else []
        )
        enum_switch_pushes = (
            _find_enum_switch_pushes(index, normalized_subtrees, siblings)
            if "push-enum-switch" in allowed_verbs
            else []
        )
        type_switch_pushes = (
            _find_dispatch_switches(index, normalized_subtrees)
            if "push-type-switch" in allowed_verbs
            else []
        )
        wants_merge = "merge-parallel-classes" in allowed_verbs
        wants_converter = "collapse-converter-chain" in allowed_verbs
        wants_mixin_hoist = bool({"adopt-mixin", "extract-mixin"} & allowed_verbs)
        dto_overlaps: list[DtoOverlapCluster] = []
        converter_chains: list[ConverterChainRow] = []
        parallel_class_merges: list[ParallelClassMergeRow] = []
        if wants_merge or wants_mixin_hoist:
            dto_overlaps = find_dto_overlap_clusters(index, normalized_subtrees, target_filter="")
        if wants_merge or wants_converter:
            converter_chains = find_converter_chains(index, normalized_subtrees, target_filter="")
        if wants_merge:
            parallel_class_merges = _find_parallel_class_merges(
                index, normalized_subtrees, siblings, dto_overlaps, converter_chains
            )
        shared_grid: SharedDeclarations | None = None
        shared_method_grid: SharedDeclarations | None = None
        shared_member_hoists = []
        shared_method_hoists = []
        if wants_mixin_hoist:
            scoped_classes = [
                record
                for record in index.classes_by_fqn.values()
                if not normalized_subtrees
                or matches_subtrees(
                    index.relpath(index.module_source_path(record.owner_module)),
                    normalized_subtrees,
                )
            ]
            shared_grid = SharedDeclarations(index, MemberKind, scoped_classes)
            hoist_floor = -max(min_loc, 1)
            shared_member_hoists = [
                block
                for block in shared_grid.blocks(2)
                if block.estimated_net_loc <= hoist_floor
            ]
            shared_method_grid = SharedDeclarations(index, MethodKind, scoped_classes)
            shared_method_hoists = [
                block
                for block in shared_method_grid.blocks(1)
                if block.estimated_net_loc <= hoist_floor
            ]

        candidates: list[tuple[int, int, int, int, str, tuple[str, ...]]] = []
        seen: set[tuple[str, ...]] = set(exclude_step_keys)

        def _add_candidate(
            phase_order: int,
            step: tuple[str, ...],
            *,
            verb: str,
            net_loc: int,
            net_classes: int,
            confidence_bonus: int = 0,
        ) -> None:
            if verb not in allowed_verbs or -net_loc < min_loc or step in seen:
                return
            seen.add(step)
            impact = max(-net_loc, 0) + confidence_bonus
            candidates.append((phase_order, impact, net_loc, net_classes, verb, step))

        # Phase 0: Whole dead-module deletions and empty/re-export dissolutions.
        for dead in dead_modules:
            _add_candidate(
                0,
                dead.chain_step(),
                verb=dead.verb,
                net_loc=dead.estimated_net_loc,
                net_classes=dead.net_classes,
                confidence_bonus=18,
            )

        # Phase 1: Fast zero-mypy structural module & class collapses (`inline-thin-module`,
        # `collapse-phantom-abc`, `collapse-mixin`, `collapse-hollow-subclasses`,
        # `merge-parallel-classes`) — banked first so chains realize all fast wins before
        # any mypy-heavy wave runs.
        phase1_dropped_specs: set[str] = set()
        for thin in thin_module_inlines:
            _add_candidate(
                1,
                thin.chain_step(),
                verb="inline-thin-module",
                net_loc=thin.estimated_net_loc,
                net_classes=0,
                confidence_bonus=14,
            )
        for ph in phantom_abc_collapses:
            conf_bonus = 14 if ph.resolution_kind == "dead" else (12 if ph.same_file else 8)
            _add_candidate(
                1,
                ph.chain_step(),
                verb="collapse-phantom-abc",
                net_loc=ph.estimated_net_loc,
                net_classes=ph.net_classes,
                confidence_bonus=conf_bonus,
            )
            phase1_dropped_specs.add(f"{ph.file_path}:{ph.local_qualname}")
        for sc in single_consumer_collapses:
            if f"{sc.file_path}:{sc.local_qualname}" in phase1_dropped_specs:
                continue
            conf_bonus = (10 if sc.same_file else 0) + (6 if sc.external_ref_count == 0 else 0)
            _add_candidate(
                1,
                sc.chain_step(),
                verb="collapse-mixin",
                net_loc=sc.estimated_net_loc,
                net_classes=sc.net_classes,
                confidence_bonus=conf_bonus,
            )
            phase1_dropped_specs.add(f"{sc.file_path}:{sc.local_qualname}")
        for nc in namespace_class_collapses:
            _add_candidate(
                1,
                nc.chain_step(),
                verb="collapse-namespace-class",
                net_loc=nc.estimated_net_loc,
                net_classes=nc.net_classes,
                confidence_bonus=12,
            )
            phase1_dropped_specs.add(f"{nc.file_path}:{nc.local_qualname}")
        for sw in single_caller_wrappers:
            _add_candidate(
                1,
                sw.chain_step(),
                verb="collapse-single-caller-wrapper",
                net_loc=sw.estimated_net_loc,
                net_classes=sw.net_classes,
                confidence_bonus=sw.confidence_bonus,
            )
            phase1_dropped_specs.add(f"{sw.file_path}:{sw.local_qualname}")
        for wt in wrapper_tower_collapses:
            _add_candidate(
                1,
                wt.chain_step(),
                verb="collapse-wrapper-tower",
                net_loc=wt.estimated_net_loc,
                net_classes=wt.net_classes,
                confidence_bonus=15,
            )
            phase1_dropped_specs.update(wt.deleted_class_specs)
        for se in shadow_enum_strategies:
            _add_candidate(
                1,
                se.chain_step(),
                verb="collapse-shadow-enum-strategy",
                net_loc=se.estimated_net_loc,
                net_classes=se.net_classes,
                confidence_bonus=15,
            )
            phase1_dropped_specs.update(se.deleted_class_specs)
        for he in hollow_enum_collapses:
            if f"{he.file_path}:{he.local_qualname}" in phase1_dropped_specs:
                continue
            _add_candidate(
                1,
                he.chain_step(),
                verb="collapse-hollow-to-enum",
                net_loc=he.estimated_net_loc,
                net_classes=he.net_classes,
                confidence_bonus=14,
            )
            phase1_dropped_specs.add(f"{he.file_path}:{he.local_qualname}")
            phase1_dropped_specs.update(he.target_specs)
        for sl in stateful_leaf_enum_collapses:
            if f"{sl.file_path}:{sl.local_qualname}" in phase1_dropped_specs:
                continue
            _add_candidate(
                1,
                sl.chain_step(),
                verb="collapse-stateful-leaves-to-enum",
                net_loc=sl.estimated_net_loc,
                net_classes=sl.net_classes,
                confidence_bonus=13,
            )
            phase1_dropped_specs.add(f"{sl.file_path}:{sl.local_qualname}")
            phase1_dropped_specs.update(sl.target_specs)
        for hc in hollow_subclass_collapses:
            if f"{hc.file_path}:{hc.local_qualname}" in phase1_dropped_specs:
                continue
            _add_candidate(
                1,
                hc.chain_step(),
                verb="collapse-hollow-subclasses",
                net_loc=hc.estimated_net_loc,
                net_classes=hc.net_classes,
                confidence_bonus=12,
            )
            phase1_dropped_specs.update(hc.target_specs)
        for esp in enum_switch_pushes:
            _add_candidate(
                1,
                esp.chain_step(),
                verb="push-enum-switch",
                net_loc=esp.estimated_net_loc,
                net_classes=0,
                confidence_bonus=10,
            )
        for tsw in type_switch_pushes:
            step = tsw.chain_step(index.root)
            if step is None:
                continue
            _add_candidate(
                1,
                step,
                verb="push-type-switch",
                net_loc=-max(tsw.span_lines - 2, 1),
                net_classes=0,
                confidence_bonus=9,
            )
        for pm in parallel_class_merges:
            _add_candidate(
                1,
                pm.chain_step(),
                verb="merge-parallel-classes",
                net_loc=pm.estimated_net_loc,
                net_classes=pm.net_classes,
                confidence_bonus=12,
            )
            phase1_dropped_specs.update(pm.drop_specs)
        for dm in dead_private_methods:
            if f"{dm.file_path}:{dm.local_qualname}" in phase1_dropped_specs:
                continue
            _add_candidate(
                3,
                dm.chain_step(),
                verb="delete-member",
                net_loc=dm.estimated_net_loc,
                net_classes=0,
                confidence_bonus=8,
            )
        if "collapse-converter-chain" in allowed_verbs and converter_chains:
            has_proj = index_has_project_dataclass(index)
            for conv in converter_chains:
                conv_step = converter_chain_step(index, conv, has_project_dataclass=has_proj)
                if conv_step is None:
                    continue
                _add_candidate(
                    1,
                    conv_step,
                    verb="collapse-converter-chain",
                    net_loc=-max(conv.estimated_removable_loc, 1),
                    net_classes=0,
                    confidence_bonus=13,
                )

        # Phase 2: Net-negative MI factoring (`adopt-mixin`, `extract-mixin`) from shared
        # member/method blocks and overlapping DTO field clusters — ordered ahead of
        # mypy-heavy `delete-member` and `inline-forwarder`.
        if wants_mixin_hoist and dto_overlaps:
            dto_import_cache: dict[str, frozenset[str]] = {}
            dto_used_names: set[str] = {
                record.local_qualname.rsplit(".", 1)[-1]
                for record in index.classes_by_fqn.values()
            }
            for dto, dto_verb, dto_step in dto_overlap_hoist_steps(
                index,
                dto_overlaps,
                import_cache=dto_import_cache,
                used_names=dto_used_names,
            ):
                if any(spec in phase1_dropped_specs for spec in dto_step):
                    continue
                is_adopt = dto_verb == "adopt-mixin"
                est_dto_loc = -(
                    (len(dto.classes) - 1) * max(len(dto.shared_fields), 3)
                    - (0 if is_adopt else 3)
                )
                _add_candidate(
                    2,
                    dto_step,
                    verb=dto_verb,
                    net_loc=est_dto_loc,
                    net_classes=0 if is_adopt else 1,
                    confidence_bonus=10 if is_adopt else 4,
                )
        for grid, hoist_blocks in (
            (shared_grid, shared_member_hoists),
            (shared_method_grid, shared_method_hoists),
        ):
            if grid is None or not hoist_blocks:
                continue
            for block, raw_step in grid.chain_step_pairs(hoist_blocks, limit=limit):
                step_tuple = tuple(raw_step)
                from_specs = (
                    step_tuple[step_tuple.index("--from") + 1].split(",")
                    if "--from" in step_tuple and step_tuple.index("--from") + 1 < len(step_tuple)
                    else ()
                )
                if from_specs and sum(1 for spec in from_specs if spec not in phase1_dropped_specs) < 2:
                    continue
                step_verb = step_tuple[0] if step_tuple else "extract-mixin"
                is_adopt = step_verb == "adopt-mixin"
                _add_candidate(
                    2,
                    step_tuple,
                    verb=step_verb,
                    net_loc=block.estimated_net_loc - (3 if is_adopt else 0),
                    net_classes=0 if is_adopt else 1,
                    confidence_bonus=10 if is_adopt else 0,
                )

        # Phase 3: Dead zero-caller suitcase methods (no unresolved external ABC base).
        for zero_row in zero_caller_list:
            if zero_row.unresolved_external_bases:
                continue
            cls_rec = index.classes_by_fqn.get(zero_row.capability_fqn)
            if cls_rec is None:
                continue
            abs_path = str(index.module_source_path(cls_rec.owner_module))
            _add_candidate(
                3,
                ("delete-member", abs_path, cls_rec.local_qualname, zero_row.method),
                verb="delete-member",
                net_loc=-8,
                net_classes=0,
            )

        # Phase 4: Pure 1:1 alias forwarders (`inline-forwarder`).
        for fwd in pure_forwarders:
            _add_candidate(
                4,
                fwd.chain_step(),
                verb="inline-forwarder",
                net_loc=fwd.estimated_net_loc,
                net_classes=0,
            )

        # Pick the highest-leverage candidates across all phases, then order fast collapses
        # and hoists first (`collapse-*`/`merge-*` -> `extract-mixin` -> `delete-member` -> `inline-forwarder`).
        candidates.sort(key=lambda item: (item[2], item[3], -item[1], item[0], item[5]))
        selected = sorted(
            limit.take(candidates),
            key=lambda item: (item[0], -item[1], item[5]),
        )
        breakdown: dict[str, int] = {
            "delete-dead-module": 0,
            "dissolve": 0,
            "inline-thin-module": 0,
            "collapse-phantom-abc": 0,
            "collapse-mixin": 0,
            "collapse-namespace-class": 0,
            "collapse-single-caller-wrapper": 0,
            "collapse-wrapper-tower": 0,
            "collapse-shadow-enum-strategy": 0,
            "collapse-hollow-to-enum": 0,
            "collapse-stateful-leaves-to-enum": 0,
            "collapse-hollow-subclasses": 0,
            "push-enum-switch": 0,
            "push-type-switch": 0,
            "merge-parallel-classes": 0,
            "collapse-converter-chain": 0,
            "delete-member": 0,
            "inline-forwarder": 0,
            "adopt-mixin": 0,
            "extract-mixin": 0,
        }
        steps: list[tuple[str, ...]] = []
        est_net_loc = 0
        est_classes_delta = 0
        for _phase, _impact, net_loc, net_classes, verb, step in selected:
            steps.append(step)
            breakdown[verb] = breakdown.get(verb, 0) + 1
            est_net_loc += net_loc
            est_classes_delta += net_classes

        return LeverageChainPlan(
            root=str(index.root),
            in_subtrees=normalized_subtrees,
            min_net_loc=min_loc,
            steps=tuple(steps),
            step_breakdown=breakdown,
            estimated_net_loc=est_net_loc,
            estimated_classes_delta=est_classes_delta,
            with_roots=with_roots,
        )

    @classmethod
    def execute_for_siblings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        return cls._execute(index, args, siblings=siblings)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        return cls._execute(index, args)

    @classmethod
    @_with_leverage_ast_session
    def _execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex] = (),
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        explicit_siblings = tuple(siblings)
        explicit_with_roots = tuple(str(sibling.root) for sibling in explicit_siblings)
        siblings = _with_same_repo_sibling_indexes(index, explicit_siblings)
        sibling_catalog = _SiblingReferenceCatalog.from_siblings(explicit_siblings)
        explicit_fast = bool(args.fast_only)
        explicit_full = bool(args.full)
        auto_bounded = (
            not explicit_fast
            and not explicit_full
            and not bool(args.emit_plan)
            and len(index.modules) > _DEFAULT_FULL_MAX_MODULES
        )
        fast_only = explicit_fast or auto_bounded
        if auto_bounded:
            print(
                f"[nra query leverage] {len(index.modules)} modules (> {_DEFAULT_FULL_MAX_MODULES}); "
                "running bounded first-contact map (pass --full for deep cross-module analyses, "
                "--timing for ranked phase timings)",
                file=sys.stderr,
            )
        timer = _LeveragePhaseTimer()
        min_lines = max(int(args.min_lines), 100)
        min_motif_loc = max(int(args.min_motif_loc), 0)
        min_net_loc = max(int(args.min_net_loc), 0)
        max_thin_lines = max(int(args.max_thin_lines), 0)
        max_thin_symbols = max(int(args.max_thin_symbols), 0)
        allow_internal = bool(args.allow_internal)
        limit: ResultLimit = (
            args.limit
            if args.limit is not None
            else FirstRows(60 if args.emit_plan else (40 if fast_only else 8))
        )
        if args.emit_plan:
            selected_verbs = _parse_chain_verbs(
                str(args.verbs),
                fast_only=fast_only,
                raw_exclude_verbs=str(args.exclude_verbs),
            )
            plan = cls.collect_chain_plan(
                index,
                subtrees=subtrees,
                siblings=siblings,
                min_net_loc=min_net_loc,
                limit=limit,
                verbs=selected_verbs,
                max_thin_lines=max_thin_lines,
                max_thin_symbols=max_thin_symbols,
                allow_internal=allow_internal,
                explicit_with_roots=explicit_with_roots,
            )
            payload = plan.to_payload()
            return QueryResult.from_lines(
                [json.dumps(payload, indent=2)],
                payload,
            )

        dead_modules, thin_module_inlines = timer.measure(
            "dead_and_thin_modules",
            lambda: _find_dead_and_thin_modules(
                index,
                subtrees,
                siblings,
                want_dead=True,
                want_thin=True,
                max_thin_lines=max_thin_lines,
                max_thin_symbols=max_thin_symbols,
                allow_internal=allow_internal,
            ),
        )
        phantom_abc_collapses = timer.measure(
            "phantom_abc_collapses",
            lambda: _find_phantom_abc_collapses(index, subtrees, siblings),
        )
        single_consumer_map = timer.measure(
            "single_consumer_collapses",
            lambda: _find_single_consumer_collapses(index, subtrees, siblings),
        )
        single_consumer_collapses = single_consumer_map.candidates
        namespace_class_collapses = timer.measure(
            "namespace_class_collapses",
            lambda: _find_namespace_class_collapses(index, subtrees, siblings),
        )
        single_caller_wrappers = timer.measure(
            "single_caller_wrappers",
            lambda: _find_single_caller_wrapper_collapses(index, subtrees, siblings),
        )
        wrapper_tower_collapses: list[WrapperTowerCollapseRow] = []
        shadow_enum_strategies = timer.measure(
            "shadow_enum_strategies",
            lambda: _find_shadow_enum_strategy_collapses(index, subtrees, siblings),
        )
        hollow_enum_collapses = timer.measure(
            "hollow_enum_collapses",
            lambda: _find_hollow_enum_collapses(index, subtrees, siblings),
        )
        stateful_leaf_enum_collapses = timer.measure(
            "stateful_leaf_enum_collapses",
            lambda: _find_stateful_leaf_enum_collapses(
                index,
                subtrees,
                siblings,
                excluded_base_fqns=frozenset(he.cls_fqn for he in hollow_enum_collapses),
            ),
        )
        hollow_subclass_collapses = timer.measure(
            "hollow_subclass_collapses",
            lambda: _find_hollow_subclass_collapses(index, subtrees, siblings),
        )
        enum_switch_pushes = timer.measure(
            "enum_switch_pushes",
            lambda: _find_enum_switch_pushes(index, subtrees, siblings),
        )
        phantom_specs = frozenset(
            f"{ph.file_path}:{ph.local_qualname}" for ph in phantom_abc_collapses
        )
        dead_classes = timer.measure(
            "dead_classes",
            lambda: _find_dead_classes(
                index,
                subtrees,
                siblings,
                sibling_catalog=sibling_catalog,
                dead_module_names=frozenset(d.module_name for d in dead_modules),
                excluded_specs=phantom_specs,
            ),
        )
        dead_private_methods = timer.measure(
            "dead_private_methods",
            lambda: _find_dead_private_methods(
                index,
                subtrees,
                siblings,
                dead_module_names=frozenset(d.module_name for d in dead_modules),
                excluded_specs=phantom_specs,
            ),
        )
        dispatch_switches = timer.measure(
            "dispatch_switches",
            lambda: _find_dispatch_switches(index, subtrees),
        )

        zero_caller_list: tuple[ZeroCallerCapabilityMethod, ...] = ()
        hand_wired_list: tuple[AdoptionCells, ...] = ()
        external_abc_excluded_count = 0
        method_clusters = []
        motif_clusters = []
        suppressed_motif_count = 0
        pure_forwarders: list[PureForwarderRow] = []
        shared_member_hoists = []
        dto_overlaps = timer.measure(
            "dto_overlaps",
            lambda: find_dto_overlap_clusters(index, subtrees, target_filter=""),
        )
        converter_chains: list[ConverterChainRow] = []
        parallel_class_merges: list[ParallelClassMergeRow] = []
        bypasses: list[BypassRoot] = []
        family_generators: list[ArchitecturalGeneratorRow] = []
        singledispatch_matrices: list[SingledispatchMatrixRow] = []
        monoliths: list[LargeModuleRow] = []

        if not fast_only:
            wrapper_tower_collapses = timer.measure(
                "wrapper_tower_collapses",
                lambda: _find_wrapper_tower_collapses(index, subtrees, siblings),
            )
            adopt_ns = argparse.Namespace(
                root=str(index.root),
                consumer_subtrees=list(subtrees),
                capabilities="*Capability,*Policy,*Mixin,*Controller",
                consumer_bases=[],
                consumer_entries=[],
                hops=2,
                html_path="",
                limit=limit.or_first(40),
            )
            adopt_snap = AdoptionMatrixQueryVerb.analyze(index, adopt_ns, siblings=siblings)
            external_abc_excluded_count = adopt_snap.external_abc_excluded_count
            zero_caller_list = (
                tuple(
                    row
                    for row in adopt_snap.zero_caller_rows
                    if matches_subtrees(row.location.rsplit(":", 1)[0], subtrees)
                )
                if subtrees
                else adopt_snap.zero_caller_rows
            )
            hand_wired_list = adopt_snap.hand_wired_rows

            method_clusters = _find_parallel_method_contracts(
                index,
                subtrees,
                target_filter="",
                min_cluster=3,
                siblings=siblings,
            )
            all_motif_clusters = _find_parallel_motif_clusters(
                index,
                subtrees,
                target_filter="",
                min_ops=4,
                min_similarity=0.40,
                min_cluster=2,
                convergent_only=True,
                edge_scope=_AnyModuleEdgeScope,
            )
            singledispatch_matrices = find_singledispatch_matrices(index, subtrees)
            motif_clusters = sorted(
                (
                    mrow
                    for mrow in all_motif_clusters
                    if mrow.estimated_removable_loc >= min_motif_loc
                ),
                key=lambda mrow: (-mrow.estimated_removable_loc, -mrow.score, mrow.location),
            )
            suppressed_motif_count = len(all_motif_clusters) - len(motif_clusters)
            pure_forwarders = timer.measure("pure_forwarders", lambda: _find_pure_forwarders(index, subtrees, siblings))
            scoped_classes = [
                record
                for record in index.classes_by_fqn.values()
                if not subtrees
                or matches_subtrees(
                    index.relpath(index.module_source_path(record.owner_module)), subtrees
                )
            ]
            shared_member_hoists = [
                block
                for block in (
                    *SharedDeclarations(index, MemberKind, scoped_classes).blocks(2),
                    *SharedDeclarations(index, MethodKind, scoped_classes).blocks(1),
                )
                if block.estimated_net_loc <= -6
            ]
            converter_chains = timer.measure("converter_chains", lambda: find_converter_chains(index, subtrees, target_filter=""))
            parallel_class_merges = timer.measure("parallel_class_merges", lambda: _find_parallel_class_merges(index, subtrees, siblings, dto_overlaps, converter_chains))
            bypasses, family_generators = timer.measure("family_tax_and_bypasses", lambda: _collect_family_tax_and_bypasses(index, subtrees))
            monoliths = timer.measure("monoliths", lambda: _find_top_monoliths(index, subtrees, min_lines=min_lines))

        parallel_paths_cmd = ParallelPathsQueryVerb.example_command(
            root_override=str(index.root), in_subtrees=tuple(args.in_subtrees),
        )
        adoption_cmd = AdoptionMatrixQueryVerb.example_command(
            root_override=str(index.root),
            consumer_subtrees=",".join(subtrees) if subtrees else (),
        )
        collapse_items: list[NetNegativeCollapseItem] = []

        def _add_collapse(
            kind: str,
            title: str,
            location: str,
            estimated_net_loc: int,
            net_classes: int,
            detail: str,
            next_command: str,
            *,
            sibling_refs: int = 0,
            sibling_repos: tuple[str, ...] = (),
            executable: bool | None = None,
            repeated_statements: int = 0,
            source_spans: tuple[str, ...] = (),
            common_owner: str = "",
            differing_hooks: tuple[str, ...] = (),
            caller_count: int = 0,
            proposed_design: DesignProposal | None = None,
        ) -> None:
            if -estimated_net_loc < min_net_loc:
                return
            is_codemod = next_command.lstrip().startswith("nra codemod ")
            resolved_exec = is_codemod if executable is None else (executable and is_codemod)
            resolved_proposal = proposed_design or DesignProposal.for_template_fallback(
                executable=resolved_exec,
                common_owner=common_owner,
                differing_hooks=differing_hooks,
                caller_count=caller_count,
            )
            collapse_items.append(
                NetNegativeCollapseItem(
                    location,
                    estimated_net_loc,
                    net_classes,
                    kind,
                    title,
                    detail,
                    next_command,
                    sibling_refs=sibling_refs,
                    sibling_repos=sibling_repos,
                    executable=resolved_exec,
                    repeated_statements=repeated_statements,
                    source_spans=source_spans,
                    common_owner=common_owner,
                    differing_hooks=differing_hooks,
                    caller_count=caller_count,
                    proposed_design=resolved_proposal,
                )
            )

        for dead in dead_modules:
            sib_refs, sib_repos = sibling_catalog.for_module(dead.module_name)
            _add_collapse(
                dead.verb.replace("-", "_"),
                dead.module_name,
                dead.location,
                dead.estimated_net_loc,
                dead.net_classes,
                f"unreached dead module ({dead.verb})",
                dead.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for thin in thin_module_inlines:
            sib_refs, sib_repos = sibling_catalog.for_module(thin.module_name)
            _add_collapse(
                "inline_thin_module",
                f"{thin.module_name} -> {thin.dest_module}",
                thin.location,
                thin.estimated_net_loc,
                0,
                f"single-importer thin module ({thin.symbol_count} decl(s) -> sole owner)",
                thin.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for dc in dead_classes:
            if -dc.estimated_net_loc >= min_net_loc:
                collapse_items.append(dc)
        for dm in dead_private_methods:
            sib_refs, sib_repos = sibling_catalog.for_class(
                dm.cls_fqn, dm.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "delete_dead_private_method",
                f"{dm.local_qualname}.{dm.member_name}",
                dm.location,
                dm.estimated_net_loc,
                0,
                f"unreferenced private method (0 callers, {dm.method_loc}L)",
                dm.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for sd_row in singledispatch_matrices:
            ops_preview = f"{sd_row.operations[0]}..{sd_row.operations[-1]}"
            sd_cmd = SliceQueryVerb.example_command(
                targets=(sd_row.rel_file,),
                root_override=str(index.root),
            )
            _add_collapse(
                "singledispatch_matrix",
                ops_preview,
                sd_row.location,
                -sd_row.shared_work_loc,
                0,
                sd_row.matrix_summary(),
                sd_cmd,
                executable=False,
                repeated_statements=sd_row.repeated_statements,
                source_spans=sd_row.source_spans,
                common_owner=sd_row.owner_module,
                differing_hooks=sd_row.receiver_types,
                caller_count=sd_row.caller_count,
            )
        for mrow in motif_clusters:
            members_preview = ", ".join(m[0].rsplit(".", 1)[-1] for m in mrow.members[:4])
            tag = "HIGH-LOC " if mrow.estimated_removable_loc >= 100 else ""
            rm = mrow.region_match
            m_callers = len({c for _s, _l, callers in mrow.members for c in callers})
            m_hooks = rm.divergent_branches[:4] if rm and rm.divergent_branches else mrow.differing_holes[:4]
            m_spans = rm.member_spans if rm else tuple(m[1] for m in mrow.members[:4])
            _add_collapse(
                "motif",
                members_preview,
                mrow.location,
                -mrow.estimated_removable_loc,
                0,
                f"{tag}score={mrow.score:.2f} {mrow.relation}, {mrow.file_count} files, ops=[{', '.join(mrow.shared_ops[:5])}]",
                parallel_paths_cmd,
                executable=False,
                repeated_statements=rm.matched_statements if rm else len(mrow.shared_ops),
                source_spans=m_spans,
                common_owner=rm.common_owner if rm else mrow.relation_detail,
                differing_hooks=m_hooks,
                caller_count=m_callers,
            )
        for block in shared_member_hoists:
            names_preview = ", ".join(decl.name for decl in block.declarations[:4])
            _add_collapse(
                "shared_members",
                f"{len(block.classes)} classes x ({names_preview})",
                block.location,
                block.estimated_net_loc,
                1,
                f"{block.copies} duplicated declarations ({block.method_count} methods)",
                block.command,
            )
        for hc in hollow_subclass_collapses:
            sib_refs, sib_repos = sibling_catalog.for_class(
                hc.cls_fqn, hc.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_hollow_subclasses",
                f"{hc.local_qualname} ({hc.subclass_count} hollow subclasses)",
                hc.location,
                hc.estimated_net_loc,
                hc.net_classes,
                f"executable codemod: collapses {hc.subclass_count} hollow leaf subclasses",
                hc.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for pm in parallel_class_merges:
            sib_refs, sib_repos = sibling_catalog.for_class(
                pm.cls_fqn, pm.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "merge_parallel_classes",
                f"{pm.local_qualname} <- {', '.join(pm.drop_short_names[:4])}",
                pm.location,
                pm.estimated_net_loc,
                pm.net_classes,
                f"executable codemod: jaccard={pm.jaccard:.2f}, merges {len(pm.drop_specs)} twin class(es)",
                pm.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        dto_import_cache: dict[str, frozenset[str]] = {}
        dto_used_names = {rec.short_name for rec in index.classes_by_fqn.values()}
        proved_dto_steps = {
            id(dto_item): (verb, step)
            for dto_item, verb, step in dto_overlap_hoist_steps(
                index,
                dto_overlaps,
                import_cache=dto_import_cache,
                used_names=dto_used_names,
            )
        }
        for dto in dto_overlaps:
            if dto.estimated_removable_loc <= 0:
                continue
            short_types = ", ".join(c.rsplit(".", 1)[-1] for c in dto.classes[:4])
            proved_dto = proved_dto_steps.get(id(dto))
            if proved_dto is not None:
                dto_verb, dto_step = proved_dto
                dto_cmd = shlex.join(
                    ("nra", "codemod", dto_verb, "--root", str(index.root), *dto_step[1:])
                )
                dto_net_classes = 0 if dto_verb == "adopt-mixin" else 1
                dto_exec = True
            else:
                dto_cmd = parallel_paths_cmd
                dto_net_classes = 0
                dto_exec = False
            _add_collapse(
                "dto_overlap",
                short_types,
                dto.location,
                -dto.estimated_removable_loc,
                dto_net_classes,
                f"jaccard={dto.jaccard:.2f}, {len(dto.shared_fields)} shared fields",
                dto_cmd,
                executable=dto_exec,
            )
        for conv in converter_chains:
            if conv.estimated_removable_loc <= 0:
                continue
            if conv.chain_step():
                conv_next = (
                    f"nra codemod collapse-converter-chain --root {index.root} "
                    f"{index.relpath(conv.file_path)} {conv.local_qualname}"
                )
                conv_detail = (
                    f"proved: {conv.source_type} -> {conv.target_type.rsplit('.', 1)[-1]} "
                    f"({len(conv.copied_fields)} copied fields)"
                )
            else:
                conv_next = (
                    f"nra query symbol --root {index.root} {conv.local_qualname}"
                    if conv.local_qualname
                    else parallel_paths_cmd
                )
                conv_detail = (
                    f"speculative lead: {conv.source_type} -> {conv.target_type.rsplit('.', 1)[-1]} "
                    f"({len(conv.copied_fields)} copied fields)"
                )
            _add_collapse(
                "converter_chain",
                conv.converter.rsplit(".", 1)[-1],
                conv.location,
                -conv.estimated_removable_loc,
                0,
                conv_detail,
                conv_next,
                executable=conv.executable,
            )
        for ph in phantom_abc_collapses:
            sib_refs, sib_repos = sibling_catalog.for_class(
                ph.cls_fqn, ph.local_qualname.rsplit(".", 1)[-1]
            )
            target_label = (
                f"{ph.local_qualname} -> {ph.owner_fqn.rsplit('.', 1)[-1]}"
                if ph.owner_fqn
                else (f"{ph.local_qualname} (dead)" if ph.resolution_kind == "dead" else f"{ph.local_qualname} -> Any")
            )
            _add_collapse(
                "collapse_phantom_abc",
                target_label,
                ph.location,
                ph.estimated_net_loc,
                ph.net_classes,
                f"phantom ABC/Protocol husk ({ph.resolution_kind}, {ph.class_loc}L)",
                ph.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for sc in single_consumer_collapses:
            if f"{sc.file_path}:{sc.local_qualname}" in phantom_specs:
                continue
            sib_refs, sib_repos = sibling_catalog.for_class(
                sc.cls_fqn, sc.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_mixin",
                f"{sc.cls_fqn.rsplit('.', 1)[-1]} -> {sc.sole_child_fqn.rsplit('.', 1)[-1]}",
                sc.location,
                sc.estimated_net_loc,
                sc.net_classes,
                f"single-consumer base/wrapper ({sc.class_loc}L folded into sole owner)",
                sc.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        dead_class_locations = frozenset(dc.location for dc in dead_classes)
        for nc in namespace_class_collapses:
            if nc.location in dead_class_locations:
                continue
            sib_refs, sib_repos = sibling_catalog.for_class(
                nc.cls_fqn, nc.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_namespace_class",
                nc.local_qualname,
                nc.location,
                nc.estimated_net_loc,
                nc.net_classes,
                (
                    f"stateless namespace class ({nc.method_count} method(s)"
                    + (f", {nc.constant_count} const(s)" if nc.constant_count else "")
                    + " -> module functions)"
                ),
                nc.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for sw in single_caller_wrappers:
            sib_refs, sib_repos = sibling_catalog.for_class(
                sw.cls_fqn, sw.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_single_caller_wrapper",
                f"{sw.cls_fqn.rsplit('.', 1)[-1]} -> {sw.caller_scope.rsplit('.', 1)[-1]}",
                sw.location,
                sw.estimated_net_loc,
                sw.net_classes,
                f"single-caller wrapper ({sw.collapse_mode}, {sw.class_loc}L)",
                sw.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for wt in wrapper_tower_collapses:
            sib_refs, sib_repos = sibling_catalog.for_class(
                wt.cls_fqn, wt.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_wrapper_tower",
                f"{wt.local_qualname} -> ({', '.join(wt.flat_base_names)})",
                wt.location,
                wt.estimated_net_loc,
                wt.net_classes,
                f"compound wrapper tower ({len(wt.intermediate_names)} intermediates)",
                wt.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for se in shadow_enum_strategies:
            sib_refs, sib_repos = sibling_catalog.for_class(
                se.cls_fqn, se.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_shadow_enum_strategy",
                f"{se.local_qualname} -> {se.enum_qualname}",
                se.location,
                se.estimated_net_loc,
                se.net_classes,
                (
                    f"stateless shadow-enum strategy ({se.leaf_count}/{se.total_enum_members} "
                    f"leaves via `{se.key_attribute}` -> fold onto Enum)"
                ),
                se.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for he in hollow_enum_collapses:
            sib_refs, sib_repos = sibling_catalog.for_class(
                he.cls_fqn, he.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "collapse_hollow_to_enum",
                he.local_qualname,
                he.location,
                he.estimated_net_loc,
                he.net_classes,
                f"stateless hollow hierarchy ({he.subclass_count} leaf classes -> single Enum owner)",
                he.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for sl in stateful_leaf_enum_collapses:
            sib_refs, sib_repos = sibling_catalog.for_class(
                sl.cls_fqn, sl.local_qualname.rsplit(".", 1)[-1]
            )
            total_subs = sl.total_subclass_count or sl.subclass_count
            subset_label = (
                f"{sl.subclass_count} dataclass leaves"
                if sl.subclass_count == total_subs
                else f"{sl.subclass_count}/{total_subs} thin leaves"
            )
            _add_collapse(
                "collapse_stateful_leaves_to_enum",
                sl.local_qualname,
                sl.location,
                sl.estimated_net_loc,
                sl.net_classes,
                f"stateful thin-leaf hierarchy ({subset_label} -> parameterized owner + Enum tag)",
                sl.command,
                executable=sl.executable,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for esp in enum_switch_pushes:
            _add_collapse(
                "push_enum_switch",
                f"{esp.enclosing_name} -> {esp.enum_local_qualname}",
                esp.location,
                esp.estimated_net_loc,
                0,
                f"external `{esp.enum_local_qualname}` {esp.mode} switch -> Enum property/method",
                esp.command,
            )
        for fwd in pure_forwarders:
            sib_refs, sib_repos = sibling_catalog.for_class(
                fwd.cls_fqn, fwd.local_qualname.rsplit(".", 1)[-1]
            )
            _add_collapse(
                "inline_forwarder",
                f"{fwd.local_qualname}.{fwd.method_name} -> {fwd.target_method}",
                fwd.location,
                fwd.estimated_net_loc,
                0,
                "pure alias forwarder (inlines at every caller)",
                fwd.command,
                sibling_refs=sib_refs,
                sibling_repos=sib_repos,
            )
        for zero_row in zero_caller_list:
            _add_collapse(
                "suitcase",
                f"{zero_row.capability}.{zero_row.method}",
                zero_row.location,
                -8,
                0,
                f"zero-caller suitcase (subclasses={zero_row.subclass_count})",
                adoption_cmd,
            )
        for root in bypasses:
            bypass_count = sum(len(leaf.bypasses) for leaf in root.leaves)
            est_loc = max(len(root.leaves), bypass_count) * 10
            base_rec = index.classes_by_fqn.get(root.base)
            root_loc = (
                f"{index.relpath(index.module_source_path(base_rec.owner_module))}:{base_rec.start_line}"
                if base_rec is not None
                else root.leaves[0].location
            )
            examples = ", ".join(leaf.leaf.rsplit(".", 1)[-1] for leaf in root.leaves[:3])
            _add_collapse(
                "impl13_leaf_family",
                f"{root.base.rsplit('.', 1)[-1]} ({len(root.leaves)} bypass leaves)",
                root_loc,
                -est_loc,
                0,
                f"IMPL-13 MRO bypass family ({len(root.leaves)} leaf pairs; examples=[{examples}])",
                MroQueryVerb.example_command(
                    targets=(root.base,), root_override=str(index.root)
                ),
                executable=False,
                proposed_design=_propose_family_design(
                    root.base,
                    subclass_count=root.subclass_count,
                    thin_leaf_count=root.thin_leaf_count,
                    zero_nominal_leaf_count=root.zero_nominal_leaf_count,
                    zero_nominal_leaf_loc=root.zero_nominal_leaf_loc,
                    nominal_contract_leaf_count=root.nominal_contract_leaf_count,
                    dup_method_copies=root.dup_method_copies,
                    bypass_pair_count=len(root.leaves),
                ),
            )
        for row in method_clusters:
            sig = f"{row.method}({', '.join(row.params)})"
            contract_loc = row.members[0][1] if row.members else str(index.root)
            _add_collapse(
                "unrooted_contract",
                sig,
                contract_loc,
                -row.estimated_removable_loc,
                0,
                f"unrooted contract across {row.member_count} disjoint classes ({row.module_count} modules)",
                row.codemod_hint or parallel_paths_cmd,
                executable=False,
                proposed_design=DesignProposal(
                    move="extract_shared_protocol_or_base",
                    confidence=round(
                        min(0.90, 0.45 + 0.08 * min(row.member_count, 5) + 0.05 * min(row.module_count, 3)),
                        2,
                    ),
                    summary=(
                        f"declare a shared base/protocol owning `{sig}` across "
                        f"{row.member_count} disjoint classes in {row.module_count} modules"
                    ),
                ),
            )
        collapse_items.sort(key=NetNegativeCollapseItem.rank_key)

        zoom_out_root = _suggest_zoom_out_root(index.root, subtrees)
        max_motif_loc = max((mrow.estimated_removable_loc for mrow in motif_clusters), default=0)
        no_capability_debt = not hand_wired_list and not zero_caller_list
        low_track_ab_debt = (
            len(method_clusters) <= 2
            and max_motif_loc < 50
            and not dead_classes
            and not phantom_abc_collapses
            and not single_consumer_collapses
            and not namespace_class_collapses
            and not single_caller_wrappers
            and not wrapper_tower_collapses
            and not shadow_enum_strategies
            and not hollow_enum_collapses
            and not stateful_leaf_enum_collapses
            and not enum_switch_pushes
            and not pure_forwarders
            and not shared_member_hoists
            and not dto_overlaps
            and not converter_chains
        )
        subtree_depleted = zoom_out_root is not None and no_capability_debt and low_track_ab_debt

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        siblings_note = f" | with_siblings={len(siblings)}" if siblings else ""
        mode_note = " | mode=fast-only" if fast_only else ""
        ext_abc_note = (
            f" | external_abc_overrides_excluded={external_abc_excluded_count}"
            if external_abc_excluded_count
            else ""
        )
        suppressed_note = (
            f" | suppressed_low_value_motifs(<{min_motif_loc}L)={suppressed_motif_count}"
            if suppressed_motif_count
            else ""
        )
        lines = [
            f"LEVERAGE REPORT root={index.root}{scope_note} ({len(index.modules)} modules){siblings_note}{mode_note}",
            (
                f"  summary: net_negative_targets={len(collapse_items)} | "
                f"dead_modules={len(dead_modules)} | "
                f"thin_module_inlines={len(thin_module_inlines)} | "
                f"dead_classes={len(dead_classes)} | "
                f"dead_private_methods={len(dead_private_methods)} | "
                f"phantom_abc_collapses={len(phantom_abc_collapses)} | "
                f"single_consumer_collapses={len(single_consumer_collapses)} | "
                f"single_consumer_excluded={len(single_consumer_map.excluded)} | "
                f"namespace_class_collapses={len(namespace_class_collapses)} | "
                f"single_caller_wrappers={len(single_caller_wrappers)} | "
                f"wrapper_tower_collapses={len(wrapper_tower_collapses)} | "
                f"shadow_enum_strategies={len(shadow_enum_strategies)} | "
                f"dispatch_switches={len(dispatch_switches)}"
                + (
                    ""
                    if fast_only
                    else (
                        f" | pure_forwarders={len(pure_forwarders)} | "
                        f"shared_member_hoists={len(shared_member_hoists)} | "
                        f"dto_converter_clusters={len(dto_overlaps) + len(converter_chains)} | "
                        f"by_hand_capabilities={len(hand_wired_list)} | "
                        f"zero_caller_suitcases={len(zero_caller_list)} | "
                        f"unrooted_contracts={len(method_clusters)} | "
                        f"singledispatch_matrices={len(singledispatch_matrices)} | convergent_motifs={len(motif_clusters)} | "
                        f"impl13_roots={len(bypasses)} | impl13_leaf_pairs={sum(len(root.leaves) for root in bypasses)} | "
                        f"pure_carve_monoliths(>={min_lines}L,~0_LOC)={len(monoliths)}{suppressed_note}{ext_abc_note}"
                    )
                )
            ),
        ]
        if subtree_depleted and zoom_out_root is not None:
            lines.extend(
                [
                    (
                        "  SUBTREE DEPLETED: few net-negative deletion targets remain in this "
                        "scope — zoom out instead of nibbling tiny local helpers or adding wrapper classes:"
                    ),
                    f"    nra query leverage {zoom_out_root}",
                    (
                        f"    nra query shared-members {zoom_out_root} --kind member --emit-chain "
                        f"| nra codemod chain --root {zoom_out_root} --skip-unproved --plan -"
                    ),
                    f"    nra query parallel-paths {zoom_out_root}",
                    f"    nra fix --frontier {zoom_out_root}",
                ]
            )

        shown = limit.or_first(1000)
        if single_consumer_map.excluded:
            lines.append("  Single-owner leads withheld by indexed evidence:")
            lines.extend(row.line() for row in shown.take(single_consumer_map.excluded))
            lines.extend(shown.more(len(single_consumer_map.excluded), "    "))
        with_flags = "".join(f" --with {root}" for root in explicit_with_roots)
        fast_chain_cmd = (
            f"nra query leverage {index.root}{with_flags} --emit-chain --fast-only "
            f"| nra codemod chain --root {index.root}{with_flags} --skip-unproved --plan -"
        )
        design_items = [item for item in collapse_items if not item.executable]
        proved_items = [item for item in collapse_items if item.executable]
        exec_total = len(proved_items)
        spec_total = len(design_items)
        proved_total_net_loc = sum(item.estimated_net_loc for item in proved_items)
        proved_total_net_cls = sum(item.net_classes for item in proved_items)
        proved_headline_min_loc = 50
        proved_headline_items = [
            item for item in proved_items if -item.estimated_net_loc >= proved_headline_min_loc
        ][:3]
        arch_generators = (
            []
            if fast_only
            else _build_architectural_generators(
                index,
                collapse_items,
                dto_overlaps,
                method_clusters,
                motif_clusters,
                family_generators,
                subtrees,
            )
        )
        if arch_generators:
            lines.append("")
            lines.append(
                f"0. ARCHITECTURAL GENERATORS — HIGHEST-LOC SUBSYSTEMS, CROSS-LAYER AXES & CLASS FAMILIES "
                f"({len(arch_generators)}):"
            )
            for gen in shown.take(arch_generators):
                lines.append(
                    f"  [{gen.axis}] ~{gen.estimated_loc} LOC ({gen.breakdown})  {gen.label}"
                )
                gen.append_proposal_line(lines)
                lines.append(f"      Inspect: {gen.next_command}")

        lines.append("")
        lines.append(
            f"1. NET-NEGATIVE COLLAPSE TARGETS — DO THESE FIRST "
            f"(ranked by -net LOC, -cls tiebreaker; {len(collapse_items)} total: "
            f"{spec_total} needs design, {exec_total} native previews available):"
        )

        def _render_collapse_row(item: NetNegativeCollapseItem) -> None:
            cls_tag = f"{item.net_classes:+d} cls, " if item.net_classes < 0 else ""
            sib_tag = (
                (
                    f" [siblings={item.sibling_refs}: {', '.join(item.sibling_repos)}]"
                    if item.sibling_refs
                    else " [siblings=0]"
                )
                if sibling_catalog.has_explicit_siblings
                else ""
            )
            if item.executable:
                size_tag = f"{cls_tag}~{item.estimated_net_loc:+d} net LOC"
                action_label = "Preview"
            else:
                size_tag = f"{cls_tag}~{-item.estimated_net_loc} shared LOC"
                action_label = "Inspect"
            meta_parts: list[str] = []
            if item.repeated_statements:
                meta_parts.append(f"stmts={item.repeated_statements}")
            if item.common_owner:
                meta_parts.append(f"owner={item.common_owner}")
            if item.source_spans:
                meta_parts.append(f"spans=[{', '.join(item.source_spans[:3])}]")
            if item.differing_hooks:
                meta_parts.append(f"hooks=[{', '.join(item.differing_hooks[:3])}]")
            if item.caller_count:
                meta_parts.append(f"callers={item.caller_count}")
            meta_str = f" ({'; '.join(meta_parts)})" if meta_parts else ""
            lines.append(
                f"  [{item.readiness_label}] [{item.kind}] {size_tag}  "
                f"{item.title} ({item.location}){sib_tag}{meta_str} — {item.detail}"
            )
            item.append_proposal_line(lines)
            lines.append(f"      {action_label}: {item.next_command}")

        if fast_only:
            for item in shown.take(collapse_items):
                _render_collapse_row(item)
        else:
            for item in shown.take(design_items):
                _render_collapse_row(item)
            if proved_items:
                cls_summary = f", {proved_total_net_cls:+d} cls" if proved_total_net_cls < 0 else ""
                lines.append(
                    f"  [native preview available] {exec_total} unproved fast target(s) "
                    f"(~{proved_total_net_loc:+d} total net LOC{cls_summary}) -> {fast_chain_cmd}"
                )
                for item in proved_headline_items:
                    _render_collapse_row(item)

        lines.append("")
        lines.append(
            f"2. IMPL-1/2/3 DISPATCH SWITCHES — FAST AST LEAD FRONTIER "
            f"({len(dispatch_switches)} switch(es), >= 3 arms):"
        )
        for sw_row in shown.take(dispatch_switches):
            lines.append(
                f"  [{sw_row.pattern_id}] {sw_row.arm_count} arms ({sw_row.span_lines}L)  "
                f"{sw_row.enclosing_scope} on `{sw_row.subject}` ({sw_row.location})"
            )
            lines.append(f"      Next: {sw_row.next_command}")

        leaf_pairs = sum(len(root.leaves) for root in bypasses)
        module_groups: dict[type[LargeModuleRow], list[LargeModuleRow]] = {}
        if not fast_only:
            lines.append("")
            lines.append(
                f"3. CAPABILITY BY-HAND WIRING & SUITCASES "
                f"(by_hand={len(hand_wired_list)}, zero_callers={len(zero_caller_list)}):"
            )
            for cell_row in shown.take(hand_wired_list):
                lines.append(
                    f"  [by-hand] {cell_row.capability} ({cell_row.location})  "
                    f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                    f"by_hand=[{', '.join(cell_row.hand_wired_units)}]"
                )
                lines.extend(f"      {site.text}" for site in cell_row.hand_sites)
            for zero_row in shown.take(zero_caller_list):
                ext_note = (
                    f"  [unresolved external base: {', '.join(zero_row.unresolved_external_bases)} — pass --with to check ABC contract]"
                    if zero_row.unresolved_external_bases
                    else ""
                )
                lines.append(
                    f"  [suitcase] {zero_row.capability}.{zero_row.method} "
                    f"({zero_row.location}, subclasses={zero_row.subclass_count}){ext_note}"
                )
            lines.append("  Next: " + AdoptionMatrixQueryVerb.example_command(
                root_override=str(index.root), consumer_subtrees=','.join(subtrees) if subtrees else (),
            ))

            lines.append("")
            lines.append(
                f"4. PARALLEL UNROOTED CONTRACTS & CONVERGENT MOTIFS "
                f"(contracts={len(method_clusters)}, motifs={len(motif_clusters)}):"
            )
            for row in shown.take(method_clusters):
                sig = f"{row.method}({', '.join(row.params)})"
                lines.append(
                    f"  [contract] {sig}  ({row.member_count} disjoint classes, {row.module_count} modules) "
                    f"-> {row.codemod_hint}"
                )
            for mrow in shown.take(motif_clusters):
                members_preview = ", ".join(m[0].rsplit(".", 1)[-1] for m in mrow.members[:4])
                lines.append(
                    f"  [motif {mrow.score:.2f} {mrow.relation}] ~-{mrow.estimated_removable_loc} LOC "
                    f"({mrow.file_count} files) {members_preview}  "
                    f"ops=[{', '.join(mrow.shared_ops[:6])}]"
                )
            lines.append("  Next: " + ParallelPathsQueryVerb.example_command(
                root_override=str(index.root), in_subtrees=tuple(args.in_subtrees),
            ))

            lines.append("")
            lines.append(f"5. IMPL-13 MRO SPECIALIZATION BYPASSES ({len(bypasses)} roots, {leaf_pairs} leaf pairs):")
            for root in shown.take(bypasses):
                examples = ", ".join(leaf.leaf for leaf in root.leaves[:3])
                dup_note = f", {root.dup_method_copies} dup method copies" if root.dup_method_copies else ""
                zero_note = (
                    f" [{root.zero_nominal_leaf_count} = {root.zero_nominal_leaf_loc}L w/ 0 ext nominal use]"
                    if root.thin_leaf_count
                    else ""
                )
                tax_note = (
                    f" ({root.subclass_count} subclasses, {root.total_subclass_loc}L total, "
                    f"{root.thin_leaf_count} thin <={_THIN_LEAF_MAX_LOC}L = {root.thin_leaf_loc}L{zero_note}{dup_note})"
                    if root.subclass_count
                    else ""
                )
                lines.append(f"  {root.base}: {len(root.leaves)} leaf pairs{tax_note}; examples=[{examples}]")
            if bypasses:
                lines.append("  Next: " + MroQueryVerb.example_command(
                    targets=(bypasses[0].base,), root_override=str(index.root),
                ))

            for monolith in monoliths:
                module_groups.setdefault(type(monolith), []).append(monolith)
            lines.append("")
            lines.append(
                f"6. LARGE MODULES >= {min_lines}L (class-dense modules need family collapse; "
                f"multi-SCC modules are ~0 net LOC file carves) ({len(monoliths)}):"
            )
            for shape, members in module_groups.items():
                lines.append(f"  {shape.heading} ({len(members)}):")
                for monolith in shown.take(members):
                    lines.append(f"    {monolith.lines:5d}L ({monolith.declarations:3d} decls, {monolith.scc_count} SCCs, {len(monolith.class_names)} classes) {monolith.file}")
                lines.append(f"    Next: {members[0].next_command(index.root)}")
        lines.append("")
        chain_section_num = 3 if fast_only else 7
        lines.append(
            f"{chain_section_num}. MEGA-BATCH COLLAPSE CHAIN (simultaneous waves + sequential fixpoint rounds):"
        )
        lines.append(f"  {fast_chain_cmd}")

        ranked_timings = timer.ranked()
        if bool(args.timing) and ranked_timings:
            top_phases = ", ".join(
                f"{item.phase}={item.elapsed_ms / 1000.0:.2f}s"
                for item in ranked_timings[:6]
            )
            mode_label = "fast (auto-bounded)" if auto_bounded else ("fast" if fast_only else "full")
            print(
                f"[nra query leverage] mode={mode_label} total={timer.total_ms() / 1000.0:.2f}s "
                f"top phases: {top_phases}",
                file=sys.stderr,
            )
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "with_siblings": [str(sibling.root) for sibling in siblings],
                "explicit_with_siblings": list(explicit_with_roots),
                "fast_only": fast_only,
                "external_abc_overrides_excluded": external_abc_excluded_count,
                "min_lines": min_lines,
                "min_motif_loc": min_motif_loc,
                "min_net_loc": min_net_loc,
                "suppressed_low_value_motifs": suppressed_motif_count,
                "subtree_depleted": subtree_depleted,
                "suggested_parent_root": str(zoom_out_root) if zoom_out_root is not None else "",
                "architectural_generators": [row.to_payload() for row in shown.take(arch_generators)],
                "collapse_targets": [item.to_payload() for item in shown.take(collapse_items)],
                "native_recipe_rollup": {
                    "count": exec_total,
                    "total_estimated_net_loc": proved_total_net_loc,
                    "total_net_classes": proved_total_net_cls,
                    "headline_min_loc": proved_headline_min_loc,
                    "headline_targets": [item.to_payload() for item in proved_headline_items],
                    "chain_command": fast_chain_cmd,
                },
                "dead_modules": [row.to_payload() for row in shown.take(dead_modules)],
                "thin_module_inlines": [row.to_payload() for row in shown.take(thin_module_inlines)],
                "dead_classes": [row.to_payload() for row in shown.take(dead_classes)],
                "dispatch_switches": [row.to_payload() for row in shown.take(dispatch_switches)],
                "phantom_abc_collapses": [
                    row.to_payload() for row in shown.take(phantom_abc_collapses)
                ],
                "single_consumer_collapses": [
                    row.to_payload() for row in shown.take(single_consumer_collapses)
                ],
                "single_consumer_exclusions": [
                    row.to_payload() for row in shown.take(single_consumer_map.excluded)
                ],
                "namespace_class_collapses": [
                    row.to_payload() for row in shown.take(namespace_class_collapses)
                ],
                "single_caller_wrappers": [
                    row.to_payload() for row in shown.take(single_caller_wrappers)
                ],
                "wrapper_tower_collapses": [
                    row.to_payload() for row in shown.take(wrapper_tower_collapses)
                ],
                "shadow_enum_strategies": [
                    row.to_payload() for row in shown.take(shadow_enum_strategies)
                ],
                "pure_forwarders": [
                    row.to_payload() for row in shown.take(pure_forwarders)
                ],
                "shared_member_hoists": [
                    block.to_payload() for block in shown.take(shared_member_hoists)
                ],
                "dto_overlaps": [dto.to_payload() for dto in shown.take(dto_overlaps)],
                "converter_chains": [conv.to_payload() for conv in shown.take(converter_chains)],
                "hand_wired_capabilities": [r.to_payload() for r in shown.take(hand_wired_list)],
                "zero_caller_suitcases": [r.to_payload() for r in shown.take(zero_caller_list)],
                "unrooted_contracts": [r.to_payload() for r in shown.take(method_clusters)],
                "singledispatch_matrices": [r.to_payload() for r in shown.take(singledispatch_matrices)],
                "convergent_motifs": [r.to_payload() for r in shown.take(motif_clusters)],
                "impl13_bypasses": {
                    "root_count": len(bypasses),
                    "leaf_pairs": leaf_pairs,
                    "roots": [root.to_payload() for root in shown.take(bypasses)],
                },
                "monoliths": [row.to_payload() for row in shown.take(monoliths)],
                "monolith_shapes": {shape.__name__: len(members) for shape, members in module_groups.items()},
                "mode": "fast" if fast_only else "full",
                "auto_bounded": auto_bounded,
                "total_resolve_ms": round(timer.total_ms(), 1),
                "phase_timings_ms": [{"phase": item.phase, "elapsed_ms": round(item.elapsed_ms, 1)} for item in timer.ranked()],
            },
        )
