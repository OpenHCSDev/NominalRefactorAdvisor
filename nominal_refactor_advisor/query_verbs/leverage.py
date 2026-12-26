from __future__ import annotations
from nominal_refactor_advisor.ast_tools import FunctionDefinitionNode
import argparse
import ast
import builtins
import json
import re
import shlex
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Literal, TypeVar, cast
from nominal_refactor_advisor.analysis_scope import AnalysisContextRootResolver
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule
from nominal_refactor_advisor.class_index import CompactModuleClassProjection, CompactModuleClassProjectionFamily, build_compact_class_family_index, repository_settled_projections
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.compound_classitis import find_wrapper_tower_candidates, split_camel_tokens
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.refactors.member_rename import FamilyMember
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.indirection_graph import ContractibleChain, IndirectionGraph, _ParsedModuleContext, _ParsedModuleContext
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.query import QueryProgress
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import FirstRows, ResultLimit
from nominal_refactor_advisor.class_symbols import iter_class_definitions
from nominal_refactor_advisor.query_records import QueryClassRecord, QueryModuleRecord, matches_subtrees, normalize_subtree_prefixes
from nominal_refactor_advisor.query_report_rows import QueryPayload
from nominal_refactor_advisor.query_verbs.analysis import ParallelPathsQueryVerb, _AnyModuleEdgeScope, _MotifClusterRow, _ParallelMethodCluster, _find_parallel_method_contracts, _find_parallel_motif_clusters
from nominal_refactor_advisor.query_verbs.audit import AdoptionCells, AdoptionMatrixQueryVerb, ZeroCallerCapabilityMethod
from nominal_refactor_advisor.query_verbs.base import PlanEmittingQueryMixin, SubtreeScoped, _RootOnlyQueryVerb
from nominal_refactor_advisor.query_verbs.family_shared_work import SingledispatchMatrixRow, find_singledispatch_matrices
from nominal_refactor_advisor.query_verbs.mro import MroQueryVerb
from nominal_refactor_advisor.query_verbs.shared_members import MemberKind, MethodKind, SharedDeclarations
from nominal_refactor_advisor.query_verbs.slice import ModuleDeclarationGraph, SliceQueryVerb
from nominal_refactor_advisor.query_verbs.state_shapes import ConverterChainRow, DtoOverlapCluster, converter_chain_step, dto_overlap_hoist_steps, find_converter_chains, find_dto_overlap_clusters, index_has_project_dataclass
from nominal_refactor_advisor.refactors.classitis_codemods import partition_all_stateful_thin_leaf_groups_ast, select_schema_superset_dto_pairs
from nominal_refactor_advisor.refactors.collapse_field_subset_mixin import (
    _FORBIDDEN_LINEAGE_TAILS as _FIELD_SUBSET_FORBIDDEN_TAILS,
    is_field_subset_mixin_ast_candidate,
)
from nominal_refactor_advisor.refactors.collapse_mixin import _REGISTERING_FAMILY_BASE_NAMES, init_subclass_is_non_enumerating
from nominal_refactor_advisor.refactors.collapse_namespace_class import collect_module_namespace_class_bindings, inspect_namespace_class_node, namespace_class_refs_are_safe, top_level_class_defs_by_line
from nominal_refactor_advisor.refactors.collapse_protocol import _ContractBodyInspector, _has_dataclass_decorator
from nominal_refactor_advisor.refactors.collapse_shadow_enum import _module_all_exported_names, extract_enum_key_bindings_from_class_node
from nominal_refactor_advisor.refactors.collapse_wrapper import screen_single_caller_wrapper_candidate
from nominal_refactor_advisor.refactors.enum_switch_push import _collect_enum_members, discover_pushable_enum_switches_in_module
from nominal_refactor_advisor.refactors.dataclass_factory_collapse import is_dataclass_factory_leaf_ast_compatible
from nominal_refactor_advisor.refactors.family_instance_collapse import is_family_instance_leaf_ast_compatible
from nominal_refactor_advisor.refactors.member_rename import FamilyMember
from nominal_refactor_advisor.refactors.spec_table_collapse import SpecTableCandidate, _ConstantMethodDecl, _extract_spec_leaf_parts, _method_skeleton_key, anti_unify_leaf_method_group, is_pure_data_mixin_ast
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.semantic_match import as_ast, name_id
from nominal_refactor_advisor.refactors.cartesian_family_factor import (
    CartesianFactorCandidate,
    _extract_cartesian_leaf_parts,
    _is_cooperative_noop_init,
    _is_foldable_hollow_intermediate_ast,
    is_cartesian_axis_mixin_ast,
    screen_data_axis_product_attrs,
)
from nominal_refactor_advisor.refactors.spec_table_hooks import (
    is_default_falsy_kwarg_noop_init_subclass,
    is_replayable_init_subclass_ast,
)
from nominal_refactor_advisor.refactors.visitor_to_match import VisitorToMatchCandidate, is_visitor_to_match_compatible
from nominal_refactor_advisor.refactors.singledispatch_to_match import SingleDispatchToMatchCandidate, is_singledispatch_to_match_compatible
from nominal_refactor_advisor.refactors.hollow_enum_collapse import _fast_source_segment, is_stateless_hollow_enum_candidate_ast
from nominal_refactor_advisor.refactors.horizontal_collapse import _BOILERPLATE_DUNDER_MEMBERS, _node_accesses_subclasses_dunder, is_hollow_subclass_ast_compatible, normalize_type_annotation_text
from nominal_refactor_advisor.refactors.module_collapse import CLASS_MODULE_IDENTITY_HOOKS, MODULE_IDENTITY_BOUND_BASES, _TopLevelStatementClassifier, _is_type_checking_guard, class_def_module_identity_hook, declarations_module_global_dependency, is_file_path_reached, is_package_entry_path
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind
from nominal_refactor_advisor.registration_facets import PackageWalkRoot, _string_constant
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily, ProjectEntryPoints, TestCollection
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_match import constant_str, name_id, sequence_elts

_WRAPPER_COLLAPSE_MARKERS = ('Mixin', 'Wrapper', 'Helper', 'Bridge', 'Adapter', 'Shim', 'Facade')
_BASE_OR_IMPORT_REF_KINDS: frozenset[str] = frozenset({'base', 'import'})
_ENTRY_POINT_FUNC_NAMES: frozenset[str] = frozenset({'main', 'cli'})
_VALUE_FAMILY_TAILS: frozenset[str] = frozenset({'ValueFamily'})
_CARTESIAN_REG_TAILS: frozenset[str] = _REGISTERING_FAMILY_BASE_NAMES | _VALUE_FAMILY_TAILS
_CARTESIAN_PASSTHROUGH_TAILS: frozenset[str] = _CARTESIAN_REG_TAILS | frozenset({'ABC', 'object'})
_BUILTIN_EXCEPTION_NAMES = frozenset(n for n, o in vars(builtins).items() if isinstance(o, type) and issubclass(o, BaseException))
_NON_COLLAPSIBLE_BASE_NAMES = frozenset({'Protocol', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum', 'TypedDict', 'NamedTuple', 'ValidatedScalar', 'WireValue', DeclaredFamily.__name__, 'DeclaredChoice', 'LifecycleState'}) | _REGISTERING_FAMILY_BASE_NAMES | _BUILTIN_EXCEPTION_NAMES
_REGISTRATION_AUTHORITY_MEMBERS = frozenset({'__init_subclass__', '__registry_key__', '__registry_family__', '__registry__', 'validate_module_name'})
_DEAD_CLASS_SAFE_DECORATORS = frozenset({'dataclass', 'final', 'total_ordering', 'runtime_checkable'})
_DATACLASS_GENERATED_DUNDERS = frozenset({'__init__', '__repr__', '__eq__', '__hash__', '__setattr__', '__delattr__', '__match_args__'})
_METHOD_DECORATORS = frozenset(sub.decorator_name for sub in MethodBindingKind.__subclasses__() if sub.decorator_name)
_PRIVATE_METHOD_MEMBER_KINDS = frozenset({'method', *_METHOD_DECORATORS})
_ENUM_PUSH_BASE_NAMES = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum'})
_SHADOW_ENUM_BASE_NAMES = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag'})
_SHADOW_ENUM_ALLOWED_ROOT_BASES = frozenset({'ABC', 'Generic', 'EnumKeyedStrategyMixin', 'KeyedAutoRegistry', 'object'})
_HOLLOW_ENUM_EXCLUDED_BASES = _NON_COLLAPSIBLE_BASE_NAMES - {DeclaredFamily.__name__, 'FamilyMember'}
_DECLARED_FAMILY_BLOCKING_CALLS = frozenset({'encode', 'decoded', 'lookup', 'by_name', 'concrete_families', 'adapters', 'within'})
_SAFE_EXTERNAL_MARKER_BASES = frozenset({'object', 'ABC', 'Generic', 'Protocol'})
_PARALLEL_CONCEPT_SUFFIXES = ('CliCommand', 'Command', 'Options', 'Result', 'Tool', 'Wire', 'Payload', 'Record', 'Request', 'Response', 'Member', 'Args', 'Event', 'Spec', 'Config', 'State', 'Entry', 'Row', 'Model')
_SUBSYSTEM_ROLLUP_KINDS = frozenset({'dto_overlap', 'converter_chain', 'motif', 'unrooted_contract', 'shared_members', 'collapse_hollow_to_enum', 'collapse_stateful_leaves_to_enum', 'factor_cartesian_family', 'collapse_family_to_spec_table', 'collapse_visitor_to_match', 'collapse_singledispatch_to_match', 'collapse_family_to_instances', 'collapse_dataclass_leaves_to_factory', 'collapse_hollow_subclasses', 'collapse_mixin', 'collapse_phantom_abc', 'collapse_wrapper_tower', 'collapse_shadow_enum_strategy'})
_DEFAULT_DEAD_MODULE_BUILD_HOOKS = frozenset({'hatch_build.py', 'setup.py', 'conftest.py'})
_DEFAULT_DEAD_MODULE_NON_PROD_DIRS = frozenset({'docs', 'examples', 'benchmarks', 'tools'})
_FAST_CHAIN_VERBS = frozenset({
    'delete-dead-module', 'dissolve', 'inline-thin-module', 'delete-unused-declaration',
    'drop-restated-bases', 'collapse-phantom-abc', 'collapse-mixin', 'collapse-field-subset-mixin',
    'collapse-sole-subclass', 'collapse-namespace-class', 'collapse-single-caller-wrapper',
    'collapse-wrapper-tower', 'collapse-shadow-enum-strategy', 'collapse-hollow-to-enum',
    'factor-cartesian-family', 'collapse-family-to-spec-table', 'collapse-visitor-to-match',
    'collapse-singledispatch-to-match', 'collapse-family-to-instances',
    'collapse-dataclass-leaves-to-factory', 'collapse-stateful-leaves-to-enum',
    'collapse-hollow-subclasses', 'push-enum-switch', 'merge-parallel-classes',
    'collapse-converter-chain', 'collapse-indirection',
})
_ALL_CHAIN_VERBS = _FAST_CHAIN_VERBS | frozenset(
    {
        'method-to-classvar',
        'inline-forwarder',
        'delete-member',
        'adopt-mixin',
        'extract-mixin',
    }
)
_THIN_LEAF_MAX_LOC, _CLASS_DENSE_MIN_CLASSES, _CLASS_DENSE_MAX_AVG_LOC = 15, 25, 35.0
_THIN_MODULE_MAX_LINES, _THIN_MODULE_MAX_SYMBOLS, _DEFAULT_FULL_MAX_MODULES = 120, 6, 400
_PhaseT = TypeVar('_PhaseT')


type _LeverageAstCache = tuple[dict[str, tuple[str, ast.Module] | None], dict[str, tuple[str, dict[int, ast.ClassDef]]], dict[str, dict[str, frozenset[int]]], dict[str, str | None]]
_ACTIVE_LEVERAGE_AST_SESSION: ContextVar[_LeverageAstCache | None] = ContextVar('_ACTIVE_LEVERAGE_AST_SESSION', default=None)


@contextmanager
def _leverage_ast_session() -> Iterator[_LeverageAstCache]:
    if (existing := _ACTIVE_LEVERAGE_AST_SESSION.get()) is not None:
        yield existing
        return
    session: _LeverageAstCache = ({}, {}, {}, {})
    token = _ACTIVE_LEVERAGE_AST_SESSION.set(session)
    try: yield session
    finally: _ACTIVE_LEVERAGE_AST_SESSION.reset(token)


def _with_leverage_ast_session[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def _wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        with _leverage_ast_session(): return fn(*args, **kwargs)
    return _wrapped


def _read_module_text_safe(path: str | Path) -> str | None:
    key = str(path)
    if (session := _ACTIVE_LEVERAGE_AST_SESSION.get()) is not None:
        if key in session[3]: return session[3][key]
        if key in session[0]:
            cached = session[0][key]
            text = None if cached is None else cached[0]
            session[3][key] = text
            return text
    try: text = Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError): text = None
    if session is not None: session[3][key] = text
    return text


def _parse_module_source_safe(path: str | Path) -> tuple[str, ast.Module] | None:
    key = str(path)
    if (session := _ACTIVE_LEVERAGE_AST_SESSION.get()) is not None and key in session[0]: return session[0][key]
    if (text := _read_module_text_safe(path)) is None:
        result: tuple[str, ast.Module] | None = None
    else:
        try: result = (text, ast.parse(text, filename=key))
        except SyntaxError: result = None
    if session is not None: session[0][key] = result
    return result


def _load_class_nodes_by_line(file_path: Path | str, cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] | None = None) -> tuple[str, dict[int, ast.ClassDef]]:
    key = str(file_path)
    if cache is not None and (hit := cache.get(key)) is not None: return hit
    session = _ACTIVE_LEVERAGE_AST_SESSION.get()
    if session is not None and (shit := session[1].get(key)) is not None:
        if cache is not None: cache[key] = shit
        return shit
    parsed = _parse_module_source_safe(file_path)
    result: tuple[str, dict[int, ast.ClassDef]] = (parsed[0], {n.lineno: n for n in ast.walk(parsed[1]) if isinstance(n, ast.ClassDef)}) if parsed else ('', {})
    if session is not None: session[1][key] = result
    if cache is not None: cache[key] = result
    return result


@ScanCache.cached
def _qual_class_defs_for_path(fp_key: str) -> Mapping[str, ast.ClassDef]:
    parsed = _parse_module_source_safe(fp_key)
    return dict(iter_class_definitions(list(parsed[1].body))) if parsed else {}


def _lookup_class_ast_node(
    file_path: Path | str,
    rec: QueryClassRecord,
    cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] | None = None,
) -> tuple[str, ast.ClassDef | None]:
    fp_key = str(file_path)
    src, by_line = _load_class_nodes_by_line(fp_key, cache)
    if rec.start_line in by_line and by_line[rec.start_line].name == rec.short_name:
        return (src, by_line[rec.start_line])
    qmap = _qual_class_defs_for_path(fp_key)
    return (src, qmap.get(rec.local_qualname))


def _estimate_deleted_classes_loc(recs: Sequence[QueryClassRecord]) -> int:
    spans = {(rec.owner_module, rec.start_line, rec.stop_line) for rec in recs}
    return sum(max(e_ln - s_ln + 1, 1) + (1 if e_ln > s_ln else 0) for _mod, s_ln, e_ln in spans)


def _module_runtime_value_lines(abs_path: str) -> dict[str, frozenset[int]]:
    session = _ACTIVE_LEVERAGE_AST_SESSION.get()
    if session is not None and (hit := session[2].get(abs_path)) is not None: return hit
    found: dict[str, set[int]] = {}
    if (parsed := _parse_module_source_safe(abs_path)) is not None:
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.Name(): found.setdefault(node.id, set()).add(node.lineno)
                case ast.Attribute(value=ast.Name()): return
                case ast.Call(func=ast.Name(id='isinstance'), args=[arg0, _], keywords=[]):
                    _visit(arg0)
                case ast.Call(func=ast.Name(id='TypeVar')):
                    for kw in node.keywords:
                        if kw.arg != 'bound': _visit(kw.value)
                case ast.ClassDef():
                    for c in (*node.decorator_list, *node.body): _visit(c)
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    for c in (*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d), *node.body): _visit(c)
                case ast.AnnAssign():
                    if node.value: _visit(node.value)
                case _: visit_children(node, _visit)
        _visit(parsed[1])
    res = {k: frozenset(v) for k, v in found.items()}
    if session is not None: session[2][abs_path] = res
    return res


def _base_tail(raw: str) -> str: return raw.split('[', 1)[0].rsplit('.', 1)[-1]


def _classify_module_tree(tree: ast.Module) -> _TopLevelStatementClassifier:
    c = _TopLevelStatementClassifier(allow_docstring=True)
    for idx, stmt in enumerate(tree.body): c.classify(stmt, is_first=idx == 0)
    return c


def _module_reaches(imports_by_module: dict[str, frozenset[str]], start: str, target: str, *, blocked_node: str = '', blocked_edge: tuple[str, str] | None = None, cache: dict[str, frozenset[str]] | None = None) -> bool:
    if start == target: return True
    if cache is not None and not blocked_node and blocked_edge is None:
        if (reach := cache.get(start)) is None:
            vis: set[str] = set()
            st = list(imports_by_module.get(start, ()))
            while st:
                if (cur := st.pop()) in vis: continue
                vis.add(cur)
                st.extend(imports_by_module.get(cur, ()))
            reach = cache[start] = frozenset(vis)
        return target in reach
    vis = {start} | ({blocked_node} if blocked_node else set())
    st = [start]
    while st:
        cur = st.pop()
        for nxt in imports_by_module.get(cur, ()):
            if nxt == blocked_node or (blocked_edge is not None and cur == blocked_edge[0] and nxt == blocked_edge[1]): continue
            if nxt == target: return True
            if nxt not in vis:
                vis.add(nxt)
                st.append(nxt)
    return False


@dataclass(frozen=True)
class _CollapseRow:
    location: str
    estimated_net_loc: int
    net_classes: int
    file_path: str
    command: str
    step: tuple[str, ...]
    cls_fqn: str = ''
    local_qualname: str = ''
    module_name: str = ''
    extra: dict[str, object] = field(default_factory=dict)

    def to_payload(self) -> dict[str, object]:
        out: dict[str, object] = {'location': self.location, 'estimated_net_loc': self.estimated_net_loc, 'net_classes': self.net_classes, 'command': self.command}
        if self.file_path: out['file_path'] = self.file_path
        if self.cls_fqn: out['cls_fqn'] = self.cls_fqn; out['local_qualname'] = self.local_qualname
        if self.module_name: out['module_name'] = self.module_name
        out.update(self.extra)
        return out


@dataclass(frozen=True)
class LeverageChainPlan(QueryPayload):
    root: str
    in_subtrees: tuple[str, ...]
    min_net_loc: int
    steps: tuple[tuple[str, ...], ...]
    step_breakdown: dict[str, int]
    estimated_net_loc: int
    estimated_classes_delta: int
    with_roots: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {'step_count': len(self.steps), 'steps': [list(s) for s in self.steps], 'chain_command': f"nra codemod chain --root {self.root}{''.join(f' --with {s}' for s in self.with_roots)} --skip-unproved --fixpoint --plan -"}


@dataclass(frozen=True)
class DispatchSwitchRow(QueryPayload):
    pattern_id: str
    location: str
    enclosing_scope: str
    subject: str
    arm_count: int
    span_lines: int
    next_command: str

    def chain_step(self, root: Path) -> tuple[str, ...] | None:
        if self.pattern_id != 'IMPL-3' or ':' not in self.location or not self.enclosing_scope or self.enclosing_scope == '<module>' or '<locals>' in self.enclosing_scope: return None
        rel_path, line_str = self.location.rsplit(':', 1)
        return ('push-type-switch', str((root / rel_path).resolve()), self.enclosing_scope, line_str)


@dataclass(frozen=True)
class DesignProposal(QueryPayload):
    move: str
    confidence: float
    summary: str

    def format_line(self) -> str: return f'Proposed design (p={self.confidence:.2f}, uncalibrated): {self.summary}'

    @classmethod
    def for_template_fallback(cls, *, executable: bool, common_owner: str, differing_hooks: tuple[str, ...], caller_count: int) -> DesignProposal | None:
        if executable or (not common_owner and not differing_hooks): return None
        conf = round(min(0.88, 0.45 + (0.15 if common_owner else 0.0) + 0.08 * min(len(differing_hooks), 3) + 0.04 * min(caller_count, 3)), 2)
        return cls('hoist_template_to_common_owner', conf, f"hoist shared logic{(f' onto {common_owner}' if common_owner else ' into a shared template')}{(f''' parameterizing {', '.join(differing_hooks[:3])}''' if differing_hooks else '')}")


@dataclass(frozen=True)
class NetNegativeCollapseItem(QueryPayload):
    location: str
    estimated_net_loc: int
    net_classes: int
    kind: str
    title: str
    detail: str
    next_command: str
    sibling_refs: int = 0
    sibling_repos: tuple[str, ...] = ()
    executable: bool = False
    repeated_statements: int = 0
    source_spans: tuple[str, ...] = ()
    common_owner: str = ''
    differing_hooks: tuple[str, ...] = ()
    caller_count: int = 0
    proposed_design: DesignProposal | None = None

    @property
    def readiness_label(self) -> str: return 'native preview available' if self.executable else 'needs design'

    def rank_key(self) -> tuple[bool, int, int, bool, str]: return (bool(self.sibling_refs), self.estimated_net_loc, self.net_classes, self.executable, self.title)

    def to_payload(self) -> dict[str, object]:
        base = super().to_payload() | {'readiness': self.readiness_label, 'measured_net_loc': None, 'write_paths': None, 'estimated_net_loc': self.estimated_net_loc, 'shared_work_loc': -self.estimated_net_loc}
        if not self.executable: base['gross_shared_work_loc'] = -self.estimated_net_loc
        for k, v in (('repeated_statements', self.repeated_statements), ('source_spans', list(self.source_spans)), ('common_owner', self.common_owner), ('differing_hooks', list(self.differing_hooks)), ('caller_count', self.caller_count)):
            if v: base[k] = v
        return base


@dataclass(frozen=True)
class ArchitecturalGeneratorRow(QueryPayload):
    axis: str
    label: str
    estimated_loc: int
    item_count: int
    class_count: int
    breakdown: str
    next_command: str
    zero_nominal_leaf_count: int = 0
    zero_nominal_leaf_loc: int = 0
    nominal_contract_leaf_count: int = 0
    strict_nominal_leaf_count: int = 0
    proposed_design: DesignProposal | None = None


@dataclass(frozen=True)
class BypassLeaf(QueryPayload):
    leaf: str
    location: str
    bypasses: tuple[str, ...]


@dataclass(frozen=True)
class BypassRoot(QueryPayload):
    base: str
    leaves: tuple[BypassLeaf, ...]
    subclass_count: int = 0
    total_subclass_loc: int = 0
    thin_leaf_count: int = 0
    thin_leaf_loc: int = 0
    dup_method_copies: int = 0
    zero_nominal_leaf_count: int = 0
    zero_nominal_leaf_loc: int = 0
    nominal_contract_leaf_count: int = 0
    strict_nominal_leaf_count: int = 0

    def to_payload(self) -> dict[str, object]: return super().to_payload() | {'leaf_pairs': len(self.leaves)}


@dataclass(frozen=True)
class LargeModuleRow(QueryPayload):
    lines: int
    declarations: int
    module: str
    file: str
    scc_count: int
    class_names: tuple[str, ...]
    shape: str
    heading: str

    def next_command(self, root: Path) -> str:
        if self.shape == 'ClassDenseModule': return ParallelPathsQueryVerb.example_command(root_override=str(root), in_subtrees=(self.file,))
        if self.shape == 'SingleSccClassModule': return MroQueryVerb.example_command(targets=(self.class_names[0],), root_override=str(root))
        return SliceQueryVerb.example_command(targets=(self.module,), root_override=str(root), min_lines=40)

    def to_payload(self) -> dict[str, object]: return super().to_payload() | {'class_count': len(self.class_names), 'shape': self.shape}

    @staticmethod
    def measured(mod: QueryModuleRecord, rel_file: str, lines: int) -> LargeModuleRow:
        graph = ModuleDeclarationGraph.of(mod)
        n_cls, n_sccs = len(graph.class_names), len(graph.sccs)
        shape, heading = (
            ('ClassDenseModule', 'CLASS-DENSE MODULES: collapse nominal class families before slicing') if n_cls >= _CLASS_DENSE_MIN_CLASSES and lines / n_cls <= _CLASS_DENSE_MAX_AVG_LOC else
            ('MultiSccModule', 'MULTI-SCC MODULES: slice candidates') if n_sccs > 1 else
            ('NoSliceRootsModule', 'MODULES WITHOUT LOCAL SLICE ROOTS') if not n_sccs else
            ('SingleSccClassModule', 'SINGLE-SCC CLASS MODULES: inspect the class family') if n_cls else
            ('SingleSccModule', 'SINGLE-SCC MODULES: no separate local declaration component')
        )
        return LargeModuleRow(lines, sum(1 for s in mod.symbols if '.' not in s.local_qualname), mod.import_name, rel_file, n_sccs, graph.class_names, shape, heading)


@dataclass
class _LeverageContext:
    index: RepositoryQueryIndex
    siblings: tuple[RepositoryQueryIndex, ...]
    explicit_siblings: tuple[RepositoryQueryIndex, ...]
    sib_fqns: frozenset[str]
    sib_names: frozenset[str]
    sib_by_fqn: dict[str, dict[str, int]]
    sib_by_short: dict[str, dict[str, int]]
    sib_by_mod: dict[str, dict[str, int]]
    constructed_fqns: frozenset[str]
    importers_by_fqn: dict[str, set[str]]
    imports_by_module: dict[str, frozenset[str]]
    super_methods_by_class: dict[str, set[str]]
    mod_name_by_path: dict[str, str]
    subclasses_dunder_receivers: frozenset[str]
    df_api_receivers: frozenset[str]
    direct_called_names: frozenset[str]
    non_base_import_ref_fqns: frozenset[str] = frozenset()
    reach_cache: dict[str, frozenset[str]] = field(default_factory=dict)
    snapshot_parsed_modules: tuple[ParsedModule, ...] = ()
    indirection_module_cache: dict[str, tuple[str, _ParsedModuleContext]] | None = None

    def parsed_modules_by_path(self) -> dict[str, ParsedModule]:
        out: dict[str, ParsedModule] = {pm.file_path: pm for pm in self.snapshot_parsed_modules}
        if (session := _ACTIVE_LEVERAGE_AST_SESSION.get()):
            for mod in self.index.modules:
                sp = str(mod.source_path)
                if sp not in out and (cached := session[0].get(sp)):
                    out[sp] = ParsedModule(path=Path(sp), module_name=mod.import_name, source=cached[0], module=cached[1])
        return out

    @classmethod
    def build(
        cls,
        index: RepositoryQueryIndex,
        explicit_siblings: Sequence[RepositoryQueryIndex],
        *,
        parsed_modules: Sequence[ParsedModule] = (),
        indirection_module_cache: dict[str, tuple[str, _ParsedModuleContext]] | None = None,
    ) -> _LeverageContext:
        resolved_root = index.root.resolve()
        covered = [resolved_root, *(s.root.resolve() for s in explicit_siblings)]
        merged = list(explicit_siblings)
        for cand in AnalysisContextRootResolver.context_roots_for_path(resolved_root):
            res = cand.resolve()
            if not res.is_dir() or any(res.is_relative_to(e) or e.is_relative_to(res) for e in covered): continue
            try: sib_idx = RepositoryQueryIndex.load(res)
            except (OSError, ValueError): continue
            if sib_idx.modules:
                merged.append(sib_idx)
                covered.append(res)
        siblings = tuple(merged)
        explicit_set = set(id(s) for s in explicit_siblings)
        sib_fqns: set[str] = set()
        sib_names: set[str] = set()
        sib_by_fqn: dict[str, dict[str, int]] = {}
        sib_by_short: dict[str, dict[str, int]] = {}
        sib_by_mod: dict[str, dict[str, int]] = {}
        def _bump(bucket: dict[str, dict[str, int]], key: str, label: str) -> None:
            if key:
                per = bucket.setdefault(key, {})
                per[label] = per.get(label, 0) + 1
        for sib in siblings:
            is_exp = id(sib) in explicit_set
            label = sib.root.parent.name if sib.root.name in ('src', 'lib') and sib.root.parent.name else sib.root.name
            for mod in sib.modules:
                seen_mods = {e[0] for e in mod.import_edges}
                for ln, tfqn in mod.top_import_bindings:
                    sib_names.add(ln); sib_fqns.add(tfqn); sib_names.add(tfqn.rsplit('.', 1)[-1])
                    if is_exp:
                        _bump(sib_by_fqn, tfqn, label); _bump(sib_by_short, tfqn.rsplit('.', 1)[-1], label)
                        if '.' in tfqn: seen_mods.add(tfqn.rsplit('.', 1)[0])
                if is_exp:
                    for im in seen_mods: _bump(sib_by_mod, im, label)
                for cfqn, *_ in mod.constructions:
                    sib_fqns.add(cfqn); sib_names.add(cfqn.rsplit('.', 1)[-1])
                    if is_exp: _bump(sib_by_fqn, cfqn, label)
                for bfqn in mod.runtime_class_bases:
                    sib_fqns.add(bfqn); sib_names.add(bfqn.rsplit('.', 1)[-1])
                    if is_exp: _bump(sib_by_fqn, bfqn, label)
            for scls in sib.classes_by_fqn.values():
                for b in scls.resolved_bases:
                    sib_fqns.add(b); sib_names.add(b.rsplit('.', 1)[-1])
                    if is_exp: _bump(sib_by_fqn, b, label)
                for rb in scls.raw_bases:
                    tail = _base_tail(rb); sib_names.add(tail)
                    if is_exp: _bump(sib_by_short, tail, label)
            for refs in sib.references_by_path.values():
                for sfqn, *_ in refs:
                    sib_fqns.add(sfqn); sib_names.add(sfqn.rsplit('.', 1)[-1])
                    if is_exp: _bump(sib_by_fqn, sfqn, label); _bump(sib_by_short, sfqn.rsplit('.', 1)[-1], label)
            for calls in sib.call_sites_by_path.values():
                for leaf, dotted, *_ in calls:
                    if leaf and leaf[0].isupper(): sib_names.add(leaf)
                    if dotted and '.' in dotted and (h := dotted.split('.', 1)[0]) and h[0].isupper(): sib_names.add(h)
        constructed: set[str] = set()
        importers_by_fqn: dict[str, set[str]] = {}
        imports_by_module: dict[str, frozenset[str]] = {}
        super_methods: dict[str, set[str]] = {}
        mod_name_by_path: dict[str, str] = {}
        for mod in index.modules:
            mod_name_by_path[str(mod.source_path)] = mod.import_name
            constructed.update(r[0] for r in mod.constructions)
            constructed.update(r[2] for r in mod.receiver_constructions)
            constructed.update(mod.runtime_class_bases)
            imports_by_module[mod.import_name] = frozenset(mod.all_internal_imports)
            for _, _, cfqn, aname in mod.super_calls: super_methods.setdefault(cfqn, set()).add(aname)
            for _, tfqn in mod.top_import_bindings: importers_by_fqn.setdefault(tfqn, set()).add(mod.import_name)
        sub_dunder: set[str] = set()
        df_recvs: set[str] = set()
        direct_calls: set[str] = set()
        for calls in index.call_sites_by_path.values():
            for leaf, dotted, _, scope, _, _ in calls:
                if leaf == '__subclasses__' or dotted.endswith('.__subclasses__'):
                    if '.' in dotted: sub_dunder.add(dotted.split('.', 1)[0])
                    if scope: sub_dunder.add(scope.rsplit('.', 1)[0]); sub_dunder.add(scope.rsplit('.', 1)[-1])
                elif leaf in _DECLARED_FAMILY_BLOCKING_CALLS and '.' in dotted: df_recvs.add(dotted.split('.', 1)[0])
                elif leaf: direct_calls.add(leaf)
        non_base_refs = frozenset(
            sf
            for refs in index.references_by_path.values()
            for sf, _, _, kind, _ in refs
            if kind not in _BASE_OR_IMPORT_REF_KINDS
        )
        pm_tuple = tuple(parsed_modules)
        if pm_tuple and (session := _ACTIVE_LEVERAGE_AST_SESSION.get()):
            for pm in pm_tuple:
                sp = pm.file_path
                session[3][sp] = pm.source
                if 'module' in pm.__dict__:
                    session[0][sp] = (pm.source, pm.module)
        return cls(
            index,
            siblings,
            tuple(explicit_siblings),
            frozenset(sib_fqns),
            frozenset(sib_names),
            sib_by_fqn,
            sib_by_short,
            sib_by_mod,
            frozenset(constructed),
            importers_by_fqn,
            imports_by_module,
            super_methods,
            mod_name_by_path,
            frozenset(sub_dunder),
            frozenset(df_recvs),
            frozenset(direct_calls),
            non_base_import_ref_fqns=non_base_refs,
            snapshot_parsed_modules=pm_tuple,
            indirection_module_cache=indirection_module_cache,
        )

    def sibling_for_class(self, fqn: str, short: str) -> tuple[int, tuple[str, ...]]:
        if not self.explicit_siblings or not (per := (self.sib_by_fqn.get(fqn) or self.sib_by_short.get(short))): return (0, ())
        return (sum(per.values()), tuple(sorted(per)))

    def sibling_for_module(self, mod_name: str) -> tuple[int, tuple[str, ...]]:
        if not self.explicit_siblings or not (per := self.sib_by_mod.get(mod_name)): return (0, ())
        return (sum(per.values()), tuple(sorted(per)))


def _is_non_enumerating_init_subclass_rec(index: RepositoryQueryIndex, rec: QueryClassRecord, *, allow_cls_key_table: bool = True) -> bool:
    if not any(m[0] == '__init_subclass__' and m[5] for m in rec.members): return False
    if any(m[0] in _REGISTRATION_AUTHORITY_MEMBERS - {'__init_subclass__'} for m in rec.members): return False
    if not (src_path := index.module_source_path(rec.owner_module)): return False
    if (cnode := _lookup_class_ast_node(src_path, rec)[1]) is None: return False
    fn = next((st for st in cnode.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
    return fn is not None and init_subclass_is_non_enumerating(fn, allow_cls_key_table=allow_cls_key_table)


def _class_is_unregistered_df_intermediate(index: RepositoryQueryIndex, cls_rec: QueryClassRecord) -> bool:
    if cls_rec.is_abstract: return True
    seen_concrete: set[str] = set()
    for af in index.c3_mro(cls_rec.fqn):
        if (ar := index.classes_by_fqn.get(af)) is None: continue
        for mn, _mk, _ml, _dt, is_abs, is_call in ar.members:
            if not is_call: continue
            if is_abs:
                if mn not in seen_concrete: return True
            else:
                seen_concrete.add(mn)
    if not (src_path := index.module_source_path(cls_rec.owner_module)): return False
    _, by_line = _load_class_nodes_by_line(src_path)
    if (cnode := by_line.get(cls_rec.start_line)) is None: return False
    if any(kw.arg == 'affix' for kw in cnode.keywords): return False
    if any(_base_tail(rb) == 'ABC' for rb in cls_rec.raw_bases): return True
    if any(kw.arg == 'declared_name' and isinstance(kw.value, ast.Constant) and kw.value.value is None for kw in cnode.keywords): return True
    for st in cnode.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == 'declared_name' and isinstance(st.value, ast.Constant) and st.value.value is None:
            return True
    return False


def _class_has_non_collapsible_ancestor(index: RepositoryQueryIndex, cls_rec: QueryClassRecord, *, allow_protocol: bool = False, allow_unreg_df: bool = False, allow_exception: bool = False) -> bool:
    df_names = frozenset({DeclaredFamily.__name__, 'FamilyMember'})
    is_unreg_df = allow_unreg_df and _class_is_unregistered_df_intermediate(index, cls_rec)
    if (cls_rec.is_nominal_family and not is_unreg_df) or (any(m[0] in _REGISTRATION_AUTHORITY_MEMBERS for m in cls_rec.members) and not _is_non_enumerating_init_subclass_rec(index, cls_rec)): return True
    mro_anc = index.c3_mro(cls_rec.fqn)[1:]
    base_names = [*cls_rec.resolved_bases, *cls_rec.raw_bases, *mro_anc]
    for anc_fqn in mro_anc:
        if (anc := index.classes_by_fqn.get(anc_fqn)) is None:
            for ext, _ in index.external_mro(anc_fqn):
                if ext.short_name == 'DeclaredPickleState':
                    continue
                if (ext.is_nominal_family and not is_unreg_df) or (any(m[0] in _REGISTRATION_AUTHORITY_MEMBERS for m in ext.members) and not is_unreg_df): return True
                base_names.extend((ext.fqn, *ext.raw_bases))
            continue
        if (anc.is_nominal_family and not is_unreg_df) or (any(m[0] in _REGISTRATION_AUTHORITY_MEMBERS for m in anc.members) and not _is_non_enumerating_init_subclass_rec(index, anc) and not is_unreg_df): return True
        base_names.extend((*anc.raw_bases, *anc.resolved_bases))
    blocked = _NON_COLLAPSIBLE_BASE_NAMES - ({'Protocol'} if allow_protocol else set()) - (df_names if is_unreg_df else set()) - (_BUILTIN_EXCEPTION_NAMES if allow_exception else set())
    return any(_base_tail(b) in blocked for b in base_names)


def _class_has_opaque_external_base(index: RepositoryQueryIndex, cls_rec: QueryClassRecord) -> bool:
    for anc_fqn in index.c3_mro(cls_rec.fqn):
        if (anc := index.classes_by_fqn.get(anc_fqn)) is None:
            if (tail := _base_tail(anc_fqn)) and tail not in _SAFE_EXTERNAL_MARKER_BASES: return True
            continue
        for rb, res in zip(anc.raw_bases, anc.resolved_bases):
            if res not in index.classes_by_fqn and (tail := _base_tail(rb)) and tail not in _SAFE_EXTERNAL_MARKER_BASES: return True
        for rb in anc.raw_bases[len(anc.resolved_bases):]:
            if (tail := _base_tail(rb)) and tail not in _SAFE_EXTERNAL_MARKER_BASES: return True
    return False


def _propose_family_design(base_fqn: str, *, subclass_count: int, thin_leaf_count: int, zero_nominal_leaf_count: int, zero_nominal_leaf_loc: int, nominal_contract_leaf_count: int, dup_method_copies: int, bypass_pair_count: int = 0, strict_nominal_leaf_count: int = 0, zero_method_count: int = 0, single_field_count: int = 0, unique_shape_count: int = 0, is_registry_generator: bool = False) -> DesignProposal:
    short = base_fqn.rsplit('.', 1)[-1]
    total = max(subclass_count, 1)
    z_ratio, t_ratio, dup_p = zero_nominal_leaf_count / max(thin_leaf_count, 1), thin_leaf_count / total, min(1.0, dup_method_copies / 20.0)
    zm_ratio, sf_ratio = zero_method_count / total, single_field_count / total
    comp_ratio = max(0.0, 1.0 - unique_shape_count / total) if unique_shape_count > 0 else 0.0
    erase_ratio = max(0.0, (total - strict_nominal_leaf_count) / total)
    dup_tail = f'; hoist {dup_method_copies} dup method copies' if dup_method_copies >= 4 else ''
    if subclass_count >= 12 and zero_method_count >= 10 and zm_ratio >= 0.45 and (is_registry_generator or comp_ratio >= 0.35):
        return DesignProposal('replace_subclass_registry_with_spec_table', round(min(0.95, 0.52 + 0.2 * zm_ratio + 0.15 * comp_ratio + 0.08 * erase_ratio), 2), f'replace subclass-per-entry registration on {short} with declarative spec/data table: {zero_method_count}/{subclass_count} zero-method classes ({unique_shape_count} unique shapes, {strict_nominal_leaf_count} strict type-tested/subclassed){dup_tail}')
    if subclass_count >= 8 and single_field_count >= 6 and (sf_ratio >= 0.5 or (single_field_count >= 15 and comp_ratio >= 0.4)):
        return DesignProposal('collapse_single_field_wrappers_to_newtype', round(min(0.94, 0.5 + 0.25 * sf_ratio + 0.15 * comp_ratio + 0.04 * erase_ratio), 2), f'replace {single_field_count}/{subclass_count} single-field wrapper subclasses of {short} ({unique_shape_count} unique shapes) with NewType or parameterized validator/codec; only {strict_nominal_leaf_count} need runtime class identity{dup_tail}')
    if subclass_count >= 10 and zero_method_count >= 6 and comp_ratio >= 0.45:
        return DesignProposal('collapse_quotient_shapes_to_data', round(min(0.93, 0.48 + 0.25 * comp_ratio + 0.15 * zm_ratio + 0.05 * erase_ratio), 2), f'collapse {subclass_count} subclasses of {short} ({unique_shape_count} unique shapes, {zero_method_count} zero-method) into parameterized data/enum; only {strict_nominal_leaf_count} need runtime class identity{dup_tail}')
    if zero_nominal_leaf_count >= 6 and z_ratio >= 0.55 and zero_nominal_leaf_loc >= dup_method_copies * 8:
        keep_note = f'; keep {strict_nominal_leaf_count} strict type-tested/subclassed ({nominal_contract_leaf_count} ext refs)' if strict_nominal_leaf_count else f'; keep {nominal_contract_leaf_count} ext refs' if nominal_contract_leaf_count else ''
        return DesignProposal('collapse_zero_use_leaves_to_data_or_enum', round(min(0.95, 0.5 + 0.25 * z_ratio + 0.1 * t_ratio + 0.1 * erase_ratio), 2), f'collapse {zero_nominal_leaf_count} zero-use leaves (~{zero_nominal_leaf_loc}L) into data/enum/factory on {short}{keep_note}{dup_tail}')
    if dup_method_copies >= 8 and dup_method_copies * 8 >= zero_nominal_leaf_loc:
        return DesignProposal('hoist_shared_methods_to_base', round(min(0.92, 0.45 + 0.35 * dup_p + 0.12 * erase_ratio), 2), f"hoist {dup_method_copies} duplicated method copies onto {short}{(f', then collapse {zero_nominal_leaf_count} zero-use thin leaves (~{zero_nominal_leaf_loc}L)' if zero_nominal_leaf_count >= 6 else '')}")
    if zero_nominal_leaf_count >= 6:
        return DesignProposal('split_nominal_contracts_from_data_leaves', round(min(0.9, 0.4 + 0.28 * z_ratio + 0.12 * t_ratio + 0.1 * erase_ratio), 2), f'split {short}: collapse {zero_nominal_leaf_count} zero-use leaves (~{zero_nominal_leaf_loc}L) into data/registry while keeping {strict_nominal_leaf_count} strict type-tested/subclassed ({nominal_contract_leaf_count} ext refs){dup_tail}')
    return DesignProposal('route_bypass_leaves_through_base', round(min(0.85, 0.4 + 0.35 * min(1.0, bypass_pair_count / 15.0) + 0.1 * dup_p), 2), f'route {bypass_pair_count} IMPL-13 bypass leaf pairs through {short} template/hooks instead of overriding ancestor methods directly')


def _single_consumer_preflight_incompatible(ctx: _LeverageContext, cls_rec: QueryClassRecord, sole_child: QueryClassRecord) -> bool:
    index = ctx.index
    mm, cm = cls_rec.members, sole_child.members
    m_methods, c_methods, c_all = {m[0] for m in mm if m[5]}, {m[0] for m in cm if m[5]}, {m[0] for m in cm}
    other_concrete = {m[0] for b in sole_child.resolved_bases if b != cls_rec.fqn for af in index.c3_mro(b) if (a := index.classes_by_fqn.get(af)) is not None for m in a.members if m[5] and not m[4]}
    folded = {m[0] for m in mm if m[0] != '__slots__' and m[0] not in c_all and not (m[4] and m[0] in other_concrete)}
    mixin_pos = next((i for i, rb in enumerate(sole_child.raw_bases) if _base_tail(rb) == cls_rec.short_name), 0)
    if mixin_pos > 0 and folded:
        res_tails = {b.rsplit('.', 1)[-1] for b in sole_child.resolved_bases}
        if any((t := _base_tail(rb)) and t not in res_tails and t not in _SAFE_EXTERNAL_MARKER_BASES for rb in sole_child.raw_bases[:mixin_pos]): return True
    seen_inter: set[str] = set()
    for fam_fqn in (sole_child.fqn, *(s.fqn for s in index.all_subclasses(sole_child.fqn))):
        mro = index.c3_mro(fam_fqn)
        if sole_child.fqn in mro and cls_rec.fqn in mro and (mix_i := mro.index(cls_rec.fqn)) > (ch_i := mro.index(sole_child.fqn)) + 1:
            for af in mro[ch_i + 1:mix_i]:
                if af in seen_inter: continue
                seen_inter.add(af)
                if (anc := index.classes_by_fqn.get(af)) is None:
                    if folded: return True
                    continue
                anc_m = {m[0] for m in anc.members} | (_DATACLASS_GENERATED_DUNDERS if anc.is_dataclass_class else set())
                if folded & anc_m: return True
                if ctx.super_methods_by_class.get(cls_rec.fqn, set()) & anc_m: return True
    if any(m_methods & ctx.super_methods_by_class.get(af, set()) for b in sole_child.resolved_bases if b != cls_rec.fqn for af in index.c3_mro(b)): return True
    if any(m[0] in c_methods and m[1] not in ('method', 'classmethod', 'staticmethod', 'property') for m in mm if m[5]): return True
    m_dc, c_dc = bool(cls_rec.dataclass_flags and cls_rec.dataclass_flags[0]), bool(sole_child.dataclass_flags and sole_child.dataclass_flags[0])
    if (m_dc and c_dc and cls_rec.dataclass_flags[:2] != sole_child.dataclass_flags[:2]) or (c_dc and not m_dc and any(m[1] == 'field' for m in mm)) or (m_dc and not c_dc and any(m[1] == 'field' or m[0] in _DATACLASS_GENERATED_DUNDERS for m in cm)): return True
    if (any(m[1] in ('field', 'attr') for m in mm) or cls_rec.dataclass_fields) and (m_dc or c_dc):
        for b in sole_child.resolved_bases:
            if b == cls_rec.fqn: break
            if any((a := index.classes_by_fqn.get(af)) is not None and a.dataclass_flags and a.dataclass_flags[0] and a.dataclass_fields for af in index.c3_mro(b)): return True
    c_decs = frozenset(sole_child.decorator_names)
    if any(d.rsplit('.', 1)[-1] != 'dataclass' and d not in c_decs for d in cls_rec.decorator_names): return True
    if cls_rec.owner_module != sole_child.owner_module:
        if _module_reaches(ctx.imports_by_module, cls_rec.owner_module, sole_child.owner_module, cache=ctx.reach_cache): return True
        if any(im != sole_child.owner_module and _module_reaches(ctx.imports_by_module, sole_child.owner_module, im, cache=ctx.reach_cache) for im in ctx.importers_by_fqn.get(cls_rec.fqn, ())): return True
    return False


def _find_single_consumer_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> tuple[list[_CollapseRow], list[dict[str, object]]]:
    index = ctx.index
    rows: list[_CollapseRow] = []
    excluded: list[dict[str, object]] = []
    for cls_rec in index.classes_by_fqn.values():
        if _class_has_non_collapsible_ancestor(index, cls_rec, allow_unreg_df=True, allow_protocol=True, allow_exception=True) or any(m[0] in ('__init_subclass__', '__registry__') for m in cls_rec.members) or cls_rec.fqn in ctx.constructed_fqns or cls_rec.fqn in ctx.sib_fqns or cls_rec.short_name in ctx.sib_names:
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees) or not (dsubs := index.direct_subclasses.get(cls_rec.fqn, ())) or (len(dsubs) > 1 and sum(cls_rec.fqn in ch.resolved_bases for ch in dsubs) != 1): continue
        sole_child = dsubs[0]
        refs = index.references_to(cls_rec.fqn, short_name='')
        if any(k == 'call' for _, _, _, k, _ in refs): continue
        non_base_paths = {rp for rp, _, _, k, _ in refs if k not in _BASE_OR_IMPORT_REF_KINDS}
        cls_abs = str(index.module_source_path(cls_rec.owner_module))
        child_abs = str(index.module_source_path(sole_child.owner_module))
        def _has_ext_bare_ref(rp: str) -> bool:
            abs_rp = str((index.root / rp).resolve()) if not Path(rp).is_absolute() else rp
            lns = _module_runtime_value_lines(abs_rp).get(cls_rec.short_name, frozenset())
            if not lns: return False
            if abs_rp == cls_abs: lns = frozenset(ln for ln in lns if not (cls_rec.start_line <= ln <= cls_rec.stop_line))
            if abs_rp == child_abs: lns = frozenset(ln for ln in lns if not (sole_child.start_line <= ln <= sole_child.stop_line))
            return bool(lns)
        if any(_has_ext_bare_ref(rp) for rp in non_base_paths): continue
        own_prefixes = (cls_rec.fqn, *(ch.fqn for ch in dsubs))
        non_base = sum(1 for _, _, sc, k, _ in refs if k != 'base' and not any(sc == p or sc.startswith(f'{p}.') for p in own_prefixes))
        base_refs = sum(k == 'base' for _, _, _, k, _ in refs)
        reason = ('multiple indexed direct owners; base spelling is not consumer identity' if len(dsubs) != 1 else
                  'additional indexed base uses; single-owner import/base coverage is unproved' if base_refs > len(dsubs) else
                  'existing indexed collapse preflight excludes this lead' if _single_consumer_preflight_incompatible(ctx, cls_rec, sole_child) else '')
        if reason:
            excluded.append({'location': f'{rel}:{cls_rec.start_line}', 'cls_fqn': cls_rec.fqn, 'known_child_fqns': [c.fqn for c in dsubs], 'external_ref_count': non_base, 'base_ref_count': base_refs, 'reason': reason})
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        class_loc = max(cls_rec.stop_line - cls_rec.start_line + 1, 1)
        same_file = cls_rec.owner_module == sole_child.owner_module
        rows.append(_CollapseRow(f'{rel}:{cls_rec.start_line}', -min(max(class_loc, 2), 12), -1, abs_path, f'nra codemod collapse-mixin --root {index.root} {rel} {cls_rec.local_qualname}', ('collapse-mixin', abs_path, cls_rec.local_qualname), cls_rec.fqn, cls_rec.local_qualname, extra={'sole_child_fqn': sole_child.fqn, 'class_loc': class_loc, 'same_file': same_file, 'external_ref_count': non_base}))
    rows.sort(key=lambda r: (0 if r.extra['same_file'] else 1, int(r.extra['external_ref_count']), r.estimated_net_loc, -int(r.extra['class_loc']), r.cls_fqn))  # type: ignore[arg-type]
    excluded.sort(key=lambda d: str(d['cls_fqn']))
    return (rows, excluded)


def _find_field_subset_mixin_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    """Emit `collapse-field-subset-mixin` leads for 2..8-child zero-method, zero-non-base-ref net-bloating mixins."""
    index = ctx.index
    rows: list[_CollapseRow] = []
    for cls_rec in index.classes_by_fqn.values():
        if '.' in cls_rec.local_qualname:
            continue
        raw_dsubs = index.direct_subclasses.get(cls_rec.fqn, ())
        if len(raw_dsubs) < 2:
            continue
        if any(m[5] for m in cls_rec.members):
            continue
        if cls_rec.fqn in ctx.constructed_fqns or cls_rec.fqn in ctx.non_base_import_ref_fqns:
            continue
        if cls_rec.fqn in ctx.sib_fqns or cls_rec.short_name in ctx.sib_names:
            continue
        dsubs = tuple(ch for ch in raw_dsubs if cls_rec.fqn in ch.resolved_bases)
        if len(dsubs) < 2:
            continue
        allowed_importers = {cls_rec.owner_module, *(ch.owner_module for ch in dsubs)}
        if any(im not in allowed_importers for im in ctx.importers_by_fqn.get(cls_rec.fqn, ())):
            continue
        abs_path = str(index.module_source_path(cls_rec.owner_module))
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        if any(anc.rsplit('.', 1)[-1] in _FIELD_SUBSET_FORBIDDEN_TAILS for anc in index.c3_mro(cls_rec.fqn)):
            continue
        if _class_has_non_collapsible_ancestor(index, cls_rec, allow_unreg_df=True, allow_protocol=False, allow_exception=False):
            continue
        src_text, cnode = _lookup_class_ast_node(abs_path, cls_rec)
        if not cnode:
            continue
        if not is_field_subset_mixin_ast_candidate(cnode):
            continue
        field_stmts = [st for st in cnode.body if isinstance(st, (ast.AnnAssign, ast.Assign))]
        field_count = len(field_stmts)
        src_lines = src_text.splitlines() if src_text else []
        stmt_loc_per_child = sum(max((st.end_lineno or st.lineno) - st.lineno + 1, 1) for st in field_stmts)
        stmt_chars_per_child = sum(
            sum(len(src_lines[ln - 1]) + 1 for ln in range(st.lineno, min((st.end_lineno or st.lineno) + 1, len(src_lines) + 1)))
            for st in field_stmts
        ) if src_lines else stmt_loc_per_child * 28
        c_start = statement_start_line(cnode)
        c_end = cnode.end_lineno or cls_rec.stop_line
        deleted_loc = max(c_end - c_start + 1, 1)
        deleted_chars = sum(len(src_lines[ln - 1]) + 1 for ln in range(c_start, min(c_end + 1, len(src_lines) + 1))) if src_lines else deleted_loc * 32
        one_line_children = sum(1 for ch in dsubs if ch.stop_line <= ch.start_line)
        cross_file_importers = len({ch.owner_module for ch in dsubs if ch.owner_module != cls_rec.owner_module}) if field_stmts else 0
        est_net_loc = len(dsubs) * stmt_loc_per_child + one_line_children + cross_file_importers - deleted_loc
        est_net_chars = len(dsubs) * stmt_chars_per_child - deleted_chars
        if est_net_loc >= 0 or est_net_chars >= 0:
            continue
        same_file = all(ch.owner_module == cls_rec.owner_module for ch in dsubs)
        rows.append(
            _CollapseRow(
                f'{rel}:{cls_rec.start_line}',
                est_net_loc,
                -1,
                abs_path,
                f'nra codemod collapse-field-subset-mixin --root {index.root} {rel} {cls_rec.local_qualname}',
                ('collapse-field-subset-mixin', abs_path, cls_rec.local_qualname),
                cls_rec.fqn,
                cls_rec.local_qualname,
                extra={'child_count': len(dsubs), 'field_count': field_count, 'same_file': same_file},
            )
        )
    rows.sort(key=lambda r: (0 if r.extra['same_file'] else 1, r.estimated_net_loc, r.cls_fqn))
    return rows


def _find_sole_subclass_collapses(ctx: _LeverageContext, subtrees: Sequence[str], *, already_emitted_bases: frozenset[str] = frozenset()) -> list[_CollapseRow]:
    """Emit upward `collapse-sole-subclass` leads for 1-child bases skipped by downward `collapse-mixin` (concrete/constructed bases + uncalled bases with runtime refs)."""
    index = ctx.index
    rows: list[_CollapseRow] = []
    seen_children: set[str] = set()
    wire_or_reg = frozenset({'WireRecord', 'DeclaredFamily', 'FamilyMember', 'DeclaredChoice', 'TitledChoice', 'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum', 'NamedTuple', 'TypedDict'})
    for base_rec in index.classes_by_fqn.values():
        if '.' in base_rec.local_qualname or base_rec.fqn in already_emitted_bases:
            continue
        dsubs = index.direct_subclasses.get(base_rec.fqn, ())
        if len(dsubs) != 1:
            continue
        child_rec = dsubs[0]
        if '.' in child_rec.local_qualname or child_rec.fqn in seen_children:
            continue
        if _class_has_non_collapsible_ancestor(index, child_rec, allow_unreg_df=True, allow_protocol=True, allow_exception=True):
            continue
        if any(m[0] == '__init_subclass__' for m in child_rec.members):
            continue
        rel = index.relpath(index.module_source_path(child_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        # Check whether base is directly constructed or escaped as a runtime value
        base_refs = index.references_to(base_rec.fqn, short_name='')
        base_abs = str(index.module_source_path(base_rec.owner_module))
        child_abs_chk = str(index.module_source_path(child_rec.owner_module))
        def _base_has_runtime_escape(rp: str) -> bool:
            abs_rp = str((index.root / rp).resolve()) if not Path(rp).is_absolute() else rp
            lns = _module_runtime_value_lines(abs_rp).get(base_rec.short_name, frozenset())
            if not lns:
                return False
            if abs_rp == base_abs:
                lns = frozenset(ln for ln in lns if not (base_rec.start_line <= ln <= base_rec.stop_line))
            if abs_rp == child_abs_chk:
                lns = frozenset(ln for ln in lns if not (child_rec.start_line <= ln <= child_rec.stop_line))
            if not lns or (pmod := _parse_module_source_safe(abs_rp)) is None:
                return False
            bname = base_rec.short_name
            parents: dict[int, ast.AST] = {}
            for pn in ast.walk(pmod[1]):
                for cn in ast.iter_child_nodes(pn):
                    parents[id(cn)] = pn
            for nd in ast.walk(pmod[1]):
                if isinstance(nd, ast.Name) and nd.id == bname and nd.lineno in lns and isinstance(nd.ctx, ast.Load):
                    par = parents.get(id(nd))
                    if isinstance(par, ast.Attribute) and par.value is nd and par.attr not in ('__new__', '__call__'):
                        continue
                    if isinstance(par, ast.Call) and isinstance(par.func, ast.Name) and par.func.id in ('isinstance', 'issubclass', 'cast', 'super') and par.func is not nd:
                        continue
                    if isinstance(par, ast.Tuple):
                        gpar = parents.get(id(par))
                        if isinstance(gpar, ast.Call) and isinstance(gpar.func, ast.Name) and gpar.func.id in ('isinstance', 'issubclass'):
                            continue
                        if isinstance(gpar, ast.ExceptHandler) and gpar.type is par:
                            continue
                    if isinstance(par, ast.ExceptHandler) and par.type is nd:
                        continue
                    return True
            return False
        base_called = (
            (base_rec.fqn in ctx.constructed_fqns)
            or any(k == 'call' for _, _, _, k, _ in base_refs)
            or any(_base_has_runtime_escape(rp) for rp in {rp for rp, _, _, k, _ in base_refs if k not in _BASE_OR_IMPORT_REF_KINDS})
        )
        child_methods = {m[0] for m in child_rec.members if m[5]}
        child_fields = [m for m in child_rec.members if m[1] == 'field']
        child_other_attrs = [m for m in child_rec.members if m[1] in ('attr', 'classvar')]
        base_members = {m[0] for m in base_rec.members}
        base_anc_methods = {m[0] for af in index.c3_mro(base_rec.fqn)[1:] if (a := index.classes_by_fqn.get(af)) is not None for m in a.members if m[5]}
        b_dc = bool(base_rec.dataclass_flags and base_rec.dataclass_flags[0])
        c_dc = bool(child_rec.dataclass_flags and child_rec.dataclass_flags[0])
        if b_dc and c_dc and base_rec.dataclass_flags[:2] != child_rec.dataclass_flags[:2]:
            continue
        if b_dc and not c_dc and child_fields:
            continue
        if base_called:
            if len(child_rec.raw_bases) != 1:
                continue
            if c_dc and not b_dc:
                continue
            child_all_names = {m[0] for m in child_rec.members} | {fn for fn, _, _ in child_rec.dataclass_fields}
            base_mro_all = base_members | {m[0] for af in index.c3_mro(base_rec.fqn)[1:] if (a := index.classes_by_fqn.get(af)) is not None for m in a.members} | {fn for af in index.c3_mro(base_rec.fqn) if (a := index.classes_by_fqn.get(af)) is not None for fn, _, _ in a.dataclass_fields}
            if child_all_names & base_mro_all:
                continue
            if child_other_attrs:
                child_attr_names = {m[0] for m in child_other_attrs}
                base_anc_all = {m[0] for af in index.c3_mro(base_rec.fqn)[1:] if (a := index.classes_by_fqn.get(af)) is not None for m in a.members}
                if (child_attr_names & base_members) or (child_attr_names & base_anc_all):
                    continue
            if child_fields or child_rec.dataclass_fields:
                if not (b_dc and c_dc):
                    continue
                if any(not dt for _, _, dt in child_rec.dataclass_fields) or len(child_rec.dataclass_fields) < len(child_fields):
                    continue
                if any(af.rsplit('.', 1)[-1] in wire_or_reg for af in index.c3_mro(base_rec.fqn)):
                    continue
        if base_rec.owner_module != child_rec.owner_module:
            if _module_reaches(ctx.imports_by_module, base_rec.owner_module, child_rec.owner_module, cache=ctx.reach_cache):
                continue
            if any(im != base_rec.owner_module and _module_reaches(ctx.imports_by_module, base_rec.owner_module, im, cache=ctx.reach_cache) for im in ctx.importers_by_fqn.get(child_rec.fqn, ())):
                continue
        child_abs = str(index.module_source_path(child_rec.owner_module))
        child_loc = max(child_rec.stop_line - child_rec.start_line + 1, 1)
        same_file = base_rec.owner_module == child_rec.owner_module
        est_del = -max(1, min(child_loc, 10))
        seen_children.add(child_rec.fqn)
        rows.append(_CollapseRow(f'{rel}:{child_rec.start_line}', est_del, -1, child_abs, f'nra codemod collapse-sole-subclass --root {index.root} {rel} {child_rec.local_qualname}', ('collapse-sole-subclass', child_abs, child_rec.local_qualname), child_rec.fqn, child_rec.local_qualname, extra={'base_fqn': base_rec.fqn, 'child_loc': child_loc, 'same_file': same_file, 'base_called': base_called}))
    rows.sort(key=lambda r: (0 if r.extra['same_file'] else 1, 0 if not r.extra['base_called'] else 1, r.estimated_net_loc, -int(r.extra['child_loc']), r.cls_fqn))  # type: ignore[arg-type]
    return rows


def _find_dead_classes(ctx: _LeverageContext, subtrees: Sequence[str], *, dead_module_names: frozenset[str], excluded_specs: frozenset[str]) -> list[NetNegativeCollapseItem]:
    index = ctx.index
    sd_fqns: set[str] = set()
    sd_names: set[str] = set()
    for calls in index.call_sites_by_path.values():
        for leaf, dotted, _, scope, _, _ in calls:
            if leaf != '__subclasses__': continue
            if '.' in dotted and (h := dotted.split('.', 1)[0]) and h[0].isupper(): sd_names.add(h)
            if scope:
                parts = scope.split('.')
                for cut in range(len(parts), 0, -1):
                    if (c := '.'.join(parts[:cut])) in index.classes_by_fqn:
                        sd_fqns.add(c); sd_names.add(index.classes_by_fqn[c].short_name); break
    ref_fqns = set(ctx.constructed_fqns)
    ref_outside: dict[str, set[str]] = {}
    same_scopes: dict[str, set[str]] = {}
    raw_base_owners: dict[str, set[str]] = {}
    for mod in index.modules:
        for ln, tfqn in mod.top_import_bindings:
            ref_fqns.add(tfqn); ref_outside.setdefault(tfqn.rsplit('.', 1)[-1], set()).add(mod.import_name); ref_outside.setdefault(ln, set()).add(mod.import_name)
        for _, target in mod.symbol_local_imports:
            ref_fqns.add(target); ref_outside.setdefault(target.rsplit('.', 1)[-1], set()).add(mod.import_name)
    for c in index.classes_by_fqn.values():
        for rb in c.raw_bases: raw_base_owners.setdefault(_base_tail(rb), set()).add(c.fqn)
    for path, calls in index.call_sites_by_path.items():
        mn = ctx.mod_name_by_path.get(str(path), '')
        for leaf, dotted, _, sc, _, _ in calls:
            if leaf: same_scopes.setdefault(f'{mn}.{leaf}', set()).add(sc)
            if '.' in dotted and (h := dotted.split('.', 1)[0]): same_scopes.setdefault(f'{mn}.{h}', set()).add(sc)
    for refs in index.references_by_path.values():
        for sfqn, _, sc, _, _ in refs:
            same_scopes.setdefault(sfqn, set()).add(sc)
            if '.' in sfqn: same_scopes.setdefault(sfqn.rsplit('.', 1)[0], set()).add(sc)
    dyn_reads: set[str] = set()
    for path, accesses in index.field_accesses_by_path.items():
        mn = ctx.mod_name_by_path.get(str(path), '')
        for attr, _, sc, mode, hint, _, _, chain in accesses:
            if mode != 'read' or not attr: continue
            if 'import_module' in hint or 'import_module' in chain: dyn_reads.add(attr)
            elif (st := attr.lstrip('_')) and st[0].isupper():
                ref_outside.setdefault(attr, set()).add(mn); same_scopes.setdefault(f'{mn}.{attr}', set()).add(sc)
    all_exports: dict[str, frozenset[str]] = {}
    rows: list[NetNegativeCollapseItem] = []
    for c in index.classes_by_fqn.values():
        if '.' in c.local_qualname or c.owner_module in dead_module_names: continue
        abs_path = str(index.module_source_path(c.owner_module))
        if f'{abs_path}:{c.local_qualname}' in excluded_specs: continue
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees) or index.all_subclasses(c.fqn) or c.fqn in ctx.sib_fqns or c.short_name in ctx.sib_names or c.fqn in ref_fqns or c.short_name in dyn_reads or any(o != c.fqn for o in raw_base_owners.get(c.short_name, ())) or any(m != c.owner_module for m in ref_outside.get(c.short_name, ())): continue
        if any(sc != c.fqn and not sc.startswith(f'{c.fqn}.') for sc in same_scopes.get(c.fqn, ())) or _class_has_opaque_external_base(index, c) or any(a in sd_fqns or a.rsplit('.', 1)[-1] in sd_names for a in (*index.c3_mro(c.fqn)[1:], *c.resolved_bases, *c.raw_bases)): continue
        if _class_has_non_collapsible_ancestor(index, c) or c.subclass_hook_computes or any(m[0] == '__init_subclass__' for m in c.members) or any(d.rsplit('.', 1)[-1] not in _DEAD_CLASS_SAFE_DECORATORS for d in c.decorator_names): continue
        if any(((anc := index.classes_by_fqn.get(af)) is not None and (anc.subclass_hook_computes or any(m[0] == '__init_subclass__' for m in anc.members))) or (anc is None and any(ext.subclass_hook_computes or any(m[0] == '__init_subclass__' for m in ext.members) for ext, _ in index.external_mro(af))) for af in index.c3_mro(c.fqn)[1:]): continue
        if abs_path not in all_exports:
            p = _parse_module_source_safe(abs_path)
            all_exports[abs_path] = _module_all_exported_names(p[1]) if p is not None else frozenset()
        if c.short_name in all_exports[abs_path]: continue
        cloc = max(c.stop_line - c.start_line + 1, 1)
        srefs, srepos = ctx.sibling_for_class(c.fqn, c.short_name)
        rows.append(NetNegativeCollapseItem(f'{rel}:{c.start_line}', -cloc, -1, 'dead_class', c.local_qualname, f'unreferenced non-registered class (0 subclasses, 0 callers, {cloc}L)', f'nra query symbol {c.fqn} --root {index.root} --include-tests', sibling_refs=srefs, sibling_repos=srepos))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.location))
    return rows


def _find_dead_functions(ctx: _LeverageContext, subtrees: Sequence[str], *, dead_module_names: frozenset[str], excluded_specs: frozenset[str]) -> list[_CollapseRow]:
    index = ctx.index
    entry_points = ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
    ref_names: set[str] = set()
    ref_fqns: set[str] = set()
    for repo in (index, *ctx.siblings):
        for mod in repo.modules:
            for ln, tfqn in mod.top_import_bindings:
                ref_fqns.add(tfqn); ref_names.add(ln); ref_names.add(tfqn.rsplit('.', 1)[-1])
            for _, target in mod.symbol_local_imports:
                ref_fqns.add(target); ref_names.add(target.rsplit('.', 1)[-1])
            if (p_mod := _parse_module_source_safe(str(mod.source_path))) is not None:
                for call_n in ast.walk(p_mod[1]):
                    if isinstance(call_n, ast.Call) and len(call_n.args) >= 2 and isinstance(call_n.args[1], ast.Constant) and isinstance(call_n.args[1].value, str) and call_n.args[1].value.isidentifier():
                        ref_names.add(call_n.args[1].value)
        for calls in repo.call_sites_by_path.values():
            for leaf, dotted, *_ in calls:
                if leaf: ref_names.add(leaf)
                if '.' in dotted:
                    ref_names.add(dotted.split('.', 1)[0]); ref_names.add(dotted.rsplit('.', 1)[-1])
        for refs in repo.references_by_path.values():
            for sf, *_ in refs:
                ref_fqns.add(sf); ref_names.add(sf.rsplit('.', 1)[-1])
        for accs in repo.field_accesses_by_path.values():
            for a in accs:
                if a[0]: ref_names.add(a[0])
    safe_decs = frozenset({'lru_cache', 'cache', 'overload', 'deprecated', 'override'})
    rows: list[_CollapseRow] = []
    cls_short_by_mod: dict[str, frozenset[str]] = {
        m.import_name: frozenset(c.local_qualname for c in m.classes if '.' not in c.local_qualname)
        for m in index.modules
    }
    for mod in index.modules:
        if mod.import_name in dead_module_names or entry_points.protects(mod.import_name): continue
        abs_path = str(mod.source_path)
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees): continue
        mod_cls_names = cls_short_by_mod[mod.import_name]
        has_unreferenced_top_fn = any(
            '.' not in sym.local_qualname
            and sym.local_qualname not in mod_cls_names
            and not (sym.local_qualname.startswith('__') and sym.local_qualname.endswith('__'))
            and sym.local_qualname not in _ENTRY_POINT_FUNC_NAMES
            and sym.local_qualname not in ref_names
            and f'{mod.import_name}.{sym.local_qualname}' not in ref_fqns
            and f'{abs_path}:{sym.local_qualname}' not in excluded_specs
            for sym in mod.symbols
        )
        if not has_unreferenced_top_fn: continue
        if (parsed := _parse_module_source_safe(abs_path)) is None: continue
        tree = parsed[1]
        exports = _module_all_exported_names(tree)
        # Collect all AST Load/Attribute references inside this module outside each function's own body
        mod_name_counts: Counter[str] = Counter()
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): mod_name_counts[n.id] += 1
            elif isinstance(n, ast.Attribute): mod_name_counts[n.attr] += 1
        for st in tree.body:
            if not isinstance(st, FunctionDefinitionNode): continue
            fname = st.name
            if fname.startswith('__') and fname.endswith('__'): continue
            if fname in _ENTRY_POINT_FUNC_NAMES or fname in exports or f'{abs_path}:{fname}' in excluded_specs: continue
            if any(_base_tail(ast.unparse(d.func if isinstance(d, ast.Call) else d)) not in safe_decs for d in st.decorator_list): continue
            fqn = f'{mod.import_name}.{fname}'
            if fqn in ref_fqns or fname in ref_names: continue
            if mod_name_counts[fname] > 0: continue
            floc = max((st.end_lineno or st.lineno) - st.lineno + 1, 1)
            rows.append(_CollapseRow(f'{rel}:{st.lineno}', -floc, 0, abs_path, f'nra codemod delete-unused-declaration --root {index.root} {rel} {fname}', ('delete-unused-declaration', abs_path, fname), fqn, fname, extra={'func_loc': floc}))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.location))
    return rows


def _find_dispatch_switches(index: RepositoryQueryIndex, subtrees: Sequence[str]) -> list[DispatchSwitchRow]:
    enum_names = frozenset(c.short_name for c in index.classes_by_fqn.values() if c.enum_member_values)
    root_str = str(index.root)
    def _lit_kind(node: ast.expr) -> str:
        return 'IMPL-1' if constant_str(node) is not None else 'IMPL-2' if isinstance(node, ast.Attribute) and (o := name_id(node.value)) and (o in enum_names or (o[:1].isupper() and node.attr.isupper())) else ''
    def _if_test(test: ast.expr) -> tuple[str, str] | None:
        if isinstance(test, ast.Call): return ('IMPL-3', ast.unparse(test.args[0])) if len(test.args) == 2 and not test.keywords and name_id(test.func) == 'isinstance' else None
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op, comp = test.ops[0], test.comparators[0]
            if isinstance(op, (ast.Eq, ast.Is)): return (k, ast.unparse(test.left)) if (k := _lit_kind(comp)) else None
            if isinstance(op, ast.In) and (elts := sequence_elts(comp)):
                kinds = {_lit_kind(e) for e in elts}
                return (next(iter(kinds)), ast.unparse(test.left)) if len(kinds) == 1 and '' not in kinds else None
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) and test.values and (first := _if_test(test.values[0])) is not None and all(_if_test(v) == first for v in test.values[1:]): return first
        return None
    def _match_pat(pat: ast.pattern) -> str:
        return 'IMPL-3' if isinstance(pat, ast.MatchClass) else _lit_kind(pat.value) if isinstance(pat, ast.MatchValue) else _match_pat(pat.pattern) if isinstance(pat, ast.MatchAs) and pat.pattern is not None else first if isinstance(pat, ast.MatchOr) and pat.patterns and (first := _match_pat(pat.patterns[0])) and all(_match_pat(p) == first for p in pat.patterns[1:]) else ''
    rows: list[DispatchSwitchRow] = []
    for mod in index.modules:
        rel = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel, subtrees) or (parsed := _parse_module_source_safe(mod.source_path)) is None: continue
        spans = tuple([*((s.start_line, s.stop_line, s.local_qualname) for s in mod.symbols), *((c.start_line, c.stop_line, c.local_qualname) for c in mod.classes)])
        consumed: set[int] = set()
        def _record(pid: str, sl: int, el: int, subj: str, arms: int) -> None:
            scope = min(((e - s, name) for s, e, name in spans if s <= sl <= e), default=(10**9, '<module>'))[1]
            cmd = f'nra codemod push-type-switch --root {root_str} {rel} {scope} {sl}' if pid == 'IMPL-3' and scope and scope != '<module>' and '<locals>' not in scope else f'nra query symbol {scope} --root {root_str} --source'
            rows.append(DispatchSwitchRow(pid, f'{rel}:{sl}', scope, subj, arms, max(el - sl + 1, 1), cmd))
        for node in ast.walk(parsed[1]):
            if isinstance(node, ast.If) and id(node) not in consumed:
                counts: dict[tuple[str, str], int] = {}
                cur: ast.If | None = node
                el = node.end_lineno or node.lineno
                while cur is not None:
                    el = max(el, cur.end_lineno or el)
                    if (cl := _if_test(cur.test)) is not None: counts[cl] = counts.get(cl, 0) + 1
                    nxt = cur.orelse[0] if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If) else None
                    if nxt is not None: consumed.add(id(nxt))
                    cur = nxt
                if counts and (best := max(counts.items(), key=lambda kv: kv[1]))[1] >= 3:
                    _record(best[0][0], node.lineno, el, best[0][1], best[1])
            elif isinstance(node, ast.Match):
                mcounts: dict[str, int] = {}
                for c in node.cases:
                    if (pid := _match_pat(c.pattern)): mcounts[pid] = mcounts.get(pid, 0) + 1
                if mcounts and (best_m := max(mcounts.items(), key=lambda kv: kv[1]))[1] >= 3:
                    _record(best_m[0], node.lineno, node.end_lineno or node.lineno, ast.unparse(node.subject), best_m[1])
    rows.sort(key=lambda r: (-r.arm_count, -r.span_lines, r.location))
    return rows


def _find_dead_private_methods(ctx: _LeverageContext, subtrees: Sequence[str], *, dead_module_names: frozenset[str], excluded_specs: frozenset[str]) -> list[_CollapseRow]:
    index = ctx.index
    ref_priv: set[str] = set()
    for repo in (index, *ctx.siblings):
        for mod in repo.modules:
            for ln, tfqn in mod.top_import_bindings:
                if ln.startswith('_'): ref_priv.add(ln)
                if (lf := tfqn.rsplit('.', 1)[-1]).startswith('_'): ref_priv.add(lf)
            ref_priv.update(lf for _, t in mod.symbol_local_imports if (lf := t.rsplit('.', 1)[-1]).startswith('_'))
        for accs in repo.field_accesses_by_path.values(): ref_priv.update(a[0] for a in accs if a[0] and a[0].startswith('_'))
        for calls in repo.call_sites_by_path.values():
            for lf, dot, *_ in calls:
                if lf and lf.startswith('_'): ref_priv.add(lf)
                if '.' in dot and (t := dot.rsplit('.', 1)[-1]).startswith('_'): ref_priv.add(t)
        for refs in repo.references_by_path.values(): ref_priv.update(lf for sf, *_ in refs if (lf := sf.rsplit('.', 1)[-1]).startswith('_'))
    _trivial_bases = frozenset({'object', 'ABC', 'Generic', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'NamedTuple', 'TypedDict', 'Exception', 'BaseException'})
    cands: list[tuple[QueryClassRecord, str, str, int]] = []
    for c in index.classes_by_fqn.values():
        if c.owner_module in dead_module_names: continue
        abs_path = str(index.module_source_path(c.owner_module))
        if f'{abs_path}:{c.local_qualname}' in excluded_specs: continue
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees) or any(_base_tail(rb) == 'Protocol' for rb in c.raw_bases): continue
        mro_ancs = index.c3_mro(c.fqn)[1:]
        if _class_has_opaque_external_base(index, c) or any(af not in index.classes_by_fqn and _base_tail(af) not in _trivial_bases for af in mro_ancs): continue
        anc_m = {m[0] for af in mro_ancs if (a := index.classes_by_fqn.get(af)) is not None for m in a.members}
        desc_m = {m[0] for s in index.all_subclasses(c.fqn) for m in s.members}
        cands.extend((c, rel, mn, ml) for mn, mk, ml, *_ in c.members if mk in _PRIVATE_METHOD_MEMBER_KINDS and mn.startswith('_') and not mn.startswith('__') and mn not in ref_priv and mn not in anc_m and mn not in desc_m)
    if not cands: return []
    cand_names = frozenset(item[2] for item in cands)
    str_refs: set[str] = set()
    for p in (*(str(m.source_path) for m in index.modules), *(str(m.source_path) for s in ctx.siblings for m in s.modules)):
        if (text := _read_module_text_safe(p)) is None or not any(n in text for n in cand_names) or (parsed := _parse_module_source_safe(p)) is None: continue
        for node in ast.walk(parsed[1]):
            if isinstance(node, ast.Name) and node.id in cand_names: str_refs.add(node.id)
            elif isinstance(node, ast.Attribute) and node.attr in cand_names: str_refs.add(node.attr)
            elif isinstance(node, ast.keyword) and node.arg in cand_names: str_refs.add(node.arg)
            elif (val := _string_constant(node)) in cand_names: str_refs.add(val)
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[_CollapseRow] = []
    for c, rel, mn, ml in cands:
        if mn in str_refs: continue
        abs_path = str(index.module_source_path(c.owner_module))
        if not (cls_node := _lookup_class_ast_node(abs_path, c, ast_cache)[1]): continue
        fn = next((f for f in ast_within(cls_node.body, FunctionDefinition) if f.name == mn), None)
        if fn is None or any(len((ns := tuple(ast_within((d,), ast.Name)))) != 1 or ns[0].id not in _METHOD_DECORATORS for d in fn.decorator_list): continue
        mloc = max((fn.end_lineno or fn.lineno) - fn.lineno + 1, 1)
        rows.append(_CollapseRow(f'{rel}:{ml}', -mloc, 0, abs_path, f'nra codemod delete-member --root {index.root} {rel} {c.local_qualname} {mn}', ('delete-member', abs_path, c.local_qualname, mn), c.fqn, c.local_qualname, extra={'member_name': mn, 'method_loc': mloc}))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.location))
    return rows


def _find_phantom_abc_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    entry_points = ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
    called_cls: set[str] = set()
    for calls in index.call_sites_by_path.values():
        for leaf, dot, *_ in calls:
            if leaf and leaf[0].isupper(): called_cls.add(leaf)
            if '.' in dot and (h := dot.split('.', 1)[0]) and h[0].isupper(): called_cls.add(h)
    imported_mod_counts: dict[tuple[str, str], int] = {}
    bound_names_by_mod: dict[str, set[str]] = {}
    aliased_fqns: set[str] = set()
    for mod in index.modules:
        b = bound_names_by_mod.setdefault(mod.import_name, set())
        b.update(s.local_qualname for s in mod.symbols if '.' not in s.local_qualname)
        for ln, tfqn in mod.top_import_bindings:
            b.add(ln)
            if ln != tfqn.rsplit('.', 1)[-1]: aliased_fqns.add(tfqn)
            if '.' in tfqn:
                k = (mod.import_name, tfqn.rsplit('.', 1)[0])
                imported_mod_counts[k] = imported_mod_counts.get(k, 0) + 1
    ref_kinds: dict[str, set[str]] = {}
    non_base_cnt: dict[str, int] = {}
    non_base_paths: dict[str, set[str]] = {}
    for rp, refs in index.references_by_path.items():
        rps = str(rp)
        for sf, _, _, k, _ in refs:
            ref_kinds.setdefault(sf, set()).add(k)
            if k != 'base':
                non_base_cnt[sf] = non_base_cnt.get(sf, 0) + 1
                non_base_paths.setdefault(sf, set()).add(rps)
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    contract_cache: dict[str, tuple[bool, bool, frozenset[str], frozenset[str]]] = {}
    def _inspect_contract(rec: QueryClassRecord) -> tuple[bool, bool, frozenset[str], frozenset[str]]:
        if (hit := contract_cache.get(rec.fqn)) is not None: return hit
        tails = tuple(_base_tail(rb) for rb in rec.raw_bases)
        is_proto = 'Protocol' in tails
        is_abc = not is_proto and ('ABC' in tails or 'ABCMeta' in tails or any(m[4] for m in rec.members))
        if not (is_proto or is_abc) or _class_has_non_collapsible_ancestor(index, rec, allow_protocol=True) or any(m[0] in ('__init_subclass__', '__registry__', '__subclasshook__') for m in rec.members) or any(t in MODULE_IDENTITY_BOUND_BASES for t in tails):
            res: tuple[bool, bool, frozenset[str], frozenset[str]] = (False, is_proto, frozenset(), frozenset())
        else:
            cn = _lookup_class_ast_node(str(index.module_source_path(rec.owner_module)), rec, ast_cache)[1]
            if not cn or _has_dataclass_decorator(cn): res = (False, is_proto, frozenset(), frozenset())
            else:
                insp = _ContractBodyInspector.inspect(cn)
                allow_empty = bool(index.all_subclasses(rec.fqn))
                res = (False, False, frozenset(), frozenset()) if not is_proto and (insp.has_concrete_method or insp.has_concrete_state or (not allow_empty and not (insp.required_methods or insp.required_attrs))) else (True, is_proto, frozenset(insp.required_methods), frozenset(insp.required_attrs))
        contract_cache[rec.fqn] = res
        return res
    mro_cache: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    def _mro_members(fqn: str) -> tuple[frozenset[str], frozenset[str]]:
        if (hit := mro_cache.get(fqn)) is not None: return hit
        all_m: set[str] = set()
        meths: set[str] = set()
        for af in index.c3_mro(fqn):
            if (a := index.classes_by_fqn.get(af)) is None: continue
            for mn, mk, *_ in a.members:
                all_m.add(mn)
                if mk in ('method', 'classmethod', 'staticmethod'): meths.add(mn)
            all_m.update(f[0] for f in a.dataclass_fields)
        res = mro_cache[fqn] = (frozenset(all_m), frozenset(meths))
        return res
    def _owner_blocked(cls_rec: QueryClassRecord, owner_rec: QueryClassRecord, *, is_proto: bool, force_contract_mod: bool) -> bool:
        if is_proto:
            wre = re.compile(rf'\b{re.escape(cls_rec.short_name)}\b')
            for af in index.c3_mro(owner_rec.fqn):
                if (a := index.classes_by_fqn.get(af)) is None: continue
                if any(te and wre.search(te) for _, te, _ in a.member_types) or any(ft and wre.search(ft) for _, ft, _ in a.dataclass_fields) or any(wre.search(s) for s in a.member_signatures('__init__')): return True
        om, cm = owner_rec.owner_module, cls_rec.owner_module
        drop_edge = (om, cm) if om != cm and imported_mod_counts.get((om, cm), 0) == 1 and om in ctx.importers_by_fqn.get(cls_rec.fqn, ()) else None
        imps = set(ctx.importers_by_fqn.get(cls_rec.fqn, ()))
        if force_contract_mod or non_base_cnt.get(cls_rec.fqn, 0) > 0: imps.add(cm)
        for im in imps:
            if im == om: continue
            if owner_rec.short_name in bound_names_by_mod.get(im, ()):
                if im not in ctx.importers_by_fqn.get(owner_rec.fqn, ()): return True
            elif _module_reaches(ctx.imports_by_module, om, im, blocked_edge=drop_edge): return True
        return False
    rows: list[_CollapseRow] = []
    for c in index.classes_by_fqn.values():
        if '.' in c.local_qualname: continue
        abs_path = str(index.module_source_path(c.owner_module))
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees) or entry_points.protects(c.owner_module) or c.fqn in ctx.sib_fqns or c.short_name in ctx.sib_names or c.fqn in ctx.constructed_fqns or c.short_name in called_cls or c.fqn in aliased_fqns: continue
        eligible, is_proto, req_m, req_a = _inspect_contract(c)
        if not eligible or 'call' in (rks := ref_kinds.get(c.fqn, set())) or any(c.short_name in _module_runtime_value_lines(str((index.root / rp).resolve()) if not Path(rp).is_absolute() else rp) for rp in non_base_paths.get(c.fqn, ())): continue
        cloc = max(c.stop_line - c.start_line + 1, 1)
        def _add(rkind: str, ofqn: str, same: bool) -> None:
            rows.append(_CollapseRow(f'{rel}:{c.start_line}', -cloc, -1, abs_path, f'nra codemod collapse-phantom-abc --root {index.root} {rel} {c.local_qualname}', ('collapse-phantom-abc', abs_path, c.local_qualname), c.fqn, c.local_qualname, extra={'resolution_kind': rkind, 'owner_fqn': ofqn, 'class_loc': cloc, 'same_file': same}))
        if (all_subs := index.all_subclasses(c.fqn)):
            sub_fqns = frozenset(s.fqn for s in all_subs)
            roots = [s for s in all_subs if not any(a in sub_fqns for a in index.c3_mro(s.fqn)[1:])]
            if len(roots) == 1 and not all(_inspect_contract(s)[0] for s in (roots[0], *index.all_subclasses(roots[0].fqn))) and not _owner_blocked(c, roots[0], is_proto=is_proto, force_contract_mod=False):
                _add('single_owner', roots[0].fqn, roots[0].owner_module == c.owner_module)
            continue
        if 'base' in rks: continue
        if non_base_cnt.get(c.fqn, 0) == 0 and not ctx.importers_by_fqn.get(c.fqn):
            _add('dead', '', True); continue
        req_all = req_m | req_a
        if (len(req_all) >= 1 and req_m) or len(req_a) >= 2:
            sat = [cand for cand in index.classes_by_fqn.values() if cand.fqn != c.fqn and not any(_base_tail(rb) == 'Protocol' for rb in cand.raw_bases) and (mm := _mro_members(cand.fqn)) and req_all.issubset(mm[0]) and req_m.issubset(mm[1])]
            sat_fqns = frozenset(r.fqn for r in sat)
            sroots = [r for r in sat if not any(a in sat_fqns for a in index.c3_mro(r.fqn)[1:])]
            if len(sroots) == 1 and not _owner_blocked(c, sroots[0], is_proto=is_proto, force_contract_mod=True):
                _add('single_owner', sroots[0].fqn, sroots[0].owner_module == c.owner_module)
    rows.sort(key=lambda r: (0 if r.extra['resolution_kind'] == 'dead' else 1, r.estimated_net_loc, r.cls_fqn))
    return rows


def _find_namespace_class_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    mod_by_name = {m.import_name: m for m in index.modules}
    importers_by_mod: dict[str, set[str]] = {}
    for m in index.modules:
        for im in m.all_internal_imports: importers_by_mod.setdefault(im, set()).add(m.import_name)
    top_cache: dict[str, tuple[str, ast.Module, dict[int, ast.ClassDef]] | None] = {}
    def _load_top(p: str) -> tuple[str, ast.Module, dict[int, ast.ClassDef]] | None:
        if p in top_cache: return top_cache[p]
        parsed = _parse_module_source_safe(p)
        res = top_cache[p] = None if parsed is None else (parsed[0], parsed[1], top_level_class_defs_by_line(parsed[1]))
        return res
    rows: list[_CollapseRow] = []
    for c in index.classes_by_fqn.values():
        if '.' in c.local_qualname or c.resolved_bases or any(b != 'object' for b in c.raw_bases) or index.all_subclasses(c.fqn) or c.fqn in ctx.sib_fqns or c.short_name in ctx.sib_names or _class_has_non_collapsible_ancestor(index, c) or (c.is_dataclass_class and c.dataclass_fields) or any(d.rsplit('.', 1)[-1] != 'dataclass' for d in c.decorator_names) or not any(m[5] for m in c.members) or any(m[0].startswith('__') and m[0].endswith('__') and m[5] for m in c.members): continue
        abs_path = str(index.module_source_path(c.owner_module))
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees) or (loaded := _load_top(abs_path)) is None: continue
        src, tree, by_line = loaded
        cn = by_line.get(c.start_line) or _lookup_class_ast_node(abs_path, c)[1]
        if not cn or not (insp := inspect_namespace_class_node(cn)).ok: continue
        own = frozenset(m.name for m in insp.members)
        if not namespace_class_refs_are_safe(tree, src, class_name=c.short_name, local_names=frozenset({c.short_name}), module_aliases=frozenset(), own_member_names=own, excluded_node_ids=frozenset({id(cn)})): continue
        cand_imps = (set(ctx.importers_by_fqn.get(c.fqn, ())) | set(importers_by_mod.get(c.owner_module, ()))) - {c.owner_module}
        safe, reexp = True, set()
        for im_name in cand_imps:
            if (im_mod := mod_by_name.get(im_name)) is None: continue
            if (imp_l := _load_top(im_mod.source_path)) is None: safe = False; break
            if c.short_name not in imp_l[0]: continue
            mb = collect_module_namespace_class_bindings(imp_l[1], module_name=im_mod.import_name, file_path=im_mod.source_path, source_module=c.owner_module, class_name=c.short_name)
            if mb.refusal or ((mb.local_names or mb.module_aliases) and not namespace_class_refs_are_safe(imp_l[1], imp_l[0], class_name=c.short_name, local_names=mb.local_names, module_aliases=mb.module_aliases, own_member_names=own)): safe = False; break
            if mb.local_names: reexp.add(im_mod.import_name)
        if not safe or any(ctx.importers_by_fqn.get(f'{rm}.{c.short_name}') for rm in reexp): continue
        est = max(2 + sum(len(m.strip_decorator_lines) for m in insp.members) + (1 if insp.is_dataclass else 0), 3)
        rows.append(_CollapseRow(f'{rel}:{c.start_line}', -est, -1, abs_path, f'nra codemod collapse-namespace-class --root {index.root} {rel} {c.local_qualname}', ('collapse-namespace-class', abs_path, c.local_qualname), c.fqn, c.local_qualname, extra={'method_count': insp.method_count, 'constant_count': insp.constant_count}))
    rows.sort(key=lambda r: (r.estimated_net_loc, -int(r.extra['method_count']), r.cls_fqn))  # type: ignore[arg-type]
    return rows


def _inspect_enum_collapse_base_mro(ctx: _LeverageContext, base_mro: Sequence[str], *, check_anc_subclasses: bool) -> tuple[bool, bool]:
    df_names = frozenset({DeclaredFamily.__name__, FamilyMember.__name__})
    uses_df = any(
        af.rsplit('.', 1)[-1] in df_names
        or (
            (anc_df := ctx.index.classes_by_fqn.get(af)) is not None
            and (anc_df.short_name in df_names or any(rb.rsplit('.', 1)[-1] in df_names for rb in anc_df.raw_bases))
        )
        for af in base_mro
    )
    for af in base_mro:
        if (leaf := af.rsplit('.', 1)[-1]) in df_names: continue
        if leaf in _HOLLOW_ENUM_EXCLUDED_BASES: return (uses_df, True)
        if (anc := ctx.index.classes_by_fqn.get(af)) is not None:
            if anc.short_name in df_names or any(rb.rsplit('.', 1)[-1] in df_names for rb in anc.raw_bases): continue
            if any(m[0] in ('__init_subclass__', *_REGISTRATION_AUTHORITY_MEMBERS) and m[5] for m in anc.members) and not _is_non_enumerating_init_subclass_rec(ctx.index, anc): return (uses_df, True)
            if check_anc_subclasses and (anc.short_name in ctx.subclasses_dunder_receivers or anc.fqn in ctx.subclasses_dunder_receivers): return (uses_df, True)
            for rb in anc.raw_bases:
                if (rl := rb.rsplit('.', 1)[-1]) not in df_names and rl in _HOLLOW_ENUM_EXCLUDED_BASES: return (uses_df, True)
    return (uses_df, False)


def _find_hollow_subclass_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    non_call_refs = {sf for refs in index.references_by_path.values() for sf, _, _, k, _ in refs if k not in ('call', 'annotation', 'import')}
    direct_ctors = {r[0] for m in index.modules for r in m.constructions}
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[_CollapseRow] = []
    for base in index.classes_by_fqn.values():
        bmro = index.c3_mro(base.fqn)
        uses_df, blocked = _inspect_enum_collapse_base_mro(ctx, bmro, check_anc_subclasses=True)
        if blocked or (not uses_df and _class_has_non_collapsible_ancestor(index, base)) or (not base.is_dataclass_class and any(m[0] == '__init__' and m[5] for m in base.members)) or any(m[0] == '__init_subclass__' and m[5] for m in base.members) or (not uses_df and not base.is_dataclass_class and (bc := [m for m in base.members if m[5]]) and all(m[1] in ('classmethod', 'staticmethod') for m in bc)): continue
        if uses_df and (base.short_name in ctx.df_api_receivers or base.fqn in ctx.df_api_receivers): continue
        if any((a := index.classes_by_fqn.get(af)) is not None and ((not uses_df and any(m[0] == '__init_subclass__' and m[5] for m in a.members) and not _is_non_enumerating_init_subclass_rec(index, a)) or a.short_name in ctx.subclasses_dunder_receivers or a.fqn in ctx.subclasses_dunder_receivers) for af in bmro): continue
        base_abs = str(index.module_source_path(base.owner_module))
        base_rel = index.relpath(base_abs)
        if subtrees and not matches_subtrees(base_rel, subtrees): continue
        by_sig: dict[tuple[str, ...], list[QueryClassRecord]] = {}
        for sub in index.all_subclasses(base.fqn):
            if len(sub.raw_bases) != 1 or len(sub.resolved_bases) != 1 or sub.resolved_bases[0] != base.fqn or index.all_subclasses(sub.fqn) or sub.fqn in ctx.sib_fqns or sub.short_name in ctx.sib_names or _class_has_non_collapsible_ancestor(index, sub, allow_unreg_df=uses_df) or sub.fqn in non_call_refs or (sub.fqn not in direct_ctors and sub.short_name not in ctx.direct_called_names): continue
            if sub.is_abstract or (sub.decorator_names and not all(d.rsplit('.', 1)[-1] == 'dataclass' for d in sub.decorator_names)): continue
            if not sub.members and not sub.dataclass_fields: continue
            keys: list[str] = []
            mcnt, ok = 0, True
            for fn, _, dt in sub.dataclass_fields:
                if not dt: ok = False; break
                keys.append(fn)
            if not ok: continue
            dc_fnames = {fn for fn, _, _ in sub.dataclass_fields}
            for mn, mk, _, dtext, is_abs, is_call in sub.members:
                if mn in dc_fnames or mn in _DATACLASS_GENERATED_DUNDERS: continue
                if is_abs: ok = False; break
                if is_call:
                    if mk not in ('property', 'method') or mn.startswith('__') or (mcnt := mcnt + 1) > 1: ok = False; break
                    keys.append(mn)
                elif mk not in ('attr', 'classvar', 'field') or '=' not in dtext: ok = False; break
                else: keys.append(mn)
            if not ok or not keys: continue
            src, cn = _lookup_class_ast_node(index.module_source_path(sub.owner_module), sub, ast_cache)
            if not cn or not is_hollow_subclass_ast_compatible(cn, src, allow_declared_name_kw=uses_df, allow_dataclass=True): continue
            by_sig.setdefault(tuple(sorted(keys)), []).append(sub)
        if not any(len(s) >= 2 for s in by_sig.values()): continue
        if any((a := index.classes_by_fqn.get(af)) is not None and (acn := _lookup_class_ast_node(index.module_source_path(a.owner_module), a, ast_cache)[1]) is not None and _node_accesses_subclasses_dunder(acn) for af in bmro): continue
        for hsubs in by_sig.values():
            if len(hsubs) < 2: continue
            hsubs.sort(key=lambda r: r.fqn)
            tspecs = tuple(f'{index.module_source_path(s.owner_module)}:{s.local_qualname}' for s in hsubs)
            est = _estimate_deleted_classes_loc(hsubs)
            rel_t = ' '.join(f'{index.relpath(index.module_source_path(s.owner_module))}:{s.local_qualname}' for s in hsubs[:4])
            rows.append(_CollapseRow(f'{base_rel}:{base.start_line}', -max(est - 3, 2), -len(hsubs), base_abs, f'nra codemod collapse-hollow-subclasses --root {index.root} {base_rel} {base.local_qualname} --targets {rel_t}', ('collapse-hollow-subclasses', base_abs, base.local_qualname, '--targets', *tspecs), base.fqn, base.local_qualname, extra={'target_specs': tspecs, 'subclass_count': len(hsubs)}))
    rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    return rows


def _find_enum_leaf_collapses(ctx: _LeverageContext, subtrees: Sequence[str], *, want_hollow: bool, want_stateful: bool) -> tuple[list[_CollapseRow], list[_CollapseRow]]:
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    hollow_rows: list[_CollapseRow] = []
    hollow_fqns: set[str] = set()
    if want_hollow:
        for base in index.classes_by_fqn.values():
            if base.is_dataclass_class: continue
            if len((dsubs := sorted(index.direct_subclasses.get(base.fqn, ()), key=lambda r: r.fqn))) < 2: continue
            base_abs = str(index.module_source_path(base.owner_module))
            base_rel = index.relpath(base_abs)
            if subtrees and not matches_subtrees(base_rel, subtrees): continue
            uses_df, blocked = _inspect_enum_collapse_base_mro(ctx, index.c3_mro(base.fqn), check_anc_subclasses=True)
            if blocked or (base.is_nominal_family and not uses_df) or base.short_name in ctx.subclasses_dunder_receivers or base.fqn in ctx.subclasses_dunder_receivers: continue
            if any((s.is_dataclass_class and bool(s.dataclass_fields)) or index.direct_subclasses.get(s.fqn) or s.fqn in ctx.sib_fqns or s.short_name in ctx.sib_names for s in dsubs): continue
            bsrc, bnode = _lookup_class_ast_node(base_abs, base, ast_cache)
            if not bnode: continue
            lpairs = [(sn, ssrc) for s in dsubs for ssrc, sn in (_lookup_class_ast_node(str(index.module_source_path(s.owner_module)), s, ast_cache),) if sn]
            if len(lpairs) != len(dsubs) or not is_stateless_hollow_enum_candidate_ast(bnode, bsrc, lpairs): continue
            tspecs = tuple(f'{index.module_source_path(s.owner_module)}:{s.local_qualname}' for s in dsubs)
            del_lines = _estimate_deleted_classes_loc(dsubs)
            leaf_attrs = {m[0] for s in dsubs for m in s.members if not m[5] and m[0] != '__slots__'}
            leaf_meths = {m[0] for s in dsubs for m in s.members if m[5]}
            added_est = len(dsubs) + (2 if leaf_attrs else 0) + len(leaf_attrs) + len(leaf_meths) + (6 if uses_df else 1)
            if added_est - del_lines > 0: continue
            hollow_fqns.add(base.fqn)
            hollow_rows.append(_CollapseRow(f'{base_rel}:{base.start_line}', -(del_lines - added_est) if del_lines > added_est else -1, -len(dsubs), base_abs, f'nra codemod collapse-hollow-to-enum --root {index.root} {base_rel} {base.local_qualname}', ('collapse-hollow-to-enum', base_abs, base.local_qualname), base.fqn, base.local_qualname, extra={'target_specs': tspecs, 'subclass_count': len(dsubs)}))
        hollow_rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    stateful_rows: list[_CollapseRow] = []
    if want_stateful:
        for base in index.classes_by_fqn.values():
            if base.fqn in hollow_fqns: continue
            if len((dsubs := sorted(index.direct_subclasses.get(base.fqn, ()), key=lambda r: r.fqn))) < 2: continue
            base_abs = str(index.module_source_path(base.owner_module))
            base_rel = index.relpath(base_abs)
            if subtrees and not matches_subtrees(base_rel, subtrees): continue
            uses_df, blocked = _inspect_enum_collapse_base_mro(ctx, index.c3_mro(base.fqn), check_anc_subclasses=False)
            if blocked or uses_df or base.fqn in ctx.subclasses_dunder_receivers or base.short_name in ctx.subclasses_dunder_receivers: continue
            cands = [s for s in dsubs if not index.direct_subclasses.get(s.fqn) and s.fqn not in ctx.sib_fqns]
            if len(cands) < 2: continue
            bsrc, bnode = _lookup_class_ast_node(base_abs, base, ast_cache)
            if not bnode: continue
            anc_def_attrs: set[str] = set()
            for af in index.c3_mro(base.fqn)[1:]:
                if (ar := index.classes_by_fqn.get(af)) is not None:
                    anc_def_attrs.update(m[0] for m in ar.members if m[1] in ('attr', 'classvar') and '=' in m[3])
            loaded = [(s, sn, ssrc) for s in cands for ssrc, sn in (_lookup_class_ast_node(str(index.module_source_path(s.owner_module)), s, ast_cache),) if sn]
            groups = partition_all_stateful_thin_leaf_groups_ast(bnode, bsrc, [(sn, ssrc) for _, sn, ssrc in loaded], ancestor_default_attrs=frozenset(anc_def_attrs), uses_df=uses_df)
            if not groups: continue
            exec_ok = True
            for q_idx, _ in groups:
                lrecs = [loaded[i][0] for i in q_idx]
                full = len(lrecs) == len(dsubs) and all(len(loaded[i][1].bases) == 1 for i in q_idx)
                if not full and len(lrecs) < 3: continue
                net_cls = -(len(lrecs) - (1 if full else 2))
                del_lines = _estimate_deleted_classes_loc(lrecs)
                l_attrs = {m[0] for s in lrecs for m in s.members if not m[5] and m[0] not in ('__slots__', 'declared_name')}
                l_meths = {m[0] for s in lrecs for m in s.members if m[5] and m[0] not in _DATACLASS_GENERATED_DUNDERS}
                overhead = (len(lrecs) + 4 + 2 * len(l_attrs) + 2 * len(l_meths)) + (0 if full else 4)
                est_net_loc = overhead - del_lines
                if net_cls >= 0 or est_net_loc > 0: continue
                if est_net_loc >= 0: est_net_loc = -1
                tspecs = tuple(f'{index.module_source_path(s.owner_module)}:{s.local_qualname}' for s in lrecs)
                rel_t = tuple(f'{index.relpath(index.module_source_path(s.owner_module))}:{s.local_qualname}' for s in lrecs)
                cmd = (f'nra codemod collapse-stateful-leaves-to-enum --root {index.root} {base_rel} {base.local_qualname}' if full else f"nra codemod collapse-stateful-leaves-to-enum --root {index.root} {base_rel} {base.local_qualname} --targets {' '.join(rel_t)}") if exec_ok else f"# [needs design] collapse {len(lrecs)}/{len(dsubs)} thin leaves under {base.local_qualname} into Enum-tagged owner{(f' (retaining {len(dsubs) - len(lrecs)} rich/external subclass(es))' if not full else '')}"
                step = () if not exec_ok else ('collapse-stateful-leaves-to-enum', base_abs, base.local_qualname, '--targets', *tspecs) if not full and tspecs else ('collapse-stateful-leaves-to-enum', base_abs, base.local_qualname)
                stateful_rows.append(_CollapseRow(f'{base_rel}:{base.start_line}', est_net_loc, net_cls, base_abs, cmd, step, base.fqn, base.local_qualname, extra={'target_specs': tspecs, 'subclass_count': len(lrecs), 'total_subclass_count': len(dsubs), 'executable': exec_ok, 'is_full': full}))
        stateful_rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    return (hollow_rows, stateful_rows)


def _find_visitor_to_match_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[VisitorToMatchCandidate]:
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[VisitorToMatchCandidate] = []
    for fqn, cls_rec in sorted(index.classes_by_fqn.items()):
        if '.' in cls_rec.local_qualname:
            continue
        if not any(b.rsplit('.', 1)[-1] in ('NodeVisitor', 'AstNodeVisitor') for b in cls_rec.raw_bases):
            continue
        if index.direct_subclasses.get(fqn):
            continue
        sp_abs = str(index.module_source_path(cls_rec.owner_module))
        rel = index.relpath(sp_abs)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        src, cnode = _lookup_class_ast_node(sp_abs, cls_rec, ast_cache)
        if not cnode or not is_visitor_to_match_compatible(cnode, src):
            continue
        vcount = sum(1 for st in cnode.body if isinstance(st, ast.FunctionDef) and st.name.startswith('visit_'))
        cls_loc = max(1, (cnode.end_lineno or cnode.lineno) - cnode.lineno + 1)
        est_net = -max(3, cls_loc // 3)
        step = ('collapse-visitor-to-match', sp_abs, cls_rec.local_qualname)
        rows.append(VisitorToMatchCandidate(
            location=f'{rel}:{cls_rec.start_line}',
            estimated_net_loc=est_net,
            net_classes=-1,
            file_path=sp_abs,
            class_qualname=cls_rec.local_qualname,
            visit_method_count=vcount,
            command=f'nra codemod collapse-visitor-to-match {rel} {cls_rec.local_qualname}',
            step=step,
        ))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.location))
    return rows


def _find_singledispatch_to_match_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[SingleDispatchToMatchCandidate]:
    index = ctx.index
    rows: list[SingleDispatchToMatchCandidate] = []
    for mod in index.modules:
        rel = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        try:
            raw_src = Path(mod.source_path).read_text(encoding='utf-8')
        except OSError:
            continue
        if 'singledispatch' not in raw_src:
            continue
        parsed_pair = _parse_module_source_safe(str(mod.source_path))
        if parsed_pair is None:
            continue
        _src, tree = parsed_pair
        for st in tree.body:
            if not isinstance(st, ast.FunctionDef) or not st.decorator_list:
                continue
            if not any(
                (isinstance(d, ast.Name) and d.id == 'singledispatch')
                or (isinstance(d, ast.Attribute) and d.attr == 'singledispatch')
                for d in st.decorator_list
            ):
                continue
            compat = is_singledispatch_to_match_compatible(tree, st.name)
            if compat is None:
                continue
            arm_count, est_saved = compat
            step = ('collapse-singledispatch-to-match', str(mod.source_path), st.name)
            rows.append(SingleDispatchToMatchCandidate(
                location=f'{rel}:{st.lineno}',
                estimated_net_loc=-est_saved,
                net_classes=0,
                file_path=str(mod.source_path),
                dispatcher_name=st.name,
                arm_count=arm_count,
                command=f'nra codemod collapse-singledispatch-to-match {rel} {st.name}',
                step=step,
            ))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.location))
    return rows


def _find_cartesian_family_factors(ctx: _LeverageContext, subtrees: Sequence[str], *, excluded_base_fqns: frozenset[str] = frozenset(), min_leaves: int = 3) -> list[CartesianFactorCandidate]:
    """Discover Cartesian M x N families (Mode 1 orthogonal MI axes, Mode 2 2D data-axis products) ahead of flat spec-table collapse."""
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    mixin_safe_cache: dict[str, tuple[bool, bool]] = {}
    leaf_parts_cache: dict[tuple[str, str, str, bool, frozenset[str]], tuple[dict[str, str], dict[str, str], dict[str, ast.expr], dict[str, _ConstantMethodDecl], dict[str, str], dict[str, ast.FunctionDef], tuple[str, ...], object] | None] = {}
    type_tested_fqns = frozenset(sf for refs in index.references_by_path.values() for sf, _, _, role, _ in refs if role == 'type_test')
    if _ACTIVE_LEVERAGE_AST_SESSION.get():
        return _find_cartesian_family_factors_impl(ctx, subtrees, excluded_base_fqns=excluded_base_fqns, min_leaves=min_leaves, ast_cache=ast_cache, mixin_safe_cache=mixin_safe_cache, leaf_parts_cache=leaf_parts_cache, type_tested_fqns=type_tested_fqns)
    with _leverage_ast_session():
        return _find_cartesian_family_factors_impl(ctx, subtrees, excluded_base_fqns=excluded_base_fqns, min_leaves=min_leaves, ast_cache=ast_cache, mixin_safe_cache=mixin_safe_cache, leaf_parts_cache=leaf_parts_cache, type_tested_fqns=type_tested_fqns)


def _find_cartesian_family_factors_impl(
    ctx: _LeverageContext,
    subtrees: Sequence[str],
    *,
    excluded_base_fqns: frozenset[str],
    min_leaves: int,
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]],
    mixin_safe_cache: dict[str, tuple[bool, bool]],
    leaf_parts_cache: dict[tuple[str, str, str, bool, frozenset[str]], tuple[dict[str, str], dict[str, str], dict[str, ast.expr], dict[str, _ConstantMethodDecl], dict[str, str], dict[str, ast.FunctionDef], tuple[str, ...], object] | None],
    type_tested_fqns: frozenset[str],
) -> list[CartesianFactorCandidate]:
    index = ctx.index

    df_skip_tails = frozenset({DeclaredFamily.__name__, FamilyMember.__name__, 'ABC', 'object'})

    def _iter_public_body_assigns(cnode: ast.ClassDef) -> Iterator[tuple[str, ast.expr]]:
        for stmt in cnode.body:
            if (asgn := as_ast(stmt, ast.Assign)) and len(asgn.targets) == 1:
                if (tname := name_id(asgn.targets[0])) and not tname.startswith('__'):
                    yield (tname, asgn.value)
            elif (annasgn := as_ast(stmt, ast.AnnAssign)) and annasgn.value:
                if (tname := name_id(annasgn.target)) and not tname.startswith('__'):
                    yield (tname, annasgn.value)

    def _screen_axis_mixin_fqn(mfqn: str, base_mro_set: frozenset[str]) -> tuple[bool, bool]:
        if mfqn in mixin_safe_cache:
            return mixin_safe_cache[mfqn]
        any_members = False
        for anc_fqn in index.c3_mro(mfqn):
            if anc_fqn in base_mro_set or _base_tail(anc_fqn) in df_skip_tails:
                continue
            if anc_fqn not in index.classes_by_fqn:
                mixin_safe_cache[mfqn] = (False, False)
                return (False, False)
            anc_rec = index.classes_by_fqn[anc_fqn]
            if anc_rec.is_dataclass_class:
                mixin_safe_cache[mfqn] = (False, False)
                return (False, False)
            ap = str(index.module_source_path(anc_rec.owner_module))
            _, anode_opt = _lookup_class_ast_node(ap, anc_rec, ast_cache)
            if not anode_opt:
                mixin_safe_cache[mfqn] = (False, False)
                return (False, False)
            anode = anode_opt
            ok, has_m = is_cartesian_axis_mixin_ast(anode)
            if not ok:
                mixin_safe_cache[mfqn] = (False, False)
                return (False, False)
            if has_m:
                any_members = True
        mixin_safe_cache[mfqn] = (True, any_members)
        return (True, any_members)

    candidates: list[CartesianFactorCandidate] = []
    # Fast prefilter via direct_subclasses & descendant count BEFORE MRO/AST work (cuts 24s -> <1.5s!)
    for base in index.classes_by_fqn.values():
        if '.' in base.local_qualname or base.short_name in _FACTORY_DIRECT_ONLY_EXCLUDED:
            continue
        if base.fqn in excluded_base_fqns:
            continue
        dsubs = sorted(index.direct_subclasses.get(base.fqn, ()), key=lambda r: (r.owner_module, r.start_line))
        if not dsubs:
            continue
        base_abs = str(index.module_source_path(base.owner_module))
        base_rel = index.relpath(base_abs)
        if subtrees and not matches_subtrees(base_rel, subtrees):
            continue
        # Fast O(subtree) leaf-count screen before touching MRO or ASTs
        if len(dsubs) < min_leaves:
            leaf_est = 0
            q_cnt = list(dsubs)
            seen_cnt = {base.fqn}
            while q_cnt and leaf_est < min_leaves:
                cur_c = q_cnt.pop()
                if cur_c.fqn in seen_cnt:
                    continue
                seen_cnt.add(cur_c.fqn)
                kids_c = index.direct_subclasses.get(cur_c.fqn, ())
                if not kids_c:
                    leaf_est += 1
                else:
                    q_cnt.extend(kids_c)
            if leaf_est < min_leaves:
                continue
        bmro = index.c3_mro(base.fqn)
        bmro_set = frozenset(bmro)
        has_vf = any(_base_tail(af) in _VALUE_FAMILY_TAILS for af in (*bmro, *base.raw_bases))
        has_ar = any(
            af in index.classes_by_fqn and any(m[0] == '__registry_key__' for m in index.classes_by_fqn[af].members)
            for af in bmro
        )
        uses_df, blocked = _inspect_enum_collapse_base_mro(ctx, bmro, check_anc_subclasses=False)
        is_explicit_reg = has_vf or has_ar
        if blocked and (is_explicit_reg or uses_df):
            excl = _HOLLOW_ENUM_EXCLUDED_BASES - ({'ValueFamily', 'WireValue'} if (has_vf or uses_df) else set()) - ({'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry'} if has_ar else set())
            blocked = any(_base_tail(af) in excl for af in bmro)
        if blocked or base.short_name in ('WireRecord', 'CoercedWireRecord', 'NullDefaultingWireRecord'):
            continue
        if not is_explicit_reg and (base.fqn in ctx.subclasses_dunder_receivers or base.short_name in ctx.subclasses_dunder_receivers):
            continue
        has_blocking_init = False
        for af in bmro:
            if (a := index.classes_by_fqn.get(af)) is None or a.is_dataclass_class:
                continue
            if any(m[0] == '__new__' and m[5] for m in a.members):
                has_blocking_init = True
                break
            if any(m[0] == '__init__' and m[5] for m in a.members):
                ap_i = str(index.module_source_path(a.owner_module))
                _, anode_i = _lookup_class_ast_node(ap_i, a, ast_cache)
                init_fn = next((st for st in anode_i.body if isinstance(st, ast.FunctionDef) and st.name == '__init__'), None) if anode_i is not None else None
                if init_fn is None or not _is_cooperative_noop_init(init_fn):
                    has_blocking_init = True
                    break
        if has_blocking_init:
            continue
        is_registering_family = uses_df or is_explicit_reg
        if not is_registering_family:
            if any(
                rb != base.fqn and any(_base_tail(af) in _CARTESIAN_REG_TAILS for af in index.c3_mro(rb))
                for s in dsubs
                for rb in s.resolved_bases
                if rb in index.classes_by_fqn
            ):
                continue
        has_unsafe_anc = False
        for af in (base.fqn, *bmro):
            if _base_tail(af) in _CARTESIAN_PASSTHROUGH_TAILS or af not in index.classes_by_fqn:
                continue
            arec = index.classes_by_fqn[af]
            if not any(m[0] == '__init_subclass__' and m[5] for m in arec.members):
                continue
            ap = str(index.module_source_path(arec.owner_module))
            _, anodes = _load_class_nodes_by_line(ap, ast_cache)
            if arec.start_line not in anodes:
                continue
            for st in anodes[arec.start_line].body:
                if (init_sub_fn := as_ast(st, ast.FunctionDef)) and init_sub_fn.name == '__init_subclass__':
                    safe_non_enum = init_subclass_is_non_enumerating(init_sub_fn, allow_cls_key_table=True) or is_replayable_init_subclass_ast(init_sub_fn)
                    if not (safe_non_enum or is_default_falsy_kwarg_noop_init_subclass(init_sub_fn, ())):
                        has_unsafe_anc = True
                    break
            if has_unsafe_anc:
                break
        if has_unsafe_anc:
            continue

        # Walk direct subclasses + foldable hollow intermediates + kept behavioral subtype intermediates
        walk_leaves: list[tuple[QueryClassRecord, tuple[QueryClassRecord, ...], tuple[str, ...], str]] = []
        foldable_interm_fqns: set[str] = set()
        kept_interm_fqns: set[str] = set()
        walk_q: list[tuple[QueryClassRecord, tuple[QueryClassRecord, ...], tuple[str, ...], str]] = [(base, (), (), '')]
        seen_walk_fqns: set[str] = {base.fqn}
        while walk_q:
            cur_rec, ichain, acc_extra_fqns, owner_fqn = walk_q.pop(0)
            for s in sorted(index.direct_subclasses.get(cur_rec.fqn, ()), key=lambda r: (r.owner_module, r.start_line)):
                if s.fqn in seen_walk_fqns:
                    continue
                if s.fqn in ctx.sib_fqns or s.short_name in ctx.sib_names:
                    continue
                s_kids = index.direct_subclasses.get(s.fqn, ())
                if not s_kids:
                    if s.is_abstract or s.fqn in type_tested_fqns:
                        continue
                    seen_walk_fqns.add(s.fqn)
                    walk_leaves.append((s, ichain, acc_extra_fqns, owner_fqn))
                    continue
                sp_i = str(index.module_source_path(s.owner_module))
                ssrc_i, sn_i = _lookup_class_ast_node(sp_i, s, ast_cache)
                if sn_i is None or s.is_dataclass_class:
                    continue
                if _is_foldable_hollow_intermediate_ast(sn_i, ssrc_i, require_declared_name_none=uses_df or has_vf) is not None:
                    chain_fqn_set = {base.fqn, *(ic.fqn for ic in ichain), *kept_interm_fqns}
                    i_extras = tuple(rb for rb in s.resolved_bases if rb not in chain_fqn_set and rb.rsplit('.', 1)[-1] not in ('ABC', 'object'))
                    if not any(rb not in index.classes_by_fqn or rb in type_tested_fqns for rb in i_extras) and not any(not _screen_axis_mixin_fqn(rb, bmro_set)[0] for rb in i_extras):
                        seen_walk_fqns.add(s.fqn)
                        foldable_interm_fqns.add(s.fqn)
                        walk_q.append((s, (*ichain, s), (*acc_extra_fqns, *i_extras), owner_fqn))
                        continue
                # Kept behavioral intermediate (for registering families: declared_name=None, non-dataclass)
                if is_registering_family and not sn_i.decorator_list:
                    has_dn_none = any(
                        kw.arg == 'declared_name' and ast.unparse(kw.value) == 'None'
                        for kw in sn_i.keywords
                    )
                    if (not (uses_df or has_vf) or has_dn_none) and all(kw.arg == 'declared_name' for kw in sn_i.keywords):
                        seen_walk_fqns.add(s.fqn)
                        kept_interm_fqns.add(s.fqn)
                        walk_q.append((s, ichain, acc_extra_fqns, s.fqn))

        if len(walk_leaves) < min_leaves:
            continue

        base_dc_fields = frozenset(fn for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for fn, _, _ in a.dataclass_fields)
        mi_leaves: list[tuple[str, QueryClassRecord, tuple[str, ...]]] = []
        data_leaves: list[tuple[str, QueryClassRecord, dict[str, str]]] = []
        lattice_leaves: list[tuple[str, QueryClassRecord, tuple[str, ...], tuple[str, ...], dict[str, str]]] = []
        all_axis_fqns: set[str] = set()
        all_lattice_cap_fqns: set[str] = set()
        lattice_attr_cols: set[str] = set()
        all_dc_lattice = True
        for s, ichain, acc_extra_fqns, owner_fqn in walk_leaves:
            sp_abs = str(index.module_source_path(s.owner_module))
            ssrc, sn_opt = _lookup_class_ast_node(sp_abs, s, ast_cache)
            if not sn_opt:
                continue
            sn = sn_opt
            owner_short = index.classes_by_fqn[owner_fqn].short_name if owner_fqn and owner_fqn in index.classes_by_fqn else ''
            parent_short = ichain[-1].short_name if ichain else (owner_short or base.short_name)
            lp_key = (sp_abs, s.local_qualname, parent_short, uses_df or has_vf, base_dc_fields)
            if lp_key in leaf_parts_cache:
                parts = leaf_parts_cache[lp_key]
            else:
                parts = _extract_cartesian_leaf_parts(
                    sn, ssrc, parent_short,
                    allow_declared_name=uses_df or has_vf,
                    base_dc_field_names=base_dc_fields,
                )
                leaf_parts_cache[lp_key] = parts
            if parts is None:
                continue
            attrs, _atypes, _anodes, cmeths, _dcov, raw_meths, extra_bases, _body = parts
            if raw_meths:
                continue
            owner_mro_fqns = set(index.c3_mro(owner_fqn)) if owner_fqn else set()
            owner_mro_shorts = {fq.rsplit('.', 1)[-1] for fq in owner_mro_fqns}
            chain_fqn_set = {base.fqn, *(ic.fqn for ic in ichain), *owner_mro_fqns}
            chain_short_set = {base.short_name, *(ic.short_name for ic in ichain), *owner_mro_shorts}
            extra_bases = tuple(eb for eb in extra_bases if eb not in chain_short_set)
            extra_rb = tuple(rb for rb in s.resolved_bases if rb not in chain_fqn_set and rb.rsplit('.', 1)[-1] not in ('ABC', 'object'))
            if extra_bases and len(extra_rb) != len(extra_bases):
                continue
            all_extra_rb = tuple(dict.fromkeys((*acc_extra_fqns, *extra_rb)))
            ok_all = True
            all_pure_data_extra = True
            member_mixins: list[str] = []
            folded_extra_attrs: dict[str, str] = {}
            for rb in all_extra_rb:
                if rb not in index.classes_by_fqn or rb in type_tested_fqns:
                    ok_all = False
                    break
                ok_m, has_m = _screen_axis_mixin_fqn(rb, bmro_set)
                if not ok_m:
                    ok_all = False
                    break
                if has_m:
                    member_mixins.append(rb)
                    rb_rec = index.classes_by_fqn[rb]
                    rb_abs = str(index.module_source_path(rb_rec.owner_module))
                    rb_src, rb_node = _lookup_class_ast_node(rb_abs, rb_rec, ast_cache)
                    if rb_node and is_pure_data_mixin_ast(rb_node, rb_src):
                        for attr_n, _ in _iter_public_body_assigns(rb_node):
                            folded_extra_attrs.setdefault(attr_n, f'{rb_rec.short_name}.{attr_n}')
                    else:
                        all_pure_data_extra = False
            if not ok_all:
                continue
            if all_pure_data_extra and (is_registering_family or (not ichain and not owner_fqn)):
                merged_l_attrs = dict(attrs)
                for k_f, v_f in folded_extra_attrs.items():
                    merged_l_attrs.setdefault(k_f, v_f)
                lattice_leaves.append((sp_abs, s, all_extra_rb, (*tuple(ic.fqn for ic in ichain), *((owner_fqn,) if owner_fqn else ())), merged_l_attrs))
                all_lattice_cap_fqns.update(all_extra_rb)
                lattice_attr_cols.update(attrs)
                lattice_attr_cols.update(cmeths)
                if not _has_dataclass_decorator(sn):
                    all_dc_lattice = False
            if not ichain and not owner_fqn:
                mi_leaves.append((sp_abs, s, tuple(member_mixins)))
                all_axis_fqns.update(member_mixins)
                if not cmeths and all_pure_data_extra:
                    merged_d = dict(attrs)
                    for k_f, v_f in folded_extra_attrs.items():
                        merged_d.setdefault(k_f, v_f)
                    data_leaves.append((sp_abs, s, merged_d))

        chosen_mode: Literal['mi_axis_composition', 'data_axis_product', 'marker_capability_lattice'] | None = None
        chosen_leaves: list[tuple[str, QueryClassRecord]] = []
        axis_dims: tuple[int, ...] = ()
        facts_saved = 0

        # Mode 1: orthogonal MI-axis composition (prefer Mode 1D lattice when it covers strictly more leaves)
        mi_with_axis = [item for item in mi_leaves if item[2]]
        lattice_with_caps = [item for item in lattice_leaves if item[2] or item[3]]
        lattice_multi_attr_reg = is_registering_family and (len(lattice_attr_cols) >= 2 or len(lattice_leaves) >= 5 or all_dc_lattice)
        lattice_eligible = (
            len(lattice_leaves) >= min_leaves
            and (len(lattice_with_caps) >= 2 or len(foldable_interm_fqns) >= 1 or bool(kept_interm_fqns) or lattice_multi_attr_reg)
        )
        prefer_lattice = lattice_eligible and len(lattice_leaves) > len(mi_leaves)
        mi_density_ok = len(mi_with_axis) >= 2 and len(mi_with_axis) * 5 >= len(mi_leaves) * 2
        mi_eligible = (len(mi_leaves) >= min_leaves and bool(all_axis_fqns)) and mi_density_ok
        if not prefer_lattice and mi_eligible:
            chosen_mode = 'mi_axis_composition'
            chosen_leaves = [(fp, r) for fp, r, _ in mi_leaves]
            axis_dims = (len(all_axis_fqns),)
            facts_saved = len(mi_with_axis)
        elif len(data_leaves) >= 4 and not prefer_lattice:
            # Mode 2: 2D functional-dependency data-axis product
            ar_key_attr = ''
            base_defaults_screen: dict[str, str] = {}
            for af in bmro:
                if af not in index.classes_by_fqn:
                    continue
                arec = index.classes_by_fqn[af]
                ap_d = str(index.module_source_path(arec.owner_module))
                asrc_d, anode_d_opt = _lookup_class_ast_node(ap_d, arec, ast_cache)
                if not anode_d_opt:
                    continue
                anode_d = anode_d_opt
                if has_ar and not ar_key_attr:
                    for st in anode_d.body:
                        rk_val = (
                            asgn.value
                            if (asgn := as_ast(st, ast.Assign)) and len(asgn.targets) == 1 and name_id(asgn.targets[0]) == '__registry_key__'
                            else ann.value
                            if (ann := as_ast(st, ast.AnnAssign)) and name_id(ann.target) == '__registry_key__'
                            else None
                        )
                        if rk_val and (rk := _string_constant(rk_val)):
                            ar_key_attr = rk
                            break
                for attr_n, attr_v in _iter_public_body_assigns(anode_d):
                    base_defaults_screen.setdefault(attr_n, (_fast_source_segment(asrc_d, attr_v) or ast.unparse(attr_v)).strip())
            d_screen = screen_data_axis_product_attrs(
                base.short_name,
                [r.short_name for _, r, _ in data_leaves],
                [a for _, _, a in data_leaves],
                ar_key_attr,
                base_defaults_screen,
            )
            if d_screen and d_screen[1] >= 2:
                chosen_mode = 'data_axis_product'
                chosen_leaves = [(fp, r) for fp, r, _ in data_leaves]
                axis_dims = d_screen[0]
                facts_saved = d_screen[1]
        from_lattice = False
        if chosen_mode is None and lattice_eligible:
            from_lattice = True
            chosen_mode = 'marker_capability_lattice'
            chosen_leaves = [(fp, r) for fp, r, _, _, _ in lattice_leaves]
            axis_dims = (len(all_lattice_cap_fqns) or len(foldable_interm_fqns) or len(kept_interm_fqns) or len(lattice_attr_cols) or 1,)
            facts_saved = sum(len(caps) for _, _, caps, _, _ in lattice_leaves) + len(foldable_interm_fqns) + len(kept_interm_fqns) + len(lattice_attr_cols)
            # Screen full lattice (with virtual `_owner` & `_caps` axes) using already-extracted attrs (zero extra AST/unparse!)
            if len(lattice_leaves) >= 4:
                lat_rows_s: list[dict[str, str]] = []
                lat_owners_s = {
                    (index.classes_by_fqn[ch_f[-1]].short_name if ch_f and ch_f[-1] in index.classes_by_fqn else base.short_name)
                    for _, _, _, ch_f, _ in lattice_leaves
                }
                lat_caps_s = [
                    tuple(index.classes_by_fqn[c].short_name for c in caps if c in index.classes_by_fqn)
                    for _, _, caps, _, _ in lattice_leaves
                ]
                has_mo_s = len(lat_owners_s) >= 2
                has_mc_s = len(set(lat_caps_s)) >= 2
                for idx_s, (_fp_s, _r_s, _caps_s, ch_f, lattrs_s) in enumerate(lattice_leaves):
                    row_s = dict(lattrs_s)
                    if has_mo_s:
                        row_s['_owner'] = index.classes_by_fqn[ch_f[-1]].short_name if ch_f and ch_f[-1] in index.classes_by_fqn else base.short_name
                    if has_mc_s:
                        mc_t = lat_caps_s[idx_s]
                        row_s['_caps'] = f"({', '.join(mc_t)}{',' if len(mc_t) == 1 else ''})" if mc_t else '()'
                    lat_rows_s.append(row_s)
                d_lat_screen = screen_data_axis_product_attrs(
                    base.short_name,
                    [r_s.short_name for _, r_s, _, _, _ in lattice_leaves],
                    lat_rows_s,
                    '',
                    None,
                )
                if d_lat_screen and d_lat_screen[1] >= 2:
                    chosen_mode = 'data_axis_product'
                    axis_dims = d_lat_screen[0]
                    facts_saved = max(facts_saved, d_lat_screen[1])

        if chosen_mode is None or len(chosen_leaves) < min_leaves:
            continue
        del_lines = _estimate_deleted_classes_loc([r for _, r in chosen_leaves])
        est_net_loc = 2 * len(chosen_leaves) + 8 - del_lines
        if est_net_loc > 0:
            continue
        tspecs = tuple(f'{fp}:{r.local_qualname}' for fp, r in chosen_leaves)
        rel_t = tuple(f'{index.relpath(fp)}:{r.local_qualname}' for fp, r in chosen_leaves[:4])
        is_full = from_lattice or len(chosen_leaves) == len(dsubs)
        step = ('factor-cartesian-family', base_abs, base.local_qualname) if is_full else ('factor-cartesian-family', base_abs, base.local_qualname, '--targets', *tspecs)
        cmd = f"nra codemod factor-cartesian-family --root {index.root} {base_rel} {base.local_qualname}{('' if is_full else ' --targets ' + ' '.join(rel_t))}"
        candidates.append(CartesianFactorCandidate(
            location=f'{base_rel}:{base.start_line}',
            estimated_net_loc=est_net_loc,
            net_classes=-len(chosen_leaves),
            base_file_path=base_abs,
            base_fqn=base.fqn,
            base_local_qualname=base.local_qualname,
            target_specs=tspecs,
            subclass_count=len(chosen_leaves),
            total_subclass_count=len(dsubs),
            is_full=is_full,
            mode=chosen_mode,
            axis_summary='x'.join(str(d) for d in axis_dims),
            restated_facts_removed=facts_saved,
            command=cmd,
            step=step,
        ))
    # Drop axis-mixin candidates whose collapsed leaves are already a subset of a larger family candidate
    cand_sets = [frozenset(c.target_specs) for c in candidates]
    deduped = [
        c for i, c in enumerate(candidates)
        if not any(i != j and cand_sets[i] < cand_sets[j] for j in range(len(candidates)))
    ]
    deduped.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.base_fqn))
    return deduped


def _find_spec_table_collapses(ctx: _LeverageContext, subtrees: Sequence[str], *, excluded_base_fqns: frozenset[str] = frozenset(), min_leaves: int = 2) -> list[SpecTableCandidate]:
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    mixin_pure_cache: dict[str, bool] = {}
    type_tested_fqns = frozenset(sf for refs in index.references_by_path.values() for sf, _, _, role, _ in refs if role == 'type_test')
    non_base_ref_fqns = frozenset(sf for refs in index.references_by_path.values() for sf, _, _, role, _ in refs if role != 'base')

    def _is_pure_mixin_fqn(mfqn: str, base_mro_set: frozenset[str]) -> bool:
        if mfqn in mixin_pure_cache:
            return mixin_pure_cache[mfqn]
        for anc_fqn in index.c3_mro(mfqn):
            if anc_fqn in base_mro_set or anc_fqn.rsplit('.', 1)[-1] in (DeclaredFamily.__name__, FamilyMember.__name__, 'ABC', 'object'):
                continue
            if anc_fqn not in index.classes_by_fqn:
                mixin_pure_cache[mfqn] = False
                return False
            anc_rec = index.classes_by_fqn[anc_fqn]
            if anc_rec.is_dataclass_class:
                mixin_pure_cache[mfqn] = False
                return False
            ap = str(index.module_source_path(anc_rec.owner_module))
            asrc, anode = _lookup_class_ast_node(ap, anc_rec, ast_cache)
            if anode is None or not is_pure_data_mixin_ast(anode, asrc):
                mixin_pure_cache[mfqn] = False
                return False
        mixin_pure_cache[mfqn] = True
        return True

    candidates: list[SpecTableCandidate] = []
    for base in index.classes_by_fqn.values():
        if base.short_name in _FACTORY_DIRECT_ONLY_EXCLUDED:
            continue
        if '.' in base.local_qualname or base.fqn in excluded_base_fqns: continue
        if not index.direct_subclasses.get(base.fqn): continue
        bmro = index.c3_mro(base.fqn)
        bmro_set = frozenset(bmro)
        has_vf = any(af.rsplit('.', 1)[-1] == 'ValueFamily' for af in bmro) or any(_base_tail(rb) == 'ValueFamily' for rb in base.raw_bases)
        has_ar = any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] == '__registry_key__' for m in a.members) for af in bmro)
        if base.short_name in ctx.subclasses_dunder_receivers or base.fqn in ctx.subclasses_dunder_receivers: continue
        uses_df, anc_sub_excl = _inspect_enum_collapse_base_mro(ctx, bmro, check_anc_subclasses=True)
        if anc_sub_excl: continue
        spec_hard_excl = _FACTORY_HARD_MRO_EXCLUDED - ({'AutoRegisterMeta'} if has_ar else set())
        if any(af.rsplit('.', 1)[-1] in spec_hard_excl for af in bmro) or any(_base_tail(rb) in spec_hard_excl for rb in base.raw_bases): continue
        if base.short_name in ('WireRecord', 'CoercedWireRecord', 'NullDefaultingWireRecord'): continue
        if not has_vf and not has_ar and (base.fqn in ctx.subclasses_dunder_receivers or base.short_name in ctx.subclasses_dunder_receivers): continue
        if any((a := index.classes_by_fqn.get(af)) is not None and not a.is_dataclass_class and any(m[0] in ('__init__', '__new__') and m[5] for m in a.members) for af in bmro): continue
        dsubs = sorted(index.direct_subclasses.get(base.fqn, ()), key=lambda r: (r.owner_module, r.start_line))
        if not dsubs: continue
        # Also gather 1-hop pure-data intermediate subclasses (zero custom methods, pure leaves beneath)
        sub_candidates: list[tuple[QueryClassRecord, str]] = []
        pure_interm_fqns: set[str] = set()
        for s in dsubs:
            ch = index.direct_subclasses.get(s.fqn, ())
            if not ch:
                sub_candidates.append((s, base.short_name))
                continue
            if not s.is_dataclass_class and s.fqn not in type_tested_fqns and s.fqn not in non_base_ref_fqns and _is_pure_mixin_fqn(s.fqn, bmro_set):
                grand = sorted(ch, key=lambda r: (r.owner_module, r.start_line))
                if grand and all(not index.direct_subclasses.get(g.fqn) for g in grand):
                    pure_interm_fqns.add(s.fqn)
                    for g in grand:
                        sub_candidates.append((g, s.short_name))
        if len(sub_candidates) < min_leaves: continue
        base_abs = str(index.module_source_path(base.owner_module))
        base_rel = index.relpath(base_abs)
        if subtrees and not matches_subtrees(base_rel, subtrees): continue
        base_dc_fields = frozenset(fn for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for fn, _, _ in a.dataclass_fields)
        by_module: dict[str, list[tuple[QueryClassRecord, dict[str, ast.FunctionDef]]]] = defaultdict(list)
        all_compat: list[tuple[str, QueryClassRecord, dict[str, ast.FunctionDef]]] = []
        for s, parent_short in sub_candidates:
            if s.is_abstract or index.direct_subclasses.get(s.fqn): continue
            if s.fqn in type_tested_fqns or s.fqn in ctx.sib_fqns: continue
            if s.short_name in ctx.sib_names: continue
            sp_abs = str(index.module_source_path(s.owner_module))
            ssrc, sn_opt = _lookup_class_ast_node(sp_abs, s, ast_cache)
            if not sn_opt: continue
            sn = sn_opt
            parts = _extract_spec_leaf_parts(
                sn,
                ssrc,
                parent_short,
                allow_declared_name=uses_df or has_vf,
                base_dc_field_names=base_dc_fields,
                allow_extra_bases=True,
                allow_template_methods=True,
            )
            if parts is None: continue
            _attrs, _atypes, _anodes, _cmeths, _dcov, raw_meths, extra_bases, _body = parts
            if extra_bases:
                extra_rb = [rb for rb in s.resolved_bases if rb != base.fqn and rb not in pure_interm_fqns and rb.rsplit('.', 1)[-1] not in ('ABC', 'object')]
                if len(extra_rb) != len(extra_bases) or any(rb not in index.classes_by_fqn or rb in type_tested_fqns or not _is_pure_mixin_fqn(rb, bmro_set) for rb in extra_rb):
                    continue
            by_module[sp_abs].append((s, raw_meths))
            all_compat.append((sp_abs, s, raw_meths))

        def _filter_anti_unifiable(group_items: Sequence[tuple[str, QueryClassRecord, dict[str, ast.FunctionDef]]]) -> list[tuple[str, QueryClassRecord]]:
            skel_buckets: dict[tuple[tuple[str, str], ...], list[tuple[str, QueryClassRecord, dict[str, ast.FunctionDef]]]] = defaultdict(list)
            for item in group_items:
                skey = tuple(sorted((mn, _method_skeleton_key(fn)) for mn, fn in item[2].items()))
                skel_buckets[skey].append(item)
            best_group: list[tuple[str, QueryClassRecord]] = []
            for skey, bkt in sorted(skel_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                if len(bkt) < min_leaves:
                    continue
                if not skey:
                    cand = [(fp, rec) for fp, rec, _ in bkt]
                    if len(cand) > len(best_group):
                        best_group = cand
                    continue
                used_slots: set[str] = set(base_dc_fields)
                if all(anti_unify_leaf_method_group([rm[mn] for _, _, rm in bkt], used_field_names=used_slots, max_slots=4) is not None for mn, _ in skey):
                    cand = [(fp, rec) for fp, rec, _ in bkt]
                    if len(cand) > len(best_group):
                        best_group = cand
            return best_group

        groups_to_emit: list[list[tuple[str, QueryClassRecord]]] = []
        covered_single = 0
        for mod_abs, mgroup in sorted(by_module.items()):
            if len(mgroup) < min_leaves: continue
            ok = _filter_anti_unifiable([(mod_abs, s, rm) for s, rm in mgroup])
            if len(ok) >= min_leaves:
                groups_to_emit.append(ok)
                covered_single += len(ok)
        cross_group = _filter_anti_unifiable(all_compat) if len(by_module) > 1 else []
        if len(cross_group) >= min_leaves and (not groups_to_emit or len(cross_group) > covered_single):
            groups_to_emit = [cross_group]
        # Skip families whose base or deleted intermediates read .__subclasses__(), or whose ancestors define enumerating __init_subclass__
        if groups_to_emit:
            has_unsafe_anc = False
            for af in (base.fqn, *bmro):
                if af.rsplit('.', 1)[-1] in (DeclaredFamily.__name__, FamilyMember.__name__, 'ValueFamily', 'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry', 'ABC', 'object'):
                    continue
                if af in (base.fqn, *pure_interm_fqns) and (af in ctx.subclasses_dunder_receivers or af.rsplit('.', 1)[-1] in ctx.subclasses_dunder_receivers):
                    has_unsafe_anc = True
                    break
                if (arec := index.classes_by_fqn.get(af)) is not None and any(m[0] == '__init_subclass__' and m[5] for m in arec.members):
                    ap = str(index.module_source_path(arec.owner_module))
                    asrc, anode = _lookup_class_ast_node(ap, arec, ast_cache)
                    if anode is not None:
                        init_sub_fn = next((st for st in anode.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
                        if init_sub_fn is not None and not init_subclass_is_non_enumerating(init_sub_fn, allow_cls_key_table=True) and not is_replayable_init_subclass_ast(init_sub_fn):
                            has_unsafe_anc = True
                            break
            if has_unsafe_anc:
                continue

        raw_meths_by_fqn = {s_c.fqn: frozenset(rm_c) for _, s_c, rm_c in all_compat}
        base_mro_member_names = {m[0] for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for m in a.members} | base_dc_fields
        for group in groups_to_emit:
            del_lines = _estimate_deleted_classes_loc([s for _, s in group])
            cand_attrs = {m[0] for _, s in group for m in s.members if not m[5] and m[0] not in ('__slots__', 'declared_name')} - base_mro_member_names
            cand_meths = {mn for _, s in group for mn in raw_meths_by_fqn.get(s.fqn, ())}
            base_oh = (1 if not base.is_dataclass_class else 0) + len(cand_attrs) + 2 * len(cand_meths) + (3 if uses_df and not has_vf else 0)
            packed_rows = max(1, (len(group) + 3) // 4) if (not cand_attrs and not cand_meths) else max(1, (len(group) + 1) // 2)
            table_oh = packed_rows + (3 if has_ar and not uses_df else 2)
            est_net_loc = base_oh + table_oh - del_lines
            if len(group) <= 2 and del_lines <= 2: continue
            if est_net_loc > 0: continue
            tspecs = tuple(f'{fp}:{s.local_qualname}' for fp, s in group)
            rel_t = tuple(f'{index.relpath(fp)}:{s.local_qualname}' for fp, s in group[:4])
            is_full = len(group) == len(sub_candidates) and all(not index.direct_subclasses.get(s.fqn) or s.fqn in pure_interm_fqns for s in dsubs)
            emit_auto = is_full or (len(groups_to_emit) == 1 and len(group) == len(all_compat) and not any(rm for _, _, rm in all_compat))
            step = ('collapse-family-to-spec-table', base_abs, base.local_qualname) if emit_auto else ('collapse-family-to-spec-table', base_abs, base.local_qualname, '--targets', *tspecs)
            cmd = f"nra codemod collapse-family-to-spec-table --root {index.root} {base_rel} {base.local_qualname}{('' if emit_auto else ' --targets ' + ' '.join(rel_t))}"
            candidates.append(SpecTableCandidate(
                location=f'{base_rel}:{base.start_line}',
                estimated_net_loc=est_net_loc,
                net_classes=-len(group),
                base_file_path=base_abs,
                base_fqn=base.fqn,
                base_local_qualname=base.local_qualname,
                target_specs=tspecs,
                subclass_count=len(group),
                total_subclass_count=len(dsubs),
                is_full=is_full,
                command=cmd,
                step=step,
            ))
    candidates.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.base_fqn))
    return candidates


def _find_family_to_instance_collapses(ctx: _LeverageContext, subtrees: Sequence[str], *, excluded_base_fqns: frozenset[str] = frozenset()) -> list[_CollapseRow]:
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[_CollapseRow] = []
    for base in index.classes_by_fqn.values():
        if base.fqn in excluded_base_fqns or base.short_name in _FACTORY_DIRECT_ONLY_EXCLUDED: continue
        if not index.direct_subclasses.get(base.fqn): continue
        bmro = index.c3_mro(base.fqn)
        has_vf = any(af.rsplit('.', 1)[-1] == 'ValueFamily' for af in bmro) or any(_base_tail(rb) == 'ValueFamily' for rb in base.raw_bases)
        has_reg_kind = any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] == 'register_kind' and m[5] for m in a.members) for af in bmro)
        uses_df, _ = _inspect_enum_collapse_base_mro(ctx, bmro, check_anc_subclasses=False)
        has_ar = any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] == '__registry_key__' for m in a.members) for af in bmro)
        has_reg_src = any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] == 'registered_sources' for m in a.members) for af in bmro)
        inst_hard_excl = _FACTORY_HARD_MRO_EXCLUDED - ({'AutoRegisterMeta'} if has_ar else set())
        blocked = any(af.rsplit('.', 1)[-1] in inst_hard_excl for af in bmro) or any(
            (anc_i := index.classes_by_fqn.get(af)) is not None
            and anc_i.short_name not in (DeclaredFamily.__name__, FamilyMember.__name__, 'ValueFamily')
            and not any(rb.rsplit('.', 1)[-1] in (DeclaredFamily.__name__, FamilyMember.__name__, 'ValueFamily') for rb in anc_i.raw_bases)
            and any(m[0] in ('__init_subclass__', *_REGISTRATION_AUTHORITY_MEMBERS) and m[5] for m in anc_i.members)
            and not _is_non_enumerating_init_subclass_rec(index, anc_i, allow_cls_key_table=False)
            for af in bmro
        )
        if blocked or (not has_reg_kind and not has_reg_src and (base.fqn in ctx.subclasses_dunder_receivers or base.short_name in ctx.subclasses_dunder_receivers)): continue
        if any((a := index.classes_by_fqn.get(af)) is not None and (not a.is_dataclass_class and any(m[0] in ('__init__', '__new__') and m[5] for m in a.members)) for af in bmro): continue
        if any((a := index.classes_by_fqn.get(af)) is not None and a.is_dataclass_class and any(not dt for _, _, dt in a.dataclass_fields) for af in bmro): continue
        has_ex_reg = has_reg_kind or has_vf or any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] in ('register', 'register_instance') for m in a.members) for af in bmro)
        df_names = frozenset({DeclaredFamily.__name__, FamilyMember.__name__})
        df_root_rec = next((a for af in reversed(bmro[1:]) if af.rsplit('.', 1)[-1] not in df_names and (a := index.classes_by_fqn.get(af)) is not None and (any(_base_tail(rb) in df_names for rb in a.raw_bases) or a.is_nominal_family)), None)
        if uses_df and not has_ex_reg:
            reg_owner_rec = df_root_rec if df_root_rec is not None else base
            if any(m[0] in ('members_with', 'member_named') and m[5] for m in reg_owner_rec.members): continue
            if reg_owner_rec is not base and any(m[0] in ('members_with', 'member_named') and m[5] for m in base.members): continue
        allow_extra_caps = True
        dsubs = sorted(index.direct_subclasses.get(base.fqn, ()), key=lambda r: r.fqn)
        if not dsubs: continue
        base_abs = str(index.module_source_path(base.owner_module))
        base_rel = index.relpath(base_abs)
        if subtrees and not matches_subtrees(base_rel, subtrees): continue
        cands: list[QueryClassRecord] = []
        bmro_set = frozenset(bmro)
        for s in dsubs:
            if s.is_abstract or index.direct_subclasses.get(s.fqn): continue
            if s.fqn in ctx.sib_fqns or s.short_name in ctx.sib_names: continue
            bad_extra = False
            for eb in s.resolved_bases:
                if eb == base.fqn: continue
                for anc_eb in index.c3_mro(eb):
                    if anc_eb in bmro_set or anc_eb.rsplit('.', 1)[-1] in ('object', 'ABC', 'Generic'): continue
                    ebr = index.classes_by_fqn.get(anc_eb)
                    if ebr is None or (ebr.is_dataclass_class and any(not dt for _, _, dt in ebr.dataclass_fields)):
                        bad_extra = True
                        break
                    if any(m[0] in ('__init__', '__new__', '__post_init__', '__call__') and m[5] for m in ebr.members):
                        bad_extra = True
                        break
                if bad_extra: break
            if bad_extra: continue
            ssrc, sn_opt = _lookup_class_ast_node(str(index.module_source_path(s.owner_module)), s, ast_cache)
            if not sn_opt: continue
            sn = sn_opt
            if any(st_m.name not in _DATACLASS_GENERATED_DUNDERS for st_m in ast_within(sn.body, FunctionDefinition)): continue
            if is_family_instance_leaf_ast_compatible(sn, ssrc, base.short_name, uses_df=uses_df or has_ex_reg or has_reg_src, allow_extra_caps=allow_extra_caps):
                cands.append(s)
        if not cands: continue
        del_lines = _estimate_deleted_classes_loc(cands)
        base_m_names = {m[0] for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for m in a.members} | {fn for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for fn, _, _ in a.dataclass_fields}
        cand_attrs = {m[0] for s in cands for m in s.members if not m[5] and m[0] not in ('__slots__', 'declared_name')}
        new_attrs = len(cand_attrs - base_m_names)
        has_call_m = has_vf or any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] == '__call__' and m[5] for m in a.members) for af in bmro)
        base_oh = (2 if not base.is_dataclass_class else 0) + new_attrs + (0 if has_call_m else 1) + (4 if uses_df and not has_ex_reg else 0)
        overhead = len(cands) + base_oh
        est_net_loc = overhead - del_lines
        max_allowed_net = 2 if len(cands) >= 2 else 0
        if est_net_loc > max_allowed_net: continue
        if est_net_loc >= 0: est_net_loc = -1
        tspecs = tuple(f'{index.module_source_path(s.owner_module)}:{s.local_qualname}' for s in cands)
        rel_t = tuple(f'{index.relpath(index.module_source_path(s.owner_module))}:{s.local_qualname}' for s in cands[:4])
        is_full = len(cands) == len(dsubs)
        step = ('collapse-family-to-instances', base_abs, base.local_qualname) if is_full else ('collapse-family-to-instances', base_abs, base.local_qualname, '--targets', *tspecs)
        cmd = f"nra codemod collapse-family-to-instances --root {index.root} {base_rel} {base.local_qualname}{('' if is_full else ' --targets ' + ' '.join(rel_t))}"
        rows.append(_CollapseRow(f'{base_rel}:{base.start_line}', est_net_loc, -len(cands), base_abs, cmd, step, base.fqn, base.local_qualname, extra={'target_specs': tspecs, 'subclass_count': len(cands), 'total_subclass_count': len(dsubs), 'is_full': is_full}))
    rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    return rows


_FACTORY_HARD_MRO_EXCLUDED = frozenset({
    'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum',
    'Exception', 'BaseException', 'Protocol', 'NamedTuple', 'TypedDict',
    'AutoRegisterMeta', 'FieldCodec',
    'CodemodPayloadRecord', 'DataclassPayloadProjection', 'DataclassJsonReport', 'DataclassJsonRow',
})
_FACTORY_DIRECT_ONLY_EXCLUDED = frozenset({
    'WireValue', 'ValueFamily', DeclaredFamily.__name__, FamilyMember.__name__,
    'WireRecord', 'CoercedWireRecord', 'NullDefaultingWireRecord',
})


def _find_dataclass_factory_collapses(ctx: _LeverageContext, subtrees: Sequence[str], *, excluded_base_fqns: frozenset[str] = frozenset(), excluded_leaf_specs: frozenset[str] = frozenset()) -> list[_CollapseRow]:
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    type_tested_fqns = frozenset(sf for refs in index.references_by_path.values() for sf, _, _, role, _ in refs if role == 'type_test')
    rows: list[_CollapseRow] = []
    for base in index.classes_by_fqn.values():
        if '.' in base.local_qualname or base.fqn in excluded_base_fqns: continue
        if not index.direct_subclasses.get(base.fqn) or base.short_name in _FACTORY_DIRECT_ONLY_EXCLUDED: continue
        bmro = index.c3_mro(base.fqn)
        if any(af.rsplit('.', 1)[-1] in (_FACTORY_HARD_MRO_EXCLUDED | _BUILTIN_EXCEPTION_NAMES) for af in bmro) or any(_base_tail(rb) in (_FACTORY_HARD_MRO_EXCLUDED | _BUILTIN_EXCEPTION_NAMES) for rb in base.raw_bases): continue
        if any(af in ctx.subclasses_dunder_receivers or af.rsplit('.', 1)[-1] in ctx.subclasses_dunder_receivers for af in bmro): continue
        if any((a := index.classes_by_fqn.get(af)) is not None and not a.is_dataclass_class and any(m[0] == '__new__' and m[5] for m in a.members) for af in bmro): continue
        base_has_custom_init = (not any((a := index.classes_by_fqn.get(af)) is not None and a.is_dataclass_class for af in bmro)) and any((a := index.classes_by_fqn.get(af)) is not None and any(m[0] == '__init__' and m[5] for m in a.members) for af in bmro)
        uses_df, blocked = _inspect_enum_collapse_base_mro(ctx, bmro, check_anc_subclasses=False)
        if uses_df:
            continue
        if blocked:
            # Allow concrete domain bases inheriting WireValue/DeclaredChoice/LifecycleState/WireRecord; only block hard exclusions or enumerating __init_subclass__
            hard_block = any(af.rsplit('.', 1)[-1] in _FACTORY_HARD_MRO_EXCLUDED for af in bmro) or any(
                (anc := index.classes_by_fqn.get(af)) is not None
                and anc.short_name not in (DeclaredFamily.__name__, FamilyMember.__name__)
                and not any(rb.rsplit('.', 1)[-1] in (DeclaredFamily.__name__, FamilyMember.__name__) for rb in anc.raw_bases)
                and any(m[0] in ('__init_subclass__', *_REGISTRATION_AUTHORITY_MEMBERS) and m[5] for m in anc.members)
                and not _is_non_enumerating_init_subclass_rec(index, anc, allow_cls_key_table=False)
                for af in bmro
            )
            if hard_block: continue
        dsubs = sorted(index.direct_subclasses.get(base.fqn, ()), key=lambda r: r.fqn)
        if not dsubs: continue
        base_abs = str(index.module_source_path(base.owner_module))
        base_rel = index.relpath(base_abs)
        if subtrees and not matches_subtrees(base_rel, subtrees): continue
        bmro_set = frozenset(bmro)
        cands: list[QueryClassRecord] = []
        base_known_fields = {m[0] for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for m in a.members} | {fn for af in bmro if (a := index.classes_by_fqn.get(af)) is not None for fn, _, _ in a.dataclass_fields}
        for s in dsubs:
            if s.is_abstract or index.direct_subclasses.get(s.fqn): continue
            if s.fqn in ctx.sib_fqns or s.short_name in ctx.sib_names: continue
            if base_has_custom_init and (s.is_dataclass_class or s.dataclass_fields): continue
            if any(fn not in base_known_fields for fn, _, _ in s.dataclass_fields): continue
            if len(s.raw_bases) > 1:
                bad_extra = False
                for eb in s.resolved_bases:
                    if eb == base.fqn: continue
                    for anc_eb in index.c3_mro(eb):
                        if anc_eb in bmro_set or anc_eb.rsplit('.', 1)[-1] in ('object', 'ABC', 'Generic'): continue
                        ebr = index.classes_by_fqn.get(anc_eb)
                        if ebr is None or ebr.fqn in type_tested_fqns or ebr.short_name in _FACTORY_HARD_MRO_EXCLUDED or ebr.short_name in (DeclaredFamily.__name__, FamilyMember.__name__):
                            bad_extra = True
                            break
                        if any(fn not in base_known_fields for fn, _, _ in ebr.dataclass_fields):
                            bad_extra = True
                            break
                        if any(m[0] in ('__init__', '__new__', '__post_init__', '__call__') and m[5] for m in ebr.members):
                            bad_extra = True
                            break
                    if bad_extra: break
                if bad_extra: continue
            sp_abs = str(index.module_source_path(s.owner_module))
            if f'{sp_abs}:{s.local_qualname}' in excluded_leaf_specs: continue
            if s.fqn in type_tested_fqns: continue
            ssrc, sn_opt = _lookup_class_ast_node(sp_abs, s, ast_cache)
            if not sn_opt: continue
            sn = sn_opt
            if any(st_m.name not in _DATACLASS_GENERATED_DUNDERS for st_m in ast_within(sn.body, FunctionDefinition)): continue
            if is_dataclass_factory_leaf_ast_compatible(sn, ssrc, base.short_name, uses_df=uses_df, allow_extra_fields=False, allow_extra_bases=True):
                cands.append(s)
        if not cands: continue
        del_lines = _estimate_deleted_classes_loc(cands)
        cand_attrs = {m[0] for s in cands for m in s.members if not m[5] and m[0] not in ('__slots__', 'declared_name') and m[0] not in {fn for fn, _, _ in s.dataclass_fields}}
        base_oh = (1 if not base.is_dataclass_class else 0) + len(cand_attrs - base_known_fields)
        leaf_oh = len(cands)
        est_net_loc = base_oh + leaf_oh - del_lines
        max_allowed_net = 2 if len(cands) >= 2 else 0
        if est_net_loc > max_allowed_net: continue
        if est_net_loc >= 0: est_net_loc = -1
        tspecs = tuple(f'{index.module_source_path(s.owner_module)}:{s.local_qualname}' for s in cands)
        rel_t = tuple(f'{index.relpath(index.module_source_path(s.owner_module))}:{s.local_qualname}' for s in cands[:4])
        is_full = len(cands) == len(dsubs)
        step = ('collapse-dataclass-leaves-to-factory', base_abs, base.local_qualname) if is_full else ('collapse-dataclass-leaves-to-factory', base_abs, base.local_qualname, '--targets', *tspecs)
        cmd = f"nra codemod collapse-dataclass-leaves-to-factory --root {index.root} {base_rel} {base.local_qualname}{('' if is_full else ' --targets ' + ' '.join(rel_t))}"
        rows.append(_CollapseRow(f'{base_rel}:{base.start_line}', est_net_loc, -len(cands), base_abs, cmd, step, base.fqn, base.local_qualname, extra={'target_specs': tspecs, 'subclass_count': len(cands), 'total_subclass_count': len(dsubs), 'is_full': is_full}))
    rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    return rows


def _find_method_to_classvar_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    rows: list[_CollapseRow] = []
    def _returns_const(fn: ast.FunctionDef) -> bool:
        if len(fn.args.args) != 1 or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg: return False
        if fn.decorator_list and not (len(fn.decorator_list) == 1 and isinstance(fn.decorator_list[0], ast.Name) and fn.decorator_list[0].id in ('classmethod', 'abstractmethod')): return False
        body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
        if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None: return False
        v = body[0].value
        return isinstance(v, ast.Constant) or (isinstance(v, (ast.Tuple, ast.List, ast.Set)) and all(isinstance(e, ast.Constant) for e in v.elts))
    for base in index.classes_by_fqn.values():
        base_abs = str(index.module_source_path(base.owner_module))
        base_rel = index.relpath(base_abs)
        if subtrees and not matches_subtrees(base_rel, subtrees): continue
        subs = index.all_subclasses(base.fqn)
        if len(subs) < 2: continue
        cand_methods = [m[0] for m in base.members if m[5] and m[1] in ('method', 'classmethod') and not m[0].startswith('__')]
        if not cand_methods: continue
        if not (bnode := _lookup_class_ast_node(base_abs, base, ast_cache)[1]): continue
        for mname in cand_methods:
            sub_fns = []
            ok = True
            for s in subs:
                if not any(m[0] == mname and m[5] for m in s.members): continue
                if not (snode := _lookup_class_ast_node(str(index.module_source_path(s.owner_module)), s, ast_cache)[1]): ok = False; break
                fn = next((st for st in snode.body if isinstance(st, ast.FunctionDef) and st.name == mname), None)
                if fn is None or not _returns_const(fn): ok = False; break
                sub_fns.append(fn)
            if not ok or len(sub_fns) < 2: continue
            bfn = next((st for st in bnode.body if isinstance(st, ast.FunctionDef) and st.name == mname), None)
            if bfn is None: continue
            is_abs = any(isinstance(d, ast.Name) and d.id == 'abstractmethod' for d in bfn.decorator_list)
            if not is_abs and not _returns_const(bfn): continue
            rows.append(_CollapseRow(f'{base_rel}:{bfn.lineno}', -max(len(sub_fns), 2), 0, base_abs, f'nra codemod method-to-classvar --root {index.root} {base_rel} {base.local_qualname} {mname}', ('method-to-classvar', base_abs, base.local_qualname, mname), base.fqn, f'{base.local_qualname}.{mname}', extra={'override_count': len(sub_fns)}))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.cls_fqn))
    return rows


def _find_enum_switch_pushes(index: RepositoryQueryIndex, subtrees: Sequence[str]) -> list[_CollapseRow]:
    enum_recs: dict[str, tuple[QueryClassRecord, frozenset[str], str]] = {}
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    for c in index.classes_by_fqn.values():
        if not (any(a.rsplit('.', 1)[-1] in _ENUM_PUSH_BASE_NAMES for a in index.c3_mro(c.fqn)) or any(_base_tail(b) in _ENUM_PUSH_BASE_NAMES for b in c.raw_bases)): continue
        ea = str(index.module_source_path(c.owner_module))
        if (en := _load_class_nodes_by_line(ea, ast_cache)[1].get(c.start_line)) is not None and len((ms := frozenset(_collect_enum_members(en)))) >= 2:
            enum_recs[c.fqn] = (c, ms, ea)
    if not enum_recs: return []
    consumers: dict[str, set[str]] = {}
    for rp, refs in index.references_by_path.items():
        if not subtrees or matches_subtrees(rp, subtrees):
            for sf, *_ in refs:
                if sf in enum_recs: consumers.setdefault(sf, set()).add(rp)
    for ef, (er, _, _) in enum_recs.items():
        erel = index.relpath(index.module_source_path(er.owner_module))
        if not subtrees or matches_subtrees(erel, subtrees): consumers.setdefault(ef, set()).add(erel)
    rows: list[_CollapseRow] = []
    seen: set[tuple[str, str, int]] = set()
    for ef, crels in sorted(consumers.items()):
        er, valid_m, ea = enum_recs[ef]
        erel = index.relpath(ea)
        for rp in sorted(crels):
            ca = str((index.root / rp).resolve())
            if (ctext := _read_module_text_safe(ca)) is None or er.short_name not in ctext or (parsed := _parse_module_source_safe(ca)) is None: continue
            for lead in discover_pushable_enum_switches_in_module(parsed[1], parsed[0], ca, er.short_name, valid_m, skip_line_range=(er.start_line, er.stop_line) if ca == ea else None):
                if (k := (ef, ca, lead.start_line)) in seen: continue
                seen.add(k)
                rows.append(_CollapseRow(f'{rp}:{lead.start_line}', lead.estimated_net_loc, 0, '', f'nra codemod push-enum-switch --root {index.root} {erel} {er.local_qualname} {rp} {lead.start_line}', ('push-enum-switch', ea, er.local_qualname, ca, str(lead.start_line)), extra={'enum_fqn': ef, 'enum_local_qualname': er.local_qualname, 'enum_file_path': ea, 'consumer_file_path': ca, 'switch_line': lead.start_line, 'mode': lead.switch_mode.label, 'enclosing_name': f'{Path(rp).stem}:{lead.start_line}'}))
    rows.sort(key=lambda r: (r.estimated_net_loc, str(r.extra['enum_fqn']), r.location))
    return rows


def _mro_dc_fields(index: RepositoryQueryIndex, fqn: str) -> dict[str, tuple[bool, str]]:
    return {fn: (bool(dt), normalize_type_annotation_text(ft)) for af in reversed(index.c3_mro(fqn)) if (a := index.classes_by_fqn.get(af)) is not None for fn, ft, dt in a.dataclass_fields}


def _mro_members(index: RepositoryQueryIndex, fqn: str) -> frozenset[str]:
    return frozenset(m[0] for af in index.c3_mro(fqn) if (a := index.classes_by_fqn.get(af)) is not None for m in a.members)


def _mro_non_init_callables(index: RepositoryQueryIndex, fqn: str) -> frozenset[str]:
    return frozenset(m[0] for af in index.c3_mro(fqn) if (a := index.classes_by_fqn.get(af)) is not None for m in a.members if m[5] and m[0] not in _BOILERPLATE_DUNDER_MEMBERS)


def _find_parallel_class_merges(ctx: _LeverageContext, subtrees: Sequence[str], dto_overlaps: Sequence[DtoOverlapCluster], converter_chains: Sequence[ConverterChainRow]) -> list[_CollapseRow]:
    index = ctx.index
    ref_counts: Counter[str] = Counter(sf for refs in index.references_by_path.values() for sf, *_ in refs)
    groups: list[tuple[float, tuple[str, ...]]] = [(d.jaccard, d.classes) for d in dto_overlaps if len(d.classes) >= 2]
    for conv in converter_chains:
        if (sr := index.classes_by_fqn.get(conv.source_type)) is not None and (tr := index.classes_by_fqn.get(conv.target_type)) is not None:
            kf, df = _mro_dc_fields(index, tr.fqn), _mro_dc_fields(index, sr.fqn)
            subsumed = sr.fqn != tr.fqn and not index.all_subclasses(sr.fqn) and sr.fqn not in ctx.sib_fqns and not _class_has_non_collapsible_ancestor(index, sr) and tr.is_dataclass_class == sr.is_dataclass_class and bool(kf) and bool(df) and not ((ex := [f for f in df if f not in kf]) and (not tr.is_dataclass_class or len(ex) > 2 or any(not df[f][0] for f in ex))) and not any(not hd and (f not in df or df[f][0]) for f, (hd, _) in kf.items()) and all(not (dt and kt and dt != kt) for f, (_, dt) in df.items() if (ke := kf.get(f)) is not None for _, kt in (ke,)) and _mro_non_init_callables(index, sr.fqn).issubset(_mro_members(index, tr.fqn))
            groups.append((1.0 if subsumed else 0.9, (conv.target_type, conv.source_type)))
    rows: list[_CollapseRow] = []
    claimed: set[str] = set()
    for jac, gfqns in groups:
        recs = [r for f in gfqns if (r := index.classes_by_fqn.get(f)) is not None]
        if len(recs) < 2: continue
        fmaps = {r.fqn: _mro_dc_fields(index, r.fqn) for r in recs}
        recs.sort(key=lambda r: (-len(fmaps[r.fqn]), -ref_counts.get(r.short_name, 0), r.fqn))
        for pair in select_schema_superset_dto_pairs(index=index, recs=recs, jaccard=jac, claimed_drops=claimed, sibling_used_fqns=ctx.sib_fqns, sibling_used_names=ctx.sib_names, field_map_fn=fmaps, member_names_fn={r.fqn: _mro_members(index, r.fqn) for r in recs}, method_names_fn={r.fqn: _mro_non_init_callables(index, r.fqn) for r in recs}, non_collapsible_fqns=frozenset(r.fqn for r in recs if _class_has_non_collapsible_ancestor(index, r))):
            kr = pair.keep_rec
            kabs = str(index.module_source_path(kr.owner_module))
            krel = index.relpath(kabs)
            if subtrees and not matches_subtrees(krel, subtrees): continue
            drops = pair.drop_recs
            dspecs = tuple(f'{index.module_source_path(d.owner_module)}:{d.local_qualname}' for d in drops)
            rel_d = ' '.join(f'{index.relpath(index.module_source_path(d.owner_module))}:{d.local_qualname}' for d in drops)
            est = sum(max(d.stop_line - d.start_line + 1, 3) for d in drops)
            rows.append(_CollapseRow(f'{krel}:{kr.start_line}', -est, -len(drops), kabs, f'nra codemod merge-parallel-classes --root {index.root} --keep {krel}:{kr.local_qualname} --drop {rel_d}', ('merge-parallel-classes', '--keep', f'{kabs}:{kr.local_qualname}', '--drop', *dspecs), kr.fqn, kr.local_qualname, extra={'drop_specs': dspecs, 'drop_short_names': tuple(d.short_name for d in drops), 'jaccard': pair.jaccard}))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.net_classes, r.cls_fqn))
    return rows


def _is_inlinable_method_forwarder_ast(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    decs = [d.id if isinstance(d, ast.Name) else d.attr if isinstance(d, ast.Attribute) else '' for d in fn.decorator_list]
    if any(d not in {'classmethod', 'staticmethod', 'property'} for d in decs) or len(decs) > 1: return False
    is_prop = 'property' in decs
    is_static = 'staticmethod' in decs
    args = fn.args
    if args.vararg or args.kwarg or args.posonlyargs or (not is_static and not args.args): return False
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
    if len(body) != 1 or not isinstance(body[0], (ast.Return, ast.Expr)): return False
    val: ast.expr | None = body[0].value
    if isinstance(fn, ast.AsyncFunctionDef): val = val.value if isinstance(val, ast.Await) else None
    if val is None: return False
    sn = args.args[0].arg if args.args else ''
    if is_prop:
        if len(args.args) != 1 or args.kwonlyargs: return False
        cur: ast.expr = val
        if isinstance(cur, ast.Call) and not cur.keywords and len(cur.args) == 1 and isinstance(cur.func, ast.Name) and cur.func.id == 'str':
            cur = cur.args[0]
        if not isinstance(cur, ast.Attribute): return False
        while isinstance(cur, ast.Attribute): cur = cur.value
        return isinstance(cur, ast.Name) and cur.id == sn
    if isinstance(val, ast.Attribute) and not decs and len(args.args) == 1 and not args.kwonlyargs and isinstance(body[0], ast.Return):
        cur = val
        while isinstance(cur, ast.Attribute): cur = cur.value
        return isinstance(cur, ast.Name) and cur.id == sn
    if not isinstance(val, ast.Call): return False
    if any(isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.IfExp, ast.BoolOp)) for n in ast.walk(val)):
        return False
    cur = val.func
    while isinstance(cur, ast.Attribute): cur = cur.value
    if not isinstance(cur, ast.Name): return False
    pnames = [a.arg for a in (*args.args[0 if is_static else 1:], *args.kwonlyargs)]
    reads = [n.id for n in ast.walk(val) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
    if any(reads.count(p) != 1 for p in pnames): return False
    if not is_static and reads.count(sn) > 1: return False
    if 'classmethod' in decs and reads.count(sn) == 1:
        if not (isinstance(val.func, ast.Attribute) and isinstance(val.func.value, ast.Name) and val.func.value.id == sn):
            return False
    return True


def _is_inlinable_standalone_forwarder_ast(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, allow_single_expr: bool = False) -> bool:
    if fn.decorator_list or fn.args.vararg or fn.args.kwarg: return False
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
    if len(body) != 1 or not isinstance(body[0], (ast.Return, ast.Expr)): return False
    val: ast.expr | None = body[0].value
    if isinstance(fn, ast.AsyncFunctionDef): val = val.value if isinstance(val, ast.Await) else None
    if val is None: return False
    if isinstance(val, ast.Call):
        if any(isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.IfExp, ast.BoolOp)) for n in ast.walk(val)):
            return False
        cur: ast.expr = val.func
        while isinstance(cur, ast.Attribute): cur = cur.value
        if not isinstance(cur, ast.Name): return False
        pnames = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)]
        first_pos = pnames[0] if pnames else ''
        if isinstance(val.func, ast.Attribute) and cur.id in set(pnames) and cur.id != first_pos:
            return False
        reads = [n.id for n in ast.walk(val) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
        return all(reads.count(p) == 1 for p in pnames)
    if allow_single_expr and isinstance(fn, ast.FunctionDef) and isinstance(body[0], ast.Return):
        if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr, ast.Lambda)) for n in ast.walk(val)):
            return False
        return True
    return False


def _find_pure_forwarders(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    entry_points = ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
    sib_over: set[tuple[str, str]] = set()
    for sib in ctx.siblings:
        for sc in sib.classes_by_fqn.values():
            owners: dict[str, set[str]] = {}
            for mf in sib.c3_mro(sc.fqn):
                if (mr := sib.classes_by_fqn.get(mf)) is not None:
                    for mem in mr.members: owners.setdefault(mem[0], set()).add(mf)
            for b in sc.resolved_bases:
                for n, ows in owners.items():
                    if any(o != b for o in ows): sib_over.add((b, n))
    rows: list[_CollapseRow] = []
    seen_steps: set[tuple[str, ...]] = set()
    standalone_cands: list[tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef, str, str]] = []
    cand_fnames: set[str] = set()
    for mod in index.modules:
        if entry_points.protects(mod.import_name): continue
        abs_path = str(mod.source_path)
        rel = index.relpath(abs_path)
        if subtrees and not matches_subtrees(rel, subtrees): continue
        if (parsed := _parse_module_source_safe(abs_path)) is None: continue
        tree = parsed[1]
        exports = _module_all_exported_names(tree)
        for st in tree.body:
            if not isinstance(st, FunctionDefinitionNode): continue
            fname = st.name
            if fname.startswith('__') and fname.endswith('__'): continue
            if fname in _ENTRY_POINT_FUNC_NAMES or fname in exports: continue
            fqn = f'{mod.import_name}.{fname}'
            if fqn in ctx.sib_fqns or fname in ctx.sib_names: continue
            if not _is_inlinable_standalone_forwarder_ast(st, allow_single_expr=fname.startswith('_')):
                continue
            standalone_cands.append((abs_path, rel, st, fname, fqn))
            cand_fnames.add(fname)
    if standalone_cands:
        repo_name_refs: Counter[str] = Counter()
        for mod in index.modules:
            if not (mtext := _read_module_text_safe(mod.source_path)): continue
            if not any(fn in mtext for fn in cand_fnames): continue
            if not (parsed := _parse_module_source_safe(mod.source_path)): continue
            for n in ast.walk(parsed[1]):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in cand_fnames:
                    repo_name_refs[n.id] += 1
                elif isinstance(n, ast.Attribute) and n.attr in cand_fnames:
                    repo_name_refs[n.attr] += 1
                elif isinstance(n, ast.ImportFrom):
                    for a in n.names:
                        if a.name in cand_fnames:
                            repo_name_refs[a.name] += 1
        for abs_path, rel, st, fname, fqn in standalone_cands:
            rcnt = repo_name_refs[fname]
            if rcnt == 0: continue
            is_priv_1ref = fname.startswith('_') and rcnt == 1
            if not _is_inlinable_standalone_forwarder_ast(st, allow_single_expr=is_priv_1ref): continue
            floc = max((st.end_lineno or st.lineno) - st.lineno + 1, 2)
            step = ('inline-forwarder', abs_path, fname)
            if step in seen_steps: continue
            seen_steps.add(step)
            rows.append(_CollapseRow(f'{rel}:{st.lineno}', -floc, 0, abs_path, f'nra codemod inline-forwarder --root {index.root} {rel} {fname}', step, fqn, fname, extra={'method_name': fname, 'target_method': ''}))
    # 2. Class pass-through methods, @classmethod, @staticmethod, attribute aliases, and @property aliases
    ast_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
    for cr in index.classes_by_fqn.values():
        if '.' in cr.local_qualname or _class_has_opaque_external_base(index, cr): continue
        if any(_base_tail(rb) == 'Protocol' for rb in cr.raw_bases): continue
        ap = str(index.module_source_path(cr.owner_module))
        rel = index.relpath(ap)
        if subtrees and not matches_subtrees(rel, subtrees): continue
        if not (cn := _lookup_class_ast_node(ap, cr, ast_cache)[1]): continue
        subs = index.all_subclasses(cr.fqn)
        sub_mro_members: set[str] = set()
        for s in subs:
            for af in index.c3_mro(s.fqn):
                if af != cr.fqn and (ar := index.classes_by_fqn.get(af)) is not None:
                    for m in ar.members: sub_mro_members.add(m[0])
        for st in cn.body:
            if not isinstance(st, FunctionDefinitionNode): continue
            mname = st.name
            if mname.startswith('__') or mname in sub_mro_members: continue
            if (cr.fqn, mname) in sib_over: continue
            if index.method_owner(cr.fqn, mname, skip_self=True) is not None: continue
            if not _is_inlinable_method_forwarder_ast(st): continue
            mloc = max((st.end_lineno or st.lineno) - st.lineno + 1, 2)
            step = ('inline-forwarder', ap, cr.local_qualname, mname)
            if step in seen_steps: continue
            seen_steps.add(step)
            rows.append(_CollapseRow(f'{rel}:{st.lineno}', -mloc, 0, ap, f'nra codemod inline-forwarder --root {index.root} {rel} {cr.local_qualname} {mname}', step, cr.fqn, cr.local_qualname, extra={'method_name': mname, 'target_method': ''}))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.cls_fqn, str(r.extra['method_name'])))
    return rows


def _forwarder_target_spec(row: _CollapseRow) -> str:
    qual = f"{row.local_qualname}.{row.extra['method_name']}" if len(row.step) == 4 else row.local_qualname
    return f'{row.file_path}:{qual}'


def _find_indirection_chain_collapses(
    ctx: _LeverageContext,
    subtrees: Sequence[str],
    *,
    dropped: frozenset[str] = frozenset(),
) -> tuple[list[ContractibleChain], frozenset[str]]:
    report = IndirectionGraph.analyze(
        ctx.index,
        subtrees=subtrees,
        siblings=ctx.siblings,
        parsed_modules_by_path=ctx.parsed_modules_by_path(),
        module_context_cache=ctx.indirection_module_cache,
    )
    chains: list[ContractibleChain] = []
    covered: set[str] = set()
    for chain in report.contractible_chains:
        root = chain.root
        root_spec = f'{root.file_path}:{root.local_qualname}'
        cls_spec = f"{root.file_path}:{root.local_qualname.rsplit('.', 1)[0]}" if '.' in root.local_qualname else ''
        if root_spec in dropped or (cls_spec and cls_spec in dropped):
            continue
        chains.append(chain)
        for node in chain.nodes:
            covered.add(f'{node.file_path}:{node.local_qualname}')
    return (chains, frozenset(covered))


def _subpackage_key(rel_path: str) -> str:
    if not (clean := rel_path.split(':', 1)[0].strip().lstrip('./')) or clean.startswith('/') or not (parts := [p for p in Path(clean).parts if p not in ('', '.')]): return ''
    if parts[-1].endswith('.py'): parts = parts[:-1]
    return Path(clean).stem if not parts else '/'.join(parts[:3]) if parts[0] == 'src' and len(parts) >= 3 else '/'.join(parts[:2]) if len(parts) >= 2 else parts[0]


def _collect_family_tax_and_bypasses(index: RepositoryQueryIndex, subtrees: Sequence[str]) -> tuple[list[BypassRoot], list[ArchitecturalGeneratorRow]]:
    roots: list[BypassRoot] = []
    fam_gens: list[ArchitecturalGeneratorRow] = []
    nom_cache: dict[str, tuple[bool, bool]] = {}
    def _nom_use(rec: QueryClassRecord) -> tuple[bool, bool]:
        if (hit := nom_cache.get(rec.fqn)) is not None: return hit
        strict = ext = bool(index.all_subclasses(rec.fqn))
        sp = str(index.module_source_path(rec.owner_module))
        for rp, rl, _, role, _ in index.references_to(rec.fqn, short_name=''):
            if rp == sp and rec.start_line <= rl <= rec.stop_line: continue
            if role in {'type_test', 'base'}: strict = ext = True; break
            if rp != sp and role == 'reference': ext = True
        res = nom_cache[rec.fqn] = (strict, ext)
        return res
    for cr in index.classes_by_fqn.values():
        if len((subs := index.all_subclasses(cr.fqn))) < 3: continue
        scoped = [s for s in subs if not subtrees or matches_subtrees(index.relpath(index.module_source_path(s.owner_module)), subtrees)]
        if len(scoped) < 3: continue
        tloc = thin_n = thin_loc = zn_n = zn_loc = nc_n = sn_n = zm_n = sf_n = 0
        shapes: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
        digests: Counter[tuple[str, str]] = Counter()
        for s in scoped:
            sloc = max(s.stop_line - s.start_line + 1, 1)
            tloc += sloc
            pf = tuple(sorted(str(m[0]) for m in s.members if not m[5] and not str(m[0]).startswith('_')))
            ndm = tuple(sorted(str(m[0]) for m in s.members if m[5] and not (str(m[0]).startswith('__') and str(m[0]).endswith('__'))))
            shapes[pf, ndm] += 1
            if not ndm:
                zm_n += 1
                if len(pf) == 1: sf_n += 1
            strict, ext = _nom_use(s)
            if strict: sn_n += 1
            if sloc <= _THIN_LEAF_MAX_LOC and len(ndm) <= 1:
                thin_n += 1; thin_loc += sloc
                if ext: nc_n += 1
                else: zn_n += 1; zn_loc += sloc
            for mn, dg in s.method_digests: digests[mn, dg] += 1
        dups = sum(c - 1 for c in digests.values() if c > 1)
        ushapes = len(shapes)
        q_quot = len(scoped) >= 10 and zm_n >= 6 and ushapes <= int(len(scoped) * 0.55)
        if (zn_n >= 6 and zn_loc >= 120) or dups >= 4 or q_quot or (len(scoped) >= 8 and sf_n >= 6):
            parts = [f'{len(scoped)} subclasses', f'{tloc}L total', f'{ushapes} shapes', f'{zm_n} zero-method', f'{thin_n} thin <={_THIN_LEAF_MAX_LOC}L = {thin_loc}L ({zn_n} = {zn_loc}L w/ 0 ext nominal use [{100 * zn_n // thin_n}%], {sn_n} strict type-tested/subclassed)' if thin_n else f'0 thin <={_THIN_LEAF_MAX_LOC}L ({sn_n} strict type-tested/subclassed)']
            if dups: parts.append(f'{dups} dup method copies')
            fam_gens.append(ArchitecturalGeneratorRow('class_family', cr.fqn, max(zn_loc, dups * 8, zm_n * 6 if q_quot else 0), max(zn_n, zm_n), len(scoped), ', '.join(parts), MroQueryVerb.example_command(targets=(cr.fqn,), root_override=str(index.root)), zn_n, zn_loc, nc_n, sn_n, _propose_family_design(cr.fqn, subclass_count=len(scoped), thin_leaf_count=thin_n, zero_nominal_leaf_count=zn_n, zero_nominal_leaf_loc=zn_loc, nominal_contract_leaf_count=nc_n, dup_method_copies=dups, strict_nominal_leaf_count=sn_n, zero_method_count=zm_n, single_field_count=sf_n, unique_shape_count=ushapes, is_registry_generator=bool(cr.is_nominal_family or cr.subclass_hook_computes or cr.family_key_spec))))
        leaves = [BypassLeaf(sub.fqn, f'{rel}:{sub.start_line}', byp) for sub, _, _, _, byp in MroQueryVerb._build_subclass_tree_rows(index, cr.fqn, subs) if byp for rel in (index.relpath(index.module_source_path(sub.owner_module)),) if not subtrees or matches_subtrees(rel, subtrees)]
        if leaves:
            roots.append(BypassRoot(cr.fqn, tuple(leaves), len(scoped), tloc, thin_n, thin_loc, dups, zn_n, zn_loc, nc_n, sn_n))
    roots.sort(key=lambda r: (-len(r.leaves), -r.zero_nominal_leaf_loc, r.base))
    fam_gens.sort(key=lambda r: (-r.estimated_loc, -r.class_count, r.label))
    deduped: list[ArchitecturalGeneratorRow] = []
    kept_sets: list[frozenset[str]] = []
    for row in fam_gens:
        sset = frozenset(s.fqn for s in index.all_subclasses(row.label))
        if any(len(sset & ex) >= 0.85 * min(len(sset), len(ex)) for ex in kept_sets if sset and ex): continue
        deduped.append(row); kept_sets.append(sset)
    return (roots, deduped)


def _build_architectural_generators(index: RepositoryQueryIndex, collapse_items: Sequence[NetNegativeCollapseItem], dto_overlaps: Sequence[DtoOverlapCluster], method_clusters: Sequence[_ParallelMethodCluster], motif_clusters: Sequence[_MotifClusterRow], family_generators: Sequence[ArchitecturalGeneratorRow], subtrees: Sequence[str] = ()) -> list[ArchitecturalGeneratorRow]:
    sub_loc: Counter[str] = Counter()
    sub_items: Counter[str] = Counter()
    sub_cls: Counter[str] = Counter()
    sub_kinds: dict[str, Counter[str]] = defaultdict(Counter)
    for item in collapse_items:
        if item.kind in _SUBSYSTEM_ROLLUP_KINDS and (pkg := _subpackage_key(item.location)) and (loc := max(-item.estimated_net_loc, 0)) > 0:
            sub_loc[pkg] += loc; sub_items[pkg] += 1; sub_cls[pkg] += max(-item.net_classes, 0); sub_kinds[pkg][item.kind] += 1
    pair_loc: Counter[tuple[str, str]] = Counter()
    pair_items: Counter[tuple[str, str]] = Counter()
    pair_kinds: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    def _rec_pair(kind: str, loc: int, paths: Sequence[str]) -> None:
        if loc <= 0 or len((pkgs := sorted({pk for p in paths if (pk := _subpackage_key(p))})[:3])) < 2: return
        for i in range(len(pkgs)):
            for j in range(i + 1, len(pkgs)):
                pair = (pkgs[i], pkgs[j])
                pair_loc[pair] += loc; pair_items[pair] += 1; pair_kinds[pair][kind] += 1
    for dto in dto_overlaps: _rec_pair('dto_overlap', dto.estimated_removable_loc, [index.relpath(index.module_source_path(r.owner_module)) for f in dto.classes if (r := index.classes_by_fqn.get(f)) is not None])
    for mc in method_clusters: _rec_pair('unrooted_contract', mc.estimated_removable_loc, [loc for _, loc in mc.members])
    for mf in motif_clusters: _rec_pair('motif', mf.estimated_removable_loc, [loc for _, loc, _ in mf.members])
    rows = list(family_generators)
    # Parallel hierarchy generators
    elig = [(g.label, frozenset(s.fqn for s in subs), subs) for g in family_generators if len((subs := index.all_subclasses(g.label))) >= 5]
    def _stem(sn: str) -> str: return next((sn[:-len(sf)] for sf in _PARALLEL_CONCEPT_SUFFIXES if sn.endswith(sf) and len(sn) - len(sf) >= 4), sn)
    for i in range(len(elig)):
        fa, sa, subsa = elig[i]
        for j in range(i + 1, len(elig)):
            fb, sb, subsb = elig[j]
            oa, ob = [s for s in subsa if s.fqn not in sb], [s for s in subsb if s.fqn not in sa]
            sta, stb = {_stem(s.short_name): s for s in oa}, {_stem(s.short_name): s for s in ob}
            if len((sh := sorted(set(sta) & set(stb)))) < 5: continue
            mloc = min(sum(max(sta[st].stop_line - sta[st].start_line + 1, 1) for st in sh), sum(max(stb[st].stop_line - stb[st].start_line + 1, 1) for st in sh))
            if mloc < 60: continue
            conf = round(min(0.92, 0.5 + 0.3 * min(1.0, len(sh) / max(min(len(oa), len(ob)), 1)) + 0.12 * min(1.0, len(sh) / 20.0)), 2)
            rows.append(ArchitecturalGeneratorRow('parallel_hierarchy', f'{fa} <-> {fb}', mloc, len(sh), len(sh) * 2, f"{len(sh)} paired concepts across disjoint families (examples: {', '.join(sh[:4])})", MroQueryVerb.example_command(targets=(fa, fb), root_override=str(index.root)), proposed_design=DesignProposal('collapse_parallel_hierarchy', conf, f"unify {len(sh)} parallel concepts mirrored across {fa.rsplit('.', 1)[-1]} and {fb.rsplit('.', 1)[-1]} (~{mloc}L) into one declarative spec")))
    # MRO spine generators
    by_root: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for fqn, rec in index.classes_by_fqn.items():
        if subtrees and not matches_subtrees(index.relpath(index.module_source_path(rec.owner_module)), subtrees) or not (lb := [b for b in rec.resolved_bases if b in index.classes_by_fqn]) or not (dsubs := index.direct_subclasses.get(fqn, ())): continue
        has_ndm = any(m[5] and not (str(m[0]).startswith('__') and str(m[0]).endswith('__')) for m in rec.members)
        has_pf = any(not m[5] and not str(m[0]).startswith('_') for m in rec.members)
        if (has_ndm or has_pf) and len(dsubs) != 1: continue
        own_p = str(index.module_source_path(rec.owner_module))
        if any(role in {'type_test', 'call'} or (rp != own_p and role == 'reference') for rp, rl, _, role, _ in index.references_to(fqn, short_name='') if not (rp == own_p and rec.start_line <= rl <= rec.stop_line)): continue
        cur, seen = lb[0], {fqn}
        while cur in index.classes_by_fqn and cur not in seen:
            seen.add(cur)
            if not (nlb := [b for b in index.classes_by_fqn[cur].resolved_bases if b in index.classes_by_fqn]): break
            cur = nlb[0]
        by_root[cur].append((fqn, max(rec.stop_line - rec.start_line + 1, 1)))
    for rfqn, items in by_root.items():
        tloc = sum(loc for _, loc in items)
        if len(items) < 3 or tloc < 40: continue
        conf = round(min(0.92, 0.55 + 0.25 * min(1.0, len(items) / 15.0) + 0.12 * min(1.0, tloc / 300.0)), 2)
        rows.append(ArchitecturalGeneratorRow('mro_spine', rfqn, tloc, len(items), len(items), f"{len(items)} pass-through/single-child intermediate bases (~{tloc}L; examples: {', '.join(f.rsplit('.', 1)[-1] for f, _ in items[:4])})", MroQueryVerb.example_command(targets=(rfqn,), root_override=str(index.root)), proposed_design=DesignProposal('contract_mro_spine', conf, f"contract {len(items)} unreferenced pass-through intermediate bases under {rfqn.rsplit('.', 1)[-1]} (~{tloc}L) into direct inheritance")))
    for pkg, loc in sub_loc.items():
        if loc >= 150 and (sub_items[pkg] >= 2 or loc >= 200):
            rows.append(ArchitecturalGeneratorRow('subsystem', pkg, loc, sub_items[pkg], sub_cls[pkg], f"{sub_items[pkg]} targets: {', '.join(f'{c} {k}' for k, c in sub_kinds[pkg].most_common(4))}", ParallelPathsQueryVerb.example_command(root_override=str(index.root), in_subtrees=(pkg,))))
    for (pa, pb), loc in pair_loc.items():
        if loc >= 100 and pair_items[pa, pb] >= 2:
            rows.append(ArchitecturalGeneratorRow('cross_layer', f'{pa} <-> {pb}', loc, pair_items[pa, pb], 0, f"{pair_items[pa, pb]} clusters: {', '.join(f'{c} {k}' for k, c in pair_kinds[pa, pb].most_common(4))}", ParallelPathsQueryVerb.example_command(root_override=str(index.root), in_subtrees=(pa, pb))))
    rows.sort(key=lambda r: (-r.estimated_loc, -r.class_count, r.label))
    return rows


def _suggest_zoom_out_root(root: Path, subtrees: Sequence[str]) -> Path | None:
    resolved = root.resolve()
    if subtrees: return resolved
    cand: Path | None = None
    cur = resolved
    for _ in range(4):
        if (parent := cur.parent) == cur: break
        has_repo = (parent / '.git').exists() or (parent / 'pyproject.toml').exists()
        is_pkg, is_src = (parent / '__init__.py').is_file(), parent.name == 'src'
        if is_pkg or is_src: cand = parent
        if has_repo:
            if cand is None and (sd := parent / 'src').is_dir() and sd != resolved: cand = sd
            break
        if not (is_pkg or is_src): break
        cur = parent
    return cand


def _dest_imports_source_cleanly(dest_tree: ast.Module, *, dest_module: str, dest_is_package_init: bool, source_module: str, moved_names: frozenset[str]) -> bool:
    top_ids: set[int] = set()
    for stmt in dest_tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)): top_ids.add(id(stmt))
        elif isinstance(stmt, ast.If) and _is_type_checking_guard(stmt): top_ids.update(id(c) for c in stmt.body if isinstance(c, (ast.Import, ast.ImportFrom)))
    parts = tuple(dest_module.split('.'))
    pkg_parts = parts if dest_is_package_init else parts[:-1]
    src_pkg, _, src_leaf = source_module.rpartition('.')
    saw = False
    for node in ast.walk(dest_tree):
        if isinstance(node, ast.Import):
            if any(a.name == source_module or a.name.startswith(f'{source_module}.') for a in node.names): return False
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0: resolved = node.module or ''
            else:
                if (up := node.level - 1) > len(pkg_parts): continue
                base = pkg_parts[:len(pkg_parts) - up] if up else pkg_parts
                resolved = '.'.join((*base, node.module)) if node.module else '.'.join(base)
            if resolved == src_pkg and any(a.name == src_leaf for a in node.names): return False
            if resolved != source_module: continue
            if id(node) not in top_ids or any(a.name == '*' or a.name not in moved_names or (a.asname and a.asname != a.name) for a in node.names): return False
            saw = True
    return saw


def _find_dead_and_thin_modules(ctx: _LeverageContext, subtrees: Sequence[str], *, want_dead: bool, want_thin: bool, max_thin_lines: int = _THIN_MODULE_MAX_LINES, max_thin_symbols: int = _THIN_MODULE_MAX_SYMBOLS, allow_internal: bool = False) -> tuple[list[_CollapseRow], list[_CollapseRow]]:
    if not want_dead and not want_thin: return ([], [])
    index = ctx.index
    mods_by_name = {m.import_name: m for m in index.modules}
    rt_imports = {m.import_name: frozenset(im for im in m.internal_imports if im != m.import_name) for m in index.modules}
    importers: dict[str, set[str]] = {m.import_name: set() for m in index.modules}
    for m in index.modules:
        for im in m.all_internal_imports:
            if im != m.import_name and im in importers: importers[im].add(m.import_name)
        for em, enames, _, _ in m.import_edges:
            if em != m.import_name and em in importers: importers[em].add(m.import_name)
            for n in enames:
                if (cand := f'{em}.{n}' if em else n) != m.import_name and cand in importers: importers[cand].add(m.import_name)
    sib_imp = {t for s in ctx.siblings for sm in s.modules for em, enames, _, _ in sm.import_edges for t in (em, *(f'{em}.{n}' for n in enames if em))}
    entry_pts = ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
    test_col = TestCollection.declared_for(index.root)
    dead_pre: list[QueryModuleRecord] = []
    thin_pre: list[tuple[QueryModuleRecord, QueryModuleRecord]] = []
    for m in index.modules:
        if m.import_name in sib_imp: continue
        rel = index.relpath(m.source_path)
        if subtrees and not matches_subtrees(rel, subtrees) or is_package_entry_path(m.source_path) or test_col.collects(m.source_path): continue
        imps = importers[m.import_name]
        if want_dead and not imps:
            norm = rel.replace('\\', '/').lstrip('./')
            parts = norm.split('/')
            excl = (parts[-1] in _DEFAULT_DEAD_MODULE_BUILD_HOOKS or (len(parts) > 1 and parts[0] in _DEFAULT_DEAD_MODULE_NON_PROD_DIRS)) and not any((s := rs.replace('\\', '/').strip('./')) and (norm == s or norm.startswith(f'{s}/')) for rs in subtrees)
            if not entry_pts.protects(m.import_name) and not excl: dead_pre.append(m)
        elif want_thin and len(imps) == 1:
            if (entry_pts.protects_entry_point(m.import_name) if allow_internal else entry_pts.protects(m.import_name)) or (dm := mods_by_name.get(next(iter(imps)))) is None or is_package_entry_path(dm.source_path): continue
            if (ts := [s for s in m.symbols if '.' not in s.local_qualname]) and (max_thin_symbols <= 0 or len(ts) <= max_thin_symbols): thin_pre.append((m, dm))
    walk_roots: set[PackageWalkRoot] = set()
    dead_names = {m.import_name for m in dead_pre}
    rpref = f'{index.root.name}.' if index.root.name else ''
    pref_to_dead = {f'{rpref}{n}': n for n in dead_names if rpref and not n.startswith(rpref)}
    mentioned: set[str] = set()
    dyn_named: set[str] = set()
    reached_paths: set[str] = set()
    if dead_pre or thin_pre:
        fneedles: set[str] = set()
        dneedles: dict[str, tuple[str, str, str]] = {}
        for m in (*dead_pre, *(m for m, _ in thin_pre)):
            p = Path(m.source_path)
            if p.name: fneedles.add(p.name)
            for par in p.parents:
                if par == index.root or not par.is_relative_to(index.root): break
                if par.name and (ps := str(par)) not in dneedles: dneedles[ps] = (f'{ps}/', f'{par.name}/', f'/{par.name}')
        fneed_t, dneed_t = tuple(sorted(fneedles)), tuple((k, *v) for k, v in sorted(dneedles.items()))
        fcache_dir = InstalledModule.current_family_cache_dir()
        seen_paths: set[str] = set()
        for other in (*(m for m in index.modules), *(m for s in ctx.siblings for m in s.modules)):
            if other.source_path in seen_paths: continue
            seen_paths.add(other.source_path)
            if (otext := _read_module_text_safe(other.source_path)) is None: continue
            for cn in tuple(dead_names - mentioned):
                if other.import_name != cn and cn in otext: mentioned.add(cn)
            for pn, cn in pref_to_dead.items():
                if cn not in mentioned and pn in otext: mentioned.add(cn)
            has_dyn = ModuleReferenceFamily.has_dynamic_import_marker(otext)
            has_path = '.py' in otext and any(n in otext for n in fneed_t)
            if not has_path and '/' in otext:
                odir = other.source_path.rpartition('/')[0]
                has_path = any(odir != ps and not odir.startswith(psl) and (sa in otext or sb in otext) for ps, psl, sa, sb in dneed_t)
            if has_dyn or has_path or any(k in otext for k in ('discovery_package', 'walk_packages', 'iter_modules')):
                cc = CollectedFamilyCacheContext.from_source(path=(op := Path(other.source_path)), module_name=other.import_name, source=otext, family_cache_dir=fcache_dir)
                if (rfacts := cc.load_items(ModuleReferenceFamily)) is None:
                    if (pp := _parse_module_source_safe(other.source_path)) is None: continue
                    rfacts = tuple(ModuleReferenceFamily.collect(ParsedModule(path=op, module_name=other.import_name, module=pp[1], source=otext)))
                    cc.store_items(ModuleReferenceFamily, rfacts)
                for facts in rfacts:
                    if has_dyn:
                        for nm in facts.named:
                            if nm != other.import_name:
                                dyn_named.add(nm); mentioned.add(nm)
                                if rpref and nm.startswith(rpref): dyn_named.add(nm[len(rpref):]); mentioned.add(nm[len(rpref):])
                    if has_path and facts.paths: reached_paths.update(facts.reached_files())
                    for r in facts.enumerated:
                        walk_roots.add(r)
                        if (st := r.package.lstrip('.')) and st != r.package: walk_roots.add(PackageWalkRoot(package=st, recursive=r.recursive))
        if walk_roots or reached_paths:
            for c in dead_pre:
                if c.import_name not in mentioned and (is_file_path_reached(c.source_path, reached_paths, stop_at=index.root) or any(wr.walks(c.import_name) or wr.walks_file_path(c.source_path) for wr in walk_roots)):
                    mentioned.add(c.import_name)
    dead_rows: list[_CollapseRow] = []
    for m in dead_pre:
        if m.import_name in mentioned or (pp := _parse_module_source_safe(m.source_path)) is None or any(ModuleReferenceFamily.is_main_guard(s) for s in pp[1].body) or (cls := _classify_module_tree(pp[1])).side_effect_lines: continue
        rel = index.relpath(m.source_path)
        verb = 'dissolve' if not cls.declarations else 'delete-dead-module'
        dead_rows.append(_CollapseRow(f'{rel}:1', -max(len(pp[0].splitlines()), 2), -len(m.classes), m.source_path, f'nra codemod {verb} --root {index.root} {rel}', (verb, m.source_path), module_name=m.import_name, extra={'verb': verb}))
    dead_rows.sort(key=lambda r: (r.estimated_net_loc, r.net_classes, r.module_name))
    thin_rows: list[_CollapseRow] = []
    hook_fqns: set[str] = set()
    if thin_pre:
        hcache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
        for cr in index.classes_by_fqn.values():
            if any(m[0] in CLASS_MODULE_IDENTITY_HOOKS and m[5] for m in cr.members) and (cn := _load_class_nodes_by_line(index.module_source_path(cr.owner_module), hcache)[1].get(cr.start_line)) is not None and class_def_module_identity_hook(cn) is not None:
                hook_fqns.add(cr.fqn)
    dest_cache: dict[str, tuple[str, ast.Module, _TopLevelStatementClassifier] | None] = {}
    for m, dm in thin_pre:
        if m.import_name in dyn_named or is_file_path_reached(m.source_path, reached_paths, stop_at=index.root) or any(wr.leaving_reason(m.import_name, dm.import_name) is not None for wr in walk_roots): continue
        if any(af.rsplit('.', 1)[-1] in MODULE_IDENTITY_BOUND_BASES or af in hook_fqns or ((ar := index.classes_by_fqn.get(af)) is not None and any(_base_tail(rb) in MODULE_IDENTITY_BOUND_BASES for rb in ar.raw_bases)) for cr in m.classes for af in index.c3_mro(cr.fqn)): continue
        if (ps := _parse_module_source_safe(m.source_path)) is None or (max_thin_lines > 0 and len(ps[0].splitlines()) > max_thin_lines) or any(ModuleReferenceFamily.is_main_guard(s) for s in ps[1].body) or (sc := _classify_module_tree(ps[1])).side_effect_lines or not sc.declarations or declarations_module_global_dependency(sc.declarations, same_package=m.import_name.rpartition('.')[0] == dm.import_name.rpartition('.')[0]) is not None or dm.import_name in m.internal_imports: continue
        if dm.source_path not in dest_cache:
            pd = _parse_module_source_safe(dm.source_path)
            dest_cache[dm.source_path] = None if pd is None else (pd[0], pd[1], _classify_module_tree(pd[1]))
        if (de := dest_cache[dm.source_path]) is None: continue
        if ('annotations' in sc.future_names and 'annotations' not in de[2].future_names) or (moved := frozenset(sc.declared_names)) & frozenset(de[2].declared_names) or not _dest_imports_source_cleanly(de[1], dest_module=dm.import_name, dest_is_package_init=is_package_entry_path(dm.source_path), source_module=m.import_name, moved_names=moved) or any(_module_reaches(rt_imports, im, dm.import_name, blocked_node=m.import_name) for im in rt_imports.get(m.import_name, ()) if im != dm.import_name): continue
        rsrc, rdst = index.relpath(m.source_path), index.relpath(dm.source_path)
        step = ('inline-thin-module', m.source_path, '--into', dm.source_path, *(('--allow-internal',) if allow_internal else ()))
        thin_rows.append(_CollapseRow(f'{rsrc}:1', -max(len(sc.runtime_imports) + 3, 4), 0, m.source_path, f"nra codemod inline-thin-module --root {index.root} {rsrc} --into {rdst}{(' --allow-internal' if allow_internal else '')}", step, module_name=m.import_name, extra={'dest_module': dm.import_name, 'dest_path': dm.source_path, 'symbol_count': len(moved), 'allow_internal': allow_internal}))
    thin_rows.sort(key=lambda r: (r.estimated_net_loc, int(r.extra['symbol_count']), r.module_name))  # type: ignore[arg-type]
    return (dead_rows, thin_rows)


def _has_wrapper_tower_seed(index: RepositoryQueryIndex) -> bool:
    tokens_by_fqn = {fqn: toks for fqn, cls in index.classes_by_fqn.items() if (toks := split_camel_tokens(cls.short_name))}
    by_norm: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for fqn, toks in tokens_by_fqn.items(): by_norm[tuple(t.lower() for t in toks)].add(fqn)
    children_by_fqn: dict[str, set[str]] = defaultdict(set)
    for fqn, cls in index.classes_by_fqn.items():
        for bfqn in cls.resolved_bases: children_by_fqn[bfqn].add(fqn)
    for fqn, cls in index.classes_by_fqn.items():
        if len(cls.raw_bases) != 1 or len(cls.resolved_bases) != 1: continue
        ctoks = tokens_by_fqn.get(fqn)
        if not ctoks: continue
        curr_fqn, curr_cls, curr_toks = fqn, cls, ctoks
        visited = {fqn}
        layers: list[str] = []
        spans: list[tuple[str, ...]] = []
        while len(curr_cls.raw_bases) == 1 and len(curr_cls.resolved_bases) == 1:
            pfqn = curr_cls.resolved_bases[0]
            if pfqn in visited or (pcls := index.classes_by_fqn.get(pfqn)) is None or (ptoks := tokens_by_fqn.get(pfqn)) is None: break
            p_len, c_len = len(ptoks), len(curr_toks)
            if c_len <= p_len: break
            p_norm, c_norm = tuple(t.lower() for t in ptoks), tuple(t.lower() for t in curr_toks)
            span = curr_toks[:c_len - p_len] if c_norm[-p_len:] == p_norm else curr_toks[p_len:] if c_norm[:p_len] == p_norm else None
            if span is None: break
            layers.append(curr_fqn)
            spans.append(span)
            visited.add(pfqn)
            curr_fqn, curr_cls, curr_toks = pfqn, pcls, ptoks
        if len(spans) >= 2 and all(children_by_fqn.get(layers[i], set()) <= {layers[i - 1]} for i in range(1, len(layers))) and all(bool(by_norm.get(tuple(t.lower() for t in sp), set()) - visited) for sp in spans):
            return True
    return False


def _find_wrapper_tower_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    if not _has_wrapper_tower_seed(index): return []
    projs: list[CompactModuleClassProjection] = []
    fcache = InstalledModule.current_family_cache_dir()
    for m in index.modules:
        sp = Path(index.module_source_path(m.import_name))
        src = index.module_source_snapshot(m.import_name).source_text.text
        cc = CollectedFamilyCacheContext.from_source(path=sp, module_name=m.import_name, source=src, family_cache_dir=fcache)
        if (mp := cc.load_items(CompactModuleClassProjectionFamily)) is None:
            if (pp := _parse_module_source_safe(sp)) is None: continue
            mp = tuple(CompactModuleClassProjectionFamily.collect(ParsedModule(path=sp, module_name=m.import_name, module=pp[1], source=src)))
            cc.store_items(CompactModuleClassProjectionFamily, mp)
        projs.extend(mp)
    if not projs: return []
    cidx = build_compact_class_family_index(repository_settled_projections(tuple(projs)))
    verdicts = ClassOverlapVerdicts(tuple(projs), cidx)
    rows: list[_CollapseRow] = []
    for cand in find_wrapper_tower_candidates(cidx, class_uses=verdicts.uses, declared_c3=verdicts):
        if not cand.leaf.class_header_is_reconstructible or any(not i.class_header_is_reconstructible for i in cand.intermediate_wrappers): continue
        rel = index.relpath(cand.leaf.file_path)
        if subtrees and not matches_subtrees(rel, subtrees) or any(i.symbol in ctx.sib_fqns or i.simple_name in ctx.sib_names for i in cand.intermediate_wrappers): continue
        dspecs = tuple(f'{index.relpath(i.file_path)}:{i.qualname}' for i in cand.intermediate_wrappers)
        fbases = tuple(s.rsplit('.', 1)[-1] for s in cand.flat_base_symbols)
        rows.append(_CollapseRow(f'{rel}:{cand.leaf.line}', -cand.estimated_loc_saved, -len(cand.intermediate_wrappers), rel, f'nra codemod collapse-wrapper-tower --root {index.root} {rel} {cand.leaf.qualname}', ('collapse-wrapper-tower', rel, cand.leaf.qualname), cand.leaf.symbol, cand.leaf.qualname, extra={'root_base_name': cand.base.simple_name, 'intermediate_names': tuple(i.simple_name for i in cand.intermediate_wrappers), 'flat_base_names': fbases, 'deleted_class_specs': dspecs}))
    rows.sort(key=lambda r: (r.estimated_net_loc, r.net_classes, r.location))
    return rows


def _find_single_caller_wrapper_collapses(ctx: _LeverageContext, subtrees: Sequence[str]) -> list[_CollapseRow]:
    index = ctx.index
    ctors_by_fqn: dict[str, list[tuple[str, str, int]]] = {}
    for m in index.modules:
        for r in m.constructions: ctors_by_fqn.setdefault(r[0], []).append((m.import_name, r[1], r[2]))
    calls_by_short: dict[str, list[tuple[str, str, int]]] = {}
    for path, calls in index.call_sites_by_path.items():
        if (mn := ctx.mod_name_by_path.get(str(path), '')):
            for leaf, _, ln, sc, _, _ in calls:
                if leaf and leaf[0].isupper(): calls_by_short.setdefault(leaf, []).append((mn, sc, ln))
    refs_by_fqn: dict[str, list[tuple[str, int, str, str]]] = {}
    for path, refs in index.references_by_path.items():
        for sf, ln, sc, k, _ in refs:
            if k != 'import': refs_by_fqn.setdefault(sf, []).append((str(path), ln, sc, k))
    top_cache: dict[str, tuple[ast.Module, dict[int, ast.ClassDef]] | None] = {}
    def _pfile(ps: str) -> tuple[ast.Module, dict[int, ast.ClassDef]] | None:
        if ps in top_cache: return top_cache[ps]
        pp = _parse_module_source_safe(ps)
        res = top_cache[ps] = None if pp is None else (pp[1], top_level_class_defs_by_line(pp[1]))
        return res
    rows: list[_CollapseRow] = []
    for c in index.classes_by_fqn.values():
        if _class_has_non_collapsible_ancestor(index, c) or c.is_abstract or index.all_subclasses(c.fqn) or any(_base_tail(b) not in ('object', 'Generic') for b in c.raw_bases) or c.fqn in ctx.sib_fqns or c.short_name in ctx.sib_names: continue
        wpath = str(index.module_source_path(c.owner_module))
        rel = index.relpath(wpath)
        if subtrees and not matches_subtrees(rel, subtrees) or not any(m[5] and m[0] not in ('__init__', '__post_init__', '__repr__', '__eq__', '__hash__') for m in c.members): continue
        imps = ctx.importers_by_fqn.get(c.fqn, set())
        allowed_m = imps | {c.owner_module}
        ctors = list(dict.fromkeys([*ctors_by_fqn.get(c.fqn, ()), *((mn, sc, ln) for mn, sc, ln in calls_by_short.get(c.short_name, ()) if mn in allowed_m and sc != c.fqn and not sc.startswith(f'{c.fqn}.'))]))
        if not ctors or len((cscopes := {(m, s) for m, s, _ in ctors})) != 1: continue
        cmod, cscope = next(iter(cscopes))
        if any(im != cmod for im in imps): continue
        cpath = str(index.module_source_path(cmod))
        ext_refs = [r for r in refs_by_fqn.get(c.fqn, ()) if r[2] != c.fqn and not r[2].startswith(f'{c.fqn}.')]
        if any(r[0] != cpath for r in ext_refs) or (wp := _pfile(wpath)) is None or (cp := _pfile(cpath)) is None or not (wn := wp[1].get(c.start_line) or _lookup_class_ast_node(wpath, c)[1]): continue
        clines = tuple(sorted({ln for _, _, ln in ctors}))
        if (screened := screen_single_caller_wrapper_candidate(wrapper_node=wn, wrapper_module_tree=wp[0], caller_tree=cp[0], caller_lines_of_calls=clines, wrapper_simple=c.short_name)) is None: continue
        if (needle_attr := screened.external_attr_needle()):
            if any(r[1] not in clines for r in ext_refs): continue
            needle = f'.{needle_attr}'
            if any((mp := str(index.module_source_path(m.import_name))) != cpath and (mt := _read_module_text_safe(mp)) is not None and needle in mt and (pp := _parse_module_source_safe(mp)) is not None and any(isinstance(n, ast.Attribute) and n.attr == needle_attr for n in ast.walk(pp[1])) for m in index.modules): continue
        same = c.owner_module == cmod
        cloc = max(c.stop_line - c.start_line + 1, 1)
        rows.append(_CollapseRow(f'{rel}:{c.start_line}', -min(max(cloc // 6, 4), 18), -1, wpath, f'nra codemod collapse-single-caller-wrapper --root {index.root} {rel} {c.local_qualname}', ('collapse-single-caller-wrapper', wpath, c.local_qualname), c.fqn, c.local_qualname, extra={'caller_scope': cscope, 'collapse_mode': screened.mode_name, 'class_loc': cloc, 'confidence_bonus': screened.confidence_bonus(same_file=same), 'same_file': same}))
    rows.sort(key=lambda r: (0 if r.extra['same_file'] else 1, r.estimated_net_loc, -int(r.extra['class_loc']), r.cls_fqn))  # type: ignore[arg-type]
    return rows


def _find_shadow_enum_strategy_collapses(index: RepositoryQueryIndex, subtrees: Sequence[str]) -> list[_CollapseRow]:
    enums_by_mod: dict[str, dict[str, tuple[QueryClassRecord, frozenset[str]]]] = {}
    for c in index.classes_by_fqn.values():
        if any(_base_tail(rb) in _SHADOW_ENUM_BASE_NAMES for rb in c.raw_bases) and len((mns := frozenset(m[0] for m in c.members if m[1] in ('attr', 'field') and not m[0].startswith('_')))) >= 2:
            enums_by_mod.setdefault(c.owner_module, {})[c.local_qualname] = (c, mns)
    if not enums_by_mod: return []
    descs: dict[str, list[QueryClassRecord]] = {}
    for c in index.classes_by_fqn.values():
        for af in index.c3_mro(c.fqn)[1:]:
            if af in index.classes_by_fqn: descs.setdefault(af, []).append(c)
    cands: list[tuple[_CollapseRow, frozenset[str], int]] = []
    for bfqn, dlist in descs.items():
        base = index.classes_by_fqn[bfqn]
        if '.' in base.local_qualname or not (menums := enums_by_mod.get(base.owner_module)) or base.local_qualname in menums: continue
        sp = str(index.module_source_path(base.owner_module))
        rel = index.relpath(sp)
        if subtrees and not matches_subtrees(rel, subtrees) or any(_base_tail(rb) not in _SHADOW_ENUM_ALLOWED_ROOT_BASES for rb in base.raw_bases) or any(d.owner_module != base.owner_module for d in dlist): continue
        leaves = [d for d in dlist if not descs.get(d.fqn) and not d.is_abstract]
        if len(leaves) < 2 or any(r.dataclass_fields or any(m[0] in ('__init__', '__new__', '__post_init__') for m in r.members) for r in (base, *dlist)): continue
        if (pp := _parse_module_source_safe(sp)) is None or ((ea := _module_all_exported_names(pp[1])) and any(r.local_qualname in ea for r in (base, *dlist))): continue
        elookup = {q: q for q in menums}
        bindings: dict[tuple[str, str], set[str]] = {}
        for lf in leaves:
            if (ln := _lookup_class_ast_node(sp, lf)[1]):
                for an, eq, mn in extract_enum_key_bindings_from_class_node(ln, elookup):
                    if mn in menums[eq][1]: bindings.setdefault((an, eq), set()).add(mn)
        lf_set = frozenset(l.fqn for l in leaves)
        for (an, eq), members in bindings.items():
            tot = len(menums[eq][1])
            if len(members) != len(leaves) or (len(leaves) != tot and not (tot >= 3 and len(leaves) == tot - 1)): continue
            drecs = (base, *dlist)
            est = max(sum(max(r.line_span[1] - r.line_span[0] + 1, 3) for r in drecs) // 2, len(drecs) * 6)
            dspecs = tuple(f'{sp}:{r.local_qualname}' for r in drecs)
            cands.append((_CollapseRow(f'{rel}:{base.start_line}', -est, -len(drecs), sp, f'nra codemod collapse-shadow-enum-strategy --root {index.root} {rel} {base.local_qualname}', ('collapse-shadow-enum-strategy', sp, base.local_qualname), base.fqn, base.local_qualname, extra={'enum_qualname': eq, 'key_attribute': an, 'leaf_count': len(leaves), 'total_enum_members': tot, 'deleted_class_specs': dspecs}), lf_set, len(index.c3_mro(bfqn))))
    if not cands: return []
    by_exact: dict[tuple[frozenset[str], str, str], list[tuple[_CollapseRow, frozenset[str], int]]] = {}
    for item in cands: by_exact.setdefault((item[1], str(item[0].extra['key_attribute']), str(item[0].extra['enum_qualname'])), []).append(item)
    dedup = [min(g, key=lambda it: (it[2], it[0].cls_fqn)) for g in by_exact.values()]
    rows = [r for r, ls, _ in dedup if not any(o is not r and o.extra['key_attribute'] == r.extra['key_attribute'] and o.extra['enum_qualname'] == r.extra['enum_qualname'] and ls < ols for o, ols, _ in dedup)]
    rows.sort(key=lambda r: (r.net_classes, r.estimated_net_loc, r.cls_fqn))
    return rows


def _parse_chain_verbs(raw_verbs: str, *, fast_only: bool, raw_exclude_verbs: str = '') -> frozenset[str] | None:
    if fast_only: selected = set(_FAST_CHAIN_VERBS)
    elif raw_verbs.strip():
        req = frozenset(p.strip() for p in raw_verbs.split(',') if p.strip())
        if (unk := sorted(req - _ALL_CHAIN_VERBS)): raise ValueError(f"unknown --verbs value(s): {', '.join(unk)} (valid: {', '.join(sorted(_ALL_CHAIN_VERBS))})")
        selected = set(req)
    else:
        if not raw_exclude_verbs.strip(): return None
        selected = set(_ALL_CHAIN_VERBS)
    if raw_exclude_verbs.strip():
        excl = frozenset(p.strip() for p in raw_exclude_verbs.split(',') if p.strip())
        if (unk := sorted(excl - _ALL_CHAIN_VERBS)): raise ValueError(f"unknown --exclude-verbs/--exclude-ops value(s): {', '.join(unk)} (valid: {', '.join(sorted(_ALL_CHAIN_VERBS))})")
        selected.difference_update(excl)
    return frozenset(selected)



@dataclass(frozen=True)
class ClassDenominatorLedger(QueryPayload):
    """AR-1 Denominator Conservation Ledger: partitions 100% of in-scope indexed classes with zero silent drops."""

    total_indexed_classes: int
    explicit_class_defs: int
    dynamic_factory_classes: int
    targeted_for_deletion: int
    active_family_owners: int
    protected_boundary_or_sibling: int
    irreducible_single_authorities: int
    uncollapsed_multi_leaf_gaps: int
    sum_verified: bool
    top_uncollapsed_bases: tuple[tuple[str, int], ...]

    @classmethod
    def build(
        cls,
        ctx: _LeverageContext,
        subtrees: Sequence[str],
        steps: Sequence[Sequence[str]],
    ) -> ClassDenominatorLedger:
        index = ctx.index
        entry_points = ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
        in_scope: list[QueryClassRecord] = []
        spec_to_fqn: dict[str, str] = {}
        for crec in index.classes_by_fqn.values():
            abs_p = str(index.module_source_path(crec.owner_module))
            rel_p = index.relpath(abs_p)
            if subtrees and not matches_subtrees(rel_p, subtrees):
                continue
            in_scope.append(crec)
            spec_to_fqn[f'{abs_p}:{crec.local_qualname}'] = crec.fqn

        targeted_fqns: set[str] = set()
        owner_fqns: set[str] = set()
        family_verbs = frozenset({
            'factor-cartesian-family',
            'collapse-family-to-spec-table',
            'collapse-family-to-instances',
            'collapse-dataclass-leaves-to-factory',
            'collapse-hollow-to-enum',
            'collapse-stateful-leaves-to-enum',
            'collapse-hollow-subclasses',
        })
        single_del_verbs = frozenset({
            'collapse-phantom-abc',
            'delete-unused-declaration',
            'collapse-mixin',
            'collapse-field-subset-mixin',
            'collapse-sole-subclass',
            'collapse-namespace-class',
            'collapse-single-caller-wrapper',
        })
        for st in steps:
            if len(st) < 3:
                continue
            verb = st[0]
            head_spec = f'{st[1]}:{st[2]}'
            if verb in family_verbs and head_spec in spec_to_fqn:
                bfqn = spec_to_fqn[head_spec]
                owner_fqns.add(bfqn)
                if '--targets' in st:
                    t_idx = list(st).index('--targets')
                    for ts in st[t_idx + 1 :]:
                        if ts in spec_to_fqn:
                            targeted_fqns.add(spec_to_fqn[ts])
                else:
                    for sub_r in index.direct_subclasses.get(bfqn, ()):
                        if not index.direct_subclasses.get(sub_r.fqn):
                            targeted_fqns.add(sub_r.fqn)
            elif verb in single_del_verbs and head_spec in spec_to_fqn:
                targeted_fqns.add(spec_to_fqn[head_spec])

        owner_fqns.difference_update(targeted_fqns)
        uncollapsed_concrete_by_base: dict[str, list[str]] = defaultdict(list)
        for crec in in_scope:
            if crec.fqn in targeted_fqns or crec.fqn in owner_fqns:
                continue
            is_concrete_leaf = not crec.is_abstract and not index.direct_subclasses.get(crec.fqn)
            if is_concrete_leaf:
                for bfqn in crec.resolved_bases:
                    if bfqn in index.classes_by_fqn:
                        uncollapsed_concrete_by_base[bfqn].append(crec.fqn)

        multi_leaf_bases = {bfqn for bfqn, kids in uncollapsed_concrete_by_base.items() if len(kids) >= 2}
        protected_cnt = 0
        irreducible_cnt = 0
        gap_cnt = 0
        gap_by_base: dict[str, int] = defaultdict(int)
        prot_base_tails = _BUILTIN_EXCEPTION_NAMES | frozenset({'Protocol'})

        for crec in in_scope:
            if crec.fqn in targeted_fqns or crec.fqn in owner_fqns:
                continue
            in_sib = crec.fqn in ctx.sib_fqns or crec.short_name in ctx.sib_names
            has_prot = in_sib or any(_base_tail(rb) in prot_base_tails for rb in crec.raw_bases)
            if entry_points.protects(crec.owner_module) or has_prot:
                protected_cnt += 1
                continue
            matching_bases = [bf for bf in crec.resolved_bases if bf in multi_leaf_bases]
            is_concrete_leaf = not crec.is_abstract and not index.direct_subclasses.get(crec.fqn)
            if is_concrete_leaf and matching_bases:
                gap_cnt += 1
                gap_by_base[matching_bases[0]] += 1
            else:
                irreducible_cnt += 1

        dyn_cnt = sum(1 for c in in_scope if c.is_dynamic_factory)
        top_gaps = tuple(sorted(gap_by_base.items(), key=lambda kv: (-kv[1], kv[0]))[:10])
        tot = len(in_scope)
        del_cnt = len(targeted_fqns)
        own_cnt = len(owner_fqns)
        return cls(
            total_indexed_classes=tot,
            explicit_class_defs=tot - dyn_cnt,
            dynamic_factory_classes=dyn_cnt,
            targeted_for_deletion=del_cnt,
            active_family_owners=own_cnt,
            protected_boundary_or_sibling=protected_cnt,
            irreducible_single_authorities=irreducible_cnt,
            uncollapsed_multi_leaf_gaps=gap_cnt,
            sum_verified=(del_cnt + own_cnt + protected_cnt + irreducible_cnt + gap_cnt == tot),
            top_uncollapsed_bases=top_gaps,
        )

    def format_summary_line(self) -> str:
        top_str = ', '.join(f"{b.rsplit('.', 1)[-1]}({n})" for b, n in self.top_uncollapsed_bases[:5])
        gap_note = f' [top_gaps: {top_str}]' if top_str else ''
        return (
            f'  denominator_ledger: total={self.total_indexed_classes}'
            f' (ClassDef={self.explicit_class_defs}, dynamic_factory={self.dynamic_factory_classes})'
            f' == targeted_delete={self.targeted_for_deletion}'
            f' + family_owners={self.active_family_owners}'
            f' + protected_boundary={self.protected_boundary_or_sibling}'
            f' + irreducible={self.irreducible_single_authorities}'
            f' + uncollapsed_multi_leaf_gaps={self.uncollapsed_multi_leaf_gaps}{gap_note}'
        )


class LeverageQueryVerb(PlanEmittingQueryMixin, SubtreeScoped, _RootOnlyQueryVerb):
    verb_name = 'leverage'
    help_text = 'First-contact meta-query ranking net-negative code/class deletion levers (bounded fast map by default on large repos >400 modules; pass --full for deep cross-module analyses, --fast-only to force fast mode, --timing for ranked phase timings)'

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, 'Restrict leverage report to relative subtree prefix (repeatable)')
        parser.add_argument('--min-lines', type=int, default=400, help='Minimum line count for monolith candidates (default: 400)')
        parser.add_argument('--min-motif-loc', type=int, default=30, help='Minimum estimated removable prod LOC for cross-module motif clusters (default: 30)')
        parser.add_argument('--min-net-loc', type=int, default=0, help='Minimum estimated LOC reduction for net-negative targets / --emit-chain (default: 0)')
        parser.add_argument('--emit-chain', '--emit-plan', dest='emit_plan', action='store_true', help="Emit one unified dependency-ordered JSON plan (`{'steps': [...]}`) combining all executable net-negative targets (fast zero-mypy class collapses first, then extract-mixin, delete-member, inline-forwarder) pipeable into `nra codemod chain --skip-unproved --plan -`")
        parser.add_argument(
            '--verbs',
            default='',
            help=(
                'Comma-separated subset of chain verbs for --emit-chain '
                '(delete-dead-module,dissolve,inline-thin-module,collapse-phantom-abc,collapse-mixin,'
                'collapse-sole-subclass,collapse-namespace-class,collapse-single-caller-wrapper,'
                'collapse-wrapper-tower,collapse-shadow-enum-strategy,collapse-hollow-to-enum,'
                'factor-cartesian-family,collapse-family-to-spec-table,collapse-stateful-leaves-to-enum,'
                'collapse-hollow-subclasses,push-enum-switch,push-type-switch,merge-parallel-classes,'
                'extract-mixin,delete-member,collapse-indirection,inline-forwarder)'
            ),
        )
        parser.add_argument('--exclude-verbs', '--exclude-ops', dest='exclude_verbs', default='', help='Comma-separated chain verbs to omit from --emit-chain (e.g. --exclude-ops inline-forwarder)')
        parser.add_argument('--full', action='store_true', help=f'Run all deep cross-module leverage phases even on large repos (> {_DEFAULT_FULL_MAX_MODULES} modules)')
        parser.add_argument('--fast-only', action='store_true', help='Restrict report and --emit-chain to fast zero-mypy classitis/module collapse targets + IMPL-1/2/3 dispatch switches (skips slow adoption/parallel/monolith scans; default --limit 40 in report mode)')
        parser.add_argument('--max-thin-lines', type=int, default=_THIN_MODULE_MAX_LINES, help=f'Maximum line count for inline-thin-module candidates (default: {_THIN_MODULE_MAX_LINES}; 0 = unlimited)')
        parser.add_argument('--max-thin-symbols', type=int, default=_THIN_MODULE_MAX_SYMBOLS, help=f'Maximum top-level declarations for inline-thin-module candidates (default: {_THIN_MODULE_MAX_SYMBOLS}; 0 = unlimited)')
        parser.add_argument('--allow-internal', action='store_true', help='Allow inline-thin-module to emit modules under [tool.nominal-refactor-advisor] public-modules prefixes when verified against --with sibling repos (console/gui/manifest entry points stay protected)')
        parser.add_argument('--limit', type=ResultLimit.parse, default=None, metavar='N', help='Max items per lever section (default: 8 for full report, 40 for --fast-only report, 60 for --emit-chain; 0 = all)')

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
        fast_only: bool = False,
        parsed_modules: Sequence[ParsedModule] = (),
        indirection_module_cache: dict[str, tuple[str, _ParsedModuleContext]] | None = None,
    ) -> LeverageChainPlan:
        norm_sub = normalize_subtree_prefixes(subtrees)
        with_roots = explicit_with_roots or tuple(str(s.root) for s in siblings)
        ctx = _LeverageContext.build(
            index,
            siblings,
            parsed_modules=parsed_modules,
            indirection_module_cache=indirection_module_cache,
        )
        min_loc, allowed = int(min_net_loc), verbs if verbs is not None else _ALL_CHAIN_VERBS
        dead_mods, thin_mods = _find_dead_and_thin_modules(ctx, norm_sub, want_dead=bool({'delete-dead-module', 'dissolve'} & allowed), want_thin='inline-thin-module' in allowed, max_thin_lines=max_thin_lines, max_thin_symbols=max_thin_symbols, allow_internal=allow_internal)
        zero_callers: tuple[ZeroCallerCapabilityMethod, ...] = ()
        if 'delete-member' in allowed:
            asnap = AdoptionMatrixQueryVerb.analyze(index, argparse.Namespace(root=str(index.root), consumer_subtrees=list(norm_sub), capabilities='*Capability,*Policy,*Mixin,*Controller', consumer_bases=[], consumer_entries=[], hops=2, html_path='', limit=FirstRows(200)), siblings=ctx.siblings)
            zero_callers = tuple(r for r in asnap.zero_caller_rows if matches_subtrees(r.location.rsplit(':', 1)[0], norm_sub)) if norm_sub else asnap.zero_caller_rows
        hollow_enums, stateful_enums = _find_enum_leaf_collapses(ctx, norm_sub, want_hollow='collapse-hollow-to-enum' in allowed, want_stateful='collapse-stateful-leaves-to-enum' in allowed)
        wants_merge, wants_conv, wants_hoist = 'merge-parallel-classes' in allowed, 'collapse-converter-chain' in allowed, bool({'adopt-mixin', 'extract-mixin'} & allowed)
        dtos = find_dto_overlap_clusters(index, norm_sub, target_filter='') if (wants_merge or wants_hoist) else []
        convs = find_converter_chains(index, norm_sub, target_filter='') if (wants_merge or wants_conv) else []
        cands: list[tuple[int, int, int, int, str, tuple[str, ...]]] = []
        seen = set(exclude_step_keys)
        def _add(phase: int, step: tuple[str, ...], verb: str, net_loc: int, net_cls: int, bonus: int = 0) -> None:
            if step and verb in allowed and -net_loc >= min_loc and step not in seen:
                seen.add(step); cands.append((phase, max(-net_loc, 0) + bonus, net_loc, net_cls, verb, step))
        for d in dead_mods: _add(0, d.step, str(d.extra['verb']), d.estimated_net_loc, d.net_classes, 18)
        dropped: set[str] = set()
        for t in thin_mods: _add(1, t.step, 'inline-thin-module', t.estimated_net_loc, 0, 14)
        for ph in (_find_phantom_abc_collapses(ctx, norm_sub) if 'collapse-phantom-abc' in allowed else ()):
            _add(1, ph.step, 'collapse-phantom-abc', ph.estimated_net_loc, ph.net_classes, 14 if ph.extra['resolution_kind'] == 'dead' else 12 if ph.extra['same_file'] else 8)
            dropped.add(f'{ph.file_path}:{ph.local_qualname}')
        if 'delete-unused-declaration' in allowed:
            dead_mod_names = frozenset(d.module_name for d in dead_mods)
            for dc in _find_dead_classes(ctx, norm_sub, dead_module_names=dead_mod_names, excluded_specs=frozenset(dropped)):
                rel_p = dc.location.rsplit(':', 1)[0]
                abs_p = str((index.root / rel_p).resolve())
                if f'{abs_p}:{dc.title}' in dropped: continue
                _add(1, ('delete-unused-declaration', abs_p, dc.title), 'delete-unused-declaration', dc.estimated_net_loc, dc.net_classes, 15)
                dropped.add(f'{abs_p}:{dc.title}')
            for df in _find_dead_functions(ctx, norm_sub, dead_module_names=dead_mod_names, excluded_specs=frozenset(dropped)):
                if f'{df.file_path}:{df.local_qualname}' in dropped: continue
                _add(1, df.step, 'delete-unused-declaration', df.estimated_net_loc, 0, 14)
                dropped.add(f'{df.file_path}:{df.local_qualname}')
        if 'drop-restated-bases' in allowed:
            seen_restated_files: set[str] = set()
            for c in index.classes_by_fqn.values():
                if c.is_dynamic_factory or len(c.resolved_bases) < 2 or len(c.raw_bases) != len(c.resolved_bases): continue
                abs_p = str(index.module_source_path(c.owner_module))
                if abs_p in seen_restated_files: continue
                rel_p = index.relpath(abs_p)
                if (norm_sub and not matches_subtrees(rel_p, norm_sub)) or f'{abs_p}:{c.local_qualname}' in dropped: continue
                if any('[' in rb or '(' in rb for rb in c.raw_bases): continue
                ancs_by_base = [set(index.c3_mro(b)[1:]) for b in c.resolved_bases]
                if any(b in index.classes_by_fqn and any(b in other_ancs for j, other_ancs in enumerate(ancs_by_base) if j != i and c.resolved_bases[j] in index.classes_by_fqn) for i, b in enumerate(c.resolved_bases)):
                    seen_restated_files.add(abs_p)
                    _add(3, ('drop-restated-bases', abs_p, c.local_qualname), 'drop-restated-bases', -1, 0, 1)
        for he in hollow_enums:
            if f'{he.file_path}:{he.local_qualname}' in dropped: continue
            _add(1, he.step, 'collapse-hollow-to-enum', he.estimated_net_loc, he.net_classes, 14); dropped.add(f'{he.file_path}:{he.local_qualname}'); dropped.update(he.extra['target_specs'])  # type: ignore[arg-type]
        hollow_base_fqns = frozenset(he.cls_fqn for he in hollow_enums)
        cart_excl = hollow_base_fqns if 'collapse-hollow-to-enum' in allowed else frozenset()
        cart_dropped: set[str] = set()
        for cf in (_find_cartesian_family_factors(ctx, norm_sub, excluded_base_fqns=cart_excl) if 'factor-cartesian-family' in allowed else ()):
            base_spec = f'{cf.base_file_path}:{cf.base_local_qualname}'
            if base_spec in dropped or any(ts in dropped for ts in cf.target_specs): continue
            _add(1, cf.step, 'factor-cartesian-family', cf.estimated_net_loc, cf.net_classes, 17)
            if cf.is_full: cart_dropped.add(base_spec)
            cart_dropped.update(cf.target_specs)
        for stc in (_find_spec_table_collapses(ctx, norm_sub, excluded_base_fqns=cart_excl) if 'collapse-family-to-spec-table' in allowed else ()):
            base_spec = f'{stc.base_file_path}:{stc.base_local_qualname}'
            if base_spec in dropped or any(ts in dropped for ts in stc.target_specs): continue
            _add(1, stc.step, 'collapse-family-to-spec-table', stc.estimated_net_loc, stc.net_classes, 16)
            if stc.is_full: dropped.add(base_spec)
            dropped.update(stc.target_specs)
        dropped.update(cart_dropped)
        for vtm in (_find_visitor_to_match_collapses(ctx, norm_sub) if 'collapse-visitor-to-match' in allowed else ()):
            vspec = f'{vtm.file_path}:{vtm.class_qualname}'
            if vspec in dropped: continue
            _add(1, vtm.step, 'collapse-visitor-to-match', vtm.estimated_net_loc, vtm.net_classes, 17)
            dropped.add(vspec)
        for sdm in (_find_singledispatch_to_match_collapses(ctx, norm_sub) if 'collapse-singledispatch-to-match' in allowed else ()):
            sdspec = f'{sdm.file_path}:{sdm.dispatcher_name}'
            if sdspec in dropped: continue
            _add(1, sdm.step, 'collapse-singledispatch-to-match', sdm.estimated_net_loc, sdm.net_classes, 18)
            dropped.add(sdspec)
        for sl in stateful_enums:
            base_spec = f'{sl.file_path}:{sl.local_qualname}'
            if not sl.extra['executable'] or base_spec in dropped or not sl.step: continue
            t_specs = sl.extra['target_specs']
            if any(ts in dropped for ts in t_specs): continue  # type: ignore[union-attr]
            _add(1, sl.step, 'collapse-stateful-leaves-to-enum', sl.estimated_net_loc, sl.net_classes, 13)
            if sl.extra.get('is_full', True): dropped.add(base_spec)
            dropped.update(t_specs)  # type: ignore[arg-type]
        for hc in (_find_hollow_subclass_collapses(ctx, norm_sub) if 'collapse-hollow-subclasses' in allowed else ()):
            if f'{hc.file_path}:{hc.local_qualname}' in dropped: continue
            _add(1, hc.step, 'collapse-hollow-subclasses', hc.estimated_net_loc, hc.net_classes, 12); dropped.update(hc.extra['target_specs'])  # type: ignore[arg-type]
        emitted_mixin_bases: set[str] = set()
        for sc in (_find_single_consumer_collapses(ctx, norm_sub)[0] if 'collapse-mixin' in allowed else ()):
            if f'{sc.file_path}:{sc.local_qualname}' in dropped: continue
            _add(1, sc.step, 'collapse-mixin', sc.estimated_net_loc, sc.net_classes, (10 if sc.extra['same_file'] else 0) + (6 if sc.extra['external_ref_count'] == 0 else 0))
            dropped.add(f'{sc.file_path}:{sc.local_qualname}')
            emitted_mixin_bases.add(sc.cls_fqn)
        for fsm in (_find_field_subset_mixin_collapses(ctx, norm_sub) if 'collapse-field-subset-mixin' in allowed else ()):
            if f'{fsm.file_path}:{fsm.local_qualname}' in dropped: continue
            _add(1, fsm.step, 'collapse-field-subset-mixin', fsm.estimated_net_loc, fsm.net_classes, 12 if fsm.extra['same_file'] else 6)
            dropped.add(f'{fsm.file_path}:{fsm.local_qualname}')
            emitted_mixin_bases.add(fsm.cls_fqn)
        for ss in (_find_sole_subclass_collapses(ctx, norm_sub, already_emitted_bases=frozenset(emitted_mixin_bases)) if 'collapse-sole-subclass' in allowed else ()):
            if f'{ss.file_path}:{ss.local_qualname}' in dropped: continue
            _add(1, ss.step, 'collapse-sole-subclass', ss.estimated_net_loc, ss.net_classes, (10 if ss.extra['same_file'] else 0) + (4 if not ss.extra['base_called'] else 0))
            dropped.add(f'{ss.file_path}:{ss.local_qualname}')
        for nc in (_find_namespace_class_collapses(ctx, norm_sub) if 'collapse-namespace-class' in allowed else ()):
            if f'{nc.file_path}:{nc.local_qualname}' in dropped: continue
            _add(1, nc.step, 'collapse-namespace-class', nc.estimated_net_loc, nc.net_classes, 12); dropped.add(f'{nc.file_path}:{nc.local_qualname}')
        for sw in (_find_single_caller_wrapper_collapses(ctx, norm_sub) if 'collapse-single-caller-wrapper' in allowed else ()):
            if f'{sw.file_path}:{sw.local_qualname}' in dropped: continue
            _add(1, sw.step, 'collapse-single-caller-wrapper', sw.estimated_net_loc, sw.net_classes, int(sw.extra['confidence_bonus'])); dropped.add(f'{sw.file_path}:{sw.local_qualname}')  # type: ignore[arg-type]
        for wt in (_find_wrapper_tower_collapses(ctx, norm_sub) if 'collapse-wrapper-tower' in allowed else ()):
            _add(1, wt.step, 'collapse-wrapper-tower', wt.estimated_net_loc, wt.net_classes, 15); dropped.update(wt.extra['deleted_class_specs'])  # type: ignore[arg-type]
        for se in (_find_shadow_enum_strategy_collapses(index, norm_sub) if 'collapse-shadow-enum-strategy' in allowed else ()):
            _add(1, se.step, 'collapse-shadow-enum-strategy', se.estimated_net_loc, se.net_classes, 15); dropped.update(se.extra['deleted_class_specs'])  # type: ignore[arg-type]
        for fi in (_find_family_to_instance_collapses(ctx, norm_sub, excluded_base_fqns=hollow_base_fqns) if 'collapse-family-to-instances' in allowed else ()):
            base_spec = f'{fi.file_path}:{fi.local_qualname}'
            t_specs = cast(tuple[str, ...], fi.extra['target_specs'])
            if base_spec in dropped or any(ts in dropped for ts in t_specs): continue
            _add(1, fi.step, 'collapse-family-to-instances', fi.estimated_net_loc, fi.net_classes, 14)
            if fi.extra.get('is_full', True): dropped.add(base_spec)
            dropped.update(t_specs)
        for dfc in (_find_dataclass_factory_collapses(ctx, norm_sub, excluded_base_fqns=hollow_base_fqns, excluded_leaf_specs=frozenset(dropped)) if 'collapse-dataclass-leaves-to-factory' in allowed else ()):
            base_spec = f'{dfc.file_path}:{dfc.local_qualname}'
            t_specs = cast(tuple[str, ...], dfc.extra['target_specs'])
            if base_spec in dropped or any(ts in dropped for ts in t_specs): continue
            _add(1, dfc.step, 'collapse-dataclass-leaves-to-factory', dfc.estimated_net_loc, dfc.net_classes, 14)
            if dfc.extra.get('is_full', True): dropped.add(base_spec)
            dropped.update(t_specs)
        for mc in (_find_method_to_classvar_collapses(ctx, norm_sub) if 'method-to-classvar' in allowed else ()):
            _add(1, mc.step, 'method-to-classvar', mc.estimated_net_loc, 0, 11)
        for esp in (_find_enum_switch_pushes(index, norm_sub) if 'push-enum-switch' in allowed else ()): _add(1, esp.step, 'push-enum-switch', esp.estimated_net_loc, 0, 10)
        for tsw in (_find_dispatch_switches(index, norm_sub) if 'push-type-switch' in allowed else ()):
            if (st := tsw.chain_step(index.root)) is not None: _add(1, st, 'push-type-switch', -max(tsw.span_lines - 2, 1), 0, 9)
        for pm in (_find_parallel_class_merges(ctx, norm_sub, dtos, convs) if wants_merge else ()):
            _add(1, pm.step, 'merge-parallel-classes', pm.estimated_net_loc, pm.net_classes, 12); dropped.update(pm.extra['drop_specs'])  # type: ignore[arg-type]
        if wants_conv and convs:
            has_proj = index_has_project_dataclass(index)
            for cv in convs:
                if (cs := converter_chain_step(index, cv, has_project_dataclass=has_proj)) is not None: _add(1, cs, 'collapse-converter-chain', -max(cv.estimated_removable_loc, 1), 0, 13)
        if wants_hoist and dtos:
            for dto, dv, ds in dto_overlap_hoist_steps(index, dtos, import_cache={}, used_names={r.local_qualname.rsplit('.', 1)[-1] for r in index.classes_by_fqn.values()}):
                if not any(sp in dropped for sp in ds):
                    is_ad = dv == 'adopt-mixin'
                    _add(2, ds, dv, -((len(dto.classes) - 1) * max(len(dto.shared_fields), 3) - (0 if is_ad else 3)), 0 if is_ad else 1, 10 if is_ad else 4)
        if wants_hoist:
            scls = [r for r in index.classes_by_fqn.values() if not norm_sub or matches_subtrees(index.relpath(index.module_source_path(r.owner_module)), norm_sub)]
            hfloor = -max(min_loc, 1)
            for kind, min_m in ((MemberKind, 2), (MethodKind, 1)):
                grid = SharedDeclarations(index, kind, scls)
                kfloor = min(hfloor, -8) if kind is MemberKind else hfloor
                for blk, rstep in grid.chain_step_pairs([b for b in grid.blocks(min_m) if b.estimated_net_loc <= kfloor], limit=limit):
                    st = tuple(rstep)
                    if (fspecs := st[st.index('--from') + 1].split(',') if '--from' in st and st.index('--from') + 1 < len(st) else ()) and sum(sp not in dropped for sp in fspecs) < 2: continue
                    sv = st[0] if st else 'extract-mixin'
                    is_ad = sv == 'adopt-mixin'
                    if not is_ad and blk.estimated_net_loc > -6: continue
                    _add(2, st, sv, blk.estimated_net_loc - (3 if is_ad else 0), 0 if is_ad else 1, 10 if is_ad else 0)
        for dm in (_find_dead_private_methods(ctx, norm_sub, dead_module_names=frozenset(d.module_name for d in dead_mods), excluded_specs=frozenset()) if 'delete-member' in allowed else ()):
            if f'{dm.file_path}:{dm.local_qualname}' not in dropped: _add(3, dm.step, 'delete-member', dm.estimated_net_loc, 0, 8)
        for zr in zero_callers:
            if not zr.unresolved_external_bases and (cr := index.classes_by_fqn.get(zr.capability_fqn)) is not None:
                _add(3, ('delete-member', str(index.module_source_path(cr.owner_module)), cr.local_qualname, zr.method), 'delete-member', -8, 0)
        indirection_covered: frozenset[str] = frozenset()
        if 'collapse-indirection' in allowed:
            ind_chains, indirection_covered = _find_indirection_chain_collapses(
                ctx, norm_sub, dropped=frozenset(dropped)
            )
            for ind in ind_chains:
                bonus = 6 if (ind.hop_count >= 2 or ind.is_delegation_facade) else 4
                _add(3, ind.chain_step(fast_only=fast_only), 'collapse-indirection', ind.cost.net_loc, 0, bonus)
        for fw in (_find_pure_forwarders(ctx, norm_sub) if 'inline-forwarder' in allowed else ()):
            if _forwarder_target_spec(fw) not in indirection_covered:
                _add(4, fw.step, 'inline-forwarder', fw.estimated_net_loc, 0)
        verb_order = {
            'collapse-phantom-abc': 0,
            'collapse-hollow-to-enum': 1,
            'collapse-field-subset-mixin': 2,
            'collapse-family-to-spec-table': 3,
            'factor-cartesian-family': 4,
            'collapse-family-to-instances': 5,
            'collapse-hollow-subclasses': 6,
            'delete-unused-declaration': 7,
            'collapse-sole-subclass': 8,
            'collapse-mixin': 9,
            'collapse-singledispatch-to-match': 10,
            'collapse-dataclass-leaves-to-factory': 11,
            'collapse-single-caller-wrapper': 12,
            'collapse-wrapper-tower': 13,
            'collapse-shadow-enum-strategy': 14,
            'collapse-namespace-class': 15,
            'collapse-stateful-leaves-to-enum': 16,
        }
        cands.sort(key=lambda it: (it[2], it[3], -it[1], it[0], it[5]))
        sel = sorted(
            limit.take(cands),
            key=lambda it: (
                it[0],
                verb_order.get(it[4], 16 if it[3] < 0 else 17),
                1 if abs(it[3]) > 25 else 0,
                it[2],
                it[3],
                -it[1],
                it[5],
            ),
        )
        breakdown = dict.fromkeys((*_ALL_CHAIN_VERBS, 'push-type-switch', 'collapse-converter-chain'), 0)
        steps: list[tuple[str, ...]] = []
        net_loc_tot = net_cls_tot = 0
        for _, _, nl, nc, v, st in sel:
            steps.append(st); breakdown[v] = breakdown.get(v, 0) + 1; net_loc_tot += nl; net_cls_tot += nc
        return LeverageChainPlan(str(index.root), norm_sub, min_loc, tuple(steps), breakdown, net_loc_tot, net_cls_tot, with_roots)

    @classmethod
    def execute_for_siblings(cls, index: RepositoryQueryIndex, args: argparse.Namespace, siblings: Sequence[RepositoryQueryIndex]) -> QueryResult: return cls._execute(index, args, siblings=siblings)

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult: return cls._execute(index, args)

    @classmethod
    @_with_leverage_ast_session
    def _execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace, siblings: Sequence[RepositoryQueryIndex] = ()) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        exp_sibs = tuple(siblings)
        exp_roots = tuple(str(s.root) for s in exp_sibs)
        ctx = _LeverageContext.build(index, exp_sibs)
        explicit_fast, explicit_full = bool(args.fast_only), bool(args.full)
        auto_bounded = not explicit_fast and not explicit_full and not bool(args.emit_plan) and len(index.modules) > _DEFAULT_FULL_MAX_MODULES
        fast_only = explicit_fast or auto_bounded
        if auto_bounded: print(f'[nra query leverage] {len(index.modules)} modules (> {_DEFAULT_FULL_MAX_MODULES}); running bounded first-contact map (pass --full for deep cross-module analyses, --timing for ranked phase timings)', file=sys.stderr)
        min_lines, min_motif, min_net = max(int(args.min_lines), 100), max(int(args.min_motif_loc), 0), int(args.min_net_loc)
        max_tl, max_ts, allow_int = max(int(args.max_thin_lines), 0), max(int(args.max_thin_symbols), 0), bool(args.allow_internal)
        limit: ResultLimit = args.limit if args.limit is not None else FirstRows(60 if args.emit_plan else 40 if fast_only else 8)
        if args.emit_plan:
            plan_obj = cls.collect_chain_plan(
                index,
                subtrees=subtrees,
                siblings=exp_sibs,
                min_net_loc=min_net,
                limit=limit,
                verbs=_parse_chain_verbs(
                    str(args.verbs), fast_only=fast_only, raw_exclude_verbs=str(args.exclude_verbs)
                ),
                max_thin_lines=max_tl,
                max_thin_symbols=max_ts,
                allow_internal=allow_int,
                explicit_with_roots=exp_roots,
                fast_only=fast_only,
            )
            payload = dict(plan_obj.to_payload())
            payload['denominator_ledger'] = ClassDenominatorLedger.build(ctx, subtrees, plan_obj.steps).to_payload()
            return QueryResult.from_lines([json.dumps(payload, indent=2)], payload)
        timings: list[tuple[str, float]] = []
        def _run(phase: str, fn: Callable[[], _PhaseT]) -> _PhaseT:
            QueryProgress.phase(f'Resolving leverage: {phase}')
            t0 = time.perf_counter()
            res = fn()
            timings.append((phase, (time.perf_counter() - t0) * 1000.0))
            return res
        dead_mods, thin_mods = _run('dead_and_thin_modules', lambda: _find_dead_and_thin_modules(ctx, subtrees, want_dead=True, want_thin=True, max_thin_lines=max_tl, max_thin_symbols=max_ts, allow_internal=allow_int))
        phantom_abcs = _run('phantom_abc_collapses', lambda: _find_phantom_abc_collapses(ctx, subtrees))
        single_consumers, single_excluded = _run('single_consumer_collapses', lambda: _find_single_consumer_collapses(ctx, subtrees))
        ns_classes = _run('namespace_class_collapses', lambda: _find_namespace_class_collapses(ctx, subtrees))
        sc_wrappers = _run('single_caller_wrappers', lambda: _find_single_caller_wrapper_collapses(ctx, subtrees))
        shadow_enums = _run('shadow_enum_strategies', lambda: _find_shadow_enum_strategy_collapses(index, subtrees))
        hollow_enums, stateful_enums = _run('hollow_and_stateful_enum_collapses', lambda: _find_enum_leaf_collapses(ctx, subtrees, want_hollow=True, want_stateful=True))
        cartesian_factors = _run('cartesian_family_factors', lambda: _find_cartesian_family_factors(ctx, subtrees, excluded_base_fqns=frozenset(he.cls_fqn for he in hollow_enums)))
        spec_tables = _run('spec_table_collapses', lambda: _find_spec_table_collapses(ctx, subtrees, excluded_base_fqns=frozenset(he.cls_fqn for he in hollow_enums) | frozenset(cf.base_fqn for cf in cartesian_factors)))
        visitor_matches = _run('visitor_to_match_collapses', lambda: _find_visitor_to_match_collapses(ctx, subtrees))
        sd_matches = _run('singledispatch_to_match_collapses', lambda: _find_singledispatch_to_match_collapses(ctx, subtrees))
        hollow_subs = _run('hollow_subclass_collapses', lambda: _find_hollow_subclass_collapses(ctx, subtrees))
        enum_pushes = _run('enum_switch_pushes', lambda: _find_enum_switch_pushes(index, subtrees))
        phantom_specs = frozenset(f'{p.file_path}:{p.local_qualname}' for p in phantom_abcs)
        dead_mod_names = frozenset(d.module_name for d in dead_mods)
        dead_classes = _run('dead_classes', lambda: _find_dead_classes(ctx, subtrees, dead_module_names=dead_mod_names, excluded_specs=phantom_specs))
        dead_priv = _run('dead_private_methods', lambda: _find_dead_private_methods(ctx, subtrees, dead_module_names=dead_mod_names, excluded_specs=phantom_specs))
        disp_switches = _run('dispatch_switches', lambda: _find_dispatch_switches(index, subtrees))
        dtos = _run('dto_overlaps', lambda: find_dto_overlap_clusters(index, subtrees, target_filter=''))
        wrapper_towers: list[_CollapseRow] = []
        zero_callers: tuple[ZeroCallerCapabilityMethod, ...] = ()
        hand_wired: tuple[AdoptionCells, ...] = ()
        ext_abc_excl = supp_motifs = 0
        meth_clusters: list[_ParallelMethodCluster] = []
        motif_clusters: list[_MotifClusterRow] = []
        indirection_chains: list[ContractibleChain] = []
        pure_fwds: list[_CollapseRow] = []
        shared_hoists = []
        convs: list[ConverterChainRow] = []
        par_merges: list[_CollapseRow] = []
        bypasses: list[BypassRoot] = []
        fam_gens: list[ArchitecturalGeneratorRow] = []
        sd_matrices: list[SingledispatchMatrixRow] = []
        monoliths: list[LargeModuleRow] = []
        if not fast_only:
            wrapper_towers = _run('wrapper_tower_collapses', lambda: _find_wrapper_tower_collapses(ctx, subtrees))
            asnap = AdoptionMatrixQueryVerb.analyze(index, argparse.Namespace(root=str(index.root), consumer_subtrees=list(subtrees), capabilities='*Capability,*Policy,*Mixin,*Controller', consumer_bases=[], consumer_entries=[], hops=2, html_path='', limit=limit.or_first(40)), siblings=ctx.siblings)
            ext_abc_excl, hand_wired = asnap.external_abc_excluded_count, asnap.hand_wired_rows
            zero_callers = tuple(r for r in asnap.zero_caller_rows if matches_subtrees(r.location.rsplit(':', 1)[0], subtrees)) if subtrees else asnap.zero_caller_rows
            meth_clusters = _find_parallel_method_contracts(index, subtrees, target_filter='', min_cluster=3, siblings=ctx.siblings)
            all_motifs = _find_parallel_motif_clusters(index, subtrees, target_filter='', min_ops=4, min_similarity=0.4, min_cluster=2, convergent_only=True, edge_scope=_AnyModuleEdgeScope)
            sd_matrices = find_singledispatch_matrices(index, subtrees)
            motif_clusters = sorted((m for m in all_motifs if m.estimated_removable_loc >= min_motif), key=lambda m: (-m.estimated_removable_loc, -m.score, m.location))
            supp_motifs = len(all_motifs) - len(motif_clusters)
            indirection_chains, indirection_covered = _run(
                'indirection_chains',
                lambda: _find_indirection_chain_collapses(ctx, subtrees),
            )
            pure_fwds = _run(
                'pure_forwarders',
                lambda: [
                    fw
                    for fw in _find_pure_forwarders(ctx, subtrees)
                    if _forwarder_target_spec(fw) not in indirection_covered
                ],
            )
            scls = [r for r in index.classes_by_fqn.values() if not subtrees or matches_subtrees(index.relpath(index.module_source_path(r.owner_module)), subtrees)]
            shared_hoists = [b for b in (*SharedDeclarations(index, MemberKind, scls).blocks(2), *SharedDeclarations(index, MethodKind, scls).blocks(1)) if b.estimated_net_loc <= -6]
            convs = _run('converter_chains', lambda: find_converter_chains(index, subtrees, target_filter=''))
            par_merges = _run('parallel_class_merges', lambda: _find_parallel_class_merges(ctx, subtrees, dtos, convs))
            bypasses, fam_gens = _run('family_tax_and_bypasses', lambda: _collect_family_tax_and_bypasses(index, subtrees))
            monoliths = _run('monoliths', lambda: sorted((LargeModuleRow.measured(m, rf, ml) for m in index.modules for rf in (index.relpath(m.source_path),) if (not subtrees or matches_subtrees(rf, subtrees)) and (ml := max((s.stop_line for s in m.symbols), default=0)) >= min_lines), key=lambda r: (-r.lines, -r.declarations, r.file)))
        par_cmd = ParallelPathsQueryVerb.example_command(root_override=str(index.root), in_subtrees=tuple(args.in_subtrees))
        adopt_cmd = AdoptionMatrixQueryVerb.example_command(root_override=str(index.root), consumer_subtrees=','.join(subtrees) if subtrees else ())
        items: list[NetNegativeCollapseItem] = [dc for dc in dead_classes if -dc.estimated_net_loc >= min_net]
        def _add(kind: str, title: str, loc: str, net_loc: int, net_cls: int, detail: str, cmd: str, *, sib: tuple[int, tuple[str, ...]] = (0, ()), executable: bool | None = None, rstmts: int = 0, spans: tuple[str, ...] = (), owner: str = '', hooks: tuple[str, ...] = (), callers: int = 0, proposal: DesignProposal | None = None) -> None:
            if -net_loc < min_net: return
            is_cm = cmd.lstrip().startswith('nra codemod ')
            rex = is_cm if executable is None else (executable and is_cm)
            items.append(NetNegativeCollapseItem(loc, net_loc, net_cls, kind, title, detail, cmd, sib[0], sib[1], rex, rstmts, spans, owner, hooks, callers, proposal or DesignProposal.for_template_fallback(executable=rex, common_owner=owner, differing_hooks=hooks, caller_count=callers)))
        for d in dead_mods: _add(str(d.extra['verb']).replace('-', '_'), d.module_name, d.location, d.estimated_net_loc, d.net_classes, f"unreached dead module ({d.extra['verb']})", d.command, sib=ctx.sibling_for_module(d.module_name))
        for t in thin_mods: _add('inline_thin_module', f"{t.module_name} -> {t.extra['dest_module']}", t.location, t.estimated_net_loc, 0, f"single-importer thin module ({t.extra['symbol_count']} decl(s) -> sole owner)", t.command, sib=ctx.sibling_for_module(t.module_name))
        for dm in dead_priv: _add('delete_dead_private_method', f"{dm.local_qualname}.{dm.extra['member_name']}", dm.location, dm.estimated_net_loc, 0, f"unreferenced private method (0 callers, {dm.extra['method_loc']}L)", dm.command, sib=ctx.sibling_for_class(dm.cls_fqn, dm.local_qualname.rsplit('.', 1)[-1]))
        for sd in sd_matrices: _add('singledispatch_matrix', f'{sd.operations[0]}..{sd.operations[-1]}', sd.location, -sd.shared_work_loc, 0, sd.matrix_summary(), SliceQueryVerb.example_command(targets=(sd.rel_file,), root_override=str(index.root)), executable=False, rstmts=sd.repeated_statements, spans=sd.source_spans, owner=sd.owner_module, hooks=sd.receiver_types, callers=sd.caller_count)
        for mf in motif_clusters:
            rm = mf.region_match
            _add('motif', ', '.join(m[0].rsplit('.', 1)[-1] for m in mf.members[:4]), mf.location, -mf.estimated_removable_loc, 0, f"{'HIGH-LOC ' if mf.estimated_removable_loc >= 100 else ''}score={mf.score:.2f} {mf.relation}, {mf.file_count} files, ops=[{', '.join(mf.shared_ops[:5])}]", par_cmd, executable=False, rstmts=rm.matched_statements if rm else len(mf.shared_ops), spans=rm.member_spans if rm else tuple(m[1] for m in mf.members[:4]), owner=rm.common_owner if rm else mf.relation_detail, hooks=rm.divergent_branches[:4] if rm and rm.divergent_branches else mf.differing_holes[:4], callers=len({c for _, _, cs in mf.members for c in cs}))
        for blk in shared_hoists: _add('shared_members', f"{len(blk.classes)} classes x ({', '.join(d.name for d in blk.declarations[:4])})", blk.location, blk.estimated_net_loc, 1, f'{blk.copies} duplicated declarations ({blk.method_count} methods)', blk.command)
        for hc in hollow_subs: _add('collapse_hollow_subclasses', f"{hc.local_qualname} ({hc.extra['subclass_count']} hollow subclasses)", hc.location, hc.estimated_net_loc, hc.net_classes, f"executable codemod: collapses {hc.extra['subclass_count']} hollow leaf subclasses", hc.command, sib=ctx.sibling_for_class(hc.cls_fqn, hc.local_qualname.rsplit('.', 1)[-1]))
        for pm in par_merges: _add('merge_parallel_classes', f"{pm.local_qualname} <- {', '.join(pm.extra['drop_short_names'][:4])}", pm.location, pm.estimated_net_loc, pm.net_classes, f"executable codemod: jaccard={pm.extra['jaccard']:.2f}, merges {len(pm.extra['drop_specs'])} twin class(es)", pm.command, sib=ctx.sibling_for_class(pm.cls_fqn, pm.local_qualname.rsplit('.', 1)[-1]))  # type: ignore[index,arg-type]
        proved_dtos = {id(di): (v, s) for di, v, s in dto_overlap_hoist_steps(index, dtos, import_cache={}, used_names={r.short_name for r in index.classes_by_fqn.values()})}
        for dto in dtos:
            if dto.estimated_removable_loc <= 0: continue
            pd = proved_dtos.get(id(dto))
            _add('dto_overlap', ', '.join(c.rsplit('.', 1)[-1] for c in dto.classes[:4]), dto.location, -dto.estimated_removable_loc, 0 if pd is None or pd[0] == 'adopt-mixin' else 1, f'jaccard={dto.jaccard:.2f}, {len(dto.shared_fields)} shared fields', shlex.join(('nra', 'codemod', pd[0], '--root', str(index.root), *pd[1][1:])) if pd is not None else par_cmd, executable=pd is not None)
        for cv in convs:
            if cv.estimated_removable_loc <= 0: continue
            ok_step = bool(cv.chain_step())
            _add('converter_chain', cv.converter.rsplit('.', 1)[-1], cv.location, -cv.estimated_removable_loc, 0, f"{'proved' if ok_step else 'speculative lead'}: {cv.source_type} -> {cv.target_type.rsplit('.', 1)[-1]} ({len(cv.copied_fields)} copied fields)", f'nra codemod collapse-converter-chain --root {index.root} {index.relpath(cv.file_path)} {cv.local_qualname}' if ok_step else (f'nra query symbol --root {index.root} {cv.local_qualname}' if cv.local_qualname else par_cmd), executable=cv.executable)
        for ph in phantom_abcs:
            ofqn = str(ph.extra['owner_fqn'])
            _add('collapse_phantom_abc', f"{ph.local_qualname} -> {ofqn.rsplit('.', 1)[-1]}" if ofqn else (f'{ph.local_qualname} (dead)' if ph.extra['resolution_kind'] == 'dead' else f'{ph.local_qualname} -> Any'), ph.location, ph.estimated_net_loc, ph.net_classes, f"phantom ABC/Protocol husk ({ph.extra['resolution_kind']}, {ph.extra['class_loc']}L)", ph.command, sib=ctx.sibling_for_class(ph.cls_fqn, ph.local_qualname.rsplit('.', 1)[-1]))
        for sc in single_consumers:
            if f'{sc.file_path}:{sc.local_qualname}' not in phantom_specs:
                _add('collapse_mixin', f"{sc.cls_fqn.rsplit('.', 1)[-1]} -> {str(sc.extra['sole_child_fqn']).rsplit('.', 1)[-1]}", sc.location, sc.estimated_net_loc, sc.net_classes, f"single-consumer base/wrapper ({sc.extra['class_loc']}L folded into sole owner)", sc.command, sib=ctx.sibling_for_class(sc.cls_fqn, sc.local_qualname.rsplit('.', 1)[-1]))
        dc_locs = frozenset(dc.location for dc in dead_classes)
        for nc in ns_classes:
            if nc.location not in dc_locs:
                _add('collapse_namespace_class', nc.local_qualname, nc.location, nc.estimated_net_loc, nc.net_classes, f"stateless namespace class ({nc.extra['method_count']} method(s){(f''', {nc.extra['constant_count']} const(s)''' if nc.extra['constant_count'] else '')} -> module functions)", nc.command, sib=ctx.sibling_for_class(nc.cls_fqn, nc.local_qualname.rsplit('.', 1)[-1]))
        for sw in sc_wrappers: _add('collapse_single_caller_wrapper', f"{sw.cls_fqn.rsplit('.', 1)[-1]} -> {str(sw.extra['caller_scope']).rsplit('.', 1)[-1]}", sw.location, sw.estimated_net_loc, sw.net_classes, f"single-caller wrapper ({sw.extra['collapse_mode']}, {sw.extra['class_loc']}L)", sw.command, sib=ctx.sibling_for_class(sw.cls_fqn, sw.local_qualname.rsplit('.', 1)[-1]))
        for wt in wrapper_towers: _add('collapse_wrapper_tower', f"{wt.local_qualname} -> ({', '.join(wt.extra['flat_base_names'])})", wt.location, wt.estimated_net_loc, wt.net_classes, f"compound wrapper tower ({len(wt.extra['intermediate_names'])} intermediates)", wt.command, sib=ctx.sibling_for_class(wt.cls_fqn, wt.local_qualname.rsplit('.', 1)[-1]))  # type: ignore[arg-type]
        for se in shadow_enums: _add('collapse_shadow_enum_strategy', f"{se.local_qualname} -> {se.extra['enum_qualname']}", se.location, se.estimated_net_loc, se.net_classes, f"stateless shadow-enum strategy ({se.extra['leaf_count']}/{se.extra['total_enum_members']} leaves via `{se.extra['key_attribute']}` -> fold onto Enum)", se.command, sib=ctx.sibling_for_class(se.cls_fqn, se.local_qualname.rsplit('.', 1)[-1]))
        for he in hollow_enums: _add('collapse_hollow_to_enum', he.local_qualname, he.location, he.estimated_net_loc, he.net_classes, f"stateless hollow hierarchy ({he.extra['subclass_count']} leaf classes -> single Enum owner)", he.command, sib=ctx.sibling_for_class(he.cls_fqn, he.local_qualname.rsplit('.', 1)[-1]))
        for cf in cartesian_factors:
            _add('factor_cartesian_family', cf.base_local_qualname, cf.location, cf.estimated_net_loc, cf.net_classes, f"zero-shim Cartesian M x N -> M + N ({cf.mode}, {cf.subclass_count}/{cf.total_subclass_count} leaves, axes={cf.axis_summary}, -{cf.restated_facts_removed} restated facts)", cf.command, sib=ctx.sibling_for_class(cf.base_fqn, cf.base_local_qualname.rsplit('.', 1)[-1]))
        for stc in spec_tables: _add('collapse_family_to_spec_table', stc.base_local_qualname, stc.location, stc.estimated_net_loc, stc.net_classes, f"zero-shim declarative spec table ({stc.subclass_count}/{stc.total_subclass_count} pure-data leaves -> typed spec table)", stc.command, sib=ctx.sibling_for_class(stc.base_fqn, stc.base_local_qualname.rsplit('.', 1)[-1]))
        for vtm in visitor_matches: _add('collapse_visitor_to_match', vtm.class_qualname, vtm.location, vtm.estimated_net_loc, vtm.net_classes, f"ast.NodeVisitor ({vtm.visit_method_count} visit_* method(s) -> native match/case function)", vtm.command)
        for sdm in sd_matches: _add('collapse_singledispatch_to_match', sdm.dispatcher_name, sdm.location, sdm.estimated_net_loc, sdm.net_classes, f"@singledispatch ({sdm.arm_count} @register arm(s) -> native match/case function)", sdm.command)
        for sl in stateful_enums:
            sc_n, tot_n = int(sl.extra['subclass_count']), int(sl.extra['total_subclass_count'] or sl.extra['subclass_count'])  # type: ignore[arg-type]
            _add('collapse_stateful_leaves_to_enum', sl.local_qualname, sl.location, sl.estimated_net_loc, sl.net_classes, f"stateful thin-leaf hierarchy ({f'{sc_n} dataclass leaves' if sc_n == tot_n else f'{sc_n}/{tot_n} thin leaves'} -> parameterized owner + Enum tag)", sl.command, executable=bool(sl.extra['executable']), sib=ctx.sibling_for_class(sl.cls_fqn, sl.local_qualname.rsplit('.', 1)[-1]))
        for esp in enum_pushes: _add('push_enum_switch', f"{esp.extra['enclosing_name']} -> {esp.extra['enum_local_qualname']}", esp.location, esp.estimated_net_loc, 0, f"external `{esp.extra['enum_local_qualname']}` {esp.extra['mode']} switch -> Enum property/method", esp.command)
        for ind in indirection_chains:
            root = ind.root
            _add(
                'collapse_indirection',
                f'{root.local_qualname} -> {ind.sink_display}',
                f'{root.rel_path}:{root.start_line}',
                ind.cost.net_loc,
                0,
                f'{ind.hop_count}-hop {root.edge.edge_kind} indirection chain ({ind.cost.net_loc:+d}L, {ind.cost.net_chars:+d}c)',
                ind.cli_command(index.root),
                sib=ctx.sibling_for_class(root.fqn, root.local_qualname.rsplit('.', 1)[-1]),
            )
        for fw in pure_fwds: _add('inline_forwarder', f"{fw.local_qualname}.{fw.extra['method_name']} -> {fw.extra['target_method']}", fw.location, fw.estimated_net_loc, 0, 'pure alias forwarder (inlines at every caller)', fw.command, sib=ctx.sibling_for_class(fw.cls_fqn, fw.local_qualname.rsplit('.', 1)[-1]))
        for zr in zero_callers: _add('suitcase', f'{zr.capability}.{zr.method}', zr.location, -8, 0, f'zero-caller suitcase (subclasses={zr.subclass_count})', adopt_cmd)
        for rt in bypasses:
            br = index.classes_by_fqn.get(rt.base)
            rloc = f'{index.relpath(index.module_source_path(br.owner_module))}:{br.start_line}' if br is not None else rt.leaves[0].location
            _add('impl13_leaf_family', f"{rt.base.rsplit('.', 1)[-1]} ({len(rt.leaves)} bypass leaves)", rloc, -max(len(rt.leaves), sum(len(l.bypasses) for l in rt.leaves)) * 10, 0, f"IMPL-13 MRO bypass family ({len(rt.leaves)} leaf pairs; examples=[{', '.join(l.leaf.rsplit('.', 1)[-1] for l in rt.leaves[:3])}])", MroQueryVerb.example_command(targets=(rt.base,), root_override=str(index.root)), executable=False, proposal=_propose_family_design(rt.base, subclass_count=rt.subclass_count, thin_leaf_count=rt.thin_leaf_count, zero_nominal_leaf_count=rt.zero_nominal_leaf_count, zero_nominal_leaf_loc=rt.zero_nominal_leaf_loc, nominal_contract_leaf_count=rt.nominal_contract_leaf_count, dup_method_copies=rt.dup_method_copies, bypass_pair_count=len(rt.leaves)))
        for mc in meth_clusters:
            sig = f"{mc.method}({', '.join(mc.params)})"
            _add('unrooted_contract', sig, mc.members[0][1] if mc.members else str(index.root), -mc.estimated_removable_loc, 0, f'unrooted contract across {mc.member_count} disjoint classes ({mc.module_count} modules)', mc.codemod_hint or par_cmd, executable=False, proposal=DesignProposal('extract_shared_protocol_or_base', round(min(0.9, 0.45 + 0.08 * min(mc.member_count, 5) + 0.05 * min(mc.module_count, 3)), 2), f'declare a shared base/protocol owning `{sig}` across {mc.member_count} disjoint classes in {mc.module_count} modules'))
        items.sort(key=NetNegativeCollapseItem.rank_key)
        zoom_root = _suggest_zoom_out_root(index.root, subtrees)
        subtree_depleted = (
            zoom_root is not None
            and not hand_wired
            and not zero_callers
            and len(meth_clusters) <= 2
            and max((m.estimated_removable_loc for m in motif_clusters), default=0) < 50
            and not any(
                (
                    dead_classes,
                    phantom_abcs,
                    single_consumers,
                    ns_classes,
                    sc_wrappers,
                    wrapper_towers,
                    shadow_enums,
                    hollow_enums,
                    stateful_enums,
                    enum_pushes,
                    indirection_chains,
                    pure_fwds,
                    shared_hoists,
                    dtos,
                    convs,
                )
            )
        )
        deep_summary = (
            ''
            if fast_only
            else (
                f' | indirection_chains={len(indirection_chains)}'
                f' | pure_forwarders={len(pure_fwds)}'
                f' | shared_member_hoists={len(shared_hoists)}'
                f' | dto_converter_clusters={len(dtos) + len(convs)}'
                f' | by_hand_capabilities={len(hand_wired)}'
                f' | zero_caller_suitcases={len(zero_callers)}'
                f' | unrooted_contracts={len(meth_clusters)}'
                f' | singledispatch_matrices={len(sd_matrices)}'
                f' | convergent_motifs={len(motif_clusters)}'
                f' | impl13_roots={len(bypasses)}'
                f' | impl13_leaf_pairs={sum(len(r.leaves) for r in bypasses)}'
                f' | pure_carve_monoliths(>={min_lines}L,~0_LOC)={len(monoliths)}'
                f"{(f' | suppressed_low_value_motifs(<{min_motif}L)={supp_motifs}' if supp_motifs else '')}"
                f"{(f' | external_abc_overrides_excluded={ext_abc_excl}' if ext_abc_excl else '')}"
            )
        )
        subtree_note = f" in {', '.join(subtrees)}" if subtrees else ''
        lines = [
            (
                f'LEVERAGE REPORT root={index.root}{subtree_note}'
                f' ({len(index.modules)} modules)'
                f"{(f' | with_siblings={len(ctx.siblings)}' if ctx.siblings else '')}"
                f"{(' | mode=fast-only' if fast_only else '')}"
            ),
            (
                f'  summary: net_negative_targets={len(items)}'
                f' | dead_modules={len(dead_mods)}'
                f' | thin_module_inlines={len(thin_mods)}'
                f' | dead_classes={len(dead_classes)}'
                f' | dead_private_methods={len(dead_priv)}'
                f' | phantom_abc_collapses={len(phantom_abcs)}'
                f' | single_consumer_collapses={len(single_consumers)}'
                f' | single_consumer_excluded={len(single_excluded)}'
                f' | namespace_class_collapses={len(ns_classes)}'
                f' | single_caller_wrappers={len(sc_wrappers)}'
                f' | wrapper_tower_collapses={len(wrapper_towers)}'
                f' | shadow_enum_strategies={len(shadow_enums)}'
                f' | dispatch_switches={len(disp_switches)}'
                + deep_summary
            ),
            (denom_ledger := ClassDenominatorLedger.build(ctx, subtrees, tuple([*(cf.step for cf in cartesian_factors), *(st.step for st in spec_tables), *(he.step for he in hollow_enums), *(se.step for se in stateful_enums if se.step), *(hs.step for hs in hollow_subs), *(ph.step for ph in phantom_abcs), *(sc.step for sc in single_consumers), *(ns.step for ns in ns_classes), *(sw.step for sw in sc_wrappers)]))).format_summary_line(),
        ]
        if subtree_depleted and zoom_root is not None:
            lines.extend(['  SUBTREE DEPLETED: few net-negative deletion targets remain in this scope — zoom out instead of nibbling tiny local helpers or adding wrapper classes:', f'    nra query leverage {zoom_root}', f'    nra query shared-members {zoom_root} --kind member --emit-chain | nra codemod chain --root {zoom_root} --skip-unproved --plan -', f'    nra query parallel-paths {zoom_root}', f'    nra fix --frontier {zoom_root}'])
        shown = limit.or_first(1000)
        if single_excluded:
            lines.append('  Single-owner leads withheld by indexed evidence:')
            lines.extend(f"    {d['location']} {d['cls_fqn']}: {d['reason']} (external refs={d['external_ref_count']}, base refs={d['base_ref_count']}, resolved children={len(d['known_child_fqns'])})" for d in shown.take(single_excluded))  # type: ignore[arg-type]
            lines.extend(shown.more(len(single_excluded), '    '))
        wflags = ''.join(f' --with {r}' for r in exp_roots)
        fast_cmd = f'nra query leverage {index.root}{wflags} --emit-chain --fast-only | nra codemod chain --root {index.root}{wflags} --skip-unproved --plan -'
        design_items, proved_items = [i for i in items if not i.executable], [i for i in items if i.executable]
        proved_net_loc, proved_net_cls = sum(i.estimated_net_loc for i in proved_items), sum(i.net_classes for i in proved_items)
        proved_headline = [i for i in proved_items if -i.estimated_net_loc >= 50][:3]
        if (arch_gens := [] if fast_only else _build_architectural_generators(index, items, dtos, meth_clusters, motif_clusters, fam_gens, subtrees)):
            lines.extend(['', f'0. ARCHITECTURAL GENERATORS — HIGHEST-LOC SUBSYSTEMS, CROSS-LAYER AXES & CLASS FAMILIES ({len(arch_gens)}):'])
            for g in shown.take(arch_gens):
                lines.append(f'  [{g.axis}] ~{g.estimated_loc} LOC ({g.breakdown})  {g.label}')
                if g.proposed_design is not None: lines.append(f'      {g.proposed_design.format_line()}')
                lines.append(f'      Inspect: {g.next_command}')
        lines.extend(['', f'1. NET-NEGATIVE COLLAPSE TARGETS — DO THESE FIRST (ranked by -net LOC, -cls tiebreaker; {len(items)} total: {len(design_items)} needs design, {len(proved_items)} native previews available):'])
        def _render_item(it: NetNegativeCollapseItem) -> None:
            ctag = f'{it.net_classes:+d} cls, ' if it.net_classes < 0 else ''
            stag = (f" [siblings={it.sibling_refs}: {', '.join(it.sibling_repos)}]" if it.sibling_refs else ' [siblings=0]') if ctx.explicit_siblings else ''
            size_tag, act = (f'{ctag}~{it.estimated_net_loc:+d} net LOC', 'Preview') if it.executable else (f'{ctag}~{-it.estimated_net_loc} shared LOC', 'Inspect')
            meta = [*(f'stmts={it.repeated_statements}' for _ in (1,) if it.repeated_statements), *(f'owner={it.common_owner}' for _ in (1,) if it.common_owner), *(f"spans=[{', '.join(it.source_spans[:3])}]" for _ in (1,) if it.source_spans), *(f"hooks=[{', '.join(it.differing_hooks[:3])}]" for _ in (1,) if it.differing_hooks), *(f'callers={it.caller_count}' for _ in (1,) if it.caller_count)]
            lines.append(f"  [{it.readiness_label}] [{it.kind}] {size_tag}  {it.title} ({it.location}){stag}{(f''' ({'; '.join(meta)})''' if meta else '')} — {it.detail}")
            if it.proposed_design is not None: lines.append(f'      {it.proposed_design.format_line()}')
            lines.append(f'      {act}: {it.next_command}')
        if fast_only:
            for it in shown.take(items): _render_item(it)
        else:
            for it in shown.take(design_items): _render_item(it)
            if proved_items:
                lines.append(f"  [native preview available] {len(proved_items)} unproved fast target(s) (~{proved_net_loc:+d} total net LOC{(f', {proved_net_cls:+d} cls' if proved_net_cls < 0 else '')}) -> {fast_cmd}")
                for it in proved_headline: _render_item(it)
        lines.extend(['', f'2. IMPL-1/2/3 DISPATCH SWITCHES — FAST AST LEAD FRONTIER ({len(disp_switches)} switch(es), >= 3 arms):'])
        for sw in shown.take(disp_switches):
            lines.extend([f'  [{sw.pattern_id}] {sw.arm_count} arms ({sw.span_lines}L)  {sw.enclosing_scope} on `{sw.subject}` ({sw.location})', f'      Next: {sw.next_command}'])
        leaf_pairs = sum(len(r.leaves) for r in bypasses)
        mod_groups: dict[str, list[LargeModuleRow]] = {}
        if not fast_only:
            lines.extend(['', f'3. CAPABILITY BY-HAND WIRING & SUITCASES (by_hand={len(hand_wired)}, zero_callers={len(zero_callers)}):'])
            for cr in shown.take(hand_wired):
                lines.append(f"  [by-hand] {cr.capability} ({cr.location})  inherits=[{', '.join(cr.inheriting_units)}]  by_hand=[{', '.join(cr.hand_wired_units)}]")
                lines.extend(f'      {s.text}' for s in cr.hand_sites)
            lines.extend(f"  [suitcase] {zr.capability}.{zr.method} ({zr.location}, subclasses={zr.subclass_count}){(f'''  [unresolved external base: {', '.join(zr.unresolved_external_bases)} — pass --with to check ABC contract]''' if zr.unresolved_external_bases else '')}" for zr in shown.take(zero_callers))
            lines.extend([f'  Next: {adopt_cmd}', '', f'4. PARALLEL UNROOTED CONTRACTS & CONVERGENT MOTIFS (contracts={len(meth_clusters)}, motifs={len(motif_clusters)}):'])
            lines.extend(f"  [contract] {r.method}({', '.join(r.params)})  ({r.member_count} disjoint classes, {r.module_count} modules) -> {r.codemod_hint}" for r in shown.take(meth_clusters))
            lines.extend(f"  [motif {m.score:.2f} {m.relation}] ~-{m.estimated_removable_loc} LOC ({m.file_count} files) {', '.join(x[0].rsplit('.', 1)[-1] for x in m.members[:4])}  ops=[{', '.join(m.shared_ops[:6])}]" for m in shown.take(motif_clusters))
            lines.extend([f'  Next: {par_cmd}', '', f'5. IMPL-13 MRO SPECIALIZATION BYPASSES ({len(bypasses)} roots, {leaf_pairs} leaf pairs):'])
            for rt in shown.take(bypasses):
                z_note = f' [{rt.zero_nominal_leaf_count} = {rt.zero_nominal_leaf_loc}L w/ 0 ext nominal use]' if rt.thin_leaf_count else ''
                d_note = f', {rt.dup_method_copies} dup method copies' if rt.dup_method_copies else ''
                lines.append(f"  {rt.base}: {len(rt.leaves)} leaf pairs{(f' ({rt.subclass_count} subclasses, {rt.total_subclass_loc}L total, {rt.thin_leaf_count} thin <={_THIN_LEAF_MAX_LOC}L = {rt.thin_leaf_loc}L{z_note}{d_note})' if rt.subclass_count else '')}; examples=[{', '.join(l.leaf for l in rt.leaves[:3])}]")
            if bypasses: lines.append('  Next: ' + MroQueryVerb.example_command(targets=(bypasses[0].base,), root_override=str(index.root)))
            for m in monoliths: mod_groups.setdefault(m.shape, []).append(m)
            lines.extend(['', f'6. LARGE MODULES >= {min_lines}L (class-dense modules need family collapse; multi-SCC modules are ~0 net LOC file carves) ({len(monoliths)}):'])
            for ms in mod_groups.values():
                lines.append(f'  {ms[0].heading} ({len(ms)}):')
                lines.extend(f'    {m.lines:5d}L ({m.declarations:3d} decls, {m.scc_count} SCCs, {len(m.class_names)} classes) {m.file}' for m in shown.take(ms))
                lines.append(f'    Next: {ms[0].next_command(index.root)}')
        lines.extend(['', f'{(3 if fast_only else 7)}. MEGA-BATCH COLLAPSE CHAIN (simultaneous waves + sequential fixpoint rounds):', f'  {fast_cmd}'])
        ranked_t = sorted(timings, key=lambda kv: (-kv[1], kv[0]))
        tot_ms = sum(ms for _, ms in timings)
        if bool(args.timing) and ranked_t:
            print(f"[nra query leverage] mode={('fast (auto-bounded)' if auto_bounded else 'fast' if fast_only else 'full')} total={tot_ms / 1000.0:.2f}s top phases: {', '.join(f'{p}={ms / 1000.0:.2f}s' for p, ms in ranked_t[:6])}", file=sys.stderr)
        return QueryResult.from_lines(lines, {
            'root': str(index.root), 'in_subtrees': list(subtrees), 'denominator_ledger': denom_ledger.to_payload(), 'with_siblings': [str(s.root) for s in ctx.siblings], 'explicit_with_siblings': list(exp_roots), 'fast_only': fast_only,
            'external_abc_overrides_excluded': ext_abc_excl, 'min_lines': min_lines, 'min_motif_loc': min_motif, 'min_net_loc': min_net, 'suppressed_low_value_motifs': supp_motifs,
            'subtree_depleted': subtree_depleted, 'suggested_parent_root': str(zoom_root) if zoom_root is not None else '',
            'architectural_generators': [r.to_payload() for r in shown.take(arch_gens)], 'collapse_targets': [i.to_payload() for i in shown.take(items)],
            'native_recipe_rollup': {'count': len(proved_items), 'total_estimated_net_loc': proved_net_loc, 'total_net_classes': proved_net_cls, 'headline_min_loc': 50, 'headline_targets': [i.to_payload() for i in proved_headline], 'chain_command': fast_cmd},
            'dead_modules': [r.to_payload() for r in shown.take(dead_mods)], 'thin_module_inlines': [r.to_payload() for r in shown.take(thin_mods)],
            'dead_classes': [r.to_payload() for r in shown.take(dead_classes)], 'dispatch_switches': [r.to_payload() for r in shown.take(disp_switches)],
            'phantom_abc_collapses': [r.to_payload() for r in shown.take(phantom_abcs)], 'single_consumer_collapses': [r.to_payload() for r in shown.take(single_consumers)],
            'single_consumer_exclusions': list(shown.take(single_excluded)), 'namespace_class_collapses': [r.to_payload() for r in shown.take(ns_classes)],
            'single_caller_wrappers': [r.to_payload() for r in shown.take(sc_wrappers)], 'wrapper_tower_collapses': [r.to_payload() for r in shown.take(wrapper_towers)],
            'shadow_enum_strategies': [r.to_payload() for r in shown.take(shadow_enums)],
            'indirection_chains': [c.to_payload(index.root) for c in shown.take(indirection_chains)],
            'pure_forwarders': [r.to_payload() for r in shown.take(pure_fwds)],
            'shared_member_hoists': [b.to_payload() for b in shown.take(shared_hoists)], 'dto_overlaps': [d.to_payload() for d in shown.take(dtos)],
            'converter_chains': [c.to_payload() for c in shown.take(convs)], 'hand_wired_capabilities': [r.to_payload() for r in shown.take(hand_wired)],
            'zero_caller_suitcases': [r.to_payload() for r in shown.take(zero_callers)], 'unrooted_contracts': [r.to_payload() for r in shown.take(meth_clusters)],
            'singledispatch_matrices': [r.to_payload() for r in shown.take(sd_matrices)], 'convergent_motifs': [r.to_payload() for r in shown.take(motif_clusters)],
            'impl13_bypasses': {'root_count': len(bypasses), 'leaf_pairs': leaf_pairs, 'roots': [r.to_payload() for r in shown.take(bypasses)]},
            'monoliths': [r.to_payload() for r in shown.take(monoliths)], 'monolith_shapes': {sh: len(ms) for sh, ms in mod_groups.items()},
            'mode': 'fast' if fast_only else 'full', 'auto_bounded': auto_bounded, 'total_resolve_ms': round(tot_ms, 1),
            'phase_timings_ms': [{'phase': p, 'elapsed_ms': round(ms, 1)} for p, ms in ranked_t],
        })
