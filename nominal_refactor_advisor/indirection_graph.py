"""Global Indirection Graph, C_B boundary classifier, Tarjan SCC condensation,
composed multi-hop binding closure, and joint net-LOC / net-char cost model.

Reuses NRA's existing ``RepositoryQueryIndex`` and ``ast_tools`` primitives
directly without maintaining a parallel call graph (Paper 1 Thms 3.2, 3.20,
4.6-4.8, 4.18, Prop 4.19; Paper 4 Thms 2.6, 5.5).
"""

from __future__ import annotations

import ast
import builtins
import copy
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.ast_tools import (
    CompactModuleIdentity,
    ParsedModule,
    fast_ast_nodes,
    is_docstring_statement,
    rewrite_ast,
    statements_without_docstring,
)
from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    QueryModuleRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.restated_fact_observations import ProjectEntryPoints

_MAX_RENDERED_LINE_CHARS: int = 200
_BENIGN_EXTERNAL_BASES: frozenset[str] = frozenset({
    'object',
    'ABC',
    'abc.ABC',
    'Generic',
    'typing.Generic',
    'NamedTuple',
    'typing.NamedTuple',
})
_HARD_ENUMERATION_BASE_TAILS: frozenset[str] = frozenset({
    'DeclaredChoice',
    'TitledChoice',
    'Enum',
    'IntEnum',
    'StrEnum',
    'Flag',
    'IntFlag',
    'ReprEnum',
    'NamedTuple',
    'TypedDict',
    'AutoRegisterMeta',
    'KeyedAutoRegistry',
    'AutoRegistry',
    'Sealed',
})
_DECLARED_FAMILY_BASE_TAILS: frozenset[str] = frozenset({
    DeclaredFamily.__name__,
    'FamilyMember',
})
_WIRE_BASE_TAILS: frozenset[str] = frozenset({
    'WireRecord',
    'CoercedWireRecord',
})
_ENUMERATION_BASE_TAILS: frozenset[str] = (
    _HARD_ENUMERATION_BASE_TAILS | _DECLARED_FAMILY_BASE_TAILS | _WIRE_BASE_TAILS
)
_BLOCKED_FIELD_SUBSET_KEYWORDS: frozenset[str] = frozenset({'affix', 'extensible'})
_FORBIDDEN_FIELD_SUBSET_MEMBERS: frozenset[str] = frozenset(
    {
        '__init_subclass__',
        '__registry__',
        '__registry_key__',
        '__registry_family__',
        '__match_args__',
        'entry_point_group',
    }
)
_IDENTITY_TYPE_TEST_CALLS: frozenset[str] = frozenset({
    'isinstance',
    'issubclass',
    'type',
})
_DYNAMIC_ATTR_CALLS: frozenset[str] = frozenset({
    'getattr',
    'hasattr',
    'setattr',
    'delattr',
    'attrgetter',
    'import_module',
})
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_IDENT_TOKEN_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')


def _method_owner_fqn(
    index: RepositoryQueryIndex,
    class_fqn: str,
    member_name: str,
    *,
    skip_self: bool = False,
) -> str | None:
    resolved = index.method_owner(class_fqn, member_name, skip_self=skip_self)
    if resolved is None:
        return None
    owner_rec, _ = resolved
    return owner_rec.fqn


def _slice_node_source(lines: Sequence[str], node: ast.stmt | ast.expr) -> str:
    end_lineno = node.end_lineno
    end_col = node.end_col_offset
    if end_lineno is None or end_col is None:
        return ast.unparse(node)
    lineno = node.lineno
    col = node.col_offset
    if lineno == end_lineno:
        return lines[lineno - 1][col:end_col]
    parts = [lines[lineno - 1][col:]]
    parts.extend(lines[lineno:end_lineno - 1])
    parts.append(lines[end_lineno - 1][:end_col])
    return ''.join(parts)


# ---------------------------------------------------------------------------
# Nominal C_B & Effect Boundary Protection Family (Paper 1 + Paper 4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BoundaryProtection(ABC):
    """Fail-closed reason an indirection node must not be contracted."""

    category: ClassVar[str]
    theorem_ref: ClassVar[str]
    detail: str

    def format_reason(self) -> str:
        return f'[{self.category} | {self.theorem_ref}] {self.detail}'


@dataclass(frozen=True, slots=True)
class AncestorOverrideBoundary(BoundaryProtection):
    category: ClassVar[str] = 'C_B:dispatch:ancestor_override'
    theorem_ref: ClassVar[str] = 'Paper1 Thm 3.20 / Thm 4.18'


@dataclass(frozen=True, slots=True)
class SubclassOverrideBoundary(BoundaryProtection):
    category: ClassVar[str] = 'C_B:dispatch:subclass_override'
    theorem_ref: ClassVar[str] = 'Paper1 Thm 3.20 / Thm 4.18'


@dataclass(frozen=True, slots=True)
class OpaqueExternalBaseBoundary(BoundaryProtection):
    category: ClassVar[str] = 'C_B:dispatch:opaque_external_base'
    theorem_ref: ClassVar[str] = 'Paper4 Thm 5.5'


@dataclass(frozen=True, slots=True)
class SelfDispatchConflictBoundary(BoundaryProtection):
    category: ClassVar[str] = 'C_B:dispatch:open_recursion'
    theorem_ref: ClassVar[str] = 'Paper1 Prop 4.19'


@dataclass(frozen=True, slots=True)
class NominalIdentityBoundary(BoundaryProtection):
    category: ClassVar[str] = 'C_B:identity'
    theorem_ref: ClassVar[str] = 'Paper1 Thm 3.2 / Thm 3.20'


@dataclass(frozen=True, slots=True)
class FamilyEnumerationBoundary(BoundaryProtection):
    category: ClassVar[str] = 'C_B:enumeration'
    theorem_ref: ClassVar[str] = 'Paper1 Thm 3.20'


@dataclass(frozen=True, slots=True)
class StringEntrypointBoundary(BoundaryProtection):
    category: ClassVar[str] = 'dynamic:string_entrypoint'
    theorem_ref: ClassVar[str] = 'Paper4 Thm 2.6'


@dataclass(frozen=True, slots=True)
class PublicSurfaceBoundary(BoundaryProtection):
    category: ClassVar[str] = 'boundary:public_api'
    theorem_ref: ClassVar[str] = 'Paper4 Thm 2.6'


@dataclass(frozen=True, slots=True)
class CallableEscapeBoundary(BoundaryProtection):
    category: ClassVar[str] = 'effect:callable_escape'
    theorem_ref: ClassVar[str] = 'Paper4 Thm 2.6'


@dataclass(frozen=True, slots=True)
class RecursionCycleBoundary(BoundaryProtection):
    category: ClassVar[str] = 'graph:recursion_scc'
    theorem_ref: ClassVar[str] = 'Tarjan SCC'


@dataclass(frozen=True, slots=True)
class ImpureEffectBoundary(BoundaryProtection):
    category: ClassVar[str] = 'effect:evaluation_safety'
    theorem_ref: ClassVar[str] = 'Paper4 Thm 2.6'


@dataclass(frozen=True, slots=True)
class ImportCycleBoundary(BoundaryProtection):
    category: ClassVar[str] = 'graph:import_cycle'
    theorem_ref: ClassVar[str] = 'Acyclic Module Graph'


@dataclass(frozen=True, slots=True)
class CostInflationBoundary(BoundaryProtection):
    category: ClassVar[str] = 'cost:non_negative_delta'
    theorem_ref: ClassVar[str] = 'Strict Compression Gate'


# ---------------------------------------------------------------------------
# Nominal Indirection Edge Family
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IndirectionEdge(ABC):
    """One directed indirection relationship in the global indirection graph."""

    edge_kind: ClassVar[str]
    is_callable_edge: ClassVar[bool] = True
    source_fqn: str
    target_raw: str
    target_fqn: str

    def next_chain_node(
        self,
        nodes: Mapping[str, CallableIndirectionNode],
    ) -> CallableIndirectionNode | None:
        if not self.target_fqn:
            return None
        return nodes.get(self.target_fqn)

    def append_caller_count_protections(
        self,
        fqn: str,
        call_count: int,
        out: list[BoundaryProtection],
    ) -> None:
        return None

    def append_method_escape_protections(
        self,
        fqn: str,
        escape_count: int,
        out: list[BoundaryProtection],
    ) -> None:
        if escape_count > 0:
            out.append(CallableEscapeBoundary(f'{fqn} has {escape_count} non-call attribute reference(s)'))

    def accepts_method_site_expr(self, site_expr: ast.expr) -> bool:
        return isinstance(site_expr, ast.Call)

    def delegate_facade_group(self, class_fqn: str) -> tuple[str, str, bool] | None:
        return None

    def matches_delegation_filter(self) -> bool:
        return False

    def compose_hop(
        self,
        *,
        hop_idx: int,
        node: CallableIndirectionNode,
        remaining_nodes: Sequence[CallableIndirectionNode],
        cur_expr: ast.expr,
        receiver_expr: ast.expr | None,
        class_expr: ast.expr | None,
    ) -> tuple[ast.expr | None, bool]:
        """Apply one hop substitution. Returns ``(new_expr, finished_chain)``."""
        if isinstance(cur_expr, ast.IfExp):
            body_is_call = isinstance(cur_expr.body, ast.Call)
            else_is_call = isinstance(cur_expr.orelse, ast.Call)
            if body_is_call and not else_is_call:
                sub_res = compose_chain_call_expr(remaining_nodes, cur_expr.body)
                if sub_res is None:
                    return (None, True)
                return (ast.IfExp(test=cur_expr.test, body=sub_res, orelse=cur_expr.orelse), True)
            if else_is_call and not body_is_call:
                sub_res = compose_chain_call_expr(remaining_nodes, cur_expr.orelse)
                if sub_res is None:
                    return (None, True)
                return (ast.IfExp(test=cur_expr.test, body=cur_expr.body, orelse=sub_res), True)
            return (None, True)

        if not isinstance(cur_expr, ast.Call):
            return (None, True)
        is_static = 'staticmethod' in node.decorators
        is_cls = 'classmethod' in node.decorators
        ok, hop_recv, hop_cls = node.resolve_hop_receivers(
            hop_idx=hop_idx,
            cur_expr=cur_expr,
            receiver_expr=receiver_expr,
            class_expr=class_expr,
            is_static=is_static,
            is_cls=is_cls,
        )
        if not ok:
            return (None, True)
        nxt = substitute_callable_expr(
            node.fn_ast,
            node.body_expr,
            cur_expr.args,
            cur_expr.keywords,
            receiver_expr=hop_recv,
            is_staticmethod=is_static,
            is_classmethod=is_cls,
            class_expr=hop_cls,
        )
        return (nxt, False)

    @abstractmethod
    def describe(self) -> str: ...


@dataclass(frozen=True, slots=True)
class CallableIndirectionEdge(IndirectionEdge):
    """Callable-level indirection edge participating in multi-hop contraction."""

    is_callable_edge: ClassVar[bool] = True


@dataclass(frozen=True, slots=True)
class StructuralIndirectionEdge(IndirectionEdge):
    """Class-hierarchy or thin-module edge composed in the fixpoint cascade."""

    is_callable_edge: ClassVar[bool] = False


@dataclass(frozen=True, slots=True)
class PureCallForwardEdge(CallableIndirectionEdge):
    edge_kind: ClassVar[str] = 'pure_call_forward'

    def describe(self) -> str:
        return f'pure forward -> {self.target_fqn or self.target_raw}'


@dataclass(frozen=True, slots=True)
class StarPassthroughEdge(CallableIndirectionEdge):
    edge_kind: ClassVar[str] = 'star_passthrough'

    def describe(self) -> str:
        return f'*args/**kwargs relay -> {self.target_fqn or self.target_raw}'


@dataclass(frozen=True, slots=True)
class ArgRepackForwardEdge(CallableIndirectionEdge):
    edge_kind: ClassVar[str] = 'arg_repack_forward'

    def describe(self) -> str:
        return f'arg-repack relay -> {self.target_fqn or self.target_raw}'


@dataclass(frozen=True, slots=True)
class SingleCallerRestrictedEdge(CallableIndirectionEdge):
    """Callable edge restricted to single-caller contraction (Paper 1 Thm 4.7)."""

    single_caller_label: ClassVar[str]

    def append_caller_count_protections(
        self,
        fqn: str,
        call_count: int,
        out: list[BoundaryProtection],
    ) -> None:
        if call_count > 1:
            out.append(
                ImpureEffectBoundary(
                    f'{self.single_caller_label} {fqn} has {call_count} call sites (restricted to single-caller)'
                )
            )


@dataclass(frozen=True, slots=True)
class ComputedArgRepackEdge(SingleCallerRestrictedEdge):
    """Arg-repack forwarding edge injecting computed calls; single-caller only to prevent IMPL-12."""

    edge_kind: ClassVar[str] = 'computed_arg_repack'
    single_caller_label: ClassVar[str] = 'computed-arg factory/repack'

    def describe(self) -> str:
        return f'computed-arg repack -> {self.target_fqn or self.target_raw}'


@dataclass(frozen=True, slots=True)
class GuardRelayEdge(SingleCallerRestrictedEdge):
    edge_kind: ClassVar[str] = 'guard_relay'
    single_caller_label: ClassVar[str] = 'guard/IfExp relay'

    def describe(self) -> str:
        return f'guard/IfExp relay -> {self.target_fqn or self.target_raw}'


@dataclass(frozen=True, slots=True)
class AttrAliasEdge(CallableIndirectionEdge):
    edge_kind: ClassVar[str] = 'attr_alias'
    attr_chain: tuple[str, ...]
    is_property: bool
    coerces_str: bool = False

    def next_chain_node(
        self,
        nodes: Mapping[str, CallableIndirectionNode],
    ) -> CallableIndirectionNode | None:
        return None

    def append_method_escape_protections(
        self,
        fqn: str,
        escape_count: int,
        out: list[BoundaryProtection],
    ) -> None:
        if not self.is_property:
            super().append_method_escape_protections(fqn, escape_count, out)

    def accepts_method_site_expr(self, site_expr: ast.expr) -> bool:
        if self.is_property:
            return True
        return isinstance(site_expr, ast.Call)

    def compose_hop(
        self,
        *,
        hop_idx: int,
        node: CallableIndirectionNode,
        remaining_nodes: Sequence[CallableIndirectionNode],
        cur_expr: ast.expr,
        receiver_expr: ast.expr | None,
        class_expr: ast.expr | None,
    ) -> tuple[ast.expr | None, bool]:
        if hop_idx != 0:
            return (None, True)
        recv: ast.expr | None
        if self.is_property:
            if not isinstance(cur_expr, ast.Attribute):
                return (None, True)
            recv = receiver_expr or cur_expr.value
        else:
            if not _is_zero_arg_call(cur_expr):
                return (None, True)
            assert isinstance(cur_expr, ast.Call)
            recv = receiver_expr or (cur_expr.func.value if isinstance(cur_expr.func, ast.Attribute) else None)
        if recv is None:
            return (None, True)
        nxt = substitute_callable_expr(node.fn_ast, node.body_expr, (), (), receiver_expr=recv)
        return (nxt, False)

    def describe(self) -> str:
        path = '.'.join(self.attr_chain)
        prefix = 'str(self.' if self.coerces_str else 'self.'
        suffix = ')' if self.coerces_str else ''
        kind = '@property' if self.is_property else '0-arg getter'
        return f'{kind} alias -> {prefix}{path}{suffix}'


@dataclass(frozen=True, slots=True)
class DelegateMethodEdge(CallableIndirectionEdge):
    edge_kind: ClassVar[str] = 'delegate_method'
    delegate_attr: str
    delegate_member: str
    delegate_is_cached_property: bool

    def delegate_facade_group(self, class_fqn: str) -> tuple[str, str, bool] | None:
        return (class_fqn, self.delegate_attr, self.delegate_is_cached_property)

    def matches_delegation_filter(self) -> bool:
        return True

    def describe(self) -> str:
        via = f'@cached_property self.{self.delegate_attr}' if self.delegate_is_cached_property else f'self.{self.delegate_attr}'
        return f'delegate via {via}.{self.delegate_member}'


@dataclass(frozen=True, slots=True)
class HierarchyHopEdge(StructuralIndirectionEdge):
    edge_kind: ClassVar[str] = 'hierarchy_hop'
    codemod_verb: str
    file_path: str
    local_qualname: str

    def describe(self) -> str:
        return f'{self.codemod_verb} ({self.local_qualname} -> {self.target_fqn or self.target_raw})'


@dataclass(frozen=True, slots=True)
class ModuleRelayEdge(StructuralIndirectionEdge):
    edge_kind: ClassVar[str] = 'module_relay'
    file_path: str
    dest_file_path: str

    def describe(self) -> str:
        return f'inline-thin-module ({self.source_fqn} -> {self.target_fqn or self.target_raw})'


# ---------------------------------------------------------------------------
# Orthogonal Capability Mixins & Graph Nodes (Paper 1 Prop 4.2 — Multiple Inheritance)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class IndirectionLocation(CompactModuleIdentity):
    """Source location capability shared via native inheritance (zero forwarding)."""

    rel_path: str
    local_qualname: str


@dataclass(frozen=True, kw_only=True)
class ClassScopedIndirection(IndirectionLocation):
    """Class-owned location capability shared by method nodes and delegation facades."""

    class_fqn: str


@dataclass(frozen=True, kw_only=True)
class ClassifiedIndirectionBody:
    """Classified callable body capability shared by raw candidates and graph nodes."""

    edge: IndirectionEdge
    body_expr: ast.expr
    returns_value: bool


@dataclass(frozen=True, kw_only=True)
class CallableIndirectionNode(IndirectionLocation, ClassifiedIndirectionBody, ABC):
    """One callable declaration participating in the indirection graph."""

    fqn: str
    member_name: str
    start_line: int
    end_line: int
    loc: int
    char_count: int
    is_async: bool
    decorators: tuple[str, ...]
    protections: tuple[BoundaryProtection, ...]
    direct_caller_count: int
    escape_count: int
    fn_ast: ast.FunctionDef | ast.AsyncFunctionDef
    free_names: frozenset[str]

    @property
    def is_protected(self) -> bool:
        return bool(self.protections)

    @abstractmethod
    def dynamic_string_guard_names(self) -> tuple[str, ...]: ...

    @abstractmethod
    def call_sites_from(
        self,
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
    ) -> Sequence[_IndexedCallSite]: ...

    @abstractmethod
    def accepts_site_expr(self, site_expr: ast.expr) -> bool: ...

    @abstractmethod
    def delegate_facade_group(self) -> tuple[str, str, bool] | None: ...

    @abstractmethod
    def resolve_hop_receivers(
        self,
        *,
        hop_idx: int,
        cur_expr: ast.Call,
        receiver_expr: ast.expr | None,
        class_expr: ast.expr | None,
        is_static: bool,
        is_cls: bool,
    ) -> tuple[bool, ast.expr | None, ast.expr | None]: ...

    @abstractmethod
    def find_ast_in_module(self, module: ast.Module) -> ast.FunctionDef | ast.AsyncFunctionDef | None: ...

    def declaring_class_symbols(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True, kw_only=True)
class FunctionIndirectionNode(CallableIndirectionNode):
    """Top-level module function participating in the indirection graph."""

    def dynamic_string_guard_names(self) -> tuple[str, ...]:
        return (self.member_name,)

    def call_sites_from(
        self,
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
    ) -> Sequence[_IndexedCallSite]:
        return func_call_sites.get(self.fqn, ())

    def accepts_site_expr(self, site_expr: ast.expr) -> bool:
        return isinstance(site_expr, ast.Call)

    def delegate_facade_group(self) -> tuple[str, str, bool] | None:
        return None

    def resolve_hop_receivers(
        self,
        *,
        hop_idx: int,
        cur_expr: ast.Call,
        receiver_expr: ast.expr | None,
        class_expr: ast.expr | None,
        is_static: bool,
        is_cls: bool,
    ) -> tuple[bool, ast.expr | None, ast.expr | None]:
        return (True, None, None)

    def find_ast_in_module(self, module: ast.Module) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        for stmt in module.body:
            match stmt:
                case (ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name)) if name == self.member_name:
                    return stmt
        return None


@dataclass(frozen=True, kw_only=True)
class MethodIndirectionNode(CallableIndirectionNode, ClassScopedIndirection):
    """Class method or property participating in the indirection graph."""

    def dynamic_string_guard_names(self) -> tuple[str, ...]:
        return ()

    def call_sites_from(
        self,
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
    ) -> Sequence[_IndexedCallSite]:
        return method_call_sites.get(self.fqn, ())

    def accepts_site_expr(self, site_expr: ast.expr) -> bool:
        return self.edge.accepts_method_site_expr(site_expr)

    def delegate_facade_group(self) -> tuple[str, str, bool] | None:
        return self.edge.delegate_facade_group(self.class_fqn)

    def declaring_class_symbols(self) -> frozenset[str]:
        return frozenset((self.class_fqn,))

    def resolve_hop_receivers(
        self,
        *,
        hop_idx: int,
        cur_expr: ast.Call,
        receiver_expr: ast.expr | None,
        class_expr: ast.expr | None,
        is_static: bool,
        is_cls: bool,
    ) -> tuple[bool, ast.expr | None, ast.expr | None]:
        if is_static:
            return (True, None, None)
        if hop_idx == 0:
            attr_recv = cur_expr.func.value if isinstance(cur_expr.func, ast.Attribute) else None
            if is_cls:
                return (True, None, class_expr or attr_recv)
            return (True, receiver_expr or attr_recv, None)
        if isinstance(cur_expr.func, ast.Attribute):
            if is_cls:
                return (True, None, cur_expr.func.value)
            return (True, cur_expr.func.value, None)
        return (False, None, None)

    def find_ast_in_module(self, module: ast.Module) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        cls_name = self.local_qualname.rsplit('.', 1)[0]
        for stmt in module.body:
            match stmt:
                case ast.ClassDef(name=cname, body=cbody) if cname == cls_name:
                    for cstmt in cbody:
                        match cstmt:
                            case (ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name)) if name == self.member_name:
                                return cstmt
        return None


@dataclass(frozen=True, slots=True)
class ChainCostEstimate:
    """Exact projected line and byte delta for contracting a chain."""

    decl_loc_saved: int
    decl_chars_saved: int
    call_loc_delta: int
    call_chars_delta: int
    import_loc_delta: int
    import_chars_delta: int
    rewritten_call_count: int
    max_rendered_line_chars: int

    @property
    def net_loc(self) -> int:
        return -self.decl_loc_saved + self.call_loc_delta + self.import_loc_delta

    @property
    def net_chars(self) -> int:
        return -self.decl_chars_saved + self.call_chars_delta + self.import_chars_delta

    @property
    def is_strictly_net_negative(self) -> bool:
        return (
            self.net_loc < 0
            and self.net_chars < 0
            and self.max_rendered_line_chars <= _MAX_RENDERED_LINE_CHARS
        )


@dataclass(frozen=True, slots=True)
class ContractibleChain:
    """One maximal (or single-hop) contractible callable indirection chain."""

    nodes: tuple[CallableIndirectionNode, ...]
    sink_display: str
    sink_fqn: str
    cost: ChainCostEstimate
    protections: tuple[BoundaryProtection, ...]

    @property
    def hop_count(self) -> int:
        return len(self.nodes)

    @property
    def root(self) -> CallableIndirectionNode:
        return self.nodes[0]

    @property
    def is_contractible(self) -> bool:
        return not self.protections and self.cost.is_strictly_net_negative

    @property
    def is_delegation_facade(self) -> bool:
        return any(n.edge.matches_delegation_filter() for n in self.nodes)

    def chain_step(self, *, fast_only: bool = False) -> tuple[str, ...]:
        base = ('collapse-indirection', self.root.file_path, self.root.local_qualname)
        return (*base, '--fast-only') if fast_only else base

    def cli_command(self, root_path: Path) -> str:
        node = self.root
        return (
            f'nra codemod collapse-indirection --root {root_path} '
            f'{node.rel_path} {node.local_qualname}'
        )

    def to_payload(self, root_path: Path) -> dict[str, object]:
        return {
            'root_fqn': self.root.fqn,
            'location': f'{self.root.rel_path}:{self.root.start_line}',
            'hops': [n.fqn for n in self.nodes],
            'hop_count': self.hop_count,
            'edge_kinds': [n.edge.edge_kind for n in self.nodes],
            'sink': self.sink_fqn or self.sink_display,
            'callers': self.cost.rewritten_call_count,
            'net_loc': self.cost.net_loc,
            'net_chars': self.cost.net_chars,
            'command': self.cli_command(root_path),
        }


@dataclass(frozen=True, kw_only=True)
class DelegateFacadeCluster(ClassScopedIndirection):
    """A class delegating >= 2 methods through one attribute or @cached_property."""

    delegate_attr: str
    delegate_is_cached_property: bool
    nodes: tuple[CallableIndirectionNode, ...]
    contractible_nodes: tuple[CallableIndirectionNode, ...]
    protected_nodes: tuple[CallableIndirectionNode, ...]
    estimated_net_loc: int
    estimated_net_chars: int

    @property
    def total_methods(self) -> int:
        return len(self.nodes)


@dataclass(frozen=True, slots=True)
class IndirectionGraphReport:
    """Full read-only indirection graph analysis for a repository or subtree."""

    root: Path
    module_count: int = 0
    nodes: Mapping[str, CallableIndirectionNode] = field(default_factory=dict)
    sccs: tuple[tuple[str, ...], ...] = ()
    chains: tuple[ContractibleChain, ...] = ()
    delegate_facades: tuple[DelegateFacadeCluster, ...] = ()
    hierarchy_hops: tuple[HierarchyHopEdge, ...] = ()
    module_relays: tuple[ModuleRelayEdge, ...] = ()

    @property
    def contractible_chains(self) -> tuple[ContractibleChain, ...]:
        return tuple(c for c in self.chains if c.is_contractible)

    @property
    def protected_chains(self) -> tuple[ContractibleChain, ...]:
        return tuple(c for c in self.chains if not c.is_contractible)

    @property
    def multi_hop_chains(self) -> tuple[ContractibleChain, ...]:
        return tuple(c for c in self.chains if c.hop_count >= 2)

    def to_payload(self) -> dict[str, object]:
        contractible = self.contractible_chains
        return {
            'root': str(self.root),
            'module_count': self.module_count,
            'node_count': len(self.nodes),
            'nontrivial_scc_count': len(self.sccs),
            'chain_count': len(self.chains),
            'multi_hop_chain_count': len(self.multi_hop_chains),
            'contractible_chain_count': len(contractible),
            'estimated_net_loc': sum(c.cost.net_loc for c in contractible),
            'estimated_net_chars': sum(c.cost.net_chars for c in contractible),
            'delegate_facade_count': len(self.delegate_facades),
            'hierarchy_hop_count': len(self.hierarchy_hops),
            'module_relay_count': len(self.module_relays),
            'contractible_chains': [c.to_payload(self.root) for c in contractible],
            'delegate_facades': [
                {
                    'class_fqn': f.class_fqn,
                    'location': f'{f.rel_path}:{f.nodes[0].start_line}',
                    'delegate_attr': f.delegate_attr,
                    'cached_property': f.delegate_is_cached_property,
                    'total_methods': f.total_methods,
                    'contractible_methods': len(f.contractible_nodes),
                    'protected_methods': len(f.protected_nodes),
                    'estimated_net_loc': f.estimated_net_loc,
                    'estimated_net_chars': f.estimated_net_chars,
                }
                for f in self.delegate_facades
            ],
            'protected_sample': [
                {
                    'fqn': c.root.fqn,
                    'location': f'{c.root.rel_path}:{c.root.start_line}',
                    'edge_kind': c.root.edge.edge_kind,
                    'reasons': [p.format_reason() for p in c.protections],
                }
                for c in self.protected_chains[:50]
            ],
        }


# ---------------------------------------------------------------------------
# AST & Expression Safety Helpers
# ---------------------------------------------------------------------------


def _decorator_name(dec: ast.expr) -> str:
    match dec:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=attr):
            return attr
        case ast.Call(func=fn):
            return _decorator_name(fn)
    return '<complex>'


def _attr_chain(expr: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return tuple(reversed(parts))
    return None


def _expr_is_pure_atomic(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Name():
            return True
        case ast.Attribute(value=val):
            return _expr_is_pure_atomic(val)
    return False


def _expr_is_pure_default(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant():
            return True
        case ast.UnaryOp(op=ast.UAdd() | ast.USub() | ast.Not(), operand=operand):
            return _expr_is_pure_default(operand)
        case ast.Tuple(elts=elts):
            return all(_expr_is_pure_default(el) for el in elts)
        case ast.Name(id=name):
            return name in {'None', 'True', 'False'}
    return False


def _expr_has_unsafe_side_effect(expr: ast.expr) -> bool:
    for node in fast_ast_nodes(expr):
        match node:
            case ast.NamedExpr() | ast.Yield() | ast.YieldFrom() | ast.Await() | ast.Lambda():
                return True
    return False


def _expr_has_comprehension(expr: ast.expr) -> bool:
    for node in fast_ast_nodes(expr):
        match node:
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                return True
    return False


def _expr_is_safe_receiver_for_inline(expr: ast.expr) -> bool:
    if _expr_is_pure_atomic(expr):
        return True
    match expr:
        case ast.Subscript(value=val, slice=slc):
            return _expr_is_safe_receiver_for_inline(val) and _expr_is_pure_atomic(slc)
    return False


def _expr_free_names(expr: ast.expr, bound_params: frozenset[str]) -> frozenset[str]:
    names: set[str] = set()
    excluded = bound_params | _BUILTIN_NAMES
    for node in fast_ast_nodes(expr):
        match node:
            case ast.Name(id=nid, ctx=ast.Load()) if nid not in excluded:
                names.add(nid)
    return frozenset(names)


def _is_docstring_constant(node: ast.Constant, parents: Mapping[ast.AST, ast.AST]) -> bool:
    stmt = parents.get(node)
    if not isinstance(stmt, ast.Expr) or not is_docstring_statement(stmt):
        return False
    owner = parents.get(stmt)
    match owner:
        case ast.Module(body=[first, *_]) | ast.ClassDef(body=[first, *_]) | ast.FunctionDef(body=[first, *_]) | ast.AsyncFunctionDef(body=[first, *_]):
            return first is stmt
    return False


def _extract_module_all_exports(tree: ast.Module) -> frozenset[str]:
    exports: set[str] = set()
    for stmt in tree.body:
        value: ast.expr | None = None
        match stmt:
            case ast.Assign(targets=[ast.Name(id='__all__')], value=assigned):
                value = assigned
            case ast.AnnAssign(target=ast.Name(id='__all__'), value=assigned):
                value = assigned
        match value:
            case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
                for elt in elts:
                    match elt:
                        case ast.Constant(value=str() as item):
                            exports.add(item)
    return frozenset(exports)


def _extract_reexported_fqns(tree: ast.Module, is_init_or_facade: bool) -> frozenset[str]:
    """Capture explicit `from pkg.mod import X as X` re-exports and __init__ exports."""
    out: set[str] = set()
    for stmt in tree.body:
        match stmt:
            case ast.ImportFrom(module=str() as mod, level=0, names=aliases) if mod:
                for alias in aliases:
                    if alias.name == '*':
                        continue
                    if alias.asname == alias.name or is_init_or_facade:
                        out.add(f'{mod}.{alias.name}')
    return frozenset(out)


def _node_char_count(source_lines: Sequence[str], start_line: int, end_line: int) -> int:
    return sum(len(line) for line in source_lines[max(start_line - 1, 0):end_line])


def _decl_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    if node.decorator_list:
        return min(d.lineno for d in node.decorator_list)
    return node.lineno


def _is_zero_arg_call(expr: ast.expr) -> bool:
    match expr:
        case ast.Call(args=[], keywords=[]):
            return True
    return False


def _is_double_star_kw(kw: ast.keyword) -> bool:
    match kw:
        case ast.keyword(arg=None):
            return True
    return False


def _matches_starred_name(arg: ast.expr, target_name: str) -> bool:
    match arg:
        case ast.Starred(value=ast.Name(id=nid)):
            return nid == target_name
    return False


def _matches_dblstar_name(kw: ast.keyword, target_name: str) -> bool:
    match kw:
        case ast.keyword(arg=None, value=ast.Name(id=nid)):
            return nid == target_name
    return False


def _extract_guard_relay_call(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    body: Sequence[ast.stmt],
) -> tuple[ast.IfExp, ast.Call] | None:
    if isinstance(fn, ast.AsyncFunctionDef):
        return None
    match body:
        case [
            ast.If(test=test_expr, body=[ast.Return(value=ast.expr() as early_val)], orelse=[]),
            ast.Return(value=ast.Call() as fallback_call),
        ]:
            guard_expr = ast.IfExp(
                test=copy.deepcopy(test_expr),
                body=copy.deepcopy(early_val),
                orelse=copy.deepcopy(fallback_call),
            )
            return (guard_expr, fallback_call)
    return None


def _is_zero_arg_instance_method(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    is_static: bool,
    is_cls: bool,
    returns_val: bool,
    self_name: str,
) -> bool:
    if is_static or is_cls:
        return False
    if not returns_val or not self_name:
        return False
    args = fn.args
    if len(args.args) != 1:
        return False
    return not any((args.posonlyargs, args.kwonlyargs, args.vararg, args.kwarg))


def _unwrap_str_coercion(is_prop: bool, val: ast.expr) -> tuple[bool, ast.expr]:
    if not is_prop:
        return (False, val)
    match val:
        case ast.Call(func=ast.Name(id='str'), args=[inner], keywords=[]):
            return (True, inner)
    return (False, val)


def _is_self_attr_chain(chain: tuple[str, ...], self_name: str) -> bool:
    return len(chain) >= 2 and chain[0] == self_name


def _is_delegate_target_chain(
    tgt_chain: tuple[str, ...],
    *,
    is_static: bool,
    is_cls: bool,
    self_name: str,
) -> bool:
    if is_static or is_cls:
        return False
    if not self_name:
        return False
    return len(tgt_chain) == 3 and tgt_chain[0] == self_name


# ---------------------------------------------------------------------------
# Composed Call-Site Substitution Engine (Multi-Hop + *args/**kwargs + Guards)
# ---------------------------------------------------------------------------


def substitute_callable_expr(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    body_expr: ast.expr,
    call_args: Sequence[ast.expr],
    call_keywords: Sequence[ast.keyword],
    *,
    receiver_expr: ast.expr | None = None,
    is_staticmethod: bool = False,
    is_classmethod: bool = False,
    class_expr: ast.expr | None = None,
) -> ast.expr | None:
    """Substitute call arguments (and optional receiver) into ``body_expr``.

    Supports:
    - positional-only, positional-or-keyword, and keyword-only parameters,
    - pure default parameter values,
    - pure ``*args`` / ``**kwargs`` pass-through calls (single-hop or composed!),
    - ``IfExp`` / None-guard expressions when argument evaluation is preserved.

    Returns ``None`` if binding cannot be proved exact and side-effect-safe.
    """
    arguments = fn.args
    pos_params = list(arguments.posonlyargs) + list(arguments.args)
    kwonly_params = list(arguments.kwonlyargs)
    self_param_name: str | None = None

    if (receiver_expr is not None and not is_staticmethod) or (is_classmethod and class_expr is not None):
        if not pos_params:
            return None
        self_param_name = pos_params[0].arg
        pos_params = pos_params[1:]

    vararg_name = arguments.vararg.arg if arguments.vararg else None
    kwarg_name = arguments.kwarg.arg if arguments.kwarg else None

    has_call_starred = any(isinstance(a, ast.Starred) for a in call_args)
    has_call_dblstar = any(_is_double_star_kw(kw) for kw in call_keywords)

    bound: dict[str, ast.expr] = {}
    extra_pos: list[ast.expr] = []
    extra_kw: list[ast.keyword] = []

    if self_param_name is not None:
        target_recv = class_expr if is_classmethod and class_expr is not None else receiver_expr
        if target_recv is None:
            return None
        bound[self_param_name] = target_recv

    if has_call_starred:
        if vararg_name is None:
            return None
        if len(pos_params) > 0:
            first_star = next(i for i, a in enumerate(call_args) if isinstance(a, ast.Starred))
            if first_star < len(pos_params):
                return None
            for p, a in zip(pos_params, call_args[:len(pos_params)]):
                bound[p.arg] = a
            extra_pos.extend(call_args[len(pos_params):])
        else:
            extra_pos.extend(call_args)
    elif len(call_args) > len(pos_params):
        if vararg_name is None:
            return None
        for p, a in zip(pos_params, call_args[:len(pos_params)]):
            bound[p.arg] = a
        extra_pos.extend(call_args[len(pos_params):])
    else:
        for p, a in zip(pos_params, call_args):
            bound[p.arg] = a

    posonly_names = {p.arg for p in arguments.posonlyargs}
    accept_kw_names = {p.arg for p in pos_params if p.arg not in posonly_names} | {p.arg for p in kwonly_params}

    for kw in call_keywords:
        match kw:
            case ast.keyword(arg=None):
                if kwarg_name is None:
                    return None
                extra_kw.append(kw)
            case ast.keyword(arg=str() as kw_name, value=kw_val):
                if kw_name in accept_kw_names:
                    if kw_name in bound:
                        return None
                    bound[kw_name] = kw_val
                elif kwarg_name is not None:
                    extra_kw.append(kw)
                else:
                    return None

    all_pos = list(arguments.posonlyargs) + list(arguments.args)
    defaults_map: dict[str, ast.expr] = {}
    if arguments.defaults:
        for p, d in zip(all_pos[-len(arguments.defaults):], arguments.defaults):
            defaults_map[p.arg] = d
    for p, kw_def in zip(kwonly_params, arguments.kw_defaults):
        if kw_def is not None:
            defaults_map[p.arg] = kw_def

    from_default: set[str] = set()
    for p in (*pos_params, *kwonly_params):
        if p.arg not in bound:
            if p.arg not in defaults_map:
                return None
            default_expr = defaults_map[p.arg]
            if not _expr_is_pure_default(default_expr):
                return None
            bound[p.arg] = default_expr
            from_default.add(p.arg)

    if has_call_dblstar and any(p.arg in from_default for p in (*pos_params, *kwonly_params)):
        return None

    vararg_as_tuple = False
    if vararg_name is not None or kwarg_name is not None:
        body_nodes = fast_ast_nodes(body_expr)
        vararg_uses = [n for n in body_nodes if isinstance(n, ast.Name) and n.id == vararg_name] if vararg_name else []
        kwarg_uses = [n for n in body_nodes if isinstance(n, ast.Name) and n.id == kwarg_name] if kwarg_name else []
        if vararg_name and len(vararg_uses) != 1:
            return None
        if kwarg_name and len(kwarg_uses) != 1:
            return None
        if kwarg_name:
            if not isinstance(body_expr, ast.Call):
                return None
            if not any(_matches_dblstar_name(kw, kwarg_name) for kw in body_expr.keywords):
                return None
        if vararg_name:
            is_spliced = isinstance(body_expr, ast.Call) and any(
                _matches_starred_name(a, vararg_name) for a in body_expr.args
            )
            if not is_spliced:
                if has_call_starred:
                    return None
                vararg_as_tuple = True
                bound[vararg_name] = ast.Tuple(elts=[copy.deepcopy(ep) for ep in extra_pos], ctx=ast.Load())

    explicit_names = [k for k in bound if k not in from_default]
    use_counts: dict[str, int] = dict.fromkeys(bound, 0)
    read_order: list[str] = []
    for node in fast_ast_nodes(body_expr):
        match node:
            case ast.Name(id=nid, ctx=ast.Load()) if nid in use_counts:
                use_counts[nid] += 1
                read_order.append(nid)

    for name in explicit_names:
        arg_expr = bound[name]
        if _expr_has_unsafe_side_effect(arg_expr):
            return None
        cnt = use_counts[name]
        if cnt == 0:
            if not _expr_is_pure_atomic(arg_expr):
                return None
        elif cnt > 1:
            if name == self_param_name:
                if not _expr_is_safe_receiver_for_inline(arg_expr):
                    return None
            elif not _expr_is_pure_atomic(arg_expr):
                return None

    explicit_reads = [n for n in read_order if n in explicit_names and n != self_param_name]
    expected_explicit = [n for n in explicit_names if n != self_param_name and use_counts[n] > 0]
    if explicit_reads != expected_explicit and any(not _expr_is_pure_atomic(bound[n]) for n in expected_explicit):
        return None

    cloned = copy.deepcopy(body_expr)
    if isinstance(cloned, ast.Call) and (vararg_name is not None or kwarg_name is not None):
        if vararg_name is not None and not vararg_as_tuple:
            new_args: list[ast.expr] = []
            for a in cloned.args:
                if _matches_starred_name(a, vararg_name):
                    new_args.extend(copy.deepcopy(ep) for ep in extra_pos)
                else:
                    new_args.append(a)
            cloned.args = new_args
        if kwarg_name is not None:
            new_kws: list[ast.keyword] = []
            for kw in cloned.keywords:
                if _matches_dblstar_name(kw, kwarg_name):
                    new_kws.extend(copy.deepcopy(ek) for ek in extra_kw)
                else:
                    new_kws.append(kw)
            cloned.keywords = new_kws

    substituted = rewrite_ast(
        cloned,
        lambda n: copy.deepcopy(bound[n.id]) if isinstance(n, ast.Name) and n.id in bound else None,
    )
    return substituted if isinstance(substituted, ast.expr) else None


def compose_chain_call_expr(
    chain_nodes: Sequence[CallableIndirectionNode],
    call_expr: ast.expr,
    *,
    receiver_expr: ast.expr | None = None,
    class_expr: ast.expr | None = None,
) -> ast.expr | None:
    """Compose multi-hop substitutions ``u_0 -> u_1 -> ... -> u_m -> sink`` on one call site."""
    if not chain_nodes:
        return None
    cur_expr: ast.expr = call_expr
    for hop_idx, node in enumerate(chain_nodes):
        nxt, finished = node.edge.compose_hop(
            hop_idx=hop_idx,
            node=node,
            remaining_nodes=chain_nodes[hop_idx:],
            cur_expr=cur_expr,
            receiver_expr=receiver_expr,
            class_expr=class_expr,
        )
        if nxt is None:
            return None
        cur_expr = nxt
        if finished:
            return cur_expr
    return cur_expr


# ---------------------------------------------------------------------------
# Tarjan SCC Condensation
# ---------------------------------------------------------------------------


def _tarjan_nontrivial_sccs(adjacency: Mapping[str, Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    """Iterative Tarjan SCC returning all nontrivial SCCs (size >= 2 or self-loop)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    nontrivial: list[tuple[str, ...]] = []

    for root in sorted(adjacency):
        if root in indices:
            continue
        call_stack: list[tuple[str, int]] = [(root, 0)]
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        stack.append(root)
        on_stack.add(root)
        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adjacency.get(v, ())
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if w not in adjacency:
                    continue
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) >= 2 or (len(comp) == 1 and v in adjacency.get(v, ())):
                        nontrivial.append(tuple(sorted(comp)))
    nontrivial.sort()
    return tuple(nontrivial)


# ---------------------------------------------------------------------------
# Indirection Graph Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class _ParsedModuleContext(CompactModuleIdentity):
    rel_path: str
    source: str
    lines: tuple[str, ...]
    tree: ast.Module
    parents: Mapping[ast.AST, ast.AST]
    imports: Mapping[str, str]  # local_name -> target fqn
    module_imports: Mapping[str, str]  # alias -> module_name
    all_exports: frozenset[str]
    top_level_names: frozenset[str]
    class_nodes: Mapping[str, ast.ClassDef]  # class_fqn -> ClassDef
    non_doc_strings: tuple[tuple[str, str], ...]
    dynamic_attr_strings: frozenset[str]
    reexported_fqns: frozenset[str]
    identity_referenced_classes: frozenset[str]
    load_names_by_id: Mapping[str, tuple[ast.Name, ...]]
    load_attrs_by_name: Mapping[str, tuple[ast.Attribute, ...]]
    mod_attr_refs: tuple[tuple[str, ast.Attribute], ...]


@dataclass(frozen=True, slots=True)
class _IndexedCallSite:
    file_path: str
    module_name: str
    lineno: int
    expr: ast.expr
    receiver_expr: ast.expr | None
    old_text: str
    enclosing_fqn: str | None

    @classmethod
    def from_site(
        cls,
        pmod: _ParsedModuleContext,
        node: ast.expr,
        *,
        receiver_expr: ast.expr | None,
        enclosing_fqn: str | None,
    ) -> _IndexedCallSite:
        return cls(
            file_path=pmod.file_path,
            module_name=pmod.module_name,
            lineno=node.lineno,
            expr=node,
            receiver_expr=receiver_expr,
            old_text=_slice_node_source(pmod.lines, node),
            enclosing_fqn=enclosing_fqn,
        )


@dataclass(frozen=True, kw_only=True)
class _RawCandidate(ClassifiedIndirectionBody, ABC):
    """Classified pre-protection candidate split nominally into function vs method."""

    pmod: _ParsedModuleContext
    fn: ast.FunctionDef | ast.AsyncFunctionDef

    @abstractmethod
    def register_lookup(
        self,
        fqn: str,
        candidate_func_fqns: set[str],
        candidate_method_names: set[str],
        method_by_name: dict[str, list[str]],
    ) -> None: ...

    @abstractmethod
    def register_candidate_class(self, candidate_classes: set[str]) -> None: ...

    @abstractmethod
    def build_node(
        self,
        *,
        fqn: str,
        index: RepositoryQueryIndex,
        entry_points: ProjectEntryPoints,
        non_doc_strings: Mapping[str, Sequence[str]],
        dynamic_attr_strings: set[str],
        reexported_fqns: set[str],
        sib_fqns: set[str],
        sib_names: set[str],
        cycle_nodes: set[str],
        sub_override_by_class: Mapping[str, Mapping[str, tuple[str, str]]],
        opaque_base_by_class: Mapping[str, str | None],
        protocol_classes: set[str],
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        func_escapes: Mapping[str, int],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_escapes: Mapping[str, int],
    ) -> CallableIndirectionNode: ...


@dataclass(frozen=True, kw_only=True)
class _RawFunctionCandidate(_RawCandidate):
    def register_lookup(
        self,
        fqn: str,
        candidate_func_fqns: set[str],
        candidate_method_names: set[str],
        method_by_name: dict[str, list[str]],
    ) -> None:
        candidate_func_fqns.add(fqn)

    def register_candidate_class(self, candidate_classes: set[str]) -> None:
        return None

    def build_node(
        self,
        *,
        fqn: str,
        index: RepositoryQueryIndex,
        entry_points: ProjectEntryPoints,
        non_doc_strings: Mapping[str, Sequence[str]],
        dynamic_attr_strings: set[str],
        reexported_fqns: set[str],
        sib_fqns: set[str],
        sib_names: set[str],
        cycle_nodes: set[str],
        sub_override_by_class: Mapping[str, Mapping[str, tuple[str, str]]],
        opaque_base_by_class: Mapping[str, str | None],
        protocol_classes: set[str],
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        func_escapes: Mapping[str, int],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_escapes: Mapping[str, int],
    ) -> CallableIndirectionNode:
        fn = self.fn
        pmod = self.pmod
        start_ln = _decl_start_line(fn)
        end_ln = fn.end_lineno or fn.lineno
        calls = func_call_sites.get(fqn, ())
        escapes = func_escapes.get(fqn, 0)
        prots = IndirectionGraph._compute_function_protections(
            fqn=fqn,
            pmod=pmod,
            fn=fn,
            edge=self.edge,
            entry_points=entry_points,
            non_doc_strings=non_doc_strings,
            reexported_fqns=reexported_fqns,
            sib_fqns=sib_fqns,
            sib_names=sib_names,
            cycle_nodes=cycle_nodes,
            call_count=len(calls),
            escape_count=escapes,
        )
        return FunctionIndirectionNode(
            fqn=fqn,
            module_name=pmod.module_name,
            file_path=pmod.file_path,
            rel_path=pmod.rel_path,
            local_qualname=fn.name,
            member_name=fn.name,
            start_line=start_ln,
            end_line=end_ln,
            loc=max(end_ln - start_ln + 1, 1),
            char_count=_node_char_count(pmod.lines, start_ln, end_ln),
            is_async=isinstance(fn, ast.AsyncFunctionDef),
            decorators=tuple(_decorator_name(d) for d in fn.decorator_list),
            edge=self.edge,
            protections=prots,
            direct_caller_count=len(calls),
            escape_count=escapes,
            fn_ast=fn,
            body_expr=self.body_expr,
            returns_value=self.returns_value,
            free_names=_expr_free_names(self.body_expr, _fn_param_names(fn)),
        )


@dataclass(frozen=True, kw_only=True)
class _RawMethodCandidate(_RawCandidate):
    class_node: ast.ClassDef

    def register_lookup(
        self,
        fqn: str,
        candidate_func_fqns: set[str],
        candidate_method_names: set[str],
        method_by_name: dict[str, list[str]],
    ) -> None:
        candidate_method_names.add(self.fn.name)
        method_by_name[self.fn.name].append(fqn)

    def register_candidate_class(self, candidate_classes: set[str]) -> None:
        candidate_classes.add(f'{self.pmod.module_name}.{self.class_node.name}')

    def build_node(
        self,
        *,
        fqn: str,
        index: RepositoryQueryIndex,
        entry_points: ProjectEntryPoints,
        non_doc_strings: Mapping[str, Sequence[str]],
        dynamic_attr_strings: set[str],
        reexported_fqns: set[str],
        sib_fqns: set[str],
        sib_names: set[str],
        cycle_nodes: set[str],
        sub_override_by_class: Mapping[str, Mapping[str, tuple[str, str]]],
        opaque_base_by_class: Mapping[str, str | None],
        protocol_classes: set[str],
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        func_escapes: Mapping[str, int],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_escapes: Mapping[str, int],
    ) -> CallableIndirectionNode:
        fn = self.fn
        pmod = self.pmod
        cfqn = f'{pmod.module_name}.{self.class_node.name}'
        start_ln = _decl_start_line(fn)
        end_ln = fn.end_lineno or fn.lineno
        calls = method_call_sites.get(fqn, ())
        escapes = method_escapes.get(fqn, 0)
        prots = IndirectionGraph._compute_method_protections(
            fqn=fqn,
            cfqn=cfqn,
            fn=fn,
            edge=self.edge,
            index=index,
            dynamic_attr_strings=dynamic_attr_strings,
            sib_fqns=sib_fqns,
            sib_names=sib_names,
            cycle_nodes=cycle_nodes,
            sub_override_by_class=sub_override_by_class,
            opaque_base_by_class=opaque_base_by_class,
            protocol_classes=protocol_classes,
            call_count=len(calls),
            escape_count=escapes,
        )
        return MethodIndirectionNode(
            fqn=fqn,
            module_name=pmod.module_name,
            file_path=pmod.file_path,
            rel_path=pmod.rel_path,
            local_qualname=f'{self.class_node.name}.{fn.name}',
            class_fqn=cfqn,
            member_name=fn.name,
            start_line=start_ln,
            end_line=end_ln,
            loc=max(end_ln - start_ln + 1, 1),
            char_count=_node_char_count(pmod.lines, start_ln, end_ln),
            is_async=isinstance(fn, ast.AsyncFunctionDef),
            decorators=tuple(_decorator_name(d) for d in fn.decorator_list),
            edge=self.edge,
            protections=prots,
            direct_caller_count=len(calls),
            escape_count=escapes,
            fn_ast=fn,
            body_expr=self.body_expr,
            returns_value=self.returns_value,
            free_names=_expr_free_names(self.body_expr, _fn_param_names(fn)),
        )


def _fn_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    return (
        frozenset(a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs))
        | ({fn.args.vararg.arg} if fn.args.vararg else set())
        | ({fn.args.kwarg.arg} if fn.args.kwarg else set())
    )


class IndirectionGraph:
    """Builds and analyzes the global typed indirection graph from ``RepositoryQueryIndex``."""

    @staticmethod
    def _in_subtrees(rel_path: str, norm_subtrees: Sequence[str]) -> bool:
        return not norm_subtrees or matches_subtrees(rel_path, norm_subtrees)

    @staticmethod
    def _merge_parsed_mod_facts(
        pmod: _ParsedModuleContext,
        *,
        non_doc_strings: dict[str, list[str]],
        dynamic_attr_strings: set[str],
        reexported_fqns: set[str],
        identity_referenced_classes: set[str],
    ) -> None:
        for val, loc in pmod.non_doc_strings:
            non_doc_strings[val].append(loc)
        dynamic_attr_strings.update(pmod.dynamic_attr_strings)
        reexported_fqns.update(pmod.reexported_fqns)
        identity_referenced_classes.update(pmod.identity_referenced_classes)

    @classmethod
    def _parse_module_context(
        cls,
        mod: QueryModuleRecord,
        index: RepositoryQueryIndex,
        *,
        source: str | None = None,
        parsed_module: ParsedModule | None = None,
    ) -> _ParsedModuleContext | None:
        src_path = str(mod.source_path)
        rel_path = index.relpath(src_path)
        if parsed_module is not None:
            text = parsed_module.source
            tree = parsed_module.module
        else:
            try:
                text = Path(src_path).read_text(encoding='utf-8') if source is None else source
                tree = ast.parse(text, filename=src_path)
            except (OSError, SyntaxError, UnicodeDecodeError):
                return None
        imports: dict[str, str] = {}
        mod_imports: dict[str, str] = {}
        top_names: set[str] = set()
        class_nodes: dict[str, ast.ClassDef] = {}
        for stmt in tree.body:
            match stmt:
                case ast.ImportFrom(module=str() as imp_mod, level=0, names=aliases) if imp_mod:
                    for alias in aliases:
                        if alias.name != '*':
                            imports[alias.asname or alias.name] = f'{imp_mod}.{alias.name}'
                case ast.Import(names=aliases):
                    for alias in aliases:
                        local = alias.asname or alias.name.split('.', 1)[0]
                        mod_imports[local] = alias.name
                case ast.FunctionDef(name=fname) | ast.AsyncFunctionDef(name=fname):
                    top_names.add(fname)
                case ast.ClassDef(name=cname):
                    top_names.add(cname)
                    class_nodes[f'{mod.import_name}.{cname}'] = stmt
                case _:
                    if isinstance(stmt, ast.Assign):
                        for t in stmt.targets:
                            if isinstance(t, ast.Name):
                                top_names.add(t.id)
                    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        top_names.add(stmt.target.id)
                    for syn in _synthetic_dynamic_class_defs(stmt):
                        top_names.add(syn.name)
                        class_nodes[f'{mod.import_name}.{syn.name}'] = syn

        all_exports = _extract_module_all_exports(tree)
        is_init = Path(src_path).name == '__init__.py' or Path(src_path).stem == 'codemod'
        mod_reexports = frozenset(_extract_reexported_fqns(tree, is_init))
        tracked_names = frozenset(imports) | frozenset(top_names)
        mod_non_doc_strings: list[tuple[str, str]] = []
        mod_dynamic_attrs: set[str] = set()
        mod_identity_classes: set[str] = set()
        load_names: dict[str, list[ast.Name]] = defaultdict(list)
        load_attrs: dict[str, list[ast.Attribute]] = defaultdict(list)
        mod_attrs: list[tuple[str, ast.Attribute]] = []

        parents: dict[ast.AST, ast.AST] = {}
        stack: list[ast.AST] = [tree]
        while stack:
            node = stack.pop()
            for child in ast.iter_child_nodes(node):
                parents[child] = node
                stack.append(child)
            match node:
                case ast.Name(id=nid, ctx=ast.Load()):
                    if nid in tracked_names:
                        load_names[nid].append(node)
                case ast.Attribute(value=attr_val, attr=attr_name, ctx=ast.Load()):
                    load_attrs[attr_name].append(node)
                    if isinstance(attr_val, ast.Name) and (mod_target_name := mod_imports.get(attr_val.id)) is not None:
                        mod_attrs.append((mod_target_name, node))
                case ast.Constant(value=str() as val) if val:
                    if not _is_docstring_constant(node, parents):
                        if len(val) <= 120 and (val.isidentifier() or '.' in val):
                            mod_non_doc_strings.append((val, f'{rel_path}:{node.lineno}'))
                        elif len(val) <= 400 and ('import ' in val or '(' in val):
                            for tok in _IDENT_TOKEN_RE.findall(val):
                                if tok.startswith('_') and len(tok) >= 4:
                                    mod_non_doc_strings.append((tok, f'{rel_path}:{node.lineno}'))
                        p = parents.get(node)
                        if isinstance(p, ast.Call) and _decorator_name(p.func) in _DYNAMIC_ATTR_CALLS:
                            mod_dynamic_attrs.add(val)
                case ast.Call(func=fn_expr, args=[_, second_arg, *_]):
                    if _decorator_name(fn_expr) in _IDENTITY_TYPE_TEST_CALLS:
                        cls._collect_class_refs_in_expr(
                            second_arg, mod.import_name, imports, class_nodes, mod_identity_classes
                        )
                case ast.MatchClass(cls=match_cls):
                    cls._collect_class_refs_in_expr(
                        match_cls, mod.import_name, imports, class_nodes, mod_identity_classes
                    )
                case ast.ExceptHandler(type=ast.expr() as exc_type):
                    cls._collect_class_refs_in_expr(
                        exc_type, mod.import_name, imports, class_nodes, mod_identity_classes
                    )

        return _ParsedModuleContext(
            module_name=mod.import_name,
            file_path=src_path,
            rel_path=rel_path,
            source=text,
            lines=tuple(text.splitlines(keepends=True)),
            tree=tree,
            parents=parents,
            imports=imports,
            module_imports=mod_imports,
            all_exports=all_exports,
            top_level_names=frozenset(top_names),
            class_nodes=class_nodes,
            non_doc_strings=tuple(mod_non_doc_strings),
            dynamic_attr_strings=frozenset(mod_dynamic_attrs),
            reexported_fqns=mod_reexports,
            identity_referenced_classes=frozenset(mod_identity_classes),
            load_names_by_id={k: tuple(v) for k, v in load_names.items()},
            load_attrs_by_name={k: tuple(v) for k, v in load_attrs.items()},
            mod_attr_refs=tuple(mod_attrs),
        )

    @staticmethod
    def _collect_class_public_attrs(
        class_fqns: Sequence[str] | set[str],
        index: RepositoryQueryIndex,
        parsed_mods: Mapping[str, _ParsedModuleContext],
    ) -> dict[str, dict[str, bool]]:
        class_public_attrs: dict[str, dict[str, bool]] = {}
        for cfqn in class_fqns:
            attr_map: dict[str, bool] = {}
            for mro_fqn in index.c3_mro(cfqn):
                mro_rec = index.classes_by_fqn.get(mro_fqn)
                if mro_rec is None:
                    continue
                pmod = parsed_mods.get(mro_rec.owner_module)
                cnode = pmod.class_nodes.get(mro_fqn) if pmod else None
                if cnode is None:
                    continue
                for stmt in cnode.body:
                    match stmt:
                        case ast.AnnAssign(target=ast.Name(id=tname)) if not tname.startswith('_'):
                            attr_map.setdefault(tname, False)
                        case ast.FunctionDef(name=fname) if not fname.startswith('_'):
                            decs = {_decorator_name(d) for d in stmt.decorator_list}
                            if 'cached_property' in decs:
                                attr_map.setdefault(fname, True)
                            elif 'property' in decs and _is_side_effect_free_property(stmt):
                                attr_map.setdefault(fname, False)
            class_public_attrs[cfqn] = attr_map
        return class_public_attrs

    @staticmethod
    def _precompute_class_mro_guards(
        candidate_classes: set[str],
        index: RepositoryQueryIndex,
    ) -> tuple[dict[str, dict[str, tuple[str, str]]], dict[str, str | None], set[str]]:
        sub_override_by_class: dict[str, dict[str, tuple[str, str]]] = {}
        opaque_base_by_class: dict[str, str | None] = {}
        protocol_classes: set[str] = set()
        for cls_fqn in candidate_classes:
            crec = index.classes_by_fqn.get(cls_fqn)
            if crec is None:
                continue
            ov_map: dict[str, tuple[str, str]] = {}
            for sub in index.all_subclasses(cls_fqn):
                for mro_fqn in index.c3_mro(sub.fqn):
                    if mro_fqn == cls_fqn:
                        continue
                    mrec = index.classes_by_fqn.get(mro_fqn)
                    if mrec is not None:
                        for m in mrec.members:
                            ov_map.setdefault(m[0], (sub.fqn, mro_fqn))
            sub_override_by_class[cls_fqn] = ov_map
            if any(rb.split('.')[-1].split('[')[0] == 'Protocol' for rb in crec.raw_bases):
                protocol_classes.add(cls_fqn)
            opaque_found: str | None = None
            for mro_fqn in index.c3_mro(cls_fqn):
                mrec = index.classes_by_fqn.get(mro_fqn)
                if mrec is None:
                    continue
                for raw_base in mrec.raw_bases:
                    base_head = raw_base.split('[')[0].strip()
                    if base_head in _BENIGN_EXTERNAL_BASES or base_head.split('.')[-1] in _BENIGN_EXTERNAL_BASES:
                        continue
                    tail = base_head.split('.')[-1]
                    if (
                        not any(
                            (rb.endswith(f'.{tail}') or rb == base_head) and rb in index.classes_by_fqn
                            for rb in mrec.resolved_bases
                        )
                        and base_head not in index.classes_by_fqn
                    ):
                        opaque_found = base_head
                        break
                if opaque_found is not None:
                    break
            opaque_base_by_class[cls_fqn] = opaque_found
        return (sub_override_by_class, opaque_base_by_class, protocol_classes)

    @classmethod
    def _assemble_nodes(
        cls,
        *,
        raw_candidates: Mapping[str, _RawCandidate],
        index: RepositoryQueryIndex,
        entry_points: ProjectEntryPoints,
        non_doc_strings: Mapping[str, Sequence[str]],
        dynamic_attr_strings: set[str],
        reexported_fqns: set[str],
        sib_fqns: set[str],
        sib_names: set[str],
        cycle_nodes: set[str],
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        func_escapes: Mapping[str, int],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_escapes: Mapping[str, int],
    ) -> dict[str, CallableIndirectionNode]:
        candidate_classes: set[str] = set()
        for cand in raw_candidates.values():
            cand.register_candidate_class(candidate_classes)
        sub_override_by_class, opaque_base_by_class, protocol_classes = cls._precompute_class_mro_guards(
            candidate_classes, index
        )
        return {
            fqn: cand.build_node(
                fqn=fqn,
                index=index,
                entry_points=entry_points,
                non_doc_strings=non_doc_strings,
                dynamic_attr_strings=dynamic_attr_strings,
                reexported_fqns=reexported_fqns,
                sib_fqns=sib_fqns,
                sib_names=sib_names,
                cycle_nodes=cycle_nodes,
                sub_override_by_class=sub_override_by_class,
                opaque_base_by_class=opaque_base_by_class,
                protocol_classes=protocol_classes,
                func_call_sites=func_call_sites,
                func_escapes=func_escapes,
                method_call_sites=method_call_sites,
                method_escapes=method_escapes,
            )
            for fqn, cand in raw_candidates.items()
        }

    @classmethod
    def _collect_all_references(
        cls,
        *,
        raw_candidates: Mapping[str, _RawCandidate],
        parsed_mods: Mapping[str, _ParsedModuleContext],
        index: RepositoryQueryIndex,
    ) -> tuple[
        dict[str, list[_IndexedCallSite]],
        dict[str, int],
        dict[str, list[_IndexedCallSite]],
        dict[str, int],
    ]:
        func_call_sites: dict[str, list[_IndexedCallSite]] = defaultdict(list)
        func_escapes: dict[str, int] = defaultdict(int)
        method_call_sites: dict[str, list[_IndexedCallSite]] = defaultdict(list)
        method_escapes: dict[str, int] = defaultdict(int)
        candidate_func_fqns: set[str] = set()
        candidate_method_names: set[str] = set()
        method_by_name: dict[str, list[str]] = defaultdict(list)
        for fqn, cand in raw_candidates.items():
            cand.register_lookup(fqn, candidate_func_fqns, candidate_method_names, method_by_name)
        for pmod in parsed_mods.values():
            cls._collect_module_references(
                pmod=pmod,
                index=index,
                candidate_func_fqns=candidate_func_fqns,
                candidate_method_names=candidate_method_names,
                method_by_name=method_by_name,
                func_call_sites=func_call_sites,
                func_escapes=func_escapes,
                method_call_sites=method_call_sites,
                method_escapes=method_escapes,
            )
        return (func_call_sites, func_escapes, method_call_sites, method_escapes)

    @classmethod
    def analyze_target(
        cls,
        index: RepositoryQueryIndex,
        file_path: Path | str,
        qualname: str,
        *,
        follow_chain: bool = True,
        sources_by_file_path: Mapping[str, str] = {},
        parsed_modules_by_path: Mapping[str, ParsedModule] = {},
        include_call_cost: bool = True,
        module_context_cache: dict[str, tuple[str, _ParsedModuleContext]] | None = None,
        identifier_modules: Mapping[str, Sequence[QueryModuleRecord]] | None = None,
        entry_points: ProjectEntryPoints | None = None,
        mod_by_path: Mapping[str, QueryModuleRecord] | None = None,
        mod_by_name: Mapping[str, QueryModuleRecord] | None = None,
    ) -> IndirectionGraphReport:
        """Exact single-target / chain analysis reusing pre-parsed ASTs and cached token indexes."""
        resolved_target = Path(file_path).resolve().as_posix()
        resolved_mod_by_path: Mapping[str, QueryModuleRecord] = (
            mod_by_path
            if mod_by_path is not None
            else {Path(m.source_path).resolve().as_posix(): m for m in index.modules}
        )
        resolved_mod_by_name: Mapping[str, QueryModuleRecord] = (
            mod_by_name
            if mod_by_name is not None
            else {m.import_name: m for m in index.modules}
        )
        if resolved_target not in resolved_mod_by_path:
            return IndirectionGraphReport(root=index.root)
        start_mod = resolved_mod_by_path[resolved_target]

        resolved_entry_points = (
            entry_points
            if entry_points is not None
            else ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
        )
        active_cache: dict[str, tuple[str, _ParsedModuleContext]] = (
            {} if module_context_cache is None else module_context_cache
        )
        parsed_mods: dict[str, _ParsedModuleContext] = {}
        non_doc_strings: dict[str, list[str]] = defaultdict(list)
        dynamic_attr_strings: set[str] = set()
        reexported_fqns: set[str] = set()
        identity_referenced_classes: set[str] = set()

        def _ensure_parsed(mod_rec: QueryModuleRecord) -> _ParsedModuleContext | None:
            existing = parsed_mods.get(mod_rec.import_name)
            if existing is not None:
                return existing
            pmod = cls._resolve_module_context(
                mod_rec,
                index,
                sources_by_file_path=sources_by_file_path,
                parsed_modules_by_path=parsed_modules_by_path,
                module_context_cache=active_cache,
            )
            if pmod is not None:
                parsed_mods[mod_rec.import_name] = pmod
                cls._merge_parsed_mod_facts(
                    pmod,
                    non_doc_strings=non_doc_strings,
                    dynamic_attr_strings=dynamic_attr_strings,
                    reexported_fqns=reexported_fqns,
                    identity_referenced_classes=identity_referenced_classes,
                )
            return pmod

        def _ensure_class_mro_parsed(cfqn: str) -> None:
            for mro_fqn in index.c3_mro(cfqn):
                mro_rec = index.classes_by_fqn.get(mro_fqn)
                if mro_rec is not None and (mmod := resolved_mod_by_name.get(mro_rec.owner_module)) is not None:
                    _ensure_parsed(mmod)

        raw_candidates: dict[str, _RawCandidate] = {}
        start_fqn = f'{start_mod.import_name}.{qualname}'
        pending_fqns: list[str] = [start_fqn]
        visited_fqns: set[str] = set()

        while pending_fqns:
            cur_fqn = pending_fqns.pop(0)
            if cur_fqn in visited_fqns:
                continue
            visited_fqns.add(cur_fqn)
            owner_mod_rec: QueryModuleRecord | None = None
            local_q = ''
            parts = cur_fqn.split('.')
            for split_idx in range(len(parts) - 1, 0, -1):
                prefix = '.'.join(parts[:split_idx])
                if prefix in resolved_mod_by_name:
                    owner_mod_rec = resolved_mod_by_name[prefix]
                    local_q = '.'.join(parts[split_idx:])
                    break
            if owner_mod_rec is None or not local_q:
                continue
            pmod = _ensure_parsed(owner_mod_rec)
            if pmod is None:
                continue

            raw_cand: _RawCandidate | None = None
            if '.' not in local_q:
                for stmt in pmod.tree.body:
                    match stmt:
                        case (ast.FunctionDef(name=fname) | ast.AsyncFunctionDef(name=fname)) if fname == local_q:
                            classified = cls._classify_function(stmt, pmod=pmod, index=index)
                            if classified is not None:
                                edge, body_expr, returns_val = classified
                                raw_cand = _RawFunctionCandidate(
                                    pmod=pmod, fn=stmt, edge=edge, body_expr=body_expr, returns_value=returns_val
                                )
                            break
            else:
                cls_name, meth_name = local_q.rsplit('.', 1)
                cfqn = f'{pmod.module_name}.{cls_name}'
                crec = index.classes_by_fqn.get(cfqn)
                cnode = pmod.class_nodes.get(cfqn)
                if crec is None:
                    continue
                if cnode is None:
                    continue
                _ensure_class_mro_parsed(cfqn)
                class_public_attrs = cls._collect_class_public_attrs((cfqn,), index, parsed_mods)
                for cstmt in cnode.body:
                    match cstmt:
                        case (ast.FunctionDef(name=fname) | ast.AsyncFunctionDef(name=fname)) if fname == meth_name:
                            classified = cls._classify_method(
                                cstmt,
                                pmod=pmod,
                                index=index,
                                class_rec=crec,
                                class_public_attrs=class_public_attrs,
                            )
                            if classified is not None:
                                edge, body_expr, returns_val = classified
                                raw_cand = _RawMethodCandidate(
                                    pmod=pmod,
                                    class_node=cnode,
                                    fn=cstmt,
                                    edge=edge,
                                    body_expr=body_expr,
                                    returns_value=returns_val,
                                )
                            break

            if raw_cand is None:
                continue
            raw_candidates[cur_fqn] = raw_cand
            next_fqn = raw_cand.edge.target_fqn
            can_follow = follow_chain and bool(next_fqn)
            if can_follow and next_fqn not in visited_fqns:
                pending_fqns.append(next_fqn)

        if not raw_candidates:
            return IndirectionGraphReport(root=index.root, module_count=len(parsed_mods))

        search_tokens = sorted({cand.fn.name for cand in raw_candidates.values()})
        if identifier_modules is not None:
            cand_mods: dict[str, QueryModuleRecord] = {}
            for tok in search_tokens:
                for mod_rec in identifier_modules.get(tok, ()):
                    if mod_rec.import_name in parsed_mods:
                        continue
                    if not include_call_cost:
                        # Caller proof, non-docstring string guards, and reflective lookup proofs
                        # are run directly on cached snapshot indexes by CollapseIndirectionChainOperation;
                        # only re-export surfaces (__init__.py / codemod.py) need parsing here.
                        sp_name = Path(mod_rec.source_path).name
                        if sp_name != '__init__.py' and sp_name != 'codemod.py':
                            continue
                    cand_mods[mod_rec.import_name] = mod_rec
            for mod_rec in cand_mods.values():
                _ensure_parsed(mod_rec)
        else:
            token_re = re.compile(r'\b(?:' + '|'.join(re.escape(t) for t in search_tokens) + r')\b')
            for mod_rec in index.modules:
                if mod_rec.import_name in parsed_mods:
                    continue
                if not include_call_cost:
                    sp_name = Path(mod_rec.source_path).name
                    if sp_name != '__init__.py' and sp_name != 'codemod.py':
                        continue
                src_path = str(mod_rec.source_path)
                if src_path in parsed_modules_by_path:
                    text = parsed_modules_by_path[src_path].source
                elif src_path in sources_by_file_path:
                    text = sources_by_file_path[src_path]
                else:
                    try:
                        text = Path(src_path).read_text(encoding='utf-8')
                    except (OSError, UnicodeDecodeError):
                        continue
                if token_re.search(text):
                    _ensure_parsed(mod_rec)

        if include_call_cost:
            func_call_sites, func_escapes, method_call_sites, method_escapes = cls._collect_all_references(
                raw_candidates=raw_candidates, parsed_mods=parsed_mods, index=index
            )
        else:
            # Caller proof and exact cost gating are performed directly by CollapseIndirectionChainOperation.
            dummy_site = _IndexedCallSite('', '', 0, ast.Constant(value=None), None, '', None)
            func_call_sites = {fqn: [dummy_site] for fqn in raw_candidates}
            method_call_sites = {fqn: [dummy_site] for fqn in raw_candidates}
            func_escapes = {}
            method_escapes = {}

        adjacency: dict[str, list[str]] = {fqn: [] for fqn in raw_candidates}
        for fqn, cand in raw_candidates.items():
            if cand.edge.target_fqn and cand.edge.target_fqn in raw_candidates:
                adjacency[fqn].append(cand.edge.target_fqn)
        sccs = _tarjan_nontrivial_sccs(adjacency)
        cycle_nodes = {n for comp in sccs for n in comp}

        nodes = cls._assemble_nodes(
            raw_candidates=raw_candidates,
            index=index,
            entry_points=resolved_entry_points,
            non_doc_strings=non_doc_strings,
            dynamic_attr_strings=dynamic_attr_strings,
            reexported_fqns=reexported_fqns,
            sib_fqns=set(),
            sib_names=set(),
            cycle_nodes=cycle_nodes,
            func_call_sites=func_call_sites,
            func_escapes=func_escapes,
            method_call_sites=method_call_sites,
            method_escapes=method_escapes,
        )
        if not include_call_cost:
            return IndirectionGraphReport(
                root=index.root,
                module_count=len(parsed_mods),
                nodes=nodes,
                sccs=sccs,
            )
        module_import_edges = cls._build_module_import_edges(parsed_mods)
        chains = cls._build_and_cost_chains(
            nodes=nodes,
            parsed_mods=parsed_mods,
            func_call_sites=func_call_sites,
            method_call_sites=method_call_sites,
            module_import_edges=module_import_edges,
        )
        return IndirectionGraphReport(
            root=index.root,
            module_count=len(parsed_mods),
            nodes=nodes,
            sccs=sccs,
            chains=chains,
            delegate_facades=cls._build_delegate_facades(nodes, chains),
        )

    @classmethod
    def _resolve_module_context(
        cls,
        mod: QueryModuleRecord,
        index: RepositoryQueryIndex,
        *,
        sources_by_file_path: Mapping[str, str],
        parsed_modules_by_path: Mapping[str, ParsedModule],
        module_context_cache: dict[str, tuple[str, _ParsedModuleContext]],
    ) -> _ParsedModuleContext | None:
        sp = str(mod.source_path)
        pm_hit = parsed_modules_by_path[sp] if sp in parsed_modules_by_path else None
        has_src_override = sp in sources_by_file_path
        src_override = sources_by_file_path[sp] if has_src_override else None
        text_hint = pm_hit.source if pm_hit is not None else src_override
        if mod.import_name in module_context_cache:
            cached = module_context_cache[mod.import_name]
            if text_hint is None:
                try:
                    text_hint = Path(sp).read_text(encoding='utf-8')
                except (OSError, UnicodeDecodeError):
                    text_hint = None
            if text_hint is not None and cached[0] == text_hint:
                return cached[1]
        pmod = cls._parse_module_context(
            mod,
            index,
            source=src_override if has_src_override else text_hint,
            parsed_module=pm_hit,
        )
        if pmod is not None:
            module_context_cache[mod.import_name] = (pmod.source, pmod)
        return pmod

    @classmethod
    def analyze(
        cls,
        index: RepositoryQueryIndex,
        *,
        subtrees: Sequence[str] = (),
        siblings: Sequence[RepositoryQueryIndex] = (),
        sources_by_file_path: Mapping[str, str] = {},
        parsed_modules_by_path: Mapping[str, ParsedModule] = {},
        module_context_cache: dict[str, tuple[str, _ParsedModuleContext]] | None = None,
        include_callable_chains: bool = True,
    ) -> IndirectionGraphReport:
        norm_subtrees = normalize_subtree_prefixes(subtrees)
        entry_points = ProjectEntryPoints.declared_for(Path(m.source_path) for m in index.modules)
        active_cache: dict[str, tuple[str, _ParsedModuleContext]] = (
            {} if module_context_cache is None else module_context_cache
        )

        parsed_mods: dict[str, _ParsedModuleContext] = {}
        non_doc_strings: dict[str, list[str]] = defaultdict(list)
        dynamic_attr_strings: set[str] = set()
        reexported_fqns: set[str] = set()
        identity_referenced_classes: set[str] = set()

        for mod in index.modules:
            pmod = cls._resolve_module_context(
                mod,
                index,
                sources_by_file_path=sources_by_file_path,
                parsed_modules_by_path=parsed_modules_by_path,
                module_context_cache=active_cache,
            )
            if pmod is not None:
                parsed_mods[mod.import_name] = pmod
                cls._merge_parsed_mod_facts(
                    pmod,
                    non_doc_strings=non_doc_strings,
                    dynamic_attr_strings=dynamic_attr_strings,
                    reexported_fqns=reexported_fqns,
                    identity_referenced_classes=identity_referenced_classes,
                )
        for stale in tuple(k for k in active_cache if k not in parsed_mods):
            del active_cache[stale]

        sib_fqns: set[str] = set()
        sib_names: set[str] = set()
        for sib in siblings:
            for sc in sib.classes_by_fqn.values():
                sib_fqns.add(sc.fqn)
                sib_names.add(sc.short_name)
                for b in sc.resolved_bases:
                    sib_fqns.add(b)
            for sm in sib.modules:
                for sym in sm.symbols:
                    sib_names.add(sym.local_qualname)

        nodes: dict[str, CallableIndirectionNode] = {}
        sccs: tuple[tuple[str, ...], ...] = ()
        chains: tuple[ContractibleChain, ...] = ()
        delegate_facades: tuple[DelegateFacadeCluster, ...] = ()
        if include_callable_chains:
            class_public_attrs = cls._collect_class_public_attrs(
                tuple(index.classes_by_fqn.keys()), index, parsed_mods
            )

            raw_candidates: dict[str, _RawCandidate] = {}
            for mod_name, pmod in parsed_mods.items():
                if not cls._in_subtrees(pmod.rel_path, norm_subtrees):
                    continue
                for stmt in pmod.tree.body:
                    match stmt:
                        case ast.FunctionDef() | ast.AsyncFunctionDef():
                            classified = cls._classify_function(stmt, pmod=pmod, index=index)
                            if classified is not None:
                                edge, body_expr, returns_val = classified
                                raw_candidates[f'{mod_name}.{stmt.name}'] = _RawFunctionCandidate(
                                    pmod=pmod, fn=stmt, edge=edge, body_expr=body_expr, returns_value=returns_val
                                )
                        case ast.ClassDef(name=cname, body=cbody):
                            cfqn = f'{mod_name}.{cname}'
                            crec = index.classes_by_fqn.get(cfqn)
                            if crec is None:
                                continue
                            for cstmt in cbody:
                                match cstmt:
                                    case ast.FunctionDef(name=mname) | ast.AsyncFunctionDef(name=mname):
                                        if mname.startswith('__') and mname.endswith('__'):
                                            continue
                                        classified = cls._classify_method(
                                            cstmt,
                                            pmod=pmod,
                                            index=index,
                                            class_rec=crec,
                                            class_public_attrs=class_public_attrs,
                                        )
                                        if classified is not None:
                                            edge, body_expr, returns_val = classified
                                            raw_candidates[f'{cfqn}.{mname}'] = _RawMethodCandidate(
                                                pmod=pmod,
                                                class_node=stmt,
                                                fn=cstmt,
                                                edge=edge,
                                                body_expr=body_expr,
                                                returns_value=returns_val,
                                            )

            func_call_sites, func_escapes, method_call_sites, method_escapes = cls._collect_all_references(
                raw_candidates=raw_candidates, parsed_mods=parsed_mods, index=index
            )

            adjacency: dict[str, list[str]] = {fqn: [] for fqn in raw_candidates}
            for fqn, cand in raw_candidates.items():
                if cand.edge.target_fqn and cand.edge.target_fqn in raw_candidates:
                    adjacency[fqn].append(cand.edge.target_fqn)
            sccs = _tarjan_nontrivial_sccs(adjacency)
            cycle_nodes: set[str] = {n for comp in sccs for n in comp}

            nodes = cls._assemble_nodes(
                raw_candidates=raw_candidates,
                index=index,
                entry_points=entry_points,
                non_doc_strings=non_doc_strings,
                dynamic_attr_strings=dynamic_attr_strings,
                reexported_fqns=reexported_fqns,
                sib_fqns=sib_fqns,
                sib_names=sib_names,
                cycle_nodes=cycle_nodes,
                func_call_sites=func_call_sites,
                func_escapes=func_escapes,
                method_call_sites=method_call_sites,
                method_escapes=method_escapes,
            )

            module_import_edges = cls._build_module_import_edges(parsed_mods)
            chains = cls._build_and_cost_chains(
                nodes=nodes,
                parsed_mods=parsed_mods,
                func_call_sites=func_call_sites,
                method_call_sites=method_call_sites,
                module_import_edges=module_import_edges,
            )

            delegate_facades = cls._build_delegate_facades(nodes, chains)
        hierarchy_hops = cls._collect_hierarchy_hops(
            index=index,
            parsed_mods=parsed_mods,
            norm_subtrees=norm_subtrees,
            identity_referenced_classes=identity_referenced_classes,
            sib_fqns=sib_fqns,
            non_doc_strings=non_doc_strings,
        )
        module_relays = cls._collect_module_relays(
            parsed_mods=parsed_mods,
            norm_subtrees=norm_subtrees,
            entry_points=entry_points,
        )

        return IndirectionGraphReport(
            root=index.root,
            module_count=len(parsed_mods),
            nodes=nodes,
            sccs=sccs,
            chains=chains,
            delegate_facades=delegate_facades,
            hierarchy_hops=hierarchy_hops,
            module_relays=module_relays,
        )

    @staticmethod
    def _collect_class_refs_in_expr(
        expr: ast.expr,
        mod_name: str,
        imports: Mapping[str, str],
        class_nodes: Mapping[str, ast.ClassDef],
        out: set[str],
    ) -> None:
        for sub in fast_ast_nodes(expr):
            if isinstance(sub, ast.Name):
                if sub.id in imports:
                    out.add(imports[sub.id])
                local_fqn = f'{mod_name}.{sub.id}'
                if local_fqn in class_nodes:
                    out.add(local_fqn)

    @classmethod
    def _classify_function(
        cls,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        pmod: _ParsedModuleContext,
        index: RepositoryQueryIndex,
    ) -> tuple[IndirectionEdge, ast.expr, bool] | None:
        if fn.decorator_list:
            return None
        body = statements_without_docstring(fn.body)
        if not body:
            return None
        fqn = f'{pmod.module_name}.{fn.name}'
        return cls._classify_common_body(
            fn=fn,
            body=body,
            fqn=fqn,
            pmod=pmod,
            index=index,
            is_prop=False,
            is_method=False,
            is_static=False,
            is_cls=False,
            self_name='',
            class_fqn='',
            class_public_attrs={},
        )

    @classmethod
    def _classify_method(
        cls,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        pmod: _ParsedModuleContext,
        index: RepositoryQueryIndex,
        class_rec: QueryClassRecord,
        class_public_attrs: Mapping[str, Mapping[str, bool]],
    ) -> tuple[IndirectionEdge, ast.expr, bool] | None:
        decs = tuple(_decorator_name(d) for d in fn.decorator_list)
        if len(decs) > 1 or any(d not in {'property', 'classmethod', 'staticmethod'} for d in decs):
            return None
        is_prop = 'property' in decs
        is_cls = 'classmethod' in decs
        is_static = 'staticmethod' in decs
        body = statements_without_docstring(fn.body)
        if not body:
            return None
        fqn = f'{class_rec.fqn}.{fn.name}'
        self_name = fn.args.args[0].arg if (not is_static and fn.args.args) else ''
        return cls._classify_common_body(
            fn=fn,
            body=body,
            fqn=fqn,
            pmod=pmod,
            index=index,
            is_prop=is_prop,
            is_method=True,
            is_static=is_static,
            is_cls=is_cls,
            self_name=self_name,
            class_fqn=class_rec.fqn,
            class_public_attrs=class_public_attrs,
        )

    @classmethod
    def _classify_common_body(
        cls,
        *,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        body: Sequence[ast.stmt],
        fqn: str,
        pmod: _ParsedModuleContext,
        index: RepositoryQueryIndex,
        is_prop: bool,
        is_method: bool,
        is_static: bool,
        is_cls: bool,
        self_name: str,
        class_fqn: str,
        class_public_attrs: Mapping[str, Mapping[str, bool]],
    ) -> tuple[IndirectionEdge, ast.expr, bool] | None:
        if (guard := _extract_guard_relay_call(fn, body)) is not None:
            guard_expr, fallback_call = guard
            tgt_chain = _attr_chain(fallback_call.func)
            if tgt_chain is None:
                return None
            tgt_fqn = cls._resolve_target_fqn(tgt_chain, pmod=pmod, index=index, class_fqn=class_fqn, self_name=self_name)
            return (GuardRelayEdge(fqn, '.'.join(tgt_chain), tgt_fqn), guard_expr, True)

        if len(body) != 1:
            return None
        match body[0]:
            case ast.Return(value=val):
                returns_val = True
            case ast.Expr(value=val):
                returns_val = False
            case _:
                return None

        if isinstance(fn, ast.AsyncFunctionDef):
            if not isinstance(val, ast.Await):
                return None
            val = val.value
        if val is None or _expr_has_unsafe_side_effect(val):
            return None

        if is_method and _is_zero_arg_instance_method(
            fn, is_static=is_static, is_cls=is_cls, returns_val=returns_val, self_name=self_name
        ):
            coerces_str, attr_candidate = _unwrap_str_coercion(is_prop, val)
            if (chain := _attr_chain(attr_candidate)) is not None and _is_self_attr_chain(chain, self_name):
                return (
                    AttrAliasEdge(
                        source_fqn=fqn,
                        target_raw='.'.join(chain),
                        target_fqn='',
                        attr_chain=chain[1:],
                        is_property=is_prop,
                        coerces_str=coerces_str,
                    ),
                    val,
                    True,
                )

        if isinstance(val, ast.IfExp) and not is_prop:
            call_arm = val.body if isinstance(val.body, ast.Call) else val.orelse if isinstance(val.orelse, ast.Call) else None
            if call_arm is not None:
                tgt_chain = _attr_chain(call_arm.func)
                if tgt_chain is not None:
                    tgt_fqn = cls._resolve_target_fqn(tgt_chain, pmod=pmod, index=index, class_fqn=class_fqn, self_name=self_name)
                    return (GuardRelayEdge(fqn, '.'.join(tgt_chain), tgt_fqn), val, returns_val)
            return None

        if not isinstance(val, ast.Call) or is_prop:
            return None
        tgt_chain = _attr_chain(val.func)
        if tgt_chain is None or _expr_has_comprehension(val):
            return None

        tgt_raw = '.'.join(tgt_chain)
        tgt_fqn = cls._resolve_target_fqn(tgt_chain, pmod=pmod, index=index, class_fqn=class_fqn, self_name=self_name)

        if class_fqn and _is_delegate_target_chain(tgt_chain, is_static=is_static, is_cls=is_cls, self_name=self_name):
            delegate_attr, delegate_member = tgt_chain[1], tgt_chain[2]
            pub_attrs = class_public_attrs.get(class_fqn, {})
            if delegate_attr in pub_attrs:
                return (
                    DelegateMethodEdge(
                        source_fqn=fqn,
                        target_raw=tgt_raw,
                        target_fqn=tgt_fqn,
                        delegate_attr=delegate_attr,
                        delegate_member=delegate_member,
                        delegate_is_cached_property=pub_attrs[delegate_attr],
                    ),
                    val,
                    returns_val,
                )

        if any((fn.args.vararg, fn.args.kwarg)):
            return (StarPassthroughEdge(fqn, tgt_raw, tgt_fqn), val, returns_val)

        skip_first = 1 if (is_method and not is_static) else 0
        pnames = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args[skip_first:], *fn.args.kwonlyargs)]
        pos_names = [a.id for a in val.args if isinstance(a, ast.Name)]
        kw_names = [kw.value.id for kw in val.keywords if kw.arg and isinstance(kw.value, ast.Name)]
        is_pure = (
            len(val.args) + len(val.keywords) == len(pnames)
            and len(pos_names) == len(val.args)
            and len(kw_names) == len(val.keywords)
            and set(pos_names + kw_names) == set(pnames)
            and len(pos_names) + len(kw_names) == len(set(pos_names + kw_names))
        )
        has_computed_arg_call = any(
            isinstance(sub, ast.Call)
            for arg_expr in (*val.args, *(kw.value for kw in val.keywords))
            for sub in fast_ast_nodes(arg_expr)
        )
        edge: IndirectionEdge = (
            PureCallForwardEdge(fqn, tgt_raw, tgt_fqn)
            if is_pure
            else ComputedArgRepackEdge(fqn, tgt_raw, tgt_fqn)
            if has_computed_arg_call
            else ArgRepackForwardEdge(fqn, tgt_raw, tgt_fqn)
        )
        return (edge, val, returns_val)

    @staticmethod
    def _resolve_target_fqn(
        tgt_chain: Sequence[str],
        *,
        pmod: _ParsedModuleContext,
        index: RepositoryQueryIndex,
        class_fqn: str,
        self_name: str,
    ) -> str:
        if len(tgt_chain) == 1:
            name = tgt_chain[0]
            if name in pmod.imports:
                return pmod.imports[name]
            if name in pmod.top_level_names:
                return f'{pmod.module_name}.{name}'
            return ''
        if len(tgt_chain) == 2:
            head, tail = tgt_chain
            if class_fqn and head == self_name:
                owner = _method_owner_fqn(index, class_fqn, tail)
                return f'{owner}.{tail}' if owner else f'{class_fqn}.{tail}'
            if head in pmod.module_imports:
                return f'{pmod.module_imports[head]}.{tail}'
            cls_fqn = pmod.imports.get(head) or (
                f'{pmod.module_name}.{head}' if f'{pmod.module_name}.{head}' in index.classes_by_fqn else ''
            )
            if cls_fqn and cls_fqn in index.classes_by_fqn:
                owner = _method_owner_fqn(index, cls_fqn, tail) or cls_fqn
                return f'{owner}.{tail}'
            return ''
        return ''

    @classmethod
    def _collect_module_references(
        cls,
        *,
        pmod: _ParsedModuleContext,
        index: RepositoryQueryIndex,
        candidate_func_fqns: frozenset[str] | set[str],
        candidate_method_names: set[str],
        method_by_name: Mapping[str, Sequence[str]],
        func_call_sites: dict[str, list[_IndexedCallSite]],
        func_escapes: dict[str, int],
        method_call_sites: dict[str, list[_IndexedCallSite]],
        method_escapes: dict[str, int],
    ) -> None:
        local_to_func: dict[str, str] = {}
        for local_name, target_fqn in pmod.imports.items():
            if target_fqn in candidate_func_fqns:
                local_to_func[local_name] = target_fqn
        for name in pmod.top_level_names:
            fqn = f'{pmod.module_name}.{name}'
            if fqn in candidate_func_fqns:
                local_to_func[name] = fqn

        def _enclosing_fqn(node: ast.AST) -> str | None:
            cur = pmod.parents.get(node)
            fn_name: str | None = None
            cls_name: str | None = None
            while cur is not None:
                match cur:
                    case ast.FunctionDef(name=fname) | ast.AsyncFunctionDef(name=fname) if fn_name is None:
                        fn_name = fname
                    case ast.ClassDef(name=cname) if cls_name is None:
                        cls_name = cname
                cur = pmod.parents.get(cur)
            if cls_name and fn_name:
                return f'{pmod.module_name}.{cls_name}.{fn_name}'
            if fn_name:
                return f'{pmod.module_name}.{fn_name}'
            return None

        for local_name, ref_fqn in local_to_func.items():
            for name_node in pmod.load_names_by_id.get(local_name, ()):
                parent = pmod.parents.get(name_node)
                if isinstance(parent, ast.Call) and parent.func is name_node:
                    func_call_sites[ref_fqn].append(
                        _IndexedCallSite.from_site(
                            pmod, parent, receiver_expr=None, enclosing_fqn=_enclosing_fqn(parent)
                        )
                    )
                else:
                    func_escapes[ref_fqn] += 1

        handled_attr_ids: set[int] = set()
        for mod_target_name, attr_node in pmod.mod_attr_refs:
            mod_target = f'{mod_target_name}.{attr_node.attr}'
            if mod_target in candidate_func_fqns:
                handled_attr_ids.add(id(attr_node))
                parent = pmod.parents.get(attr_node)
                if isinstance(parent, ast.Call) and parent.func is attr_node:
                    func_call_sites[mod_target].append(
                        _IndexedCallSite.from_site(
                            pmod, parent, receiver_expr=None, enclosing_fqn=_enclosing_fqn(parent)
                        )
                    )
                else:
                    func_escapes[mod_target] += 1

        for attr_name in candidate_method_names & pmod.load_attrs_by_name.keys():
            matching_fqns = method_by_name.get(attr_name, ())
            for attr_node in pmod.load_attrs_by_name[attr_name]:
                if id(attr_node) in handled_attr_ids:
                    continue
                target_mfqn: str | None = (
                    matching_fqns[0]
                    if len(matching_fqns) == 1
                    else cls._disambiguate_method_attr(attr_node, pmod, index, matching_fqns)
                )
                if target_mfqn is None:
                    continue
                parent = pmod.parents.get(attr_node)
                if isinstance(parent, ast.Call) and parent.func is attr_node:
                    method_call_sites[target_mfqn].append(
                        _IndexedCallSite.from_site(
                            pmod, parent, receiver_expr=attr_node.value, enclosing_fqn=_enclosing_fqn(parent)
                        )
                    )
                else:
                    method_call_sites[target_mfqn].append(
                        _IndexedCallSite.from_site(
                            pmod, attr_node, receiver_expr=attr_node.value, enclosing_fqn=_enclosing_fqn(attr_node)
                        )
                    )
                    method_escapes[target_mfqn] += 1

    @staticmethod
    def _disambiguate_method_attr(
        attr: ast.Attribute,
        pmod: _ParsedModuleContext,
        index: RepositoryQueryIndex,
        matching_fqns: Sequence[str],
    ) -> str | None:
        if isinstance(attr.value, ast.Name) and attr.value.id in {'self', 'cls'}:
            cur = pmod.parents.get(attr)
            while cur is not None:
                if isinstance(cur, ast.ClassDef):
                    cfqn = f'{pmod.module_name}.{cur.name}'
                    owner = _method_owner_fqn(index, cfqn, attr.attr)
                    if owner:
                        cand = f'{owner}.{attr.attr}'
                        if cand in matching_fqns:
                            return cand
                    return None
                cur = pmod.parents.get(cur)
        if isinstance(attr.value, ast.Name):
            cls_fqn = pmod.imports.get(attr.value.id) or f'{pmod.module_name}.{attr.value.id}'
            if cls_fqn in index.classes_by_fqn:
                owner = _method_owner_fqn(index, cls_fqn, attr.attr) or cls_fqn
                cand = f'{owner}.{attr.attr}'
                if cand in matching_fqns:
                    return cand
        return None

    @staticmethod
    def _compute_common_protections(
        *,
        fqn: str,
        edge: IndirectionEdge,
        cycle_nodes: frozenset[str] | set[str],
        call_count: int,
    ) -> list[BoundaryProtection]:
        prots: list[BoundaryProtection] = []
        if fqn in cycle_nodes:
            prots.append(RecursionCycleBoundary(f'{fqn} belongs to a recursive call SCC'))
        edge.append_caller_count_protections(fqn, call_count, prots)
        if call_count == 0:
            prots.append(
                ImpureEffectBoundary(
                    f'{fqn} has 0 resolved callers (handle via dead-declaration deletion instead)'
                )
            )
        return prots

    @classmethod
    def _compute_function_protections(
        cls,
        *,
        fqn: str,
        pmod: _ParsedModuleContext,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        edge: IndirectionEdge,
        entry_points: ProjectEntryPoints,
        non_doc_strings: Mapping[str, Sequence[str]],
        reexported_fqns: frozenset[str] | set[str],
        sib_fqns: frozenset[str] | set[str],
        sib_names: frozenset[str] | set[str],
        cycle_nodes: frozenset[str] | set[str],
        call_count: int,
        escape_count: int,
    ) -> tuple[BoundaryProtection, ...]:
        prots = cls._compute_common_protections(
            fqn=fqn, edge=edge, cycle_nodes=cycle_nodes, call_count=call_count
        )
        if entry_points.protects(pmod.module_name):
            prots.append(PublicSurfaceBoundary(f'{pmod.module_name} is a declared project entry point'))
        if fn.name in {'main', 'cli'} or fn.name in pmod.all_exports:
            prots.append(PublicSurfaceBoundary(f'{fqn} is exported via __all__ or CLI entry'))
        if fqn in reexported_fqns:
            prots.append(PublicSurfaceBoundary(f'{fqn} is explicitly re-exported as public package API'))
        if fqn in sib_fqns or fn.name in sib_names:
            prots.append(PublicSurfaceBoundary(f'{fqn} is referenced by a sibling consumer repository'))
        if fn.name in non_doc_strings:
            sample = ', '.join(non_doc_strings[fn.name][:3])
            prots.append(StringEntrypointBoundary(f'string literal {fn.name!r} at {sample}'))
        if escape_count > 0:
            prots.append(CallableEscapeBoundary(f'{fqn} has {escape_count} non-call callable reference(s)'))
        return tuple(prots)

    @classmethod
    def _compute_method_protections(
        cls,
        *,
        fqn: str,
        cfqn: str,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        edge: IndirectionEdge,
        index: RepositoryQueryIndex,
        dynamic_attr_strings: frozenset[str] | set[str],
        sib_fqns: frozenset[str] | set[str],
        sib_names: frozenset[str] | set[str],
        cycle_nodes: frozenset[str] | set[str],
        sub_override_by_class: Mapping[str, Mapping[str, tuple[str, str]]],
        opaque_base_by_class: Mapping[str, str | None],
        protocol_classes: frozenset[str] | set[str],
        call_count: int,
        escape_count: int,
    ) -> tuple[BoundaryProtection, ...]:
        prots = cls._compute_common_protections(
            fqn=fqn, edge=edge, cycle_nodes=cycle_nodes, call_count=call_count
        )
        crec = index.classes_by_fqn.get(cfqn)
        if crec is not None:
            ancestor_owner = _method_owner_fqn(index, cfqn, fn.name, skip_self=True)
            if ancestor_owner is not None:
                prots.append(
                    AncestorOverrideBoundary(
                        f'{fqn} overrides ancestor/ABC member {ancestor_owner}.{fn.name}'
                    )
                )
            if (sub_ov := sub_override_by_class.get(cfqn, {}).get(fn.name)) is not None:
                prots.append(
                    SubclassOverrideBoundary(f'{sub_ov[0]} overrides {fn.name} via {sub_ov[1]}')
                )
            if cfqn in protocol_classes:
                prots.append(OpaqueExternalBaseBoundary(f'{cfqn} is a Protocol contract'))
            if (opaque_base := opaque_base_by_class.get(cfqn)) is not None:
                prots.append(
                    OpaqueExternalBaseBoundary(f'{cfqn} inherits opaque external base {opaque_base!r}')
                )
            if _contains_super_call(fn):
                prots.append(SelfDispatchConflictBoundary(f'{fqn} uses super() cooperative dispatch'))
            if fn.name in dynamic_attr_strings:
                prots.append(StringEntrypointBoundary(f'dynamic getattr/hasattr lookup references {fn.name!r}'))
            if cfqn in sib_fqns or fn.name in sib_names:
                prots.append(PublicSurfaceBoundary(f'{fqn} is referenced by a sibling consumer repository'))
        edge.append_method_escape_protections(fqn, escape_count, prots)
        return tuple(prots)

    @staticmethod
    def _build_module_import_edges(
        parsed_mods: Mapping[str, _ParsedModuleContext],
    ) -> Mapping[str, frozenset[str]]:
        edges: dict[str, set[str]] = {m: set() for m in parsed_mods}
        for mod_name, pmod in parsed_mods.items():
            for imp_fqn in pmod.imports.values():
                owner = imp_fqn.rsplit('.', 1)[0]
                if owner in parsed_mods and owner != mod_name:
                    edges[mod_name].add(owner)
            for dep_mod in pmod.module_imports.values():
                if dep_mod in parsed_mods and dep_mod != mod_name:
                    edges[mod_name].add(dep_mod)
        return {m: frozenset(ds) for m, ds in edges.items()}

    @staticmethod
    def _module_reaches(
        start: str,
        target: str,
        edges: Mapping[str, frozenset[str]],
        reach_cache: dict[str, frozenset[str]],
    ) -> bool:
        if start == target:
            return True
        if start not in reach_cache:
            seen: set[str] = set()
            stack = list(edges.get(start, ()))
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(edges.get(cur, ()))
            reach_cache[start] = frozenset(seen)
        return target in reach_cache[start]

    @classmethod
    def _build_and_cost_chains(
        cls,
        *,
        nodes: Mapping[str, CallableIndirectionNode],
        parsed_mods: Mapping[str, _ParsedModuleContext],
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        module_import_edges: Mapping[str, frozenset[str]],
    ) -> tuple[ContractibleChain, ...]:
        reach_cache: dict[str, frozenset[str]] = {}
        incoming_from_unprotected: set[str] = set()
        for node in nodes.values():
            if not node.is_protected and (nxt := node.edge.next_chain_node(nodes)) is not None:
                incoming_from_unprotected.add(nxt.fqn)

        chains: list[ContractibleChain] = []
        visited_as_root: set[str] = set()

        for fqn in sorted(nodes):
            if fqn in incoming_from_unprotected:
                continue
            visited_as_root.add(fqn)
            path = _follow_unprotected_chain(nodes[fqn], nodes)
            chains.append(
                cls._score_chain(
                    path,
                    parsed_mods=parsed_mods,
                    func_call_sites=func_call_sites,
                    method_call_sites=method_call_sites,
                    module_import_edges=module_import_edges,
                    reach_cache=reach_cache,
                )
            )

        covered = {n.fqn for c in chains for n in c.nodes}
        for fqn in sorted(nodes):
            if fqn not in visited_as_root and fqn not in covered:
                chains.append(
                    cls._score_chain(
                        (nodes[fqn],),
                        parsed_mods=parsed_mods,
                        func_call_sites=func_call_sites,
                        method_call_sites=method_call_sites,
                        module_import_edges=module_import_edges,
                        reach_cache=reach_cache,
                    )
                )

        chains.sort(key=lambda c: (not c.is_contractible, c.cost.net_loc, c.cost.net_chars, -c.hop_count, c.root.fqn))
        return tuple(chains)

    @classmethod
    def _score_chain(
        cls,
        chain_nodes: Sequence[CallableIndirectionNode],
        *,
        parsed_mods: Mapping[str, _ParsedModuleContext],
        func_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        method_call_sites: Mapping[str, Sequence[_IndexedCallSite]],
        module_import_edges: Mapping[str, frozenset[str]],
        reach_cache: dict[str, frozenset[str]],
    ) -> ContractibleChain:
        chain_fqns = {n.fqn for n in chain_nodes}
        last_node = chain_nodes[-1]
        sink_fqn = last_node.edge.target_fqn
        sink_display = sink_fqn or last_node.edge.target_raw
        prots: list[BoundaryProtection] = [p for n in chain_nodes for p in n.protections]

        decl_loc_saved = 0
        decl_chars_saved = 0
        call_loc_delta = 0
        call_chars_delta = 0
        import_loc_delta = 0
        import_chars_delta = 0
        rewritten_calls = 0
        max_line_chars = 0

        already_protected = bool(prots)
        for hop_idx, node in enumerate(chain_nodes):
            decl_loc_saved += node.loc
            decl_chars_saved += node.char_count
            sub_chain = chain_nodes[hop_idx:]
            raw_sites = node.call_sites_from(func_call_sites, method_call_sites)
            for site in raw_sites:
                if site.enclosing_fqn in chain_fqns:
                    continue
                if not node.accepts_site_expr(site.expr):
                    continue
                if already_protected:
                    rewritten_calls += 1
                    continue
                rewritten_ast = compose_chain_call_expr(
                    sub_chain,
                    site.expr,
                    receiver_expr=site.receiver_expr,
                    class_expr=site.receiver_expr if 'classmethod' in node.decorators else None,
                )
                if rewritten_ast is None:
                    prots.append(
                        ImpureEffectBoundary(
                            f'{site.file_path}:{site.lineno} call to {node.fqn} cannot be safely substituted'
                        )
                    )
                    continue
                new_text = ast.unparse(rewritten_ast)
                rewritten_calls += 1
                old_lines = site.old_text.count('\n') + 1
                new_lines = new_text.count('\n') + 1
                site_max_line = max((len(ln) for ln in new_text.splitlines()), default=0)
                if site_max_line > _MAX_RENDERED_LINE_CHARS and isinstance(
                    rewritten_ast, (ast.Call, ast.IfExp, ast.BoolOp)
                ):
                    # CollapseIndirectionChainOperation wraps calls/IfExps onto <=118c lines.
                    est_wrapped_lines = max(new_lines, (len(new_text) + 99) // 100)
                    new_lines = est_wrapped_lines
                    site_max_line = min(site_max_line, 118)
                call_loc_delta += new_lines - old_lines
                call_chars_delta += len(new_text) - len(site.old_text)
                max_line_chars = max(max_line_chars, site_max_line)

                if site.module_name != last_node.module_name and last_node.free_names:
                    if site.module_name in parsed_mods:
                        caller_mod = parsed_mods[site.module_name]
                        missing = [
                            name for name in sorted(last_node.free_names)
                            if name not in caller_mod.imports and name not in caller_mod.top_level_names
                        ]
                        if missing:
                            import_loc_delta += 1
                            import_chars_delta += len(f'from {last_node.module_name} import {", ".join(missing)}\n')
                            if cls._module_reaches(last_node.module_name, site.module_name, module_import_edges, reach_cache):
                                prots.append(
                                    ImportCycleBoundary(
                                        f'inlining {node.fqn} into {site.module_name} would import {last_node.module_name} in a cycle'
                                    )
                                )

        cost = ChainCostEstimate(
            decl_loc_saved=decl_loc_saved,
            decl_chars_saved=decl_chars_saved,
            call_loc_delta=call_loc_delta,
            call_chars_delta=call_chars_delta,
            import_loc_delta=import_loc_delta,
            import_chars_delta=import_chars_delta,
            rewritten_call_count=rewritten_calls,
            max_rendered_line_chars=max_line_chars,
        )
        if not prots and not cost.is_strictly_net_negative:
            prots.append(
                CostInflationBoundary(
                    f'net_loc={cost.net_loc:+d}, net_chars={cost.net_chars:+d}, max_line={cost.max_rendered_line_chars}'
                )
            )
        return ContractibleChain(
            nodes=tuple(chain_nodes),
            sink_display=sink_display,
            sink_fqn=sink_fqn,
            cost=cost,
            protections=tuple(prots),
        )

    @staticmethod
    def _build_delegate_facades(
        nodes: Mapping[str, CallableIndirectionNode],
        chains: Sequence[ContractibleChain],
    ) -> tuple[DelegateFacadeCluster, ...]:
        chain_by_root = {c.root.fqn: c for c in chains}
        grouped: dict[tuple[str, str, bool], list[CallableIndirectionNode]] = defaultdict(list)
        for node in nodes.values():
            if (group_key := node.delegate_facade_group()) is not None:
                grouped[group_key].append(node)
        facades: list[DelegateFacadeCluster] = []
        for (cfqn, dattr, is_cp), members in grouped.items():
            if len(members) < 2:
                continue
            members.sort(key=lambda n: n.start_line)
            contractible = tuple(
                m for m in members
                if (c := chain_by_root.get(m.fqn)) is not None and c.is_contractible
            )
            protected = tuple(m for m in members if m not in contractible)
            net_loc = sum(chain_by_root[m.fqn].cost.net_loc for m in contractible)
            net_chars = sum(chain_by_root[m.fqn].cost.net_chars for m in contractible)
            first = members[0]
            facades.append(
                DelegateFacadeCluster(
                    module_name=first.module_name,
                    file_path=first.file_path,
                    rel_path=first.rel_path,
                    local_qualname=first.local_qualname.rsplit('.', 1)[0],
                    class_fqn=cfqn,
                    delegate_attr=dattr,
                    delegate_is_cached_property=is_cp,
                    nodes=tuple(members),
                    contractible_nodes=contractible,
                    protected_nodes=protected,
                    estimated_net_loc=net_loc,
                    estimated_net_chars=net_chars,
                )
            )
        facades.sort(key=lambda f: (f.estimated_net_loc, -f.total_methods, f.class_fqn))
        return tuple(facades)

    @classmethod
    def _has_base_in_tails(
        cls,
        class_fqn: str,
        index: RepositoryQueryIndex,
        tails: frozenset[str],
    ) -> bool:
        for mro_fqn in index.c3_mro(class_fqn):
            if mro_fqn.rsplit('.', 1)[-1] in tails:
                return True
            mrec = index.classes_by_fqn.get(mro_fqn)
            if mrec is not None and any(
                rb.split('.')[-1].split('[')[0] in tails for rb in mrec.raw_bases
            ):
                return True
        return False

    @classmethod
    def _has_registered_or_enum_ancestor(cls, class_fqn: str, index: RepositoryQueryIndex) -> bool:
        return cls._has_base_in_tails(class_fqn, index, _ENUMERATION_BASE_TAILS)

    @staticmethod
    def _is_unregistered_family_intermediate(cnode: ast.ClassDef, raw_bases: Sequence[str]) -> bool:
        if any(
            kw.arg == 'declared_name' and isinstance(kw.value, ast.Constant) and kw.value.value is None
            for kw in cnode.keywords
        ):
            return True
        if any(rb.split('.')[-1].split('[')[0] == 'ABC' for rb in raw_bases):
            return True
        for st in cnode.body:
            match st:
                case ast.Assign(targets=[ast.Name(id='declared_name')], value=ast.Constant(value=None)):
                    return True
                case ast.AnnAssign(target=ast.Name(id='declared_name'), value=ast.Constant(value=None)):
                    return True
                case ast.FunctionDef(decorator_list=decs) | ast.AsyncFunctionDef(decorator_list=decs):
                    if any(_decorator_name(d) == 'abstractmethod' for d in decs):
                        return True
        return False

    @staticmethod
    def _is_namespace_class_candidate(cnode: ast.ClassDef) -> bool:
        has_method = False
        for st in cnode.body:
            match st:
                case ast.Pass():
                    continue
                case ast.Expr(value=ast.Constant(value=str())):
                    continue
                case ast.FunctionDef(name=fname, decorator_list=decs) | ast.AsyncFunctionDef(name=fname, decorator_list=decs):
                    if fname.startswith('__') and fname.endswith('__'):
                        return False
                    dec_names = {_decorator_name(d) for d in decs}
                    if not (dec_names & {'staticmethod', 'classmethod'}):
                        return False
                    has_method = True
                case ast.Assign() | ast.AnnAssign():
                    continue
                case _:
                    return False
        return has_method

    @staticmethod
    def _class_has_init_subclass(cnode: ast.ClassDef) -> bool:
        for stmt in cnode.body:
            match stmt:
                case ast.FunctionDef(name='__init_subclass__') | ast.AsyncFunctionDef(name='__init_subclass__'):
                    return True
        return False

    @staticmethod
    def _is_field_subset_mixin_candidate(cr: QueryClassRecord, cnode: ast.ClassDef) -> bool:
        kws = CallKeywords.of(cnode.keywords)
        if kws.splats or any(k.name in _BLOCKED_FIELD_SUBSET_KEYWORDS for k in kws.named):
            return False
        if any(d not in {'dataclass', 'total_ordering'} for d in cr.decorator_names):
            return False
        if any(m[5] for m in cr.members):
            return False
        if any(m[0] in _FORBIDDEN_FIELD_SUBSET_MEMBERS for m in cr.members):
            return False
        field_stmts = sum(1 for m in cr.members if not m[5] and not m[0].startswith('__'))
        return field_stmts <= 4

    @classmethod
    def _is_field_subset_hop_eligible(
        cls,
        *,
        cr: QueryClassRecord,
        cnode: ast.ClassDef,
        pmod: _ParsedModuleContext,
        is_df: bool,
        has_unsafe_kw: bool,
        has_init_sub: bool,
        index: RepositoryQueryIndex,
        norm_subtrees: Sequence[str],
        identity_referenced_classes: frozenset[str] | set[str],
        sib_fqns: frozenset[str] | set[str],
        ctors_by_fqn: Mapping[str, set[tuple[str, str]]],
    ) -> bool:
        if cr.fqn in sib_fqns or cr.fqn in identity_referenced_classes:
            return False
        if cr.fqn in ctors_by_fqn or not cls._in_subtrees(pmod.rel_path, norm_subtrees):
            return False
        if has_unsafe_kw or has_init_sub:
            return False
        if is_df and not cls._is_unregistered_family_intermediate(cnode, cr.raw_bases):
            return False
        if cls._has_base_in_tails(cr.fqn, index, frozenset({'Protocol', 'StageCliSpec', 'CliFlagMixin'})):
            return False
        return cls._is_field_subset_mixin_candidate(cr, cnode)

    @classmethod
    def _is_sole_subclass_hop_candidate(
        cls,
        *,
        sole_child: QueryClassRecord,
        is_df: bool,
        is_wire: bool,
        index: RepositoryQueryIndex,
        parsed_mods: Mapping[str, _ParsedModuleContext],
        norm_subtrees: Sequence[str],
        identity_referenced_classes: frozenset[str] | set[str],
        sib_fqns: frozenset[str] | set[str],
    ) -> _ParsedModuleContext | None:
        if is_df or is_wire:
            return None
        if '.' in sole_child.local_qualname:
            return None
        if sole_child.fqn in identity_referenced_classes or sole_child.fqn in sib_fqns:
            return None
        if cls._has_registered_or_enum_ancestor(sole_child.fqn, index):
            return None
        if sole_child.owner_module not in parsed_mods:
            return None
        child_pmod = parsed_mods[sole_child.owner_module]
        if sole_child.fqn not in child_pmod.class_nodes:
            return None
        child_cnode = child_pmod.class_nodes[sole_child.fqn]
        if child_cnode.keywords:
            return None
        if not cls._in_subtrees(child_pmod.rel_path, norm_subtrees):
            return None
        if cls._class_has_init_subclass(child_cnode):
            return None
        return child_pmod

    @classmethod
    def _collect_hierarchy_hops(
        cls,
        *,
        index: RepositoryQueryIndex,
        parsed_mods: Mapping[str, _ParsedModuleContext],
        norm_subtrees: Sequence[str],
        identity_referenced_classes: frozenset[str] | set[str],
        sib_fqns: frozenset[str] | set[str],
        non_doc_strings: Mapping[str, Sequence[str]] = {},
    ) -> tuple[HierarchyHopEdge, ...]:
        hops: list[HierarchyHopEdge] = []
        seen_hops: set[tuple[str, str]] = set()

        def _add_hop(verb: str, cr_item: QueryClassRecord, mod_ctx: _ParsedModuleContext, target_fqn: str = '') -> None:
            key = (verb, cr_item.fqn)
            if key in seen_hops:
                return
            seen_hops.add(key)
            hops.append(
                HierarchyHopEdge(
                    source_fqn=cr_item.fqn,
                    target_raw=target_fqn,
                    target_fqn=target_fqn,
                    codemod_verb=verb,
                    file_path=mod_ctx.file_path,
                    local_qualname=cr_item.local_qualname,
                )
            )

        ctors_by_fqn: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for mod_rec in index.modules:
            for rec in mod_rec.constructions:
                ctors_by_fqn[rec[0]].add((mod_rec.import_name, rec[1]))
        referenced_names: set[str] = set(non_doc_strings.keys())
        for pm_rec in parsed_mods.values():
            referenced_names.update(pm_rec.load_names_by_id.keys())
            referenced_names.update(pm_rec.load_attrs_by_name.keys())
            for imp_fqn in pm_rec.imports.values():
                _, _, tail = imp_fqn.rpartition('.')
                if tail:
                    referenced_names.add(tail)
        for cr in index.classes_by_fqn.values():
            if '.' in cr.local_qualname:
                continue
            if cr.owner_module not in parsed_mods:
                continue
            pmod = parsed_mods[cr.owner_module]
            if cr.fqn not in pmod.class_nodes:
                continue
            cnode = pmod.class_nodes[cr.fqn]
            if cls._has_base_in_tails(cr.fqn, index, _HARD_ENUMERATION_BASE_TAILS):
                continue
            is_df = cls._has_base_in_tails(cr.fqn, index, _DECLARED_FAMILY_BASE_TAILS)
            is_wire = cls._has_base_in_tails(cr.fqn, index, _WIRE_BASE_TAILS)
            direct_children = [
                sub for sub in index.all_subclasses(cr.fqn)
                if cr.fqn in sub.resolved_bases
            ]
            is_protocol = any(rb.split('.')[-1].split('[')[0] == 'Protocol' for rb in cr.raw_bases)
            is_pure_abc = (
                any(rb.split('.')[-1].split('[')[0] == 'ABC' for rb in cr.raw_bases)
                and not _class_has_concrete_method(cnode)
            )
            has_init_sub = cls._class_has_init_subclass(cnode)
            cnode_kws = CallKeywords.of(cnode.keywords)
            has_unsafe_kw = bool(cnode_kws.splats) or 'affix' in cnode_kws.by_name
            if len(direct_children) == 0:
                if (
                    (is_protocol or is_pure_abc)
                    and not is_df
                    and not is_wire
                    and cr.fqn not in sib_fqns
                    and cls._in_subtrees(pmod.rel_path, norm_subtrees)
                    and not has_unsafe_kw
                    and not has_init_sub
                ):
                    _add_hop('collapse-phantom-abc', cr, pmod)
                elif (
                    not is_df
                    and not is_wire
                    and cr.fqn not in sib_fqns
                    and cls._in_subtrees(pmod.rel_path, norm_subtrees)
                    and not has_unsafe_kw
                    and not has_init_sub
                    and cr.short_name not in referenced_names
                ):
                    _add_hop('delete-unused-declaration', cr, pmod)
                elif (
                    not is_df
                    and not is_wire
                    and not cr.resolved_bases
                    and all(rb.split('.')[-1].split('[')[0] in {'object', 'Generic'} for rb in cr.raw_bases)
                    and cr.fqn not in sib_fqns
                    and cls._in_subtrees(pmod.rel_path, norm_subtrees)
                    and not cnode.keywords
                    and not has_init_sub
                ):
                    if not cr.raw_bases and cls._is_namespace_class_candidate(cnode):
                        _add_hop('collapse-namespace-class', cr, pmod, cr.owner_module)
                    elif (
                        not cr.is_abstract
                        and cr.fqn not in identity_referenced_classes
                        and len((cscopes := ctors_by_fqn.get(cr.fqn, set()))) == 1
                        and any(
                            isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and st.name not in {'__init__', '__post_init__', '__repr__', '__eq__', '__hash__'}
                            for st in cnode.body
                        )
                    ):
                        cmod, cscope = next(iter(cscopes))
                        if cscope != cr.fqn and not cscope.startswith(f'{cr.fqn}.'):
                            _add_hop('collapse-single-caller-wrapper', cr, pmod, f'{cmod}.{cscope}')
                continue
            if 2 <= len(direct_children) <= 8:
                if cls._is_field_subset_hop_eligible(
                    cr=cr,
                    cnode=cnode,
                    pmod=pmod,
                    is_df=is_df,
                    has_unsafe_kw=has_unsafe_kw,
                    has_init_sub=has_init_sub,
                    index=index,
                    norm_subtrees=norm_subtrees,
                    identity_referenced_classes=identity_referenced_classes,
                    sib_fqns=sib_fqns,
                    ctors_by_fqn=ctors_by_fqn,
                ):
                    _add_hop('collapse-field-subset-mixin', cr, pmod)
                continue
            if len(direct_children) != 1:
                continue
            sole_child = direct_children[0]
            can_collapse_parent = (
                cr.fqn not in sib_fqns
                and cls._in_subtrees(pmod.rel_path, norm_subtrees)
                and not has_unsafe_kw
                and not has_init_sub
                and (not is_df or cls._is_unregistered_family_intermediate(cnode, cr.raw_bases))
            )
            if can_collapse_parent:
                is_abc_like = any(rb.split('.')[-1].split('[')[0] in {'ABC', 'Protocol'} for rb in cr.raw_bases)
                has_concrete = _class_has_concrete_method(cnode)
                verb = 'collapse-phantom-abc' if (is_abc_like and not has_concrete) else 'collapse-mixin'
                _add_hop(verb, cr, pmod, sole_child.fqn)
            child_pmod = cls._is_sole_subclass_hop_candidate(
                sole_child=sole_child,
                is_df=is_df,
                is_wire=is_wire,
                index=index,
                parsed_mods=parsed_mods,
                norm_subtrees=norm_subtrees,
                identity_referenced_classes=identity_referenced_classes,
                sib_fqns=sib_fqns,
            )
            if child_pmod is not None:
                _add_hop('collapse-sole-subclass', sole_child, child_pmod, cr.fqn)
        verb_rank = {
            'delete-unused-declaration': 0,
            'collapse-phantom-abc': 1,
            'collapse-mixin': 2,
            'collapse-field-subset-mixin': 3,
            'collapse-namespace-class': 4,
            'collapse-single-caller-wrapper': 5,
            'collapse-sole-subclass': 6,
        }
        hops.sort(key=lambda h: (verb_rank.get(h.codemod_verb, 9), h.source_fqn))
        return tuple(hops)

    @classmethod
    def _collect_module_relays(
        cls,
        *,
        parsed_mods: Mapping[str, _ParsedModuleContext],
        norm_subtrees: Sequence[str],
        entry_points: ProjectEntryPoints,
    ) -> tuple[ModuleRelayEdge, ...]:
        importers: dict[str, set[str]] = defaultdict(set)
        for pmod in parsed_mods.values():
            for imp_fqn in pmod.imports.values():
                owner = imp_fqn.rsplit('.', 1)[0]
                if owner in parsed_mods and owner != pmod.module_name:
                    importers[owner].add(pmod.module_name)
            for mod_name in pmod.module_imports.values():
                if mod_name in parsed_mods and mod_name != pmod.module_name:
                    importers[mod_name].add(pmod.module_name)
        relays: list[ModuleRelayEdge] = []
        for mod_name, pmod in parsed_mods.items():
            if not cls._in_subtrees(pmod.rel_path, norm_subtrees):
                continue
            if Path(pmod.file_path).name == '__init__.py' or entry_points.protects(mod_name):
                continue
            if len(pmod.lines) <= 60 and len(importers.get(mod_name, ())) == 1:
                sole_imp = next(iter(importers[mod_name]))
                dest_mod = parsed_mods[sole_imp]
                relays.append(
                    ModuleRelayEdge(
                        source_fqn=mod_name,
                        target_raw=sole_imp,
                        target_fqn=sole_imp,
                        file_path=pmod.file_path,
                        dest_file_path=dest_mod.file_path,
                    )
                )
        relays.sort(key=lambda r: r.source_fqn)
        return tuple(relays)


def _follow_unprotected_chain(
    root: CallableIndirectionNode,
    nodes: Mapping[str, CallableIndirectionNode],
) -> tuple[CallableIndirectionNode, ...]:
    path: list[CallableIndirectionNode] = [root]
    seen = {root.fqn}
    cur = root
    while not cur.is_protected:
        nxt = cur.edge.next_chain_node(nodes)
        if nxt is None:
            break
        if nxt.fqn in seen or nxt.is_protected:
            break
        path.append(nxt)
        seen.add(nxt.fqn)
        cur = nxt
    return tuple(path)


def _contains_super_call(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in fast_ast_nodes(fn):
        match node:
            case ast.Call(func=ast.Name(id='super')):
                return True
    return False


def _class_has_concrete_method(cnode: ast.ClassDef) -> bool:
    for stmt in cnode.body:
        match stmt:
            case ast.FunctionDef(decorator_list=decs) | ast.AsyncFunctionDef(decorator_list=decs):
                if not any(_decorator_name(d) == 'abstractmethod' for d in decs):
                    return True
    return False


def _is_side_effect_free_property(fn: ast.FunctionDef) -> bool:
    """Check that a @property body performs no mutations, loops, or IO calls."""
    body = statements_without_docstring(fn.body)
    match body:
        case [ast.Return(value=ast.expr() as val)]:
            if _expr_has_unsafe_side_effect(val):
                return False
            return _expr_is_pure_atomic(val) or isinstance(val, (ast.Subscript, ast.BinOp, ast.IfExp))
    return False
