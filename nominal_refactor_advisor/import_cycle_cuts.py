"""Rank cycle-cutting import edges, prioritizing type-alias and marker-class edges first.

Importing a single 1-line type alias (`TypeAlias` or `X = str` / `X = Hashable`)
or a 2-line empty marker class (`class Authority: ...`) from a heavy module can
drag dozens of transitive modules into a cycle SCC. This leaf module identifies
top-level type-alias and marker-class declarations and ranks direct import edges
inside cycle subgraphs so those lightweight edges and single-edge bridges
surface at the top of cut prescriptions across detectors and `nra query deps`.
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)

_BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "memoryview",
        "object",
        "set",
        "str",
        "tuple",
        "type",
    }
)

_STDLIB_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "AbstractSet",
        "Annotated",
        "Any",
        "AsyncGenerator",
        "AsyncIterable",
        "AsyncIterator",
        "Awaitable",
        "BinaryIO",
        "Callable",
        "ChainMap",
        "ClassVar",
        "Collection",
        "Container",
        "Coroutine",
        "Counter",
        "DefaultDict",
        "Deque",
        "Dict",
        "Final",
        "FrozenSet",
        "Generator",
        "Generic",
        "Hashable",
        "IO",
        "Iterable",
        "Iterator",
        "List",
        "Literal",
        "LiteralString",
        "Mapping",
        "Match",
        "MutableMapping",
        "MutableSequence",
        "MutableSet",
        "Never",
        "NoReturn",
        "NoneType",
        "Optional",
        "OrderedDict",
        "ParamSpec",
        "Path",
        "Pattern",
        "Protocol",
        "PurePath",
        "Reversible",
        "Self",
        "Sequence",
        "Set",
        "Sized",
        "TextIO",
        "Tuple",
        "Type",
        "TypeGuard",
        "TypeIs",
        "TypeVar",
        "TypeVarTuple",
        "Union",
    }
)

_TYPE_PARAM_CONSTRUCTORS: frozenset[str] = frozenset(
    {"ParamSpec", "TypeVar", "TypeVarTuple"}
)

_STDLIB_TYPE_MODULE_ROOTS: frozenset[str] = frozenset(
    {"abc", "builtins", "collections", "pathlib", "types", "typing", "typing_extensions"}
)

_MARKER_BASE_NAMES: frozenset[str] = frozenset({"ABC", "object"})

_EMPTY_NAME_MAP: Mapping[str, frozenset[str]] = {}

_BARE_OR_STAR_PENALTY = 999


@dataclass(frozen=True, slots=True)
class ModuleLightweightDeclarations:
    """Top-level type aliases and standalone empty marker classes of one module."""

    type_aliases: tuple[str, ...]
    marker_classes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImportEdgeRecord:
    """Shared target, source line, and imported member names of one import edge."""

    target: str
    lineno: int
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopLevelImportEdge(ImportEdgeRecord):
    """One direct top-level import statement edge emitted by a module."""

    is_import_from: bool


@dataclass(frozen=True, slots=True)
class CycleCutEdge(ImportEdgeRecord):
    """One ranked candidate import edge inside a cycle subgraph."""

    source: str
    is_alias_only: bool
    cuts_all_paths: bool
    disconnected_count: int
    is_bare_or_star: bool
    is_marker_only: bool = False
    is_lightweight_only: bool = False
    is_direct_edge: bool = False

    def format_prescription(self) -> str:
        """Render a concise `src:line -> dst [reason: symbols]` cut prescription."""

        if self.cuts_all_paths:
            cut_note = ", breaks cycle"
        elif self.is_direct_edge:
            cut_note = ", direct edge"
        else:
            cut_note = ""
        if self.is_alias_only:
            tag = f"type-alias only{cut_note}"
        elif self.is_marker_only:
            tag = f"marker-class only{cut_note}"
        elif self.is_lightweight_only:
            tag = f"type-alias/marker only{cut_note}"
        elif self.is_bare_or_star:
            tag = f"module import{cut_note}"
        else:
            count = len(self.members)
            noun = "symbol" if count == 1 else "symbols"
            tag = f"{count} {noun}{cut_note}"
        if not self.members:
            return f"`{self.source}:{self.lineno} -> {self.target}` [{tag}]"
        preview = ", ".join(f"`{name}`" for name in self.members[:3])
        if len(self.members) > 3:
            preview = f"{preview} (+{len(self.members) - 3} more)"
        return f"`{self.source}:{self.lineno} -> {self.target}` [{tag}: {preview}]"

    def to_json_dict(self) -> dict[str, object]:
        """Serialize this cut edge for structured CLI JSON responses."""

        return {
            "source": self.source,
            "target": self.target,
            "line": self.lineno,
            "members": list(self.members),
            "is_alias_only": self.is_alias_only,
            "is_marker_only": self.is_marker_only,
            "is_lightweight_only": self.is_lightweight_only,
            "is_direct_edge": self.is_direct_edge,
            "cuts_all_paths": self.cuts_all_paths,
            "is_bare_or_star": self.is_bare_or_star,
        }


class _BitOrOpProbe(ShallowAstNodeProbe):
    """Check whether a binary operator node is `|` (`ast.BitOr`)."""

    def visit_BitOr(self, node: ast.BitOr) -> bool:
        del node
        return True


class _EllipsisConstantProbe(ShallowAstNodeProbe):
    """Check whether an expression node is the literal `...` (`Ellipsis`)."""

    def visit_Constant(self, node: ast.Constant) -> bool:
        return node.value is Ellipsis


class _MarkerBodyStmtProbe(ShallowAstNodeProbe):
    """Check whether a class body statement is `pass` or `...`."""

    def visit_Pass(self, node: ast.Pass) -> bool:
        del node
        return True

    def visit_Expr(self, node: ast.Expr) -> bool:
        return bool(_ELLIPSIS_CONSTANT_PROBE.visit(node.value))


_BIT_OR_OP_PROBE = _BitOrOpProbe()
_ELLIPSIS_CONSTANT_PROBE = _EllipsisConstantProbe()
_MARKER_BODY_STMT_PROBE = _MarkerBodyStmtProbe()


def _is_standalone_marker_class(node: ast.ClassDef) -> bool:
    if node.decorator_list or node.keywords:
        return False
    for base in node.bases:
        chain = ExpressionReference.decoded(base).attribute_chain
        if not chain or chain[-1] not in _MARKER_BASE_NAMES:
            return False
        if len(chain) > 1 and chain[0] not in _STDLIB_TYPE_MODULE_ROOTS:
            return False
    has_doc = ast.get_docstring(node, clean=False) is not None
    remaining = node.body[1:] if has_doc else node.body
    return all(_MARKER_BODY_STMT_PROBE.visit(stmt) for stmt in remaining)


def _is_explicit_type_alias_annotation(annotation: ast.expr) -> bool:
    chain = ExpressionReference.decoded(annotation).attribute_chain
    if not chain:
        return False
    if chain == ("TypeAlias",):
        return True
    return chain[-1] == "TypeAlias" and chain[0] in _STDLIB_TYPE_MODULE_ROOTS


def _is_type_param_callee(callee: ast.expr) -> bool:
    chain = ExpressionReference.decoded(callee).attribute_chain
    if not chain or chain[-1] not in _TYPE_PARAM_CONSTRUCTORS:
        return False
    return len(chain) == 1 or chain[0] in _STDLIB_TYPE_MODULE_ROOTS


class _TypeAliasExprProbe(ShallowAstNodeProbe):
    """Decide whether an AST expression is a pure type-alias or type-param RHS."""

    def __init__(self, local_aliases: set[str], *, allow_none: bool) -> None:
        self._local_aliases = local_aliases
        self._allow_none = allow_none

    def visit_Constant(self, node: ast.Constant) -> bool:
        return self._allow_none and node.value is None

    def visit_Name(self, node: ast.Name) -> bool:
        return (
            node.id in _BUILTIN_TYPE_NAMES
            or node.id in _STDLIB_TYPE_NAMES
            or node.id in self._local_aliases
        )

    def visit_Attribute(self, node: ast.Attribute) -> bool:
        chain = ExpressionReference.decoded(node).attribute_chain
        if not chain or chain[0] not in _STDLIB_TYPE_MODULE_ROOTS:
            return False
        return chain[-1] in _STDLIB_TYPE_NAMES or chain[-1] in _BUILTIN_TYPE_NAMES

    def visit_BinOp(self, node: ast.BinOp) -> bool:
        if not _BIT_OR_OP_PROBE.visit(node.op):
            return False
        union_probe = _TypeAliasExprProbe(self._local_aliases, allow_none=True)
        return bool(union_probe.visit(node.left)) and bool(
            union_probe.visit(node.right)
        )

    def visit_Subscript(self, node: ast.Subscript) -> bool:
        base_probe = _TypeAliasExprProbe(self._local_aliases, allow_none=False)
        return bool(base_probe.visit(node.value))

    def visit_Call(self, node: ast.Call) -> bool:
        if self._allow_none:
            return False
        return _is_type_param_callee(node.func)


class _ModuleLightweightDeclarationCollector(ShallowAstNodeProbe):
    """Collect top-level type aliases, type parameters, and standalone marker classes."""

    def __init__(self) -> None:
        self.type_aliases: set[str] = set()
        self.marker_classes: set[str] = set()

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        name = ExpressionReference.decoded(node.name).identifier
        if name:
            self.type_aliases.add(name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not optional_values(node):
            return
        name = ExpressionReference.decoded(node.target).identifier
        if name and _is_explicit_type_alias_annotation(node.annotation):
            self.type_aliases.add(name)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = ExpressionReference.decoded(node.targets[0]).identifier
        if not name:
            return
        if _TypeAliasExprProbe(self.type_aliases, allow_none=False).visit(node.value):
            self.type_aliases.add(name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if _is_standalone_marker_class(node):
            self.marker_classes.add(node.name)


class _TopLevelImportEdgeCollector(ShallowAstNodeProbe):
    """Collect direct top-level import statements from module body statements."""

    def __init__(
        self,
        resolve_import_from: Callable[[str | None, int], str | None],
    ) -> None:
        self._resolve_import_from = resolve_import_from
        self.edges: list[TopLevelImportEdge] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.edges.append(
                TopLevelImportEdge(
                    target=alias.name,
                    lineno=node.lineno,
                    members=(),
                    is_import_from=False,
                )
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved = self._resolve_import_from(node.module, node.level)
        if resolved is None:
            return
        self.edges.append(
            TopLevelImportEdge(
                target=resolved,
                lineno=node.lineno,
                members=tuple(alias.name for alias in node.names),
                is_import_from=True,
            )
        )


def collect_module_lightweight_declarations(
    module: ast.Module,
) -> ModuleLightweightDeclarations:
    """Collect top-level type aliases and standalone empty marker classes in one pass."""

    collector = _ModuleLightweightDeclarationCollector()
    for stmt in module.body:
        collector.visit(stmt)
    return ModuleLightweightDeclarations(
        type_aliases=tuple(sorted(collector.type_aliases)),
        marker_classes=tuple(sorted(collector.marker_classes)),
    )


def collect_module_type_aliases(module: ast.Module) -> tuple[str, ...]:
    """Return sorted top-level names declared as type aliases or type parameters."""

    return collect_module_lightweight_declarations(module).type_aliases


def collect_top_level_import_edges(
    module: ast.Module,
    resolve_import_from: Callable[[str | None, int], str | None],
) -> tuple[TopLevelImportEdge, ...]:
    """Collect direct top-level import statements with resolved target modules."""

    collector = _TopLevelImportEdgeCollector(resolve_import_from)
    for stmt in module.body:
        collector.visit(stmt)
    return tuple(collector.edges)


def _summarize_edge(
    statements: tuple[TopLevelImportEdge, ...],
    dst_aliases: frozenset[str],
    dst_markers: frozenset[str],
) -> tuple[int, tuple[str, ...], bool, bool, bool, bool]:
    first_line = min(stmt.lineno for stmt in statements)
    is_bare_or_star = any(
        (not stmt.is_import_from) or ("*" in stmt.members) for stmt in statements
    )
    members = tuple(
        dict.fromkeys(
            member
            for stmt in statements
            for member in stmt.members
            if member != "*"
        )
    )
    if is_bare_or_star or not members:
        return first_line, members, is_bare_or_star, False, False, False
    is_alias_only = all(member in dst_aliases for member in members)
    is_marker_only = all(member in dst_markers for member in members)
    is_lightweight_only = (
        is_alias_only
        or is_marker_only
        or all(member in dst_aliases or member in dst_markers for member in members)
    )
    return (
        first_line,
        members,
        is_bare_or_star,
        is_alias_only,
        is_marker_only,
        is_lightweight_only,
    )


def _bfs_distances(
    starts: Iterable[str],
    graph: Mapping[str, Iterable[str]],
    allowed: frozenset[str],
) -> dict[str, int]:
    distances: dict[str, int] = {}
    queue: deque[str] = deque()
    for start in starts:
        if start in allowed and start not in distances:
            distances[start] = 0
            queue.append(start)
    while queue:
        cur = queue.popleft()
        next_dist = distances[cur] + 1
        for nxt in graph.get(cur, ()):
            if nxt in allowed and nxt not in distances:
                distances[nxt] = next_dist
                queue.append(nxt)
    return distances


def _reachable_without_edge(
    starts: Iterable[str],
    adj: Mapping[str, frozenset[str]],
    allowed: frozenset[str],
    blocked_source: str,
    blocked_target: str,
) -> set[str]:
    visited: set[str] = set()
    queue: deque[str] = deque()
    for start in starts:
        if start in allowed and start not in visited:
            visited.add(start)
            queue.append(start)
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if cur == blocked_source and nxt == blocked_target:
                continue
            if nxt in allowed and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def rank_backpath_cut_edges(
    *,
    source_modules: Iterable[str],
    target_modules: Iterable[str],
    adj: Mapping[str, frozenset[str]],
    edge_imports: Mapping[tuple[str, str], tuple[TopLevelImportEdge, ...]],
    type_aliases_by_module: Mapping[str, frozenset[str]],
    marker_classes_by_module: Mapping[str, frozenset[str]] = _EMPTY_NAME_MAP,
    limit: int = 3,
) -> tuple[CycleCutEdge, ...]:
    """Rank top-level import edges on paths from `source_modules` to `target_modules`."""

    sources = frozenset(source_modules)
    targets = frozenset(target_modules)
    if not sources or not targets:
        return ()

    all_nodes = frozenset(adj)
    fwd = frozenset(_bfs_distances(sources, adj, all_nodes))
    if not (fwd & targets):
        return ()

    rev_adj: dict[str, list[str]] = {}
    for u in fwd:
        for v in adj.get(u, ()):
            if v in fwd:
                rev_adj.setdefault(v, []).append(u)
    bwd = frozenset(_bfs_distances(targets, rev_adj, fwd))
    between = fwd & bwd
    if not between:
        return ()

    dist_from_src = _bfs_distances(sources, adj, between)
    dist_to_dst = _bfs_distances(targets, rev_adj, between)

    between_list = sorted(between)
    idx_of = {mod: idx for idx, mod in enumerate(between_list)}
    n_between = len(between_list)
    adj_mask = [0] * n_between
    for u_idx, u in enumerate(between_list):
        mask = 0
        for v in adj.get(u, ()):
            v_idx = idx_of.get(v)
            if v_idx is not None:
                mask |= 1 << v_idx
        adj_mask[u_idx] = mask

    src_mask = 0
    for s in sources:
        s_idx = idx_of.get(s)
        if s_idx is not None:
            src_mask |= 1 << s_idx
    target_mask = 0
    for t in targets:
        t_idx = idx_of.get(t)
        if t_idx is not None:
            target_mask |= 1 << t_idx
    n_targets = len(targets)
    base_unreachable = n_targets - target_mask.bit_count()

    # Any edge outside a BFS spanning forest rooted at `sources` cannot disconnect
    # any node in `between` from `sources`, so `disconnected == base_unreachable`.
    tree_edges: set[tuple[int, int]] = set()
    visited_tree = src_mask
    frontier_tree = src_mask
    while frontier_tree:
        next_frontier = 0
        rem = frontier_tree
        while rem:
            lsb = rem & -rem
            u_idx = lsb.bit_length() - 1
            rem ^= lsb
            new_nbrs = adj_mask[u_idx] & ~visited_tree
            if not new_nbrs:
                continue
            visited_tree |= new_nbrs
            next_frontier |= new_nbrs
            nrem = new_nbrs
            while nrem:
                nlsb = nrem & -nrem
                tree_edges.add((u_idx, nlsb.bit_length() - 1))
                nrem ^= nlsb
        frontier_tree = next_frontier

    ranked: list[tuple[tuple[int, int, int, int, int, str, int, str], CycleCutEdge]] = []
    for u_idx, u in enumerate(between_list):
        u_mask = adj_mask[u_idx]
        if not u_mask:
            continue
        rem_v = u_mask
        while rem_v:
            lsb_v = rem_v & -rem_v
            v_idx = lsb_v.bit_length() - 1
            rem_v ^= lsb_v
            v = between_list[v_idx]
            statements = edge_imports.get((u, v), ())
            if not statements:
                continue
            (
                first_line,
                members,
                is_bare_or_star,
                is_alias_only,
                is_marker_only,
                is_lightweight_only,
            ) = _summarize_edge(
                statements,
                type_aliases_by_module.get(v, frozenset()),
                marker_classes_by_module.get(v, frozenset()),
            )
            if (u_idx, v_idx) not in tree_edges:
                disconnected = base_unreachable
            else:
                visited = src_mask
                frontier = src_mask
                blocked_v_bit = 1 << v_idx
                while frontier and (visited & target_mask) != target_mask:
                    next_frontier = 0
                    rem = frontier
                    while rem:
                        lsb = rem & -rem
                        cur = lsb.bit_length() - 1
                        rem ^= lsb
                        nbrs = adj_mask[cur]
                        if cur == u_idx:
                            nbrs &= ~blocked_v_bit
                        next_frontier |= nbrs & ~visited
                    visited |= next_frontier
                    frontier = next_frontier
                disconnected = base_unreachable + (target_mask & ~visited).bit_count()
            cuts_all = disconnected == n_targets
            path_len = (
                dist_from_src[u] + 1 + dist_to_dst[v]
                if u in dist_from_src and v in dist_to_dst
                else _BARE_OR_STAR_PENALTY
            )
            is_direct_edge = path_len == 1
            edge = CycleCutEdge(
                source=u,
                target=v,
                lineno=first_line,
                members=members,
                is_alias_only=is_alias_only,
                is_marker_only=is_marker_only,
                is_lightweight_only=is_lightweight_only,
                is_direct_edge=is_direct_edge,
                cuts_all_paths=cuts_all,
                disconnected_count=disconnected,
                is_bare_or_star=is_bare_or_star,
            )
            rank_key = (
                0 if is_lightweight_only else 1,
                0 if cuts_all else 1,
                -disconnected,
                path_len,
                _BARE_OR_STAR_PENALTY if is_bare_or_star else len(members),
                u,
                first_line,
                v,
            )
            ranked.append((rank_key, edge))

    ranked.sort(key=lambda item: item[0])
    return tuple(edge for _, edge in ranked[:limit])


def rank_scc_cut_edges(
    *,
    scc_modules: Iterable[str],
    adj: Mapping[str, frozenset[str]],
    edge_imports: Mapping[tuple[str, str], tuple[TopLevelImportEdge, ...]],
    type_aliases_by_module: Mapping[str, frozenset[str]],
    marker_classes_by_module: Mapping[str, frozenset[str]] = _EMPTY_NAME_MAP,
    limit: int = 5,
) -> tuple[CycleCutEdge, ...]:
    """Rank direct edges inside a cycle SCC, placing lightweight edges first."""

    between = frozenset(scc_modules)
    if len(between) < 2:
        return ()

    between_list = sorted(between)
    idx_of = {mod: idx for idx, mod in enumerate(between_list)}
    n_between = len(between_list)
    adj_mask = [0] * n_between
    for u_idx, u in enumerate(between_list):
        mask = 0
        for v in adj.get(u, ()):
            v_idx = idx_of.get(v)
            if v_idx is not None:
                mask |= 1 << v_idx
        adj_mask[u_idx] = mask

    ranked: list[tuple[tuple[int, int, int, str, int, str], CycleCutEdge]] = []
    for u_idx, u in enumerate(between_list):
        u_mask = adj_mask[u_idx]
        if not u_mask:
            continue
        u_bit = 1 << u_idx
        rem_v = u_mask
        while rem_v:
            lsb_v = rem_v & -rem_v
            v_idx = lsb_v.bit_length() - 1
            rem_v ^= lsb_v
            v = between_list[v_idx]
            statements = edge_imports.get((u, v), ())
            if not statements:
                continue
            (
                first_line,
                members,
                is_bare_or_star,
                is_alias_only,
                is_marker_only,
                is_lightweight_only,
            ) = _summarize_edge(
                statements,
                type_aliases_by_module.get(v, frozenset()),
                marker_classes_by_module.get(v, frozenset()),
            )
            visited = u_bit
            frontier = u_bit
            v_bit = 1 << v_idx
            while frontier and not (visited & v_bit):
                next_frontier = 0
                rem = frontier
                while rem:
                    lsb = rem & -rem
                    cur = lsb.bit_length() - 1
                    rem ^= lsb
                    nbrs = adj_mask[cur]
                    if cur == u_idx:
                        nbrs &= ~v_bit
                    next_frontier |= nbrs & ~visited
                visited |= next_frontier
                frontier = next_frontier
            splits_scc = not (visited & v_bit)
            edge = CycleCutEdge(
                source=u,
                target=v,
                lineno=first_line,
                members=members,
                is_alias_only=is_alias_only,
                is_marker_only=is_marker_only,
                is_lightweight_only=is_lightweight_only,
                cuts_all_paths=splits_scc,
                disconnected_count=1 if splits_scc else 0,
                is_bare_or_star=is_bare_or_star,
            )
            rank_key = (
                0 if is_lightweight_only else 1,
                0 if splits_scc else 1,
                _BARE_OR_STAR_PENALTY if is_bare_or_star else len(members),
                u,
                first_line,
                v,
            )
            ranked.append((rank_key, edge))

    ranked.sort(key=lambda item: item[0])
    return tuple(edge for _, edge in ranked[:limit])


def rank_cycle_ring_cut_edges(
    *,
    cycle: tuple[str, ...],
    edge_imports: Mapping[tuple[str, str], tuple[TopLevelImportEdge, ...]],
    type_aliases_by_module: Mapping[str, frozenset[str]],
    marker_classes_by_module: Mapping[str, frozenset[str]] = _EMPTY_NAME_MAP,
    limit: int = 3,
) -> tuple[CycleCutEdge, ...]:
    """Rank direct edges along a concrete cycle ring `m0 -> m1 -> ... -> m0`."""

    if len(cycle) < 3:
        return ()
    seen_pairs: set[tuple[str, str]] = set()
    ranked: list[tuple[tuple[int, int, str, int, str], CycleCutEdge]] = []
    for idx in range(len(cycle) - 1):
        pair = (cycle[idx], cycle[idx + 1])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        u, v = pair
        statements = edge_imports.get(pair, ())
        if not statements:
            continue
        (
            first_line,
            members,
            is_bare_or_star,
            is_alias_only,
            is_marker_only,
            is_lightweight_only,
        ) = _summarize_edge(
            statements,
            type_aliases_by_module.get(v, frozenset()),
            marker_classes_by_module.get(v, frozenset()),
        )
        edge = CycleCutEdge(
            source=u,
            target=v,
            lineno=first_line,
            members=members,
            is_alias_only=is_alias_only,
            is_marker_only=is_marker_only,
            is_lightweight_only=is_lightweight_only,
            cuts_all_paths=True,
            disconnected_count=1,
            is_bare_or_star=is_bare_or_star,
        )
        rank_key = (
            0 if is_lightweight_only else 1,
            _BARE_OR_STAR_PENALTY if is_bare_or_star else len(members),
            u,
            first_line,
            v,
        )
        ranked.append((rank_key, edge))
    ranked.sort(key=lambda item: item[0])
    return tuple(edge for _, edge in ranked[:limit])


__all__ = (
    "CycleCutEdge",
    "ImportEdgeRecord",
    "ModuleLightweightDeclarations",
    "TopLevelImportEdge",
    "collect_module_lightweight_declarations",
    "collect_module_type_aliases",
    "collect_top_level_import_edges",
    "rank_backpath_cut_edges",
    "rank_cycle_ring_cut_edges",
    "rank_scc_cut_edges",
)
