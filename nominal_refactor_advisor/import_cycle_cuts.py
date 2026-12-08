"""Rank cycle-cutting import edges, prioritizing type-alias-only edges first.

Importing a single 1-line type alias (`TypeAlias` or `X = str` / `X = Hashable`)
from a heavy module can drag dozens of transitive modules into a cycle SCC.
This leaf module identifies top-level type-alias declarations and ranks direct
import edges inside cycle subgraphs so type-alias-only edges and single-edge
bridges surface at the top of cut prescriptions across detectors and `nra query deps`.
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

_BARE_OR_STAR_PENALTY = 999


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

    def format_prescription(self) -> str:
        """Render a concise `src:line -> dst [reason: symbols]` cut prescription."""

        cut_note = ", breaks cycle" if self.cuts_all_paths else ""
        if self.is_alias_only:
            tag = f"type-alias only{cut_note}"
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
            "cuts_all_paths": self.cuts_all_paths,
            "is_bare_or_star": self.is_bare_or_star,
        }


class _BitOrOpProbe(ShallowAstNodeProbe):
    """Check whether a binary operator node is `|` (`ast.BitOr`)."""

    def visit_BitOr(self, node: ast.BitOr) -> bool:
        del node
        return True


_BIT_OR_OP_PROBE = _BitOrOpProbe()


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


class _ModuleTypeAliasCollector(ShallowAstNodeProbe):
    """Collect top-level type-alias and type-parameter names from module statements."""

    def __init__(self) -> None:
        self.aliases: set[str] = set()

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        name = ExpressionReference.decoded(node.name).identifier
        if name:
            self.aliases.add(name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not optional_values(node):
            return
        name = ExpressionReference.decoded(node.target).identifier
        if name and _is_explicit_type_alias_annotation(node.annotation):
            self.aliases.add(name)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = ExpressionReference.decoded(node.targets[0]).identifier
        if not name:
            return
        if _TypeAliasExprProbe(self.aliases, allow_none=False).visit(node.value):
            self.aliases.add(name)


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


def collect_module_type_aliases(module: ast.Module) -> tuple[str, ...]:
    """Return sorted top-level names declared as type aliases or type parameters."""

    collector = _ModuleTypeAliasCollector()
    for stmt in module.body:
        collector.visit(stmt)
    return tuple(sorted(collector.aliases))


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
) -> tuple[int, tuple[str, ...], bool, bool]:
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
    is_alias_only = (
        not is_bare_or_star
        and bool(members)
        and all(member in dst_aliases for member in members)
    )
    return first_line, members, is_bare_or_star, is_alias_only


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
    min_path = min(
        (dist_from_src[t] for t in targets if t in dist_from_src),
        default=0,
    )

    ranked: list[tuple[tuple[int, int, int, int, int, str, int, str], CycleCutEdge]] = []
    for u in sorted(between):
        for v in sorted(adj.get(u, ()) & between):
            statements = edge_imports.get((u, v), ())
            if not statements:
                continue
            first_line, members, is_bare_or_star, is_alias_only = _summarize_edge(
                statements,
                type_aliases_by_module.get(v, frozenset()),
            )
            remaining = _reachable_without_edge(sources, adj, between, u, v)
            disconnected = len(targets - remaining)
            cuts_all = disconnected == len(targets)
            on_shortest = (
                u in dist_from_src
                and v in dist_to_dst
                and dist_from_src[u] + 1 + dist_to_dst[v] == min_path
            )
            edge = CycleCutEdge(
                source=u,
                target=v,
                lineno=first_line,
                members=members,
                is_alias_only=is_alias_only,
                cuts_all_paths=cuts_all,
                disconnected_count=disconnected,
                is_bare_or_star=is_bare_or_star,
            )
            rank_key = (
                0 if is_alias_only else 1,
                0 if cuts_all else 1,
                -disconnected,
                _BARE_OR_STAR_PENALTY if is_bare_or_star else len(members),
                0 if on_shortest else 1,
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
    limit: int = 5,
) -> tuple[CycleCutEdge, ...]:
    """Rank direct edges inside a cycle SCC, placing type-alias-only edges first."""

    between = frozenset(scc_modules)
    if len(between) < 2:
        return ()

    ranked: list[tuple[tuple[int, int, int, str, int, str], CycleCutEdge]] = []
    for u in sorted(between):
        for v in sorted(adj.get(u, ()) & between):
            statements = edge_imports.get((u, v), ())
            if not statements:
                continue
            first_line, members, is_bare_or_star, is_alias_only = _summarize_edge(
                statements,
                type_aliases_by_module.get(v, frozenset()),
            )
            splits_scc = v not in _reachable_without_edge((u,), adj, between, u, v)
            edge = CycleCutEdge(
                source=u,
                target=v,
                lineno=first_line,
                members=members,
                is_alias_only=is_alias_only,
                cuts_all_paths=splits_scc,
                disconnected_count=1 if splits_scc else 0,
                is_bare_or_star=is_bare_or_star,
            )
            rank_key = (
                0 if is_alias_only else 1,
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
        first_line, members, is_bare_or_star, is_alias_only = _summarize_edge(
            statements,
            type_aliases_by_module.get(v, frozenset()),
        )
        edge = CycleCutEdge(
            source=u,
            target=v,
            lineno=first_line,
            members=members,
            is_alias_only=is_alias_only,
            cuts_all_paths=True,
            disconnected_count=1,
            is_bare_or_star=is_bare_or_star,
        )
        rank_key = (
            0 if is_alias_only else 1,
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
    "TopLevelImportEdge",
    "collect_module_type_aliases",
    "collect_top_level_import_edges",
    "rank_backpath_cut_edges",
    "rank_cycle_ring_cut_edges",
    "rank_scc_cut_edges",
)
