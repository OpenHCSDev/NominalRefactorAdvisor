"""Static callers of every scope in a `RepositoryQueryIndex`: who calls what, by which kind of edge.

One owner for the repository's reverse call graph. `parallel-paths` reads the direct-call and
typed-receiver edges of its clustered scopes; `reachers` walks every edge kind backwards from a
target to the scopes, and the entry points, that reach it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import CallableDecl, UseAccess


@dataclass(frozen=True)
class CallerEdge:
    """`caller` reaches `callee` at `src_path:line`, by `kind`."""

    callee: str
    caller: str
    src_path: str
    line: int
    expr: str
    kind: type[CallerEdgeKind]


class CallerEdgeKind(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of the static facts that make one scope a caller of another."""

    __registry__: ClassVar[dict[str, type[CallerEdgeKind]]]
    __registry_key__: ClassVar[str] = "label"
    label: ClassVar[str]
    meaning: ClassVar[str]

    @classmethod
    @abstractmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]: ...

    @classmethod
    def edge(
        cls, callee: str, caller: str, src_path: str, line: int, expr: str
    ) -> CallerEdge:
        return CallerEdge(callee, caller, src_path, line, expr, cls)


class DirectCallEdge(CallerEdgeKind):
    label = "call"
    meaning = "a call whose callee the import bindings name (`f()`, `Cls()`, `mod.f()`)"

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        for src_path, refs in index.references_by_path.items():
            for target_sym, line, caller_scope, role, expr in refs:
                if role == "call" and caller_scope != target_sym:
                    yield cls.edge(target_sym, caller_scope, src_path, line, expr)


class TypedReceiverEdge(CallerEdgeKind):
    label = "typed-receiver"
    meaning = (
        "a member access on a receiver whose class is known, resolved through the MRO "
        "(`self.m()`, `cls.m()`, `Sub.classmethod()`, `obj.m()` for a typed `obj`, property reads)"
    )

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        declaring: dict[tuple[str, str], str] = {}
        for m_name, sites in index.accesses_by_name(UseAccess).items():
            for src_path, line, caller_scope, _mode, owner_hint, _loop, recv_type in sites:
                if not recv_type:
                    continue
                key = (recv_type, m_name)
                if key not in declaring:
                    resolved_cls = index._resolve_class_fqn(recv_type) or ""
                    declaring[key] = (
                        index._declaring_method(resolved_cls, m_name) if resolved_cls else ""
                    )
                target_scope = declaring[key]
                if target_scope and target_scope != caller_scope:
                    yield cls.edge(
                        target_scope, caller_scope, src_path, line, f"{owner_hint}.{m_name}"
                    )


class ConstructorEdge(CallerEdgeKind):
    label = "constructor"
    meaning = "constructing a class runs the `__init__`/`__post_init__` its MRO declares"

    _CONSTRUCTION_MEMBERS: ClassVar[tuple[str, ...]] = ("__init__", "__post_init__")

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        for cls_rec in index.classes_by_fqn.values():
            src_path = index.module_source_path(cls_rec.owner_module)
            for member in cls._CONSTRUCTION_MEMBERS:
                target_scope = index._declaring_method(cls_rec.fqn, member)
                if target_scope:
                    yield cls.edge(
                        target_scope,
                        cls_rec.fqn,
                        src_path,
                        cls_rec.start_line,
                        f"{cls_rec.short_name}(...) runs {member}",
                    )


class CallableInstanceEdge(CallerEdgeKind):
    label = "callable-instance"
    meaning = (
        "constructing a class whose MRO declares `__call__` is taken to call the instance "
        "(collators, hooks and callbacks are called by the library they are handed to)"
    )

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        for cls_rec in index.classes_by_fqn.values():
            target_scope = index._declaring_method(cls_rec.fqn, "__call__")
            if target_scope:
                yield cls.edge(
                    target_scope,
                    cls_rec.fqn,
                    index.module_source_path(cls_rec.owner_module),
                    cls_rec.start_line,
                    f"{cls_rec.short_name} instance called",
                )


class ClassRelativeCallEdge(CallerEdgeKind):
    label = "cls/super"
    meaning = (
        "inside a class: `cls(...)` constructs the class or any subclass, "
        "`super().m(...)` runs the next declaration of `m` in the MRO"
    )

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        for src_path, sites in index.call_sites_by_path.items():
            for leaf, dotted, line, scope, _loop, expr in sites:
                if dotted != "cls" and not dotted.startswith("super()."):
                    continue
                owner = index.enclosing_class(scope)
                if not owner:
                    continue
                for callee in cls._callees(index, owner, leaf, dotted):
                    yield cls.edge(callee, scope, src_path, line, expr)

    @staticmethod
    def _callees(index: RepositoryQueryIndex, owner: str, leaf: str, dotted: str) -> tuple[str, ...]:
        if dotted == "cls":
            return (owner, *(sub.fqn for sub in index.all_subclasses(owner)))
        return tuple(
            f"{anc_fqn}.{leaf}"
            for anc_fqn in index.c3_mro(owner)[1:]
            if anc_fqn in index.classes_by_fqn
            and any(member[0] == leaf for member in index.classes_by_fqn[anc_fqn].members)
        )[:1]


class DefaultFactoryEdge(CallerEdgeKind):
    label = "default-factory"
    meaning = (
        "constructing a dataclass runs every `field(default_factory=...)` its MRO declares; "
        "a lambda factory's calls sit in the declaring class body, so constructing a subclass "
        "reaches that class"
    )

    _MARKER: ClassVar[str] = "default_factory="

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        factory_lines: dict[str, dict[int, str]] = {}
        for cls_rec in index.classes_by_fqn.values():
            member_lines = {member[0]: member[2] for member in cls_rec.members}
            lines = {
                member_lines[name]: name
                for name, _annotation, default in cls_rec.dataclass_fields
                if cls._MARKER in default and name in member_lines
            }
            if lines:
                factory_lines[cls_rec.fqn] = lines
        factories: dict[str, list[tuple[str, int, str, str]]] = defaultdict(list)
        for declaring_fqn, lines in factory_lines.items():
            src_path = index.module_source_path(index.classes_by_fqn[declaring_fqn].owner_module)
            for target_sym, line, scope, role, _expr in index.references_by_path.get(src_path, ()):
                if role == "reference" and scope == declaring_fqn and line in lines:
                    factories[declaring_fqn].append((src_path, line, lines[line], target_sym))
        for cls_rec in index.classes_by_fqn.values():
            for anc_fqn in index.c3_mro(cls_rec.fqn):
                if anc_fqn not in factory_lines:
                    continue
                anc_path = index.module_source_path(index.classes_by_fqn[anc_fqn].owner_module)
                if anc_fqn != cls_rec.fqn:
                    yield cls.edge(
                        anc_fqn,
                        cls_rec.fqn,
                        anc_path,
                        min(factory_lines[anc_fqn]),
                        f"{cls_rec.short_name}(...) runs {anc_fqn.rsplit('.', 1)[-1]} field factories",
                    )
                for src_path, line, field_name, factory in factories[anc_fqn]:
                    yield cls.edge(
                        factory,
                        cls_rec.fqn,
                        src_path,
                        line,
                        f"{field_name}: default_factory",
                    )


class OverrideDispatchEdge(CallerEdgeKind):
    label = "override-dispatch"
    meaning = (
        "a call that resolves to a base method may run any subclass override of it "
        "(a conservative over-approximation of dynamic dispatch)"
    )

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        declared = {
            cls_rec.fqn: frozenset(member[0] for member in cls_rec.members if member[5])
            for cls_rec in index.classes_by_fqn.values()
        }
        for cls_rec in index.classes_by_fqn.values():
            src_path = index.module_source_path(cls_rec.owner_module)
            ancestors = index.c3_mro(cls_rec.fqn)[1:]
            for member in cls_rec.members:
                if not member[5]:
                    continue
                base_owner = next(
                    (
                        anc_fqn
                        for anc_fqn in ancestors
                        if member[0] in declared.get(anc_fqn, frozenset())
                    ),
                    "",
                )
                if base_owner:
                    yield cls.edge(
                        f"{cls_rec.fqn}.{member[0]}",
                        f"{base_owner}.{member[0]}",
                        src_path,
                        member[2],
                        f"override of {base_owner.rsplit('.', 1)[-1]}.{member[0]}",
                    )


class EnclosingDefEdge(CallerEdgeKind):
    label = "enclosing-def"
    meaning = "a function defined inside another is taken to run when its enclosing function does"

    @classmethod
    def edges(cls, index: RepositoryQueryIndex) -> Iterator[CallerEdge]:
        callable_scopes = StaticCallers.callable_scopes(index)
        for src_path, sites in index.call_sites_by_path.items():
            seen: set[str] = set()
            for _leaf, _dotted, line, scope, _loop, _expr in sites:
                parent = scope.rpartition(".")[0]
                if scope in seen or scope in callable_scopes or parent not in callable_scopes:
                    continue
                seen.add(scope)
                yield cls.edge(scope, parent, src_path, line, f"nested def {scope.rsplit('.', 1)[-1]}")


@dataclass(frozen=True)
class StaticCallers:
    """Every static caller edge of `kinds` in one index, keyed by callee scope."""

    index: RepositoryQueryIndex
    kinds: tuple[type[CallerEdgeKind], ...]
    edges_by_callee: Mapping[str, tuple[CallerEdge, ...]]

    @classmethod
    def build(
        cls,
        index: RepositoryQueryIndex,
        kinds: Sequence[type[CallerEdgeKind]] = (),
    ) -> StaticCallers:
        """Every edge kind unless `kinds` names a subset."""

        chosen = tuple(kinds) or tuple(CallerEdgeKind.__registry__.values())
        grouped: dict[str, list[CallerEdge]] = defaultdict(list)
        for kind in chosen:
            for edge in kind.edges(index):
                grouped[edge.callee].append(edge)
        return cls(
            index,
            chosen,
            {callee: tuple(edges) for callee, edges in grouped.items()},
        )

    @staticmethod
    def callable_scopes(index: RepositoryQueryIndex) -> frozenset[str]:
        """Every module-level function and class method scope the index declares."""

        return frozenset(
            (
                *(
                    sym.fqn
                    for mod in index.modules
                    for sym in mod.symbols
                    if sym.declares(CallableDecl)
                ),
                *(
                    f"{cls_rec.fqn}.{member[0]}"
                    for cls_rec in index.classes_by_fqn.values()
                    for member in cls_rec.members
                    if member[5]
                ),
            )
        )

    def callers_by_scope(self, scopes: frozenset[str]) -> dict[str, set[str]]:
        """`scopes` -> the scopes that call each one (those with callers only)."""

        return {
            scope: {edge.caller for edge in self.edges_by_callee[scope]}
            for scope in scopes
            if scope in self.edges_by_callee
        }

    @cached_property
    def edges_by_caller(self) -> Mapping[str, tuple[CallerEdge, ...]]:
        grouped: dict[str, list[CallerEdge]] = defaultdict(list)
        for edges in self.edges_by_callee.values():
            for edge in edges:
                grouped[edge.caller].append(edge)
        return {caller: tuple(edges) for caller, edges in grouped.items()}

    @cached_property
    def edges_by_site(self) -> Mapping[tuple[str, int], tuple[CallerEdge, ...]]:
        """`(src_path, line)` -> every edge recorded at that line."""

        grouped: dict[tuple[str, int], list[CallerEdge]] = defaultdict(list)
        for edges in self.edges_by_callee.values():
            for edge in edges:
                grouped[(edge.src_path, edge.line)].append(edge)
        return {site: tuple(edges) for site, edges in grouped.items()}

    def shortest_from(self, start: str) -> dict[str, CallerEdge]:
        """Forward BFS from `start`: each scope it reaches -> the edge that first reached it."""

        reached_by: dict[str, CallerEdge] = {}
        frontier = [start]
        reached = {start}
        while frontier:
            following: list[str] = []
            for caller in frontier:
                for edge in self.edges_by_caller.get(caller, ()):
                    if edge.callee in reached:
                        continue
                    reached.add(edge.callee)
                    reached_by[edge.callee] = edge
                    following.append(edge.callee)
            frontier = following
        return reached_by

    def shortest_to(self, targets: Sequence[str]) -> dict[str, CallerEdge]:
        """Reverse BFS from `targets`: each scope that reaches one -> the first edge of a
        shortest chain from that scope toward it."""

        next_hop: dict[str, CallerEdge] = {}
        frontier = list(targets)
        reached = set(targets)
        while frontier:
            following: list[str] = []
            for callee in frontier:
                for edge in self.edges_by_callee.get(callee, ()):
                    if edge.caller in reached:
                        continue
                    reached.add(edge.caller)
                    next_hop[edge.caller] = edge
                    following.append(edge.caller)
            frontier = following
        return next_hop

    @staticmethod
    def chain(next_hop: Mapping[str, CallerEdge], start: str) -> tuple[CallerEdge, ...]:
        """The shortest chain of edges from `start` that `shortest_to` recorded."""

        hops: list[CallerEdge] = []
        scope = start
        while scope in next_hop:
            edge = next_hop[scope]
            hops.append(edge)
            scope = edge.callee
        return tuple(hops)
