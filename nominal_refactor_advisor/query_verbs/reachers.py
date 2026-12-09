"""`nra query reachers`: which scopes, and which entry points, statically reach a callable."""

from __future__ import annotations

import argparse
import ast
import builtins
import io
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_tools import AstParentIndex
from nominal_refactor_advisor.query_callers import (
    CallerEdge,
    DefaultFactoryEdge,
    StaticCallers,
    TypedReceiverEdge,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    _CALLABLE_MEMBER_KINDS,
    CallSiteTuple,
    _matches_subtrees,
    _normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.sinks import (
    _ProcSinkCategory,
    _resolve_entrypoint_scopes,
)
from nominal_refactor_advisor.query_verbs.structure import _BatchTargetQueryVerb
from nominal_refactor_advisor.restated_fact_observations import (
    ModuleReferenceFamily,
    ProjectEntryPoints,
)


@dataclass(frozen=True)
class _EntryPoint:
    """A scope a process starts in: a script module, or a function a manifest names."""

    scope: str
    how: str
    location: str


class _EntryPointKind(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of the static facts that make a scope a process entry point."""

    __registry__: ClassVar[dict[str, type[_EntryPointKind]]]
    __registry_key__: ClassVar[str] = "label"
    label: ClassVar[str]

    @classmethod
    @abstractmethod
    def found(cls, index: RepositoryQueryIndex) -> Iterator[_EntryPoint]: ...

    @staticmethod
    def own_modules(index: RepositoryQueryIndex) -> Iterator[tuple[str, Path]]:
        """`(import name, path)` of every indexed module under the queried root."""

        for mod in index.modules:
            path = Path(mod.source_path)
            if path.is_relative_to(index.root):
                yield mod.import_name, path


class _MainGuardEntry(_EntryPointKind):
    """A module's `if __name__ == "__main__":` block; its calls sit in the module scope."""

    label = "main-guard"

    @classmethod
    def found(cls, index: RepositoryQueryIndex) -> Iterator[_EntryPoint]:
        for import_name, path in cls.own_modules(index):
            source = path.read_text(encoding="utf-8", errors="replace")
            if "__main__" not in source:
                continue
            for statement in ast.parse(source).body:
                if ModuleReferenceFamily.is_main_guard(statement):
                    yield _EntryPoint(
                        import_name,
                        'if __name__ == "__main__"',
                        f"{index.relpath(str(path))}:{statement.lineno}",
                    )


class _PackageMainEntry(_EntryPointKind):
    """A package's `__main__.py`, what `python -m package` runs."""

    label = "package-main"

    @classmethod
    def found(cls, index: RepositoryQueryIndex) -> Iterator[_EntryPoint]:
        for import_name, path in cls.own_modules(index):
            if path.name == "__main__.py":
                yield _EntryPoint(import_name, "__main__.py", f"{index.relpath(str(path))}:1")


class _ProjectScriptEntry(_EntryPointKind):
    """A `[project.scripts]` / `[project.gui-scripts]` / `[project.entry-points]` target."""

    label = "project-script"

    @classmethod
    def found(cls, index: RepositoryQueryIndex) -> Iterator[_EntryPoint]:
        directories = {
            directory
            for _name, path in cls.own_modules(index)
            for directory in (path.parent, *path.parent.parents)
            if directory.is_relative_to(index.root)
        }
        declared_lines = {
            sym.fqn: f"{index.relpath(mod.source_path)}:{sym.start_line}"
            for mod in index.modules
            for sym in mod.symbols
        }
        for pyproject in sorted(
            directory / "pyproject.toml"
            for directory in directories
            if (directory / "pyproject.toml").is_file()
        ):
            for name, target in ProjectEntryPoints.declared_targets(pyproject):
                module, _colon, attr = target.partition("[")[0].strip().partition(":")
                scope = f"{module.strip()}.{attr.strip()}" if attr.strip() else module.strip()
                yield _EntryPoint(
                    scope,
                    f"pyproject {name} = {target!r}",
                    declared_lines.get(scope, index.relpath(str(pyproject))),
                )


_FOREIGN_METHOD_NAMES: frozenset[str] = frozenset(
    name
    for foreign in (
        str, bytes, int, float, list, tuple, dict, set, frozenset, Path, io.TextIOWrapper, io.BufferedReader
    )
    for name in dir(foreign)
)
"""Members of builtin, path and file values: a call of one on an untyped receiver is most likely
that value's own method, not a repository method of the same name."""


def _called_name(node: ast.AST) -> str:
    match node:
        case ast.Call(func=ast.Name(id=name)) | ast.Call(func=ast.Attribute(attr=name)):
            return name
    return ""


def _string_argument(call: ast.Call, position: int) -> str:
    """The string literal `call` passes at `position`, or '' for any other argument."""

    match call.args[position : position + 1]:
        case [ast.Constant(value=str(text))]:
            return text
    return ""


@dataclass(frozen=True)
class _SiteSyntax:
    """The parsed source of call sites whose meaning depends on their arguments or on how
    their value is used; each module is parsed once, on its first such site."""

    parents: dict[str, AstParentIndex] = field(default_factory=dict)
    calls_by_line: dict[str, dict[int, tuple[ast.Call, ...]]] = field(default_factory=dict)
    called_names: dict[str, frozenset[str]] = field(default_factory=dict)

    def calls(self, src_path: str, line: int, name: str) -> tuple[ast.Call, ...]:
        if src_path not in self.parents:
            tree = ast.parse(Path(src_path).read_text(encoding="utf-8", errors="replace"))
            self.parents[src_path] = AstParentIndex.of(tree)
            grouped: dict[int, list[ast.Call]] = defaultdict(list)
            for node in ast.walk(tree):
                match node:
                    case ast.Call():
                        grouped[node.lineno].append(node)
            self.calls_by_line[src_path] = {lineno: tuple(nodes) for lineno, nodes in grouped.items()}
            self.called_names[src_path] = frozenset(
                _called_name(node) for nodes in grouped.values() for node in nodes
            )
        return tuple(
            call for call in self.calls_by_line[src_path].get(line, ()) if _called_name(call) == name
        )

    def may_run(self, src_path: str, call: ast.Call) -> bool:
        """Whether the value `call` returns is itself called: on the spot, or through a name
        it is bound to that the module calls."""

        parent = self.parents[src_path].get(call, call)
        match parent:
            case ast.Call(func=func) if func is call:
                return True
            case (
                ast.Assign(targets=[ast.Name(id=bound)])
                | ast.AnnAssign(target=ast.Name(id=bound))
                | ast.NamedExpr(target=ast.Name(id=bound))
            ):
                return bound in self.called_names[src_path]
        return False


@dataclass(frozen=True)
class _OpenProbe:
    """What a call site in an entry point's static reach is checked against."""

    index: RepositoryQueryIndex
    callers: StaticCallers
    known_scopes: frozenset[str]
    syntax: _SiteSyntax = field(default_factory=_SiteSyntax)

    _BUILTINS: ClassVar[frozenset[str]] = frozenset(dir(builtins))

    def callees(self, src_path: str, site: CallSiteTuple) -> frozenset[str]:
        """What the edges at this site resolve its callee to: those naming its leaf, or
        recorded from its exact expression (`cls(...)`)."""

        leaf, _dotted, line, _scope, _loop, expr = site
        return frozenset(
            edge.callee
            for edge in self.callers.edges_by_site.get((src_path, line), ())
            if edge.callee.rsplit(".", 1)[-1] == leaf or edge.expr == expr
        )

    def names_a_value(self, callee: str) -> bool:
        """Whether `callee` is a class's data member rather than a method or class."""

        owner, _dot, member = callee.rpartition(".")
        return (
            owner in self.index.classes_by_fqn
            and callee not in self.known_scopes
            and any(
                row[0] == member and row[1] != "property"
                for row in self.index.classes_by_fqn[owner].members
            )
        )

    def declares_bare_name(self, scope: str, leaf: str) -> bool:
        """Whether `leaf` called inside `scope` names a def or class some enclosing scope (or
        the module) declares: a nested def, a module function, recursion."""

        parts = scope.split(".")
        return leaf in self._BUILTINS or any(
            f"{'.'.join(parts[:end])}.{leaf}" in self.known_scopes for end in range(len(parts), 0, -1)
        )


@dataclass(frozen=True)
class _TargetView:
    """What makes an unresolved call site relevant to one target."""

    reacher_leaves: frozenset[str]
    escapes: tuple[str, ...]
    """Where a def that reaches the target is used as a value (passed, stored, returned)."""


class _OpenEdgeKind(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of call sites the static call graph cannot follow."""

    __registry__: ClassVar[dict[str, type[_OpenEdgeKind]]]
    __registry_key__: ClassVar[str] = "label"
    label: ClassVar[str]
    meaning: ClassVar[str]

    @classmethod
    @abstractmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool:
        """Whether the site is one of this kind, whatever the target."""

    @classmethod
    def applies(
        cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe
    ) -> bool:
        """Whether a site of this kind could reach `view`'s target."""

        del src_path, site, view, probe
        return True


class _GetattrOpen(_OpenEdgeKind):
    label = "getattr"
    meaning = (
        "a member fetched by name and then called (on the spot, or through the name it is bound "
        "to); a literal name counts only when it names a method that reaches the target"
    )

    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool:
        return site[1] in {"getattr", "builtins.getattr"} and any(
            probe.syntax.may_run(src_path, call)
            for call in probe.syntax.calls(src_path, site[2], "getattr")
        )

    @classmethod
    def applies(
        cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe
    ) -> bool:
        return any(
            _string_argument(call, 1) in {"", *view.reacher_leaves}
            for call in probe.syntax.calls(src_path, site[2], "getattr")
        )


class _ComputedImportOpen(_OpenEdgeKind):
    label = "computed-import"
    meaning = "a module named by a value computed at run time (a literal name is a static import)"

    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool:
        return site[0] in {"import_module", "__import__"} and any(
            not _string_argument(call, 0)
            for call in probe.syntax.calls(src_path, site[2], site[0])
        )


class _SubprocessOpen(_OpenEdgeKind):
    label = "subprocess"
    meaning = "starts another process; that process's own entry point is reported on its own"

    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool:
        del src_path, probe
        return bool(_ProcSinkCategory.matched_category(site[0], site[1], site[5]))


class _CallableValueOpen(_OpenEdgeKind):
    label = "callable-value"
    meaning = (
        "a call of a parameter, local or data member holding a callable; open only when a def "
        "that reaches the target is itself used as a value somewhere"
    )

    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool:
        leaf, dotted, _line, scope, _loop, _expr = site
        callees = probe.callees(src_path, site)
        if callees:
            return all(probe.names_a_value(callee) for callee in callees)
        return "." not in dotted and not probe.declares_bare_name(scope, leaf)

    @classmethod
    def applies(
        cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe
    ) -> bool:
        del src_path, site, probe
        return bool(view.escapes)


class _UntypedReceiverOpen(_OpenEdgeKind):
    label = "untyped-receiver"
    meaning = (
        "a method call on a receiver of unknown class, named like a method that reaches the "
        "target (names of str/bytes/list/dict/set/Path/file methods excepted)"
    )

    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool:
        leaf, dotted, _line, _scope, _loop, _expr = site
        return (
            "." in dotted
            and leaf not in _FOREIGN_METHOD_NAMES
            and not probe.callees(src_path, site)
        )

    @classmethod
    def applies(
        cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe
    ) -> bool:
        del src_path, probe
        return site[0] in view.reacher_leaves


@dataclass(frozen=True)
class _OpenSite:
    kind: str
    location: str
    scope: str
    expr: str
    via: tuple[str, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "location": self.location,
            "scope": self.scope,
            "expr": self.expr,
            "via": list(self.via),
        }


class _ReachStatus(ABC, metaclass=AutoRegisterMeta):
    """What the static call graph says about one entry point and one target."""

    __registry__: ClassVar[dict[str, type[_ReachStatus]]]
    __registry_key__: ClassVar[str] = "label"
    label: ClassVar[str]
    rank: ClassVar[int]


class _Reaches(_ReachStatus):
    label = "REACHES"
    rank = 0


class _Open(_ReachStatus):
    label = "OPEN"
    rank = 1


class _DoesNotReach(_ReachStatus):
    label = "DOES NOT REACH"
    rank = 2


@dataclass(frozen=True)
class _EntryVerdict:
    entry: _EntryPoint
    status: type[_ReachStatus]
    chain: tuple[CallerEdge, ...]
    open_sites: tuple[_OpenSite, ...]


def _hop_payload(index: RepositoryQueryIndex, edge: CallerEdge) -> dict[str, object]:
    return {
        "caller": edge.caller,
        "callee": edge.callee,
        "location": f"{index.relpath(edge.src_path)}:{edge.line}",
        "edge": edge.kind.label,
        "expr": edge.expr,
    }


def _hop_line(index: RepositoryQueryIndex, edge: CallerEdge) -> str:
    return (
        f"{index.relpath(edge.src_path)}:{edge.line}  {edge.caller} -> {edge.callee}  "
        f"[{edge.kind.label}] :: {edge.expr}"
    )


@dataclass(frozen=True)
class _EntryReach:
    """One entry point's forward static reach and the unresolved call sites inside it."""

    entry: _EntryPoint
    reached_by: Mapping[str, CallerEdge]
    unresolved: tuple[tuple[type[_OpenEdgeKind], str, CallSiteTuple], ...]

    @classmethod
    def of(
        cls,
        entry: _EntryPoint,
        callers: StaticCallers,
        sites_by_scope: Mapping[str, Sequence[tuple[str, CallSiteTuple]]],
        probe: _OpenProbe,
    ) -> _EntryReach:
        reached_by = callers.shortest_from(entry.scope)
        unresolved: list[tuple[type[_OpenEdgeKind], str, CallSiteTuple]] = []
        for scope in (entry.scope, *reached_by):
            for src_path, site in sites_by_scope.get(scope, ()):
                for kind in _OpenEdgeKind.__registry__.values():
                    if kind.matches(src_path, site, probe):
                        unresolved.append((kind, src_path, site))
                        break
        return cls(entry, reached_by, tuple(unresolved))

    def via(self, scope: str) -> tuple[str, ...]:
        hops: list[str] = [scope]
        cursor = scope
        while cursor in self.reached_by:
            cursor = self.reached_by[cursor].caller
            hops.append(cursor)
        return tuple(reversed(hops))

    def open_sites(
        self, index: RepositoryQueryIndex, view: _TargetView, probe: _OpenProbe
    ) -> tuple[_OpenSite, ...]:
        return tuple(
            sorted(
                (
                    _OpenSite(
                        kind=kind.label,
                        location=f"{index.relpath(src_path)}:{site[2]}",
                        scope=site[3],
                        expr=site[5],
                        via=self.via(site[3]),
                    )
                    for kind, src_path, site in self.unresolved
                    if kind.applies(src_path, site, view, probe)
                ),
                key=lambda row: (len(row.via), row.location, row.kind),
            )
        )


@dataclass(frozen=True)
class _ValueUses:
    """Where each def is used as a value rather than called: a direct reference that is not a
    call, or a typed read of a method (not a property) at a line that does not call it."""

    locations: Mapping[str, tuple[str, ...]]

    @classmethod
    def of(cls, index: RepositoryQueryIndex, callers: StaticCallers) -> _ValueUses:
        called = {
            (src_path, site[2], site[0])
            for src_path, sites in index.call_sites_by_path.items()
            for site in sites
        }
        modelled = {
            (edge.src_path, edge.line, callee)
            for callee, edges in callers.edges_by_callee.items()
            for edge in edges
            if edge.kind is DefaultFactoryEdge
        }
        grouped: dict[str, list[str]] = defaultdict(list)
        for src_path, refs in index.references_by_path.items():
            for target_sym, line, _scope, role, _expr in refs:
                if role == "reference" and (src_path, line, target_sym) not in modelled:
                    grouped[target_sym].append(f"{index.relpath(src_path)}:{line}")
        methods = frozenset(
            f"{cls_rec.fqn}.{member[0]}"
            for cls_rec in index.classes_by_fqn.values()
            for member in cls_rec.members
            if member[1] in _CALLABLE_MEMBER_KINDS
        )
        for callee, edges in callers.edges_by_callee.items():
            if callee not in methods:
                continue
            leaf = callee.rsplit(".", 1)[-1]
            for edge in edges:
                if edge.kind is TypedReceiverEdge and (edge.src_path, edge.line, leaf) not in called:
                    grouped[callee].append(f"{index.relpath(edge.src_path)}:{edge.line}")
        return cls({callee: tuple(locs) for callee, locs in grouped.items()})

    def of_defs(self, scopes: Sequence[str], defs: frozenset[str]) -> tuple[str, ...]:
        return tuple(
            f"{scope} at {location}"
            for scope in scopes
            if scope in defs
            for location in self.locations.get(scope, ())
        )


class ReachersQueryVerb(_BatchTargetQueryVerb):
    verb_name = "reachers"
    help_text = (
        "Scopes, and with --entry-points the process entry points (`__main__` guards, "
        "`__main__.py`, pyproject scripts), whose static call graph reaches a callable, "
        "each with its shortest call chain"
    )
    target_help = "Target callable(s) (`Class.method`, `module.function`, bare name, or a class)"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--entry-points",
            action="store_true",
            help=(
                "Report each entry point (`if __name__ == \"__main__\"` module, `__main__.py`, "
                "[project.scripts]/entry-points target) as REACHES / OPEN / DOES NOT REACH"
            ),
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=20,
            help="Max rows per section and open sites per entry point (default: 20; 0=all)",
        )

    @classmethod
    def _resolve_target(
        cls, index: RepositoryQueryIndex, target: str
    ) -> tuple[tuple[tuple[str, str, int], ...], QueryResult]:
        scopes, error = _resolve_entrypoint_scopes(index, target)
        if scopes:
            return scopes, QueryResult.from_lines((), {})
        classes = index.find_classes(target)
        if len(classes) == 1:
            found = classes[0]
            rel = index.relpath(index.module_source_path(found.owner_module))
            return ((found.fqn, rel, found.start_line),), QueryResult.from_lines((), {})
        return (), error or QueryResult.not_found("callable", target, index.root)

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        return cls._report(index, (target,), args)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        targets, _root = cls._split_targets_and_root(args)
        return cls._report(index, targets, args)

    @classmethod
    def _report(
        cls,
        index: RepositoryQueryIndex,
        targets: Sequence[str],
        args: argparse.Namespace,
    ) -> QueryResult:
        resolved: list[tuple[str, tuple[tuple[str, str, int], ...]]] = []
        for target in targets:
            scopes, error = cls._resolve_target(index, target)
            if not scopes:
                return error
            resolved.append((target, scopes))

        callers = StaticCallers.build(index)
        reachers_by_target = {
            target: callers.shortest_to(tuple(scope for scope, _rel, _line in scopes))
            for target, scopes in resolved
        }
        limit = int(args.limit)
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        lines = [
            f"REACHERS {' '.join(targets)}{' --entry-points' if args.entry_points else ''}  "
            f"root={index.root}"
        ]
        for target, scopes in resolved:
            lines.append(
                "  target "
                + target
                + ": "
                + ", ".join(f"{scope} ({rel}:{line})" for scope, rel, line in scopes)
            )
        lines.append("  edges followed (static, from the cached index):")
        lines.extend(
            f"    {kind.label}: {kind.meaning}" for kind in callers.kinds
        )
        payload: dict[str, object] = {
            "root": str(index.root),
            "targets": [
                {
                    "target": target,
                    "scopes": [
                        {"scope": scope, "file": rel, "line": line}
                        for scope, rel, line in scopes
                    ],
                }
                for target, scopes in resolved
            ],
            "edges_followed": {kind.label: kind.meaning for kind in callers.kinds},
        }
        if args.entry_points:
            return cls._entry_point_report(
                index, callers, resolved, reachers_by_target, subtrees, limit, lines, payload
            )
        reacher_payloads: list[dict[str, object]] = []
        for target, _scopes in resolved:
            reachers = reachers_by_target[target]
            rows = sorted(
                (
                    (len(StaticCallers.chain(reachers, scope)), scope, edge)
                    for scope, edge in reachers.items()
                    if _matches_subtrees(index.relpath(edge.src_path), subtrees)
                ),
                key=lambda row: (row[0], row[1]),
            )
            lines.append("")
            lines.append(f"[{target}] reached by {len(rows)} scope(s) (hops to target):")
            shown = rows if limit <= 0 else rows[:limit]
            lines.extend(
                f"  [{hops}] {scope}  first hop: {_hop_line(index, edge)}"
                for hops, scope, edge in shown
            )
            if limit > 0 and len(rows) > limit:
                lines.append(f"  ... +{len(rows) - limit} more (pass --limit 0 to expand)")
            reacher_payloads.append(
                {
                    "target": target,
                    "reachers": [
                        {"scope": scope, "hops": hops, "first_hop": _hop_payload(index, edge)}
                        for hops, scope, edge in rows
                    ],
                }
            )
        payload["reacher_reports"] = reacher_payloads
        return QueryResult.from_lines(lines, payload)

    @classmethod
    def _entry_point_report(
        cls,
        index: RepositoryQueryIndex,
        callers: StaticCallers,
        resolved: Sequence[tuple[str, tuple[tuple[str, str, int], ...]]],
        reachers_by_target: Mapping[str, Mapping[str, CallerEdge]],
        subtrees: tuple[str, ...],
        limit: int,
        lines: list[str],
        payload: dict[str, object],
    ) -> QueryResult:
        entries_by_scope: dict[str, list[_EntryPoint]] = defaultdict(list)
        for kind in _EntryPointKind.__registry__.values():
            for entry in kind.found(index):
                if _matches_subtrees(entry.location, subtrees):
                    entries_by_scope[entry.scope].append(entry)
        entries = tuple(
            _EntryPoint(
                scope,
                "; ".join(entry.how for entry in found),
                found[0].location,
            )
            for scope, found in sorted(entries_by_scope.items())
        )
        sites_by_scope: dict[str, list[tuple[str, CallSiteTuple]]] = defaultdict(list)
        for src_path, sites in index.call_sites_by_path.items():
            for site in sites:
                sites_by_scope[site[3]].append((src_path, site))
        callable_scopes = StaticCallers.callable_scopes(index)
        defs = callable_scopes | frozenset(
            scope for scope in sites_by_scope if scope.rpartition(".")[0] in callable_scopes
        )
        probe = _OpenProbe(
            index, callers, defs | frozenset(sites_by_scope) | frozenset(index.classes_by_fqn)
        )
        entry_reaches = {
            entry.scope: _EntryReach.of(entry, callers, sites_by_scope, probe)
            for entry in entries
        }
        value_uses = _ValueUses.of(index, callers)

        lines.append("  open call sites (not followed; an entry point with no static chain but")
        lines.append("  one of these in its static reach is OPEN, not DOES NOT REACH):")
        lines.extend(
            f"    {kind.label}: {kind.meaning}" for kind in _OpenEdgeKind.__registry__.values()
        )
        lines.append(
            "  caveat: a static over-approximation. REACHES names a chain the index sees; "
            "DOES NOT REACH means no chain and no open site in the entry point's static reach."
        )
        target_payloads: list[dict[str, object]] = []
        for target, scopes in resolved:
            reachers = reachers_by_target[target]
            reaching_defs = (*(row[0] for row in scopes), *reachers)
            view = _TargetView(
                reacher_leaves=frozenset(
                    scope.rsplit(".", 1)[-1] for scope in reaching_defs if scope in callable_scopes
                ),
                escapes=value_uses.of_defs(reaching_defs, defs),
            )
            verdicts = []
            for entry in entries:
                chain = StaticCallers.chain(reachers, entry.scope)
                open_sites = () if chain else entry_reaches[entry.scope].open_sites(index, view, probe)
                status: type[_ReachStatus] = (
                    _Reaches if chain else _Open if open_sites else _DoesNotReach
                )
                verdicts.append(_EntryVerdict(entry, status, chain, open_sites))
            verdicts.sort(key=lambda row: (row.status.rank, len(row.chain), row.entry.scope))
            counts = {status.label: 0 for status in _ReachStatus.__registry__.values()}
            for verdict in verdicts:
                counts[verdict.status.label] += 1
            lines.append("")
            lines.append(
                f"[{target}] entry points: {len(verdicts)} | "
                + " | ".join(f"{label} {count}" for label, count in counts.items())
            )
            lines.append(
                f"  defs reaching it used as values ({len(view.escapes)}): "
                + (
                    ", ".join(view.escapes[:5]) + (" ..." if len(view.escapes) > 5 else "")
                    if view.escapes
                    else "none, so callable-value sites cannot reach it"
                )
            )
            cls._append_verdicts(index, verdicts, limit, lines)
            target_payloads.append(
                {
                    "target": target,
                    "counts": counts,
                    "defs_used_as_values": list(view.escapes),
                    "entry_points": [
                        {
                            "scope": verdict.entry.scope,
                            "how": verdict.entry.how,
                            "location": verdict.entry.location,
                            "status": verdict.status.label,
                            "chain": [_hop_payload(index, edge) for edge in verdict.chain],
                            "open_sites": [site.to_payload() for site in verdict.open_sites],
                        }
                        for verdict in verdicts
                    ],
                }
            )
        payload["open_kinds"] = {
            kind.label: kind.meaning for kind in _OpenEdgeKind.__registry__.values()
        }
        payload["entry_point_reports"] = target_payloads
        return QueryResult.from_lines(lines, payload)

    @staticmethod
    def _append_verdicts(
        index: RepositoryQueryIndex,
        verdicts: Sequence[_EntryVerdict],
        limit: int,
        lines: list[str],
    ) -> None:
        by_status: dict[str, list[_EntryVerdict]] = defaultdict(list)
        for verdict in verdicts:
            by_status[verdict.status.label].append(verdict)
        for label, rows in by_status.items():
            shown = rows if limit <= 0 else rows[:limit]
            for verdict in shown:
                entry = verdict.entry
                lines.append(f"  [{label}] {entry.scope}  ({entry.how}; {entry.location})")
                if verdict.chain:
                    lines.append(f"    chain ({len(verdict.chain)} hops):")
                    lines.extend(f"      {_hop_line(index, edge)}" for edge in verdict.chain)
                sites = verdict.open_sites
                shown_sites = sites if limit <= 0 else sites[:limit]
                if sites:
                    lines.append(f"    open sites in its static reach ({len(sites)}):")
                lines.extend(
                    f"      [{site.kind}] {site.location} in {site.scope} :: {site.expr}"
                    f"  (via {' -> '.join(site.via)})"
                    for site in shown_sites
                )
                if limit > 0 and len(sites) > limit:
                    lines.append(
                        f"      ... +{len(sites) - limit} more (pass --limit 0 to expand)"
                    )
            if limit > 0 and len(rows) > limit:
                lines.append(
                    f"  ... +{len(rows) - limit} more {label} (pass --limit 0 to expand)"
                )
