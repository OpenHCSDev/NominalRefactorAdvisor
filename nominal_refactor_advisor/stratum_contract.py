"""First-class architectural stratum DAG and forbidden-dependency contract.

Declared in ``pyproject.toml`` under ``[tool.nominal-refactor-advisor.strata.<name>]``::

    [tool.nominal-refactor-advisor.strata.L1_kernel]
    modules = ["arraypipe.kernel", "arraypipe.protocol"]
    allows = []
    forbid-external = ["numpy", "torch", "arraybridge"]

    [tool.nominal-refactor-advisor.strata.L2_compiler]
    modules = ["arraypipe.compiler", "arraypipe.config"]
    allows = ["L1_kernel"]

    [tool.nominal-refactor-advisor.strata.L3_array]
    modules = ["arraypipe.array"]
    allows = ["L1_kernel", "L2_compiler"]

Every symbol has a mathematically computed ``min_legal_strata`` (minimal strata at or above
all of its dependencies and free of its external roots' bans) and ``max_caller_strata``
(maximal strata legal for all of its callers). When ``feasible_strata`` is empty, NRA proves
that the symbol itself is inverted rather than merely reporting a bad import line.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class ModulePrefixForbiddenEdge(Protocol):
    """Structural view of a module-prefix forbidden import edge."""

    @property
    def source_prefix(self) -> str: ...
    @property
    def target_prefix(self) -> str: ...
    def applies_to(self, module_name: str) -> bool: ...
    def forbids(self, imported_module: str) -> bool: ...


def module_matches_prefix(module_name: str, prefix: str) -> bool:
    """Return True when ``module_name`` is ``prefix`` or a submodule under ``prefix``."""
    return module_name == prefix or module_name.startswith(f"{prefix}.")

StratumDeclaration = declare_record('StratumDeclaration', [('name', 'str'), ('modules', 'tuple[str, ...]'), ('allows', 'tuple[str, ...]', ()), ('forbid_external', 'frozenset[str]', frozenset())], slots=True)


@dataclass(frozen=True)
class StratumGraph:
    """Validated DAG of architectural strata plus any legacy ``forbidden-imports`` edges."""

    strata: tuple[StratumDeclaration, ...] = ()
    by_name: Mapping[str, StratumDeclaration] = ()  # type: ignore[assignment]
    allowed_closure: Mapping[str, frozenset[str]] = ()  # type: ignore[assignment]
    rank_by_name: Mapping[str, int] = ()  # type: ignore[assignment]
    forbidden_imports: tuple[ModulePrefixForbiddenEdge, ...] = ()

    @classmethod
    def empty(
        cls,
        *,
        forbidden_imports: Sequence[ModulePrefixForbiddenEdge] = (),
    ) -> StratumGraph:
        return cls(
            strata=(),
            by_name={},
            allowed_closure={},
            rank_by_name={},
            forbidden_imports=tuple(forbidden_imports),
        )

    @classmethod
    def build(
        cls,
        declarations: Sequence[StratumDeclaration],
        *,
        forbidden_imports: Sequence[ModulePrefixForbiddenEdge] = (),
        source_label: str = "strata",
    ) -> StratumGraph:
        if not declarations:
            return cls.empty(forbidden_imports=forbidden_imports)
        by_name: dict[str, StratumDeclaration] = {}
        for decl in declarations:
            if not decl.name:
                raise ValueError(f"{source_label}: stratum name must be non-empty")
            if decl.name in by_name:
                raise ValueError(f"{source_label}: duplicate stratum {decl.name!r}")
            by_name[decl.name] = decl
        for decl in declarations:
            for dep in decl.allows:
                if dep not in by_name:
                    raise ValueError(
                        f"{source_label}: stratum {decl.name!r} allows unknown stratum {dep!r}"
                    )
                if dep == decl.name:
                    raise ValueError(
                        f"{source_label}: stratum {decl.name!r} cannot list itself in `allows`"
                    )

        # Topological sort (Kahn): lower strata (in-degree 0 in allows) come first.
        in_degree: dict[str, int] = {d.name: len(d.allows) for d in declarations}
        dependents: dict[str, list[str]] = {d.name: [] for d in declarations}
        for decl in declarations:
            for lower in decl.allows:
                dependents[lower].append(decl.name)
        queue: deque[str] = deque(
            sorted(name for name, deg in in_degree.items() if deg == 0)
        )
        ordered_names: list[str] = []
        while queue:
            current = queue.popleft()
            ordered_names.append(current)
            for upper in sorted(dependents[current]):
                in_degree[upper] -= 1
                if in_degree[upper] == 0:
                    queue.append(upper)
        if len(ordered_names) != len(by_name):
            cyclic = sorted(set(by_name) - set(ordered_names))
            raise ValueError(
                f"{source_label}: stratum `allows` graph contains a cycle involving {', '.join(cyclic)}"
            )

        closure: dict[str, frozenset[str]] = {}
        for name in ordered_names:
            allowed = {name}
            for lower in by_name[name].allows:
                allowed.update(closure[lower])
            closure[name] = frozenset(allowed)

        ordered = tuple(by_name[name] for name in ordered_names)
        rank_by_name = {name: idx for idx, name in enumerate(ordered_names)}
        return cls(
            strata=ordered,
            by_name=by_name,
            allowed_closure=closure,
            rank_by_name=rank_by_name,
            forbidden_imports=tuple(forbidden_imports),
        )

    @classmethod
    def from_toml_table(
        cls,
        pyproject: Path,
        strata_table: Mapping[str, Mapping[str, Sequence[str]]],
        *,
        forbidden_imports: Sequence[ModulePrefixForbiddenEdge] = (),
    ) -> StratumGraph:
        if not strata_table:
            return cls.empty(forbidden_imports=forbidden_imports)
        decls: list[StratumDeclaration] = []
        for raw_name, raw_body in strata_table.items():
            name = str(raw_name).strip()
            if not name:
                raise ValueError(f"{pyproject}: empty stratum name in strata table")
            raw_modules = raw_body.get("modules", ())
            raw_allows = raw_body.get("allows", ())
            raw_forbid = raw_body.get("forbid-external", ())
            modules = tuple(
                str(m).strip() for m in raw_modules if str(m).strip()
            )
            allows = tuple(
                dict.fromkeys(str(a).strip() for a in raw_allows if str(a).strip())
            )
            forbid_external = frozenset(
                str(e).strip().split(".", 1)[0]
                for e in raw_forbid
                if str(e).strip()
            )
            decls.append(
                StratumDeclaration(
                    name=name,
                    modules=modules,
                    allows=allows,
                    forbid_external=forbid_external,
                )
            )
        return cls.build(
            decls,
            forbidden_imports=forbidden_imports,
        )

    @property
    def is_empty(self) -> bool:
        return not self.strata and not self.forbidden_imports

    @property
    def has_strata(self) -> bool:
        return bool(self.strata)

    def stratum_for_module(self, module_name: str) -> str | None:
        """Longest matching stratum prefix for ``module_name``, or ``None``."""

        best_name: str | None = None
        best_len = -1
        for decl in self.strata:
            for prefix in decl.modules:
                if module_matches_prefix(module_name, prefix) and len(prefix) > best_len:
                    best_len = len(prefix)
                    best_name = decl.name
        return best_name

    def allows(self, upper: str, lower: str) -> bool:
        """Return whether stratum ``upper`` may legally depend on stratum ``lower``."""

        return lower in self.allowed_closure.get(upper, frozenset())

    def is_external_forbidden(self, stratum_name: str, external_root: str) -> bool:
        decl = self.by_name.get(stratum_name)
        if decl is None:
            return False
        root = external_root.split(".", 1)[0]
        return root in decl.forbid_external

    def forbidden_externals_for_module(self, module_name: str) -> frozenset[str]:
        roots: set[str] = set()
        stratum = self.stratum_for_module(module_name)
        if stratum is not None:
            roots.update(self.by_name[stratum].forbid_external)
        for edge in self.forbidden_imports:
            if edge.applies_to(module_name):
                roots.add(edge.target_prefix.split(".", 1)[0])
        return frozenset(roots)

    def violation_reason(self, source_module: str, target_module: str) -> str | None:
        """Return a human-readable violation reason if ``source_module -> target_module``
        breaks either the stratum DAG or ``forbidden-imports``, else ``None``."""

        source_stratum = self.stratum_for_module(source_module)
        if source_stratum is not None:
            target_stratum = self.stratum_for_module(target_module)
            if target_stratum is not None and not self.allows(source_stratum, target_stratum):
                return f"{source_stratum} -> {target_stratum}"
            target_root = target_module.split(".", 1)[0]
            if target_root in self.by_name[source_stratum].forbid_external:
                return f"{source_stratum} forbids external `{target_root}`"
        for edge in self.forbidden_imports:
            if edge.applies_to(source_module) and edge.forbids(target_module):
                return f"forbidden-imports `{edge.source_prefix}` -> `{edge.target_prefix}`"
        return None

    def legal_strata_for_deps(
        self,
        dep_strata: frozenset[str],
        external_roots: frozenset[str],
    ) -> frozenset[str]:
        """Every declared stratum at or above all ``dep_strata`` and free of ``external_roots`` bans."""

        if not self.strata:
            return frozenset()
        legal: set[str] = set()
        for decl in self.strata:
            if not all(self.allows(decl.name, dep) for dep in dep_strata):
                continue
            if external_roots & decl.forbid_external:
                continue
            legal.add(decl.name)
        return frozenset(legal)

    def min_legal_strata(
        self,
        dep_strata: frozenset[str],
        external_roots: frozenset[str],
    ) -> tuple[str, ...]:
        """Minimal elements of ``legal_strata_for_deps`` in topological order."""

        legal = self.legal_strata_for_deps(dep_strata, external_roots)
        minimal = [
            name
            for name in legal
            if not any(other != name and self.allows(name, other) for other in legal)
        ]
        return tuple(sorted(minimal, key=lambda name: self.rank_by_name[name]))

    def caller_legal_strata(self, caller_strata: frozenset[str]) -> frozenset[str]:
        """Every declared stratum that all ``caller_strata`` may legally depend on."""

        if not self.strata:
            return frozenset()
        if not caller_strata:
            return frozenset(self.by_name)
        return frozenset(
            decl.name
            for decl in self.strata
            if all(self.allows(caller, decl.name) for caller in caller_strata)
        )

    def max_caller_strata(self, caller_strata: frozenset[str]) -> tuple[str, ...]:
        """Maximal elements of ``caller_legal_strata`` in topological order."""

        legal = self.caller_legal_strata(caller_strata)
        maximal = [
            name
            for name in legal
            if not any(other != name and self.allows(other, name) for other in legal)
        ]
        return tuple(sorted(maximal, key=lambda name: self.rank_by_name[name]))

    def feasible_strata(
        self,
        dep_strata: frozenset[str],
        external_roots: frozenset[str],
        caller_strata: frozenset[str],
    ) -> tuple[str, ...]:
        """Strata simultaneously legal for all dependencies and all callers."""

        both = self.legal_strata_for_deps(dep_strata, external_roots) & self.caller_legal_strata(
            caller_strata
        )
        return tuple(sorted(both, key=lambda name: self.rank_by_name[name]))


__all__ = (
    "ModulePrefixForbiddenEdge",
    "StratumDeclaration",
    "StratumGraph",
    "module_matches_prefix",
)
