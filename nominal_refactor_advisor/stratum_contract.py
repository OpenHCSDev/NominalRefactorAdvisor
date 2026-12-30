from __future__ import annotations
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import singledispatch
from pathlib import Path
from typing import Protocol

class ModulePrefixForbiddenEdge(Protocol):
    @property
    def source_prefix(self) -> str: ...
    @property
    def target_prefix(self) -> str: ...
    def applies_to(self, module_name: str) -> bool: ...
    def forbids(self, imported_module: str) -> bool: ...

def module_matches_prefix(module_name: str, prefix: str) -> bool: return module_name == prefix or module_name.startswith(f'{prefix}.')

@singledispatch
def _toml_str_items(_raw: object) -> tuple[str, ...]: return ()

@_toml_str_items.register(list)
@_toml_str_items.register(tuple)
def _(_raw: Sequence[object]) -> tuple[str, ...]:
    return tuple((s for item in _raw if (s := str(item).strip())))

def _toml_tuple(table: Mapping[str, object], key: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_toml_str_items(table[key]))) if key in table else ()


def _toml_frozenset(table: Mapping[str, object], key: str) -> frozenset[str]:
    return frozenset(_toml_str_items(table[key])) if key in table else frozenset()


def _toml_bool(table: Mapping[str, object], key: str) -> bool:
    return table[key] is True if key in table else False


@dataclass(frozen=True, slots=True)
class StratumDeclaration:
    name: str
    modules: tuple[str, ...] = ()
    allows: tuple[str, ...] = ()
    forbid_external: frozenset[str] = frozenset()
    zero_byte_init: bool = False
    forbid_calls: frozenset[str] = frozenset()
    forbid_syntax: frozenset[str] = frozenset()

    @classmethod
    def from_toml_entry(cls, name: str, raw_body: Mapping[str, object]) -> StratumDeclaration:
        normalized = {str(k).strip().replace('-', '_'): v for k, v in raw_body.items()}
        return cls(
            name=name,
            modules=_toml_tuple(normalized, 'modules'),
            allows=_toml_tuple(normalized, 'allows'),
            forbid_external=frozenset((s.split('.', 1)[0] for s in _toml_frozenset(normalized, 'forbid_external'))),
            zero_byte_init=_toml_bool(normalized, 'zero_byte_init'),
            forbid_calls=_toml_frozenset(normalized, 'forbid_calls'),
            forbid_syntax=_toml_frozenset(normalized, 'forbid_syntax'),
        )

@dataclass(frozen=True)
class StratumGraph:
    strata: tuple[StratumDeclaration, ...] = ()
    by_name: Mapping[str, StratumDeclaration] = field(default_factory=dict)
    allowed_closure: Mapping[str, frozenset[str]] = field(default_factory=dict)
    rank_by_name: Mapping[str, int] = field(default_factory=dict)
    forbidden_imports: tuple[ModulePrefixForbiddenEdge, ...] = ()
    @classmethod
    def empty(cls, *, forbidden_imports: Sequence[ModulePrefixForbiddenEdge]=()) -> StratumGraph: return cls(strata=(), by_name={}, allowed_closure={}, rank_by_name={}, forbidden_imports=tuple(forbidden_imports))
    @classmethod
    def build(cls, declarations: Sequence[StratumDeclaration], *, forbidden_imports: Sequence[ModulePrefixForbiddenEdge]=(), source_label: str='strata') -> StratumGraph:
        if not declarations: return cls.empty(forbidden_imports=forbidden_imports)
        by_name: dict[str, StratumDeclaration] = {}
        for decl in declarations:
            if not decl.name: raise ValueError(f'{source_label}: stratum name must be non-empty')
            if decl.name in by_name: raise ValueError(f'{source_label}: duplicate stratum {decl.name!r}')
            by_name[decl.name] = decl
        for decl in declarations:
            for dep in decl.allows:
                if dep not in by_name: raise ValueError(f'{source_label}: stratum {decl.name!r} allows unknown stratum {dep!r}')
                if dep == decl.name: raise ValueError(f'{source_label}: stratum {decl.name!r} cannot list itself in `allows`')
        in_degree: dict[str, int] = {d.name: len(d.allows) for d in declarations}
        dependents: dict[str, list[str]] = {d.name: [] for d in declarations}
        for decl in declarations:
            for lower in decl.allows: dependents[lower].append(decl.name)
        queue: deque[str] = deque(sorted((name for name, deg in in_degree.items() if deg == 0)))
        ordered_names: list[str] = []
        while queue:
            current = queue.popleft()
            ordered_names.append(current)
            for upper in sorted(dependents[current]):
                in_degree[upper] -= 1
                if in_degree[upper] == 0: queue.append(upper)
        if len(ordered_names) != len(by_name): raise ValueError(f"{source_label}: stratum `allows` graph contains a cycle involving {', '.join(sorted(set(by_name) - set(ordered_names)))}")
        closure: dict[str, frozenset[str]] = {}
        for name in ordered_names:
            allowed = {name}
            for lower in by_name[name].allows: allowed.update(closure[lower])
            closure[name] = frozenset(allowed)
        return cls(strata=tuple((by_name[name] for name in ordered_names)), by_name=by_name, allowed_closure=closure, rank_by_name={name: idx for idx, name in enumerate(ordered_names)}, forbidden_imports=tuple(forbidden_imports))
    @classmethod
    def from_toml_table(cls, pyproject: Path, strata_table: Mapping[str, Mapping[str, object]], *, forbidden_imports: Sequence[ModulePrefixForbiddenEdge]=()) -> StratumGraph:
        if not strata_table: return cls.empty(forbidden_imports=forbidden_imports)
        decls: list[StratumDeclaration] = []
        for raw_name, raw_body in strata_table.items():
            if not (name := str(raw_name).strip()): raise ValueError(f'{pyproject}: empty stratum name in strata table')
            decls.append(StratumDeclaration.from_toml_entry(name, raw_body))
        return cls.build(decls, forbidden_imports=forbidden_imports)
    @property
    def is_empty(self) -> bool: return not self.strata and not self.forbidden_imports
    @property
    def has_strata(self) -> bool: return bool(self.strata)
    def stratum_for_module(self, module_name: str) -> str | None:
        best_name: str | None = None
        best_len = -1
        for decl in self.strata:
            for prefix in decl.modules:
                if module_matches_prefix(module_name, prefix) and len(prefix) > best_len:
                    best_len = len(prefix)
                    best_name = decl.name
        return best_name
    def allows(self, upper: str, lower: str) -> bool: return lower in self.allowed_closure.get(upper, frozenset())
    def violation_reason(self, source_module: str, target_module: str) -> str | None:
        if (source_stratum := self.stratum_for_module(source_module)) is not None:
            if (target_stratum := self.stratum_for_module(target_module)) is not None and (not self.allows(source_stratum, target_stratum)): return f'{source_stratum} -> {target_stratum}'
            if (target_root := target_module.split('.', 1)[0]) in self.by_name[source_stratum].forbid_external: return f'{source_stratum} forbids external `{target_root}`'
        return next((f'forbidden-imports `{edge.source_prefix}` -> `{edge.target_prefix}`' for edge in self.forbidden_imports if edge.applies_to(source_module) and edge.forbids(target_module)), None)
    def legal_strata_for_deps(self, dep_strata: frozenset[str], external_roots: frozenset[str]) -> frozenset[str]: return frozenset() if not self.strata else frozenset({decl.name for decl in self.strata if all((self.allows(decl.name, dep) for dep in dep_strata)) if not external_roots & decl.forbid_external})
    def min_legal_strata(self, dep_strata: frozenset[str], external_roots: frozenset[str]) -> tuple[str, ...]:
        legal = self.legal_strata_for_deps(dep_strata, external_roots)
        return tuple(sorted([name for name in legal if not any((other != name and self.allows(name, other) for other in legal))], key=lambda name: self.rank_by_name[name]))
    def caller_legal_strata(self, caller_strata: frozenset[str]) -> frozenset[str]: return frozenset() if not self.strata else frozenset(self.by_name) if not caller_strata else frozenset((decl.name for decl in self.strata if all((self.allows(caller, decl.name) for caller in caller_strata))))
    def max_caller_strata(self, caller_strata: frozenset[str]) -> tuple[str, ...]:
        legal = self.caller_legal_strata(caller_strata)
        return tuple(sorted([name for name in legal if not any((other != name and self.allows(other, name) for other in legal))], key=lambda name: self.rank_by_name[name]))
    def feasible_strata(self, dep_strata: frozenset[str], external_roots: frozenset[str], caller_strata: frozenset[str]) -> tuple[str, ...]: return tuple(sorted(self.legal_strata_for_deps(dep_strata, external_roots) & self.caller_legal_strata(caller_strata), key=lambda name: self.rank_by_name[name]))

__all__ = ('ModulePrefixForbiddenEdge', 'StratumDeclaration', 'StratumGraph', 'module_matches_prefix')
