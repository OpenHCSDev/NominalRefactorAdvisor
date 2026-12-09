"""What an installed class outside the scan declares, read from its source and never run.

The query index, the diff gate and the detectors ask it which members an external base gives
a repository class; a base whose source cannot be read answers nothing, so no reader of it is
called stale."""

from __future__ import annotations

from dataclasses import dataclass

from nominal_refactor_advisor.class_index import (
    CompactIndexedClass,
    CompactRepositoryPublicExposureIndex,
    InstalledClassDeclarations,
)
from nominal_refactor_advisor.role_suffixes import NameDispatchConvention

_TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES = frozenset(
    {
        "object",
        "ABC",
        "Generic",
        "Protocol",
        "NamedTuple",
        "TypedDict",
        "Enum",
        "IntEnum",
        "StrEnum",
    }
)


@dataclass(frozen=True)
class InstalledAncestry:
    """An installed class's resolved ancestry: its qualified name and every
    resolved ancestor's, with the member names they declare."""

    qualified_names: frozenset[str]
    member_names: frozenset[str]

    def dispatches(self, method_name: str) -> bool:
        """Whether a framework root in this ancestry calls `method_name` by name."""

        return any(
            convention.dispatches(method_name)
            and not convention.roots.isdisjoint(self.qualified_names)
            for convention in NameDispatchConvention.conventions()
        )


def installed_external_ancestry(
    qualified_name: str,
    unscanned: CompactRepositoryPublicExposureIndex,
    cache: dict[str, InstalledAncestry | None],
) -> InstalledAncestry | None:
    """Resolve and cache an installed external class's ancestry and declared members."""

    if qualified_name in cache:
        return cache[qualified_name]
    root = InstalledClassDeclarations.declaration(qualified_name, unscanned)
    if root is None:
        cache[qualified_name] = None
        return None
    members: set[str] = set()
    pending: list[CompactIndexedClass] = [root]
    seen: set[str] = {qualified_name}
    while pending:
        current = pending.pop()
        members.update(current.method_names)
        members.update(current.abstract_method_names)
        members.update(
            decl.name for decl in current.direct_member_declarations
        )
        for base_ref in current.base_references:
            base_name = base_ref.qualified_name
            if not base_name or base_name in seen:
                continue
            if base_name.rsplit(".", 1)[-1] in _TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES:
                continue
            seen.add(base_name)
            resolved_base = InstalledClassDeclarations.declaration(base_name, unscanned)
            if resolved_base is not None:
                pending.append(resolved_base)
    ancestry = InstalledAncestry(frozenset(seen), frozenset(members))
    cache[qualified_name] = ancestry
    return ancestry
