from __future__ import annotations

from dataclasses import dataclass

from nominal_refactor_advisor.class_index import (
    CompactCallableMemberDeclaration,
    CompactIndexedClass,
    CompactRepositoryPublicExposureIndex,
    InstalledClassDeclarations,
)
from nominal_refactor_advisor.role_suffixes import DispatchConvention

TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES = frozenset(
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

    def dispatches(self, member: CompactCallableMemberDeclaration) -> bool:
        """Whether a framework root in this ancestry reaches `member`: by its name
        (`visit_Call`, `on_mount`) or by the type its decorator registers (`@handles`)."""

        return any(
            convention.selects(member.name, member.decorators)
            and not convention.roots.isdisjoint(self.qualified_names)
            for convention in DispatchConvention.conventions()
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
            if base_name.rsplit(".", 1)[-1] in TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES:
                continue
            seen.add(base_name)
            resolved_base = InstalledClassDeclarations.declaration(base_name, unscanned)
            if resolved_base is not None:
                pending.append(resolved_base)
    ancestry = InstalledAncestry(frozenset(seen), frozenset(members))
    cache[qualified_name] = ancestry
    return ancestry
