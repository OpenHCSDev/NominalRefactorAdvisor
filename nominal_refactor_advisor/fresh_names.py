"""Single authority for choosing fresh emitted declaration names without numeric suffixes."""

from __future__ import annotations

from collections.abc import Iterable, Set as AbstractSet
import re

from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput

_NUMBERED_DECLARATION_RE = re.compile(
    r"(?:_\d+|(?:Mixin|Presence|Fields|Base|Record|Family|Result)\d+)$"
)


def has_numbered_declaration_suffix(name: str) -> bool:
    """Whether `name` ends in a generated numeric collision suffix (`_2`, `Mixin12`, `Presence7`)."""

    return bool(_NUMBERED_DECLARATION_RE.search(name))


def reserve_fresh_declaration_name(
    preferred: str,
    used_names: set[str],
    *,
    alternatives: Iterable[str] = (),
) -> str | None:
    """Reserve the first unused semantic name from `preferred` and `alternatives`.

    Records the chosen name in `used_names`. Returns `None` when every semantic
    candidate is already taken so callers leave the slot for an explicit
    `owner_pick` instead of minting numbered suffixes (`Foo2`, `MaskPresence13`).
    """

    for candidate in (preferred, *alternatives):
        if candidate and candidate not in used_names:
            used_names.add(candidate)
            return candidate
    return None


def require_fresh_declaration_name(
    preferred: str,
    occupied: AbstractSet[str],
    *,
    kind: str,
    alternatives: Iterable[str] = (),
) -> str:
    """Return the first unoccupied semantic declaration name or ask for `OWNER_PICK`."""

    for candidate in (preferred, *alternatives):
        if candidate and candidate not in occupied:
            return candidate
    raise NeedsInput(
        f"derived {kind} name `{preferred}` is already bound in scope; "
        f"supply an explicit `{kind}` name via owner_picks instead of numbering it",
        NeededInput.OWNER_PICK,
    )


__all__ = (
    "has_numbered_declaration_suffix",
    "require_fresh_declaration_name",
    "reserve_fresh_declaration_name",
)
