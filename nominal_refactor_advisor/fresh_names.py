from __future__ import annotations
from collections.abc import Iterable, Set as AbstractSet
import re
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
_NUMBERED_DECLARATION_RE = re.compile('(?:_\\d+|(?:Mixin|Presence|Fields|Base|Record|Family|Result)\\d+)$')

def has_numbered_declaration_suffix(name: str) -> bool: return bool(_NUMBERED_DECLARATION_RE.search(name))

def reserve_fresh_declaration_name(preferred: str, used_names: set[str], *, alternatives: Iterable[str]=()) -> str | None:
    for candidate in (preferred, *alternatives):
        if candidate and candidate not in used_names:
            used_names.add(candidate)
            return candidate
    return None

def require_fresh_declaration_name(preferred: str, occupied: AbstractSet[str], *, kind: str, alternatives: Iterable[str]=()) -> str:
    for candidate in (preferred, *alternatives):
        if candidate and candidate not in occupied: return candidate
    raise NeedsInput(f'derived {kind} name `{preferred}` is already bound in scope; supply an explicit `{kind}` name via owner_picks instead of numbering it', NeededInput.OWNER_PICK)

__all__ = ('has_numbered_declaration_suffix', 'require_fresh_declaration_name', 'reserve_fresh_declaration_name')
