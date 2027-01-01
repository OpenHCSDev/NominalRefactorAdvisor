"""Pure immutable nominal records, strata contracts, and shared CLI verb metadata."""

from __future__ import annotations

import difflib
import keyword
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final


@dataclass(frozen=True, slots=True)
class SourceLocation:
    """1-indexed source file span."""

    path: Path
    lineno: int
    col_offset: int = 0
    end_lineno: int = 0

    def display(self, root: Path | None = None) -> str:
        rel = self.path
        if root is not None and self.path.is_relative_to(root):
            rel = self.path.relative_to(root)
        return f"{rel}:{self.lineno}"


@dataclass(frozen=True, slots=True)
class Finding:
    """One structural defect or TOSEM Rung-5 gap observation."""

    pattern_id: str
    title: str
    message: str
    location: SourceLocation
    symbol: str = ""
    fix_command: str = ""
    removable_loc: int = 0
    removable_classes: int = 0
    d_down: int = 0
    e_excess: int = 0
    blocks_gate: bool = True

    @property
    def severity_label(self) -> str:
        return "blocking" if self.blocks_gate else "advisory"

    def signature_key(self, root: Path | None = None) -> tuple[str, str, str]:
        """Stable diff-base comparison key ``(pattern_id, rel_path, symbol_or_line)``."""
        rel = self.location.path
        if root is not None and self.location.path.is_relative_to(root):
            rel = self.location.path.relative_to(root)
        anchor = self.symbol if self.symbol else str(self.location.lineno)
        return (self.pattern_id, str(rel), anchor)

    def format_line(self, root: Path | None = None) -> str:
        loc = self.location.display(root)
        head = f"- [{self.pattern_id}] `{loc}` {self.title} — {self.message}"
        if self.fix_command:
            return f"{head}\n  fix: `{self.fix_command}`"
        return head


@dataclass(frozen=True, slots=True)
class FileEdit:
    """Whole-file before/after source edit produced by an algebraic morphism."""

    path: Path
    before_source: str
    after_source: str

    @property
    def is_deletion(self) -> bool:
        return bool(self.before_source) and not self.after_source

    @property
    def is_creation(self) -> bool:
        return not self.before_source and bool(self.after_source)

    @property
    def net_loc_delta(self) -> int:
        return len(self.after_source.splitlines()) - len(
            self.before_source.splitlines()
        )

    def unified_diff(self, root: Path | None = None) -> str:
        rel = self.path
        if root is not None and self.path.is_relative_to(root):
            rel = self.path.relative_to(root)
        return "".join(
            difflib.unified_diff(
                self.before_source.splitlines(keepends=True),
                self.after_source.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )


@dataclass(frozen=True, slots=True)
class MorphismPlan:
    """Verified multi-file transformation plan emitted by a ``RefactorRecipeOperation``."""

    operation_id: str
    summary: str
    edits: tuple[FileEdit, ...]
    quotient_map: tuple[tuple[str, str], ...] = ()
    removed_classes: tuple[str, ...] = ()
    added_classes: tuple[str, ...] = ()
    proof_notes: tuple[str, ...] = ()

    @property
    def net_loc_delta(self) -> int:
        return sum(edit.net_loc_delta for edit in self.edits)

    @property
    def net_class_delta(self) -> int:
        return len(self.added_classes) - len(self.removed_classes)

    def quotient_dict(self) -> dict[str, str]:
        return dict(self.quotient_map)


class NamedCliVerbMixin:
    """Shared C3 ClassVar provider for CLI/MCP verb families (RefactorRecipeOperation, QueryVerb)."""

    __slots__ = ()
    verb_name: ClassVar[str] = ""
    summary: ClassVar[str] = ""


_CAMEL_WORDS_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+"
)
_DECLARATION_WORDS: Final[frozenset[str]] = frozenset({"Declaration", "Declarations"})
_META_SUFFIX_WORDS: Final[frozenset[str]] = frozenset(
    {"ABC", "Base", "Meta", "Mixin", "Error", "Collection", "Summary"}
)
_NOISE_MODULE_STEMS: Final[frozenset[str]] = frozenset(
    {"declaration", "declarations", "values", "models", "types", "base", "core"}
)
_BUILTIN_AND_TYPING_COLLISIONS: Final[frozenset[str]] = frozenset(
    {
        "Any",
        "Callable",
        "ClassVar",
        "Dict",
        "Enum",
        "Final",
        "Generic",
        "Iterable",
        "Iterator",
        "List",
        "Mapping",
        "Optional",
        "Protocol",
        "Self",
        "Sequence",
        "Set",
        "Tuple",
        "Type",
        "TypeAlias",
        "TypeVar",
        "Union",
        "dict",
        "function",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
        "type",
    }
)


def has_declaration_class_token(simple_name: str) -> bool:
    """Return True when ``simple_name`` contains a ``Declaration(s)`` CamelCase token."""
    body = simple_name.lstrip("_")
    return any(w in _DECLARATION_WORDS for w in _CAMEL_WORDS_RE.findall(body))


def strip_declaration_words(simple_name: str) -> tuple[str, tuple[str, ...]]:
    """Return ``(leading_underscores, kept_camel_words)`` with ``Declaration(s)`` removed."""
    prefix_len = len(simple_name) - len(simple_name.lstrip("_"))
    prefix = simple_name[:prefix_len]
    body = simple_name[prefix_len:]
    words = tuple(
        w for w in _CAMEL_WORDS_RE.findall(body) if w not in _DECLARATION_WORDS
    )
    return prefix, words


def _is_available_identifier(cand: str, forbidden: frozenset[str] | set[str]) -> bool:
    return (
        bool(cand)
        and cand.isidentifier()
        and not keyword.iskeyword(cand)
        and cand not in forbidden
    )


def _insert_before_trailing_meta(words: Sequence[str], extra: Sequence[str]) -> str:
    split_at = len(words)
    while split_at > 0 and words[split_at - 1] in _META_SUFFIX_WORDS:
        split_at -= 1
    return "".join([*words[:split_at], *extra, *words[split_at:]])


def derive_declaration_free_class_name(
    simple_name: str,
    *,
    base_simple_names: Sequence[str] = (),
    module_name: str = "",
    taken_names: frozenset[str] | set[str] = frozenset(),
) -> str:
    """Derive a collision-free ``Declaration``-less class identifier strictly from C3/module structure.

    Zero synonym escape hatches: returns ``""`` (fail-closed) whenever a stem collision has no C3
    direct-base or enclosing-package disambiguator, keeping ``b >= 2`` splits visible until folded.
    """
    if not has_declaration_class_token(simple_name):
        return simple_name
    forbidden = (set(taken_names) | _BUILTIN_AND_TYPING_COLLISIONS) - {simple_name}
    prefix, kept = strip_declaration_words(simple_name)

    if kept and "".join(kept) not in _BUILTIN_AND_TYPING_COLLISIONS:
        primary = f"{prefix}{''.join(kept)}"
        return primary if _is_available_identifier(primary, forbidden) else ""

    for base_name in base_simple_names:
        b_words = [
            w
            for w in _CAMEL_WORDS_RE.findall(base_name.lstrip("_"))
            if w not in _DECLARATION_WORDS and w not in _META_SUFFIX_WORDS
        ]
        if b_words:
            cand = (
                f"{prefix}{_insert_before_trailing_meta(kept, b_words[-2:])}"
                if kept
                else f"{prefix}{''.join(b_words[-2:])}"
            )
            if _is_available_identifier(cand, forbidden):
                return cand

    if module_name:
        for seg in reversed(
            [p for p in module_name.split(".") if p and not p.startswith("_")]
        ):
            toks = [
                ("Value" if t.lower() == "values" else t.capitalize())
                for t in seg.split("_")
                if t
                and t.lower() not in _NOISE_MODULE_STEMS
                and t.capitalize() not in _DECLARATION_WORDS
            ]
            if toks:
                built = (
                    (
                        "".join(toks)
                        + (
                            "s"
                            if simple_name.endswith("s") and not toks[-1].endswith("s")
                            else ""
                        )
                    )
                    if not kept
                    else "".join([*(t for t in toks if t not in kept), *kept])
                )
                cand = f"{prefix}{built}"
                return cand if _is_available_identifier(cand, forbidden) else ""

    return ""
