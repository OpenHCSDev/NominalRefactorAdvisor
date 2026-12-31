"""Pure immutable nominal records, strata contracts, and morphism base family."""

from __future__ import annotations

import difflib
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily


class FindingSeverity(DeclaredFamily, affix="Severity"):
    """Nominal severity tier of a structural finding."""

    label: ClassVar[str] = "blocking"
    blocks_gate: ClassVar[bool] = True


class BlockingSeverity(FindingSeverity):
    """Structural violation that blocks `--fail-on-new` diff gates."""

    label = "blocking"
    blocks_gate = True


class AdvisorySeverity(FindingSeverity):
    """Informational structural leverage opportunity."""

    label = "advisory"
    blocks_gate = False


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
    severity: type[FindingSeverity] = BlockingSeverity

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


@dataclass(frozen=True, slots=True)
class StratumSpec:
    """Downward-closed architectural stratum declared in ``pyproject.toml``."""

    name: str
    modules: tuple[str, ...]
    allows: frozenset[str]

    def owns_module(self, dotted_module: str) -> bool:
        for prefix in self.modules:
            if dotted_module == prefix or dotted_module.startswith(f"{prefix}."):
                return True
        return False


@dataclass(frozen=True, slots=True)
class StrataPolicy:
    """Repository architectural strata DAG loaded from ``[tool.nominal-refactor-advisor.strata.*]``."""

    strata: tuple[StratumSpec, ...] = ()

    @classmethod
    def from_pyproject(cls, root: Path) -> StrataPolicy:
        pyproject = root / "pyproject.toml"
        if not pyproject.is_file():
            return cls()
        raw = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        tool_cfg = raw.get("tool", {})
        if not isinstance(tool_cfg, Mapping):
            return cls()
        nra_cfg = tool_cfg.get("nominal-refactor-advisor", {})
        if not isinstance(nra_cfg, Mapping):
            return cls()
        strata_cfg = nra_cfg.get("strata", {})
        if not isinstance(strata_cfg, Mapping):
            return cls()
        specs: list[StratumSpec] = []
        for s_name, entry in strata_cfg.items():
            if not isinstance(entry, Mapping):
                continue
            raw_mods = entry.get("modules", ())
            raw_allows = entry.get("allows", ())
            mods = tuple(str(m) for m in raw_mods) if isinstance(raw_mods, list) else ()
            allows = (
                frozenset(str(a) for a in raw_allows)
                if isinstance(raw_allows, list)
                else frozenset()
            )
            specs.append(StratumSpec(name=str(s_name), modules=mods, allows=allows))
        return cls(tuple(specs))

    def stratum_of(self, dotted_module: str) -> StratumSpec | None:
        best: StratumSpec | None = None
        best_len = -1
        for spec in self.strata:
            for prefix in spec.modules:
                if (
                    dotted_module == prefix or dotted_module.startswith(f"{prefix}.")
                ) and len(prefix) > best_len:
                    best = spec
                    best_len = len(prefix)
        return best


class NamedCliVerbMixin:
    """Shared nominal contract for CLI-addressable verbs and algebraic operations."""

    verb_name: ClassVar[str] = ""
    summary: ClassVar[str] = ""


class RefactorRecipeOperation(NamedCliVerbMixin, DeclaredFamily, affix="Operation"):
    """Nominal family root for C3-sound algebraic source transformations."""

    aliases: ClassVar[tuple[str, ...]] = ()
    requires_quotient_oracle: ClassVar[bool] = True
