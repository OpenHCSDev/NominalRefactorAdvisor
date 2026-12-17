"""Cross-package reader index for relocation-aware rejection prescriptions."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule


def package_of_module(module_name: str) -> str:
    """Return the enclosing package name for a dotted module name."""
    pkg, sep, _ = module_name.rpartition(".")
    return pkg if sep else ""


def _is_test_module(module: ParsedModule) -> bool:
    parts = module.path.parts
    if any(part in ("tests", "test") for part in parts):
        return True
    name = module.path.name
    return name.startswith("test_") or name.endswith("_test.py")


class _ModuleAttrReadCollector(ast.NodeVisitor):
    """Collect attribute load names read inside one production module."""

    def __init__(self) -> None:
        self.attr_reads: set[str] = set()
        self._pending_attr: str = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._pending_attr = node.attr
        self.visit(node.ctx)
        self._pending_attr = ""
        self.visit(node.value)

    def visit_Load(self, node: ast.Load) -> None:
        if self._pending_attr:
            self.attr_reads.add(self._pending_attr)


def _module_attr_reads(mod: ParsedModule) -> set[str]:
    collector = _ModuleAttrReadCollector()
    with mod.transient_ast() as tree:
        collector.visit(tree)
    return collector.attr_reads


@dataclass(frozen=True)
class MemberReaderIndex:
    """Maps attribute/method names to the production modules that read them."""

    readers_by_member: dict[str, tuple[str, ...]]

    @classmethod
    def _build_index(
        cls,
        module_reads: Iterable[tuple[str, Iterable[str]]],
    ) -> MemberReaderIndex:
        readers: dict[str, set[str]] = defaultdict(set)
        for module_name, attrs in module_reads:
            for attr in attrs:
                readers[attr].add(module_name)
        return cls(
            readers_by_member={
                attr: tuple(sorted(mods)) for attr, mods in readers.items()
            }
        )

    @classmethod
    def from_modules(cls, modules: Sequence[ParsedModule]) -> MemberReaderIndex:
        return cls._build_index(
            (mod.module_name, _module_attr_reads(mod))
            for mod in modules
            if not _is_test_module(mod)
        )

    @classmethod
    def from_modules_for_names(
        cls,
        modules: Sequence[ParsedModule],
        wanted_names: frozenset[str],
    ) -> MemberReaderIndex:
        if not wanted_names:
            return cls(readers_by_member={})
        return cls._build_index(
            (mod.module_name, _module_attr_reads(mod) & wanted_names)
            for mod in modules
            if not _is_test_module(mod)
            and any(name in mod.source for name in wanted_names)
        )

    def external_reader_modules(
        self,
        member_names: Sequence[str],
        owner_module: str,
    ) -> tuple[str, ...]:
        """Return sorted production modules outside `owner_module` reading any member."""
        found: set[str] = set()
        for name in member_names:
            for mod_name in self.readers_by_member.get(name, ()):
                if mod_name != owner_module:
                    found.add(mod_name)
        return tuple(sorted(found))

    def relocation_hint_for_members(
        self,
        member_names: Sequence[str],
        owner_module: str,
        *,
        local_fix_label: str,
    ) -> str:
        """Return a relocation prescription when all external readers live outside owner's package."""
        cleaned = tuple(dict.fromkeys(n for n in member_names if n and not n.startswith("_")))
        if not cleaned:
            return ""
        external_mods = self.external_reader_modules(cleaned, owner_module)
        if not external_mods:
            return ""
        owner_pkg = package_of_module(owner_module)
        reader_pkgs: set[str] = set()
        for mod_name in external_mods:
            pkg = package_of_module(mod_name)
            if owner_pkg and (pkg == owner_pkg or pkg.startswith(f"{owner_pkg}.")):
                return ""
            reader_pkgs.add(pkg or mod_name)
        if not reader_pkgs:
            return ""
        sorted_pkgs = sorted(reader_pkgs)
        pkgs_preview = ", ".join(f"`{p}`" for p in sorted_pkgs[:4])
        if len(sorted_pkgs) > 4:
            pkgs_preview += f" (+{len(sorted_pkgs) - 4} more)"
        names_preview = "/".join(f"`{n}`" for n in cleaned[:3])
        if len(cleaned) > 3:
            names_preview += f" (+{len(cleaned) - 3} more)"
        owner_label = owner_pkg or owner_module
        return (
            f"All {len(external_mods)} external caller module(s) of {names_preview} live in "
            f"{pkgs_preview} (outside `{owner_label}`) — relocate the field/method there "
            f"rather than {local_fix_label}."
        )


def format_member_relocation_hint(
    member_names: Sequence[str],
    owner_module: str,
    modules: Sequence[ParsedModule],
    *,
    local_fix_label: str,
) -> str:
    """Convenience wrapper building a `MemberReaderIndex` for a one-shot relocation hint."""
    wanted = frozenset(name for name in member_names if name and not name.startswith("_"))
    return MemberReaderIndex.from_modules_for_names(
        modules,
        wanted,
    ).relocation_hint_for_members(
        member_names,
        owner_module,
        local_fix_label=local_fix_label,
    )
