from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children
import ast
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_tools import ParsedModule

def package_of_module(module_name: str) -> str:
    pkg, sep, _ = module_name.rpartition('.')
    return pkg if sep else ''

def _is_test_module(module: ParsedModule) -> bool: return True if any((part in ('tests', 'test') for part in module.path.parts)) else (name := module.path.name).startswith('test_') or name.endswith('_test.py')

def _module_attr_read_collector(_root):
    _s_attr_reads = set()
    _s__pending_attr = ''
    def _visit(_node):
        nonlocal _s__pending_attr
        match _node:
            case ast.Attribute() as node:
                _s__pending_attr = node.attr
                _visit(node.ctx)
                _s__pending_attr = ''
                _visit(node.value)
            case ast.Load() as node:
                if _s__pending_attr: _s_attr_reads.add(_s__pending_attr)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return _s_attr_reads

def _module_attr_reads(mod: ParsedModule) -> set[str]:
    with mod.transient_ast() as tree: _collector_attr_reads = _module_attr_read_collector(tree)
    return _collector_attr_reads

@dataclass(frozen=True)
class MemberReaderIndex:
    readers_by_member: dict[str, tuple[str, ...]]
    @classmethod
    def _build_index(cls, module_reads: Iterable[tuple[str, Iterable[str]]]) -> MemberReaderIndex:
        readers: dict[str, set[str]] = defaultdict(set)
        for module_name, attrs in module_reads:
            for attr in attrs: readers[attr].add(module_name)
        return cls(readers_by_member={attr: tuple(sorted(mods)) for attr, mods in readers.items()})
    @classmethod
    def from_modules(cls, modules: Sequence[ParsedModule]) -> MemberReaderIndex: return cls._build_index(((mod.module_name, _module_attr_reads(mod)) for mod in modules if not _is_test_module(mod)))
    @classmethod
    def from_modules_for_names(cls, modules: Sequence[ParsedModule], wanted_names: frozenset[str]) -> MemberReaderIndex:
        return cls(readers_by_member={}) if not wanted_names else cls._build_index(((mod.module_name, _module_attr_reads(mod) & wanted_names) for mod in modules if not _is_test_module(mod) and any((name in mod.source for name in wanted_names))))
    def external_reader_modules(self, member_names: Sequence[str], owner_module: str) -> tuple[str, ...]: return tuple(sorted({mod_name for name in member_names for mod_name in self.readers_by_member.get(name, ()) if mod_name != owner_module}))
    def relocation_hint_for_members(self, member_names: Sequence[str], owner_module: str, *, local_fix_label: str) -> str:
        if not (cleaned := tuple(dict.fromkeys((n for n in member_names if n and (not n.startswith('_')))))) or not (external_mods := self.external_reader_modules(cleaned, owner_module)): return ''
        owner_pkg = package_of_module(owner_module)
        reader_pkgs: set[str] = set()
        for mod_name in external_mods:
            pkg = package_of_module(mod_name)
            if owner_pkg and (pkg == owner_pkg or pkg.startswith(f'{owner_pkg}.')): return ''
            reader_pkgs.add(pkg or mod_name)
        if not reader_pkgs: return ''
        sorted_pkgs = sorted(reader_pkgs)
        pkgs_preview = ', '.join((f'`{p}`' for p in sorted_pkgs[:4]))
        if len(sorted_pkgs) > 4: pkgs_preview += f' (+{len(sorted_pkgs) - 4} more)'
        names_preview = '/'.join((f'`{n}`' for n in cleaned[:3]))
        if len(cleaned) > 3: names_preview += f' (+{len(cleaned) - 3} more)'
        return f'All {len(external_mods)} external caller module(s) of {names_preview} live in {pkgs_preview} (outside `{owner_pkg or owner_module}`) — relocate the field/method there rather than {local_fix_label}.'

def format_member_relocation_hint(member_names: Sequence[str], owner_module: str, modules: Sequence[ParsedModule], *, local_fix_label: str) -> str:
    return MemberReaderIndex.from_modules_for_names(modules, frozenset((name for name in member_names if name and (not name.startswith('_'))))).relocation_hint_for_members(member_names, owner_module, local_fix_label=local_fix_label)
