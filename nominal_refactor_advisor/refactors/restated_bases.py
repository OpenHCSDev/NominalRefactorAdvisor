from __future__ import annotations
import ast
from dataclasses import dataclass
from nominal_refactor_advisor.class_symbols import referenced_bases
from nominal_refactor_advisor.codemod_declaration_source import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_attribute_reads import BasesReaders
from nominal_refactor_advisor.refactors.class_creation import ClassCreationProof
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass, obsolete_import_edits, require_static_c3

@dataclass(frozen=True)
class RestatedBaseDrop:
    overlap: OverlapClass
    dropped: tuple[tuple[ast.expr, str], ...]
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, overlap: OverlapClass) -> RestatedBaseDrop:
        if len((referenced := tuple(referenced_bases((node := overlap.node))))) != len(node.bases): raise NeedsInput(f'`{overlap.qualname}` has a computed base', NeededInput.SOURCE_CHANGE)
        if not (restated := (verdicts := snapshot.class_overlap_verdicts).restated_bases(overlap.symbol, tuple((isinstance(base, (ast.Name, ast.Attribute)) for base, _parts in referenced)))):
            raise NeedsInput(f'`{overlap.qualname}` lists no base another base supplies', NeededInput.SOURCE_CHANGE)
        ancestry = require_static_c3(snapshot, overlap.facts)
        listed = verdicts.bases(overlap.symbol)
        dropped_symbols = tuple((listed[index] for index, _supplier in restated))
        if not ClassHeaderSpanSourceAuthority(node, snapshot.sources_by_file_path[overlap.file_path]).can_rewrite: raise NeedsInput(f'`{overlap.qualname}` has an unrewritable header', NeededInput.OPERATION)
        creation = ClassCreationProof.dropping(snapshot, overlap.facts, ancestry, dropped_symbols)
        creation.require_unchanged()
        BasesReaders(snapshot).require_unread(overlap.facts, dropped_symbols, creation.installed_packages())
        return cls(overlap, tuple(((referenced[index][0], supplier) for index, supplier in restated)))
    def header_edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        node = self.overlap.node
        header = ClassHeaderSpanSourceAuthority(node, snapshot.sources_by_file_path[self.overlap.file_path])
        dropped = frozenset((id(base) for base, _supplier in self.dropped))
        return header.source_edits(header.with_base_items(tuple((header.item_source_in(header.source, base) for base in node.bases if id(base) not in dropped))), file_path=self.overlap.file_path, rationale=rationale)
    def rationale(self) -> str: return ' '.join((f"Drops `{ast.unparse(base)}` from `{self.overlap.qualname}`'s bases: `{supplier.rpartition('.')[2]}` already supplies it." for base, supplier in self.dropped))

@dataclass(frozen=True, kw_only=True)
class DropRestatedBasesOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        target = OverlapClass.require(snapshot, self.target)
        drops = [RestatedBaseDrop.proved(snapshot, target)]
        for indexed in snapshot.overlap_class_index.classes_by_symbol.values():
            if not (indexed.module_name != target.facts.module_name or indexed.symbol == target.symbol):
                try: drops.append(RestatedBaseDrop.proved(snapshot, OverlapClass.for_symbol(snapshot, indexed.symbol)))
                except (NeedsInput, ValueError): continue
        rationale = self.rationale_text(' '.join((drop.rationale() for drop in drops)))
        return (*(edit for drop in drops for edit in drop.header_edits(snapshot, rationale)), *obsolete_import_edits(snapshot, target.file_path, tuple((base for drop in drops for base, _supplier in drop.dropped)), rationale))
__all__ = ('DropRestatedBasesOperation', 'RestatedBaseDrop', 'RestatedBaseFindingRecipeSynthesizer')
