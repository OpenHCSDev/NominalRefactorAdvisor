from __future__ import annotations
import ast
import copy
from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import cast
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact, rewrite_ast
from nominal_refactor_advisor.class_index import CompactClassReferenceResolver
from nominal_refactor_advisor.class_symbols import iter_class_definitions
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput


@dataclass(frozen=True)
class _ModuleClassBodiesFact(ParsedModuleFact):
    bodies: Mapping[str, tuple[ast.stmt, ...]]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleClassBodiesFact:
        return cls({qn: tuple(cnode.body) for qn, cnode in iter_class_definitions(list(module.module.body))})


def _class_bodies_by_qualname(snapshot: CodemodSourceSnapshot, file_path: str) -> Mapping[str, tuple[ast.stmt, ...]]:
    return snapshot.parsed_module_for_source_path(file_path).fact(_ModuleClassBodiesFact).bodies


@dataclass(frozen=True)
class StoredRecords:
    snapshot: CodemodSourceSnapshot
    durable_bases: frozenset[str]
    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, file_path: str) -> StoredRecords:
        durable_bases = DeclaredRoot.durable_bases_for(Path(file_path))
        key: Hashable = ('StoredRecords', durable_bases)
        if (parent := snapshot._parent_snapshot) is not None and key in parent._operation_derivations:
            parent_sr = cast(StoredRecords, parent._operation_derivations[key])
            if 'records' in parent_sr.__dict__ and snapshot._changed_from_parent.isdisjoint(parent_sr._record_file_paths):
                cidx = snapshot.overlap_class_index
                cur_seeds = {r for b in durable_bases if b in cidx.classes_by_symbol for r in cidx.descendant_symbols(b)}
                if cur_seeds <= parent_sr._stored_set:
                    return snapshot.retained_operation_derivation(key, lambda: parent_sr)
        return snapshot.retained_operation_derivation(key, lambda: cls(snapshot, durable_bases))
    @cached_property
    def resolver(self) -> CompactClassReferenceResolver: return CompactClassReferenceResolver.from_index(self.snapshot.overlap_class_projections, self.snapshot.overlap_class_index)
    @cached_property
    def _stored_set(self) -> frozenset[str]: return frozenset(self.records)
    @cached_property
    def _record_file_paths(self) -> frozenset[str]:
        cidx = self.snapshot.overlap_class_index
        return frozenset(
            cidx.classes_by_symbol[sym].file_path
            for r in self.records
            for sym in (r, *cidx.ancestor_symbols(r))
            if sym in cidx.classes_by_symbol
        )
    @cached_property
    def _held_by_record(self) -> dict[str, frozenset[str]]:
        return {
            record: frozenset(
                sym
                for _field, annotation in self.annotated_fields(record)
                for sym in self.named_classes(record, annotation)
            )
            for record in self.records
        }
    @cached_property
    def records(self) -> tuple[str, ...]:
        index = self.snapshot.overlap_class_index
        pending = [record for base in self.durable_bases if base in index.classes_by_symbol for record in index.descendant_symbols(base)]
        stored: set[str] = set()
        while pending:
            if (symbol := pending.pop()) in stored or symbol not in index.classes_by_symbol: continue
            stored.add(symbol)
            pending.extend(index.descendant_symbols(symbol))
            for declaring in (symbol, *index.ancestor_symbols(symbol)):
                if declaring in index.classes_by_symbol:
                    for _field, annotation in self.annotated_fields(declaring): pending.extend(self.named_classes(declaring, self.held_values(annotation)))
        return tuple(sorted(stored))
    def fields_holding(self, symbols: frozenset[str]) -> tuple[str, ...]:
        held_map = self._held_by_record
        return tuple((
            f'{record}.{field}'
            for record in self.records
            if not symbols.isdisjoint(held_map[record])
            for field, annotation in self.annotated_fields(record)
            if not symbols.isdisjoint(self.named_classes(record, annotation))
        ))
    def annotated_fields(self, record: str) -> Iterator[tuple[str, ast.expr]]:
        indexed = self.snapshot.overlap_class_index.classes_by_symbol[record]
        for statement in _class_bodies_by_qualname(self.snapshot, indexed.file_path).get(indexed.qualname, ()):
            match statement:
                case ast.AnnAssign(target=ast.Name(id=field), annotation=annotation) if not self.is_class_variable(annotation): yield (field, annotation)
    @classmethod
    def held_values(cls, annotation: ast.expr) -> ast.expr:
        def _strip(node: ast.AST) -> ast.AST | None:
            if isinstance(node, ast.Subscript) and StoredRecords.chain(node.value) in (('type',), ('Type',), ('typing', 'Type')): return ast.Constant(value=None)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                try: return rewrite_ast(ast.parse(node.value, mode='eval').body, _strip, preorder=True)
                except SyntaxError: return node
            return None
        return rewrite_ast(copy.deepcopy(annotation), _strip, preorder=True)  # type: ignore[return-value]
    @classmethod
    def is_class_variable(cls, annotation: ast.expr) -> bool:
        match annotation:
            case ast.Subscript(value=value): return cls.is_class_variable(value)
            case ast.Constant(value=str() as text):
                try: return cls.is_class_variable(ast.parse(text, mode='eval').body)
                except SyntaxError: return False
        return cls.chain(annotation) in (('ClassVar',), ('typing', 'ClassVar'))
    def named_classes(self, record: str, annotation: ast.expr) -> frozenset[str]:
        module_name = self.snapshot.overlap_class_index.classes_by_symbol[record].module_name
        return frozenset((symbol for parts in self.reference_chains(annotation) if (symbol := self.resolver.symbol_for(module_name=module_name, reference_parts=parts)) is not None))
    @classmethod
    def reference_chains(cls, annotation: ast.expr) -> Iterator[tuple[str, ...]]:
        for node in ast.walk(annotation):
            match node:
                case ast.Constant(value=str() as text):
                    try: parsed = ast.parse(text, mode='eval').body
                    except SyntaxError: continue
                    yield from cls.reference_chains(parsed)
                case ast.Name() | ast.Attribute():
                    if (chain := cls.chain(node)) is not None: yield chain
    @staticmethod
    def chain(node: ast.expr) -> tuple[str, ...] | None:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        return None if not isinstance(node, ast.Name) else (node.id, *reversed(parts))
    def require_unstored(self, symbols: frozenset[str], deleted: str) -> None:
        if (holding := self.fields_holding(symbols)):
            raise NeedsInput(f"deleting {deleted} leaves stored rows naming it: {', '.join(holding)} can hold it (durable-bases), so this is a data migration, not a refactor", NeededInput.OPERATION)
