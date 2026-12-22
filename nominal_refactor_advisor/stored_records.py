from __future__ import annotations
import ast
import copy
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from nominal_refactor_advisor.ast_tools import rewrite_ast
from nominal_refactor_advisor.class_index import CompactClassReferenceResolver
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput

@dataclass(frozen=True)
class StoredRecords:
    snapshot: CodemodSourceSnapshot
    durable_bases: frozenset[str]
    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, file_path: str) -> StoredRecords: return snapshot.retained_operation_derivation((cls, (durable_bases := DeclaredRoot.durable_bases_for(Path(file_path)))), lambda: cls(snapshot, durable_bases))
    @cached_property
    def resolver(self) -> CompactClassReferenceResolver: return CompactClassReferenceResolver.from_index(self.snapshot.compact_class_projections, self.snapshot.compact_class_index)
    @cached_property
    def records(self) -> tuple[str, ...]:
        index = self.snapshot.compact_class_index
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
    def fields_holding(self, symbols: frozenset[str]) -> tuple[str, ...]: return tuple((f'{record}.{field}' for record in self.records for field, annotation in self.annotated_fields(record) if not symbols.isdisjoint(self.named_classes(record, annotation))))
    def annotated_fields(self, record: str) -> Iterator[tuple[str, ast.expr]]:
        indexed = self.snapshot.compact_class_index.classes_by_symbol[record]
        for statement in ResolvedClassTarget.from_rewrite_target(self.snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname)).node.body:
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
        module_name = self.snapshot.compact_class_index.classes_by_symbol[record].module_name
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
