from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjection, DefinedOrAbsent
from nominal_refactor_advisor.field_order_summaries import FunctionOrderSummary, HandedParameter
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
DeclaringClass = declare_member('DeclaringClass', (DefinedOrAbsent[str],), defined=lambda self, owner, declaration: (owner.symbol,))

@dataclass(frozen=True)
class FieldOrderReads:
    projections: Sequence[CompactModuleClassProjection]
    class_index: CompactClassFamilyIndex
    DEPTH: ClassVar[int] = 4
    @cached_property
    def by_symbol(self) -> Mapping[str, FunctionOrderSummary]: return {summary.symbol: summary for projection in self.projections for summary in projection.field_order_summaries}
    @cached_property
    def by_class(self) -> Mapping[str, tuple[FunctionOrderSummary, ...]]:
        grouped: dict[str, list[FunctionOrderSummary]] = {}
        for summary in self.by_symbol.values():
            if summary.class_symbol is not None: grouped.setdefault(summary.class_symbol, []).append(summary)
        return {symbol: tuple(found) for symbol, found in grouped.items()}
    @cached_property
    def file_by_module(self) -> Mapping[str, str]: return {projection.module_name: projection.file_path for projection in self.projections}
    def read_of(self, reordered: Iterable[str]) -> str | None:
        family = dict.fromkeys((member for symbol in reordered for member in (symbol, *self.class_index.descendant_symbols(symbol))))
        seen: set[str] = set()
        for member in family:
            for symbol in (member, *self.class_index.ancestor_symbols(member)):
                if symbol in seen or self.class_index.class_for(symbol) is None: continue
                seen.add(symbol)
                if (read := self.first_read(symbol)) is not None:
                    reordered_class = self.class_index.class_for(member)
                    return f'{read}: the move reorders the fields of `{(member if reordered_class is None else reordered_class.qualname)}`, which changes what it builds'
        return None
    def require_unread(self, reordered: Iterable[str]) -> None:
        if (read := self.read_of(reordered)) is not None: raise NeedsInput(read, NeededInput.SOURCE_CHANGE)
    def first_read(self, symbol: str) -> str | None:
        indexed_class = self.class_index.class_for(symbol)
        qualname = symbol if indexed_class is None else indexed_class.qualname
        for summary in self.by_class.get(symbol, ()):
            if (receiver := summary.receiver) is not None and (path := self.reads(summary, receiver, 0, frozenset())) is not None:
                module = symbol.rsplit('.', 1)[0] if indexed_class is None else indexed_class.module_name
                return f"`{qualname}.{summary.name}` ({self.file_by_module.get(module, module)}:{summary.line}) reads its class's dataclass fields in order through " + ' -> '.join((f'`{step}`' for step in path))
        return None
    def reads(self, summary: FunctionOrderSummary, parameter: str, depth: int, visited: frozenset[tuple[str, str]]) -> tuple[str, ...] | None:
        if depth > self.DEPTH or (key := (summary.symbol, parameter)) in visited: return None
        visited = visited | {key}
        for read_parameter, read in summary.reads:
            if read_parameter == parameter: return (read,)
        for handed in summary.handed:
            if handed.parameter != parameter or (callee := self.callee(summary, handed)) is None: continue
            target, label, bound_method = callee
            if (bound := target.bound(handed, bound_method)) is None: continue
            if (rest := self.reads(target, bound, depth + 1, visited)) is not None: return (label, *rest)
        return None
    def callee(self, summary: FunctionOrderSummary, handed: HandedParameter) -> tuple[FunctionOrderSummary, str, bool] | None:
        if handed.receiver_method is not None and summary.class_symbol is not None: return self.method(summary.class_symbol, handed.receiver_method)
        if handed.callee is None: return None
        owner, _, name = handed.callee.rpartition('.')
        return self.method(owner, name) if self.class_index.class_for(owner) is not None else None if (target := self.by_symbol.get(handed.callee)) is None or target.class_symbol is not None else (target, name, False)
    def method(self, owner_symbol: str, name: str) -> tuple[FunctionOrderSummary, str, bool] | None:
        for symbol in self.class_index.declared_member(owner_symbol, name).answer(DeclaringClass()):
            if (target := self.by_symbol.get(f'{symbol}.{name}')) is not None:
                indexed_class = self.class_index.class_for(symbol)
                return (target, f'{(symbol if indexed_class is None else indexed_class.qualname)}.{name}', True)
        return None
__all__ = ('DeclaringClass', 'FieldOrderReads')
