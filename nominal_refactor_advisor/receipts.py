from __future__ import annotations
from enum import nonmember
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.json_reports import SemanticRecord, json_report_property
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.taxonomy import AttributedStrEnum

class ReceiptKind(AttributedStrEnum):
    weight: float
    guards: bool
    needs: NeededInput = nonmember(NeededInput.UNTYPED)
Receipt = declare_record('Receipt', [('kind', 'ReceiptKind'), ('detail', 'str'), ('evidence', 'tuple[SourceLocation, ...]'), ('count', 'int', 1)], _bases=(SemanticRecord,), namespace={'weight': json_report_property()(lambda self: self.kind.weight * self.count)})
KeywordCuredReceipt = declare_record('KeywordCuredReceipt', [('constructed', 'tuple[str, ...]', ())], _bases=(Receipt,))
ReorderingReceipt = declare_record('ReorderingReceipt', [('reordered', 'tuple[str, ...]', ())], _bases=(Receipt,))

class ScoredByReceipts:
    receipts: tuple[Receipt, ...]
    @json_report_property()
    def log_odds(self) -> float: return sum((receipt.weight for receipt in self.receipts))
    @property
    def refusals(self) -> tuple[Receipt, ...]: return tuple((receipt for receipt in self.receipts if receipt.kind.guards))
    @json_report_property()
    def permitted(self) -> bool: return not self.refusals
    @property
    def keyword_cure(self) -> tuple[str, ...]:
        refusals = self.refusals
        cured = [receipt for receipt in refusals if isinstance(receipt, KeywordCuredReceipt)]
        return () if not refusals or len(cured) != len(refusals) else tuple(dict.fromkeys((symbol for receipt in cured for symbol in receipt.constructed)))
    @property
    def reordered(self) -> tuple[str, ...]: return tuple(dict.fromkeys((symbol for receipt in self.receipts if isinstance(receipt, ReorderingReceipt) for symbol in receipt.reordered)))
__all__ = ('KeywordCuredReceipt', 'Receipt', 'ReceiptKind', 'ReorderingReceipt', 'ScoredByReceipts')
