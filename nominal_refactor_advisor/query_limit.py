from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod

class ResultLimit(ABC):
    @staticmethod
    def parse(text): return FirstRows(rows) if (rows := int(text)) > 0 else AllRows()
    @classmethod
    def add_argument(cls, parser, *, default, what): return (parser.add_argument('--limit', type=cls.parse, default=cls.parse(str(default)), metavar='N', help=f'{what} to print (default: {default}; 0 = all)'), None)[1]
    @abstractmethod
    def take(self, rows): return None
    @abstractmethod
    def full(self, shown): return None
    @abstractmethod
    def within(self, cap): return None
    @abstractmethod
    def or_first(self, rows): return None
    def more(self, total, indent): return self.hidden_line(total, len(self.take(range(total))), indent)
    @staticmethod
    def hidden_line(total, shown, indent): return [f'{indent}... +{hidden} more (pass --limit 0 to expand)'] if (hidden := (total - shown)) > 0 else []
@dataclass(frozen=True)
class AllRows(ResultLimit):
    def take(self, rows): return rows
    def full(self, shown): return False
    def within(self, cap): return self
    def or_first(self, rows): return FirstRows(rows)
@dataclass(frozen=True)
class FirstRows(ResultLimit):
    rows: int
    def take(self, rows): return rows[:self.rows]
    def full(self, shown): return shown >= self.rows
    def within(self, cap): return FirstRows(min(self.rows, cap))
    def or_first(self, rows): return self
