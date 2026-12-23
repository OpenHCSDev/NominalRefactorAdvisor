from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod

@dataclass(frozen=True, kw_only=True)
class ResultLimit(ABC):
    @staticmethod
    def parse(text): return FirstRows(rows) if (rows := int(text)) > 0 else AllRows()
    _state: tuple[object, ...] = ()
    _fn_take: object = None
    _fn_full: object = None
    _fn_within: object = None
    _fn_or_first: object = None
    @classmethod
    def add_argument(cls, parser, *, default, what): return (parser.add_argument('--limit', type=cls.parse, default=cls.parse(str(default)), metavar='N', help=f'{what} to print (default: {default}; 0 = all)'), None)[1]
    def take(self, rows): return self._fn_take(self, rows)
    def full(self, shown): return self._fn_full(self, shown)
    def within(self, cap): return self._fn_within(self, cap)
    def or_first(self, rows): return self._fn_or_first(self, rows)
    def more(self, total, indent): return self.hidden_line(total, len(self.take(range(total))), indent)
    @staticmethod
    def hidden_line(total, shown, indent): return [f'{indent}... +{hidden} more (pass --limit 0 to expand)'] if (hidden := (total - shown)) > 0 else []
def AllRows() -> ResultLimit: return ResultLimit(_fn_take=lambda self, rows: rows, _fn_full=lambda self, shown: False, _fn_within=lambda self, cap: self, _fn_or_first=lambda self, rows: FirstRows(rows))
def FirstRows(rows: int) -> ResultLimit: return ResultLimit(_state=(rows,), _fn_take=lambda self, rows: rows[:self._state[0]], _fn_full=lambda self, shown: shown >= self._state[0], _fn_within=lambda self, cap: FirstRows(min(self._state[0], cap)), _fn_or_first=lambda self, rows: self)
