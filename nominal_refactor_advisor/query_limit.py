from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import argparse
from abc import ABC, abstractmethod
from collections.abc import Sequence

ResultLimit = declare_member('ResultLimit', (ABC,), parse=staticmethod(lambda text: FirstRows(rows) if (rows := int(text)) > 0 else AllRows()), add_argument=classmethod(lambda cls, parser, *, default, what: (parser.add_argument('--limit', type=cls.parse, default=cls.parse(str(default)), metavar='N', help=f'{what} to print (default: {default}; 0 = all)'), None)[1]), take=abstractmethod(lambda self, rows: None), full=abstractmethod(lambda self, shown: None), within=abstractmethod(lambda self, cap: None), or_first=abstractmethod(lambda self, rows: None), more=lambda self, total, indent: self.hidden_line(total, len(self.take(range(total))), indent), hidden_line=staticmethod(lambda total, shown, indent: [f'{indent}... +{hidden} more (pass --limit 0 to expand)'] if (hidden := (total - shown)) > 0 else []))
AllRows = declare_record('AllRows', _bases=(ResultLimit,), namespace={'take': lambda self, rows: rows, 'full': lambda self, shown: False, 'within': lambda self, cap: self, 'or_first': lambda self, rows: FirstRows(rows)})
FirstRows = declare_record('FirstRows', [('rows', 'int')], _bases=(ResultLimit,), namespace={'take': lambda self, rows: rows[:self.rows], 'full': lambda self, shown: shown >= self.rows, 'within': lambda self, cap: FirstRows(min(self.rows, cap)), 'or_first': lambda self, rows: self})
