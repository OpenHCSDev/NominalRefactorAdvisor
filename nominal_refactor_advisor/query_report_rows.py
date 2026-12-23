from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
from dataclasses import asdict
from dataclasses import KW_ONLY
@dataclass(frozen=True)
class QueryPayload:
    def to_payload(self): return asdict(self)
@dataclass(frozen=True)
class QueryReportRow(QueryPayload):
    location: str
@dataclass(frozen=True)
class CallSiteRow(QueryReportRow):
    scope: str
    expr: str

@dataclass(frozen=True)
class TextReportRow(QueryReportRow, ABC):
    def lines(self):
        if self._fn_lines is not None: return self._fn_lines(self)
        raise NotImplementedError
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_strength: object = None
    _fn_lines: object = None
    @property
    def strength(self):
        if self._fn_strength is not None: return self._fn_strength(self)
        raise AttributeError('strength')

@dataclass(frozen=True)
class CapabilityReportRow(QueryReportRow):
    capability: str
    capability_fqn: str
