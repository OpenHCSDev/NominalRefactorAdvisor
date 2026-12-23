from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
from dataclasses import asdict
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
    @abstractmethod
    def lines(self): return None

@dataclass(frozen=True)
class CapabilityReportRow(QueryReportRow):
    capability: str
    capability_fqn: str
