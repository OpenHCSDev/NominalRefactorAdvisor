"""Report rows shared by `nra query` verbs and the modules that compute them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QueryPayload:
    """Dataclass query results carry their own field declarations to JSON."""

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class QueryReportRow(QueryPayload):
    """A query result with a source location."""

    location: str


@dataclass(frozen=True)
class CallSiteRow(QueryReportRow):
    """A row about one source expression: the scope it sits in and its source text."""

    scope: str
    expr: str


@dataclass(frozen=True)
class TextReportRow(QueryReportRow, ABC):
    """A row a verb prints as its own block of lines."""

    @abstractmethod
    def lines(self) -> list[str]: ...


@dataclass(frozen=True)
class CapabilityReportRow(QueryReportRow):
    """Shared identity and source location for adoption-matrix report rows."""

    capability: str
    capability_fqn: str
