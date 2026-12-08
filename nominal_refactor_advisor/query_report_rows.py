"""Report rows shared by `nra query` verbs and the modules that compute them."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QueryReportRow:
    """Base for frozen dataclass report rows that serialize via `asdict`."""

    location: str

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CapabilityReportRow(QueryReportRow):
    """Shared identity and source location for adoption-matrix report rows."""

    capability: str
    capability_fqn: str
