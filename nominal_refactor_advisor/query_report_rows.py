"""Report rows shared by `nra query` verbs and the modules that compute them."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass


QueryPayload = declare_record('QueryPayload', namespace={'to_payload': lambda self: asdict(self)})


QueryReportRow = declare_record('QueryReportRow', [('location', 'str')], _bases=(QueryPayload,))


CallSiteRow = declare_record('CallSiteRow', [('scope', 'str'), ('expr', 'str')], _bases=(QueryReportRow,))


@dataclass(frozen=True)
class TextReportRow(QueryReportRow, ABC):
    """A row a verb prints as its own block of lines."""

    @abstractmethod
    def lines(self) -> list[str]: ...


CapabilityReportRow = declare_record('CapabilityReportRow', [('capability', 'str'), ('capability_fqn', 'str')], _bases=(QueryReportRow,))
