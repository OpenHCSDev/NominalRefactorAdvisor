from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
QueryPayload = declare_record('QueryPayload', namespace={'to_payload': lambda self: asdict(self)})
QueryReportRow = declare_record('QueryReportRow', [('location', 'str')], _bases=(QueryPayload,))
CallSiteRow = declare_record('CallSiteRow', [('scope', 'str'), ('expr', 'str')], _bases=(QueryReportRow,))

TextReportRow = declare_record('TextReportRow', _bases=(QueryReportRow, ABC), namespace={'lines': abstractmethod(lambda self: None)})

CapabilityReportRow = declare_record('CapabilityReportRow', [('capability', 'str'), ('capability_fqn', 'str')], _bases=(QueryReportRow,))
