from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
from dataclasses import asdict
from dataclasses import KW_ONLY
def _public_payload_dict(items: list[tuple[str, object]]) -> dict[str, object]:
    return {k: v for k, v in items if k != '_state' and not k.startswith(('_fn_', '_state_'))}

@dataclass(frozen=True)
class QueryPayload:
    def to_payload(self) -> dict[str, object]: return asdict(self, dict_factory=_public_payload_dict)
@dataclass(frozen=True)
class QueryReportRow(QueryPayload):
    location: str
@dataclass(frozen=True)
class CallSiteRow(QueryReportRow):
    scope: str
    expr: str
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_line: object = None
    def line(self):
        if self._fn_line is not None: return self._fn_line(self)
        raise AttributeError('line')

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
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_adopted_count: object = None
    _fn_to_payload: object = None
    @property
    def adopted_count(self) -> int:
        if self._fn_adopted_count is not None: return self._fn_adopted_count(self)
        raise AttributeError('adopted_count')
    def to_payload(self) -> dict[str, object]: return self._fn_to_payload(self) if self._fn_to_payload is not None else super().to_payload()
