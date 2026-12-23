from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar
from nominal_refactor_advisor.query_records import ForeignValueAdapter

@dataclass(frozen=True)
class ExitStatus(ForeignValueAdapter):
    __registry__: ClassVar[dict[type, type[ExitStatus]]]
    __registry_key__: ClassVar[str] = 'adapts'
    @classmethod
    def of(cls, exit: SystemExit) -> int: return cls.decode_with_fallback(exit.code, cls.__registry__, _MessageExitStatus).status()
    @abstractmethod
    def status(self) -> int: ...

@dataclass(frozen=True)
class _MessageExitStatus(ExitStatus):
    value: object
    adapts = object
    def status(self): return 1
