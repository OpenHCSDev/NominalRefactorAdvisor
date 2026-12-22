from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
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

_IntExitStatus = declare_record('_IntExitStatus', [('value', 'int')], _bases=(ExitStatus,), namespace={'adapts': int, 'status': lambda self: self.value})
_NoExitStatus = declare_record('_NoExitStatus', [('value', 'None')], _bases=(ExitStatus,), namespace={'adapts': type(None), 'status': lambda self: 0})
_MessageExitStatus = declare_record('_MessageExitStatus', [('value', 'object')], _bases=(ExitStatus,), namespace={'adapts': object, 'status': lambda self: 1})
