from __future__ import annotations
from dataclasses import dataclass
from uuid import UUID, uuid4
@dataclass(frozen=True)
class OperationIdentity:
    value: int
    @classmethod
    def new(cls): return cls(uuid4().int)
    @classmethod
    def parse(cls, text): return cls(UUID(text).int)
    @property
    def hex(self): return UUID(int=self.value).hex
