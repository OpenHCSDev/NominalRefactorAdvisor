"""Identity assigned before a heavy operation can be admitted."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID, uuid4


@dataclass(frozen=True)
class OperationIdentity:
    value: int

    @classmethod
    def new(cls) -> OperationIdentity:
        return cls(uuid4().int)

    @classmethod
    def parse(cls, text: str) -> OperationIdentity:
        return cls(UUID(text).int)

    @property
    def hex(self) -> str:
        return UUID(int=self.value).hex
