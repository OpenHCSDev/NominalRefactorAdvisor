"""Identity assigned before a heavy operation can be admitted."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from dataclasses import dataclass
from uuid import UUID, uuid4


OperationIdentity = declare_record('OperationIdentity', [('value', 'int')], namespace={'new': classmethod(lambda cls: cls(uuid4().int)), 'parse': classmethod(lambda cls, text: cls(UUID(text).int)), 'hex': property(lambda self: UUID(int=self.value).hex)})
