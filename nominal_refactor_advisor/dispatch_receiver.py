"""Receiver spellings shared by dispatch rewriting and measurement analysis."""
from typing import ClassVar
from nominal_refactor_advisor.class_families.declarative import declare_member
DispatchReceiver = declare_member('DispatchReceiver', _annotations={'receiver': 'ClassVar[str]', 'decorators': 'ClassVar[tuple[str, ...]]'}, decorators=())
