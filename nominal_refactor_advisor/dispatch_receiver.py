"""Receiver spellings shared by dispatch rewriting and measurement analysis."""
from nominal_refactor_advisor.class_families.declarative import declare_member
from typing import ClassVar
DispatchReceiver = declare_member('DispatchReceiver', _annotations={'receiver': 'ClassVar[str]', 'decorators': 'ClassVar[tuple[str, ...]]'}, decorators=())
