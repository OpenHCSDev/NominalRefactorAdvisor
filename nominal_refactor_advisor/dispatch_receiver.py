"""Receiver spellings shared by dispatch rewriting and measurement analysis."""
from typing import ClassVar


class DispatchReceiver:
    """The implicit parameter and decorators a dispatch method declares."""

    receiver: ClassVar[str]
    decorators: ClassVar[tuple[str, ...]] = ()


class InstanceDispatchReceiver(DispatchReceiver):
    receiver = "self"


class ClassDispatchReceiver(DispatchReceiver):
    receiver = "cls"
    decorators = ("@classmethod",)
