"""The exit status a `SystemExit` carries, read as the interpreter reads it.

`sys.exit(code)` exits with `code` when it is an integer, with 0 when it is None, and otherwise
prints it and exits with 1. NRA runs commands in-process in the MCP server and the heavy-run
server, where a command's `SystemExit` is caught and its status must be what a process would have
returned.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.query_records import ForeignValueAdapter


@dataclass(frozen=True)
class ExitStatus(ForeignValueAdapter):
    """One `SystemExit.code`, by the type the interpreter gives meaning to."""

    __registry__: ClassVar[dict[type, type[ExitStatus]]]
    __registry_key__: ClassVar[str] = "adapts"

    @classmethod
    def of(cls, exit: SystemExit) -> int:
        return cls.decode_with_fallback(exit.code, cls.__registry__, _MessageExitStatus).status()

    @abstractmethod
    def status(self) -> int: ...


@dataclass(frozen=True)
class _IntExitStatus(ExitStatus):
    adapts = int
    value: int

    def status(self) -> int:
        return self.value


@dataclass(frozen=True)
class _NoExitStatus(ExitStatus):
    adapts = type(None)
    value: None

    def status(self) -> int:
        return 0


@dataclass(frozen=True)
class _MessageExitStatus(ExitStatus):
    """Any other code is a message the interpreter prints before exiting with 1."""

    adapts = object
    value: object

    def status(self) -> int:
        return 1
