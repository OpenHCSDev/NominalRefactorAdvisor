"""Fast top-level `nra` CLI entry point.

Dispatches `nra query ...` directly to `nominal_refactor_advisor.query` without
importing the full detector and codemod engine so interactive static queries
start in tens of milliseconds; all other invocations load `cli.process_main`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from importlib import import_module
import sys
from typing import ClassVar, Protocol, cast

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.verify import run_verify_argv


class _CliProcessMainModule(Protocol):
    def process_main(self) -> int: ...


class _FastSubcommand(ABC, metaclass=AutoRegisterMeta):
    """An `nra NAME ...` subcommand that runs without loading the detector engine."""

    __registry__: ClassVar[dict[str, type[_FastSubcommand]]]
    __registry_key__ = "name"
    __skip_if_no_key__ = True
    name: ClassVar[str]

    @staticmethod
    @abstractmethod
    def run(argv: Sequence[str]) -> int: ...


class _QuerySubcommand(_FastSubcommand):
    name = "query"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        return run_query_argv(tuple(argv))


class _VerifySubcommand(_FastSubcommand):
    name = "verify"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        return run_verify_argv(argv)


def process_main() -> int:
    """Run a fast subcommand, or delegate to the full NRA CLI."""

    subcommand = _FastSubcommand.__registry__.get(sys.argv[1]) if len(sys.argv) >= 2 else None
    if subcommand is not None:
        code = subcommand.run(sys.argv[2:])
        sys.stdout.flush()
        sys.stderr.flush()
        raise SystemExit(code)

    cli_module = cast(
        _CliProcessMainModule,
        import_module(".cli", __package__),
    )
    return cli_module.process_main()
