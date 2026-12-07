"""Fast top-level `nra` CLI entry point.

Dispatches `nra query ...` directly to `nominal_refactor_advisor.query` without
importing the full detector and codemod engine so interactive static queries
start in tens of milliseconds; all other invocations load `cli.process_main`.
"""

from __future__ import annotations

from importlib import import_module
import sys
from typing import Protocol, cast

from nominal_refactor_advisor.query import run_query_argv


class _CliProcessMainModule(Protocol):
    def process_main(self) -> int: ...


def process_main() -> int:
    """Run `nra query` fast-path or delegate to the full NRA CLI."""

    if len(sys.argv) >= 2 and sys.argv[1] == "query":
        code = run_query_argv(tuple(sys.argv[2:]))
        sys.stdout.flush()
        sys.stderr.flush()
        raise SystemExit(code)

    cli_module = cast(
        _CliProcessMainModule,
        import_module(".cli", __package__),
    )
    return cli_module.process_main()
