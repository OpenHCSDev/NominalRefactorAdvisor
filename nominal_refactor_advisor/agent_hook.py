"""Pre-commit / agent hook entrypoint delegating directly to Clean-Core CLI."""

from __future__ import annotations

import sys

from nominal_refactor_advisor.cli import main as run_cli_main


def main() -> int:
    return run_cli_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
