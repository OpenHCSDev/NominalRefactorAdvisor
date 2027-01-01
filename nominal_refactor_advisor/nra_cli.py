"""Top-level ``nra`` command router."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from nominal_refactor_advisor.cli import main as run_scan_main
from nominal_refactor_advisor.cli import run_fix_argv
from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.runtime_install import (
    run_bootstrap_argv,
    run_install_argv,
    run_publish_skills_argv,
    run_update_argv,
)
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.verify import run_verify_argv

_RUN_FROM_CHECKOUT = (
    "import sys\n"
    "from pathlib import Path\n"
    "checkout = Path(sys.argv.pop(1))\n"
    "sys.path.insert(0, str(checkout))\n"
    "import nominal_refactor_advisor.nra_cli as cli\n"
    "if not Path(cli.__file__).resolve().is_relative_to(checkout):\n"
    '    raise SystemExit(f"nra --from: imported {cli.__file__}, not checkout")\n'
    "sys.exit(cli.main())\n"
)


def _run_from_checkout(argv: Sequence[str]) -> int:
    if not argv:
        raise SystemExit("usage: nra --from CHECKOUT ARGS...")
    checkout = Path(argv[0]).resolve()
    if not (checkout / "nominal_refactor_advisor" / "__init__.py").is_file():
        raise SystemExit(
            f"nra --from: {checkout} has no nominal_refactor_advisor package"
        )
    os.execv(
        sys.executable,
        [sys.executable, "-I", "-c", _RUN_FROM_CHECKOUT, str(checkout), *argv[1:]],
    )


def _run_runtime(argv: Sequence[str]) -> int:
    del argv
    print(repr(RuntimeRef.running().manifest))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return run_scan_main([])

    head = args[0]
    tail = args[1:]
    if head == "--from":
        return _run_from_checkout(tail)
    if head == "query":
        return run_query_argv(tail)
    if head in ("boundary", "sinks", "leverage"):
        return run_query_argv([head, *tail])
    if head == "codemod":
        return run_codemod_argv(tail)
    if head == "fix":
        return run_fix_argv(tail)
    if head == "check":
        return run_scan_main(tail)
    if head == "verify":
        return run_verify_argv(tail)
    if head == "install":
        return run_install_argv(tail)
    if head == "update":
        return run_update_argv(tail)
    if head == "bootstrap":
        return run_bootstrap_argv(tail)
    if head == "publish-skills":
        return run_publish_skills_argv(tail)
    if head == "runtime":
        return _run_runtime(tail)
    return run_scan_main(args)


def process_main() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    process_main()
