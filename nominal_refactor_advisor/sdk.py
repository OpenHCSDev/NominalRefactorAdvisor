"""Run SDK scripts with the caller's selected NRA runtime, source and admission."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys
import tokenize
from types import ModuleType

from nominal_refactor_advisor import sdk_worker
from nominal_refactor_advisor.cache_checkout import lexical_absolute_path
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest, code_identity
from nominal_refactor_advisor.heavy_run_server import HeavyRun, HeavyRunClient
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.sdk_environment import SdkEnvironment
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus


@dataclass(frozen=True, kw_only=True)
class SdkScriptRequest(HeavyRequest):
    """Captured script/import inputs; the inherited operation owns its admission."""

    script: str
    program: str
    arguments: tuple[str, ...]
    environment: SdkEnvironment
    timeout: float
    reader_roots: tuple[Path, ...]

    def capture_inputs(self) -> SubmittedSourceCorpus:
        return SubmittedSourceCorpus.capture(self.reader_roots)

    @classmethod
    def capture(
        cls, script: Path, arguments: Sequence[str], environment: SdkEnvironment,
        *, timeout: float, reader_roots: Sequence[Path],
    ) -> SdkScriptRequest:
        script = script.resolve(strict=True)
        with tokenize.open(script) as source:
            program = source.read()
        return cls(
            argv=("sdk", str(script), *arguments), cwd=os.getcwd(), code=code_identity(),
            script=str(script), program=program, arguments=tuple(arguments),
            environment=environment, timeout=timeout,
            reader_roots=tuple(dict.fromkeys(lexical_absolute_path(root) for root in reader_roots)),
        )

    def invoke(self) -> int:
        """A fresh child keeps project dependencies out of the warm server's imports.

        This method is called only inside the inherited server/local admission.
        The parent retains the heavy slot and captures this child's answer.
        """
        if not HeavyRun.holding():
            raise RuntimeError("SDK execution requires heavy-run admission")
        paths = (
            str(ChildSearchPath.package_directory().parent),
            str(Path(self.script).parent),
            *self.environment.search_path,
        )
        result = subprocess.run(
            [str(RuntimeRef.running().python), "-I", str(Path(sdk_worker.__file__).resolve()), *paths],
            input=self.source(), cwd=self.cwd, env=self.environment.child_environment(),
            capture_output=True, text=True, timeout=self.timeout,
        )
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode

    def execute_script(self) -> int:
        """Execute the captured source, not a possibly edited file at the same path."""
        if not HeavyRun.holding():
            raise RuntimeError("SDK script requires its admitted worker")
        sys.argv[:] = [self.script, *self.arguments]
        main = ModuleType("__main__")
        main.__file__ = self.script
        sys.modules[main.__name__] = main
        with ReceiptJournal.default().read_inputs(self.operation).activated():
            exec(compile(self.program, self.script, "exec"), main.__dict__)
        return 0


def run_sdk_argv(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="nra sdk", description="Run a Python SDK script with heavy admission and a retained outcome",
    )
    project = os.environ.get("VIRTUAL_ENV")
    parser.add_argument(
        "--python", type=Path,
        default=Path(project) / "bin" / "python" if project else Path(sys.executable),
        help="Project Python whose dependencies/import paths the script uses (defaults to the active venv)",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Execution/environment-probe timeout in seconds")
    parser.add_argument("--root", action="append", type=Path, default=[], help="Consumer source root to capture before queueing (repeatable; default: current directory)")
    parser.add_argument("--context-root", action="append", type=Path, default=[], help="External consumer context root to capture before queueing (repeatable)")
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    if options.timeout <= 0:
        parser.error("--timeout must be positive")
    environment = SdkEnvironment.capture(options.python, timeout=options.timeout)
    request = SdkScriptRequest.capture(
        options.script, options.arguments, environment, timeout=options.timeout,
        reader_roots=(*options.root, *options.context_root) if options.root else (Path.cwd(), *options.context_root),
    )
    return HeavyRunClient.outcome(request).result(request.invoke)


if __name__ == "__main__":
    # Keep serialized request types importable by their package identity, never __main__.
    raise SystemExit(import_module(__spec__.name).run_sdk_argv(sys.argv[1:]))
