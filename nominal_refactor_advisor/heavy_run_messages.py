"""Heavy NRA request identity and captured answers."""

from __future__ import annotations

import hashlib
import os
import sys
import io
import traceback
from collections.abc import Callable, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Protocol, Self, cast

from pycodify import Assignment, generate_python_source
from zmqruntime.messages import ExecutionRecord

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.exit_status import ExitStatus
from nominal_refactor_advisor.operation_identity import OperationIdentity


class _Cli(Protocol):
    def main(self, *, hard_exit_on_deadline: bool = False) -> int: ...


@cache
def code_identity() -> str:
    """Pin this process's package, Python environment and source-file fingerprint.

    A new installed environment or changed checkout gets its own endpoint; an admitted
    request keeps the server that accepted it instead of being rerouted to new code.
    """

    package = ChildSearchPath.package_directory()
    digest = hashlib.sha256(f"{package}:{Path(sys.prefix).resolve()}".encode())
    for source in sorted(package.rglob("*.py")):
        status = source.stat()
        digest.update(f"{source.relative_to(package)}:{status.st_size}:{status.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class HeavyRequest:
    """One heavy `nra` invocation: its arguments after `nra`, where it ran, the code it expects."""

    argv: tuple[str, ...]
    cwd: str
    code: str
    operation: OperationIdentity = field(default_factory=OperationIdentity.new)

    @classmethod
    def here(cls, argv: Sequence[str]) -> Self:
        return cls(tuple(argv), os.getcwd(), code_identity())

    def invoke(self) -> int:
        """Execute this request once inside its admitted worker."""
        cli = cast(_Cli, import_module('.cli', __package__))
        return cli.main(hard_exit_on_deadline=False)

    def source(self) -> str:
        """This request as Python source, which the server executes to rebuild it."""
        return generate_python_source(Assignment("request", self))

    @classmethod
    def from_source(cls, source: str) -> HeavyRequest:
        namespace: dict[str, object] = {}
        exec(compile(source, "<nra heavy request>", "exec"), namespace)
        request = namespace["request"]
        if not isinstance(request, cls):
            raise TypeError('The heavy request source did not construct a HeavyRequest')
        return request


@dataclass(frozen=True)
class HeavyAnswer:
    """What a request printed and returned."""

    exit_code: int
    stdout: str
    stderr: str

    @classmethod
    def capture(cls, run: Callable[[], int]) -> HeavyAnswer:
        """Capture the real CLI outcome once, in either an admitted or local worker."""
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = run()
            except SystemExit as exit:
                code = ExitStatus.of(exit)
            except Exception:
                traceback.print_exc()
                code = 1
        return cls(code, out.getvalue(), err.getvalue())

    @classmethod
    def failed(cls, reason: str) -> HeavyAnswer:
        """The answer for a job whose worker died before answering."""
        return cls(1, "", f"nra: the heavy-run worker failed: {reason}\n")

    @classmethod
    def of(cls, record: ExecutionRecord) -> HeavyAnswer:
        """The answer a completed record carries: `finalize_execution_record` puts it there."""
        summary = record.results_summary
        if summary is None:
            raise RuntimeError(
                f'Execution {record.execution_id} ended as {record.status} without a captured NRA exit; '
                'inspect its recorded error rather than inventing an exit code'
            )
        return cls(**summary)

    def replay(self) -> int:
        """Print the answer as the run would have, and return its exit code."""
        sys.stdout.write(self.stdout)
        sys.stderr.write(self.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        return self.exit_code
