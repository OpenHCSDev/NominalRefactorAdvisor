"""Audit measures catch __dict__ and vars() evasions of frozen writes and named access."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path

from nominal_refactor_advisor.audit.identity import DeclaredSpellings, IdentityReading
from nominal_refactor_advisor.audit.project import Project, StoredFormat
from nominal_refactor_advisor.audit.source_measures import BroadSwallow


class _ProbeProject(Project[object]):
    def pool(self, workers: int) -> Executor:
        return ThreadPoolExecutor(max_workers=workers)

    def run(
        self, command: tuple[str, ...], *, cwd: Path, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(command, cwd=cwd, env=env, timeout=timeout, capture_output=True, check=False)

    def lock_owners(self) -> tuple[str, ...]:
        return ()

    def lock_functions(self) -> frozenset[str]:
        return frozenset()

    def absence_boundaries(self) -> tuple[Callable[..., object], ...]:
        return ()

    def mechanism_modules(self) -> frozenset[Path]:
        return frozenset()

    def selecting_calls(self) -> frozenset[str]:
        return frozenset()

    def stored_formats(self, ref: str, root: str, changed: set[str]) -> dict[str, StoredFormat]:
        return {}

    def carried(self, base: str, head: str) -> bool:
        return False

    def guard_roots(self) -> frozenset[str]:
        return frozenset()

    def failing_guards(self, commit: str) -> frozenset[type[object]]:
        return frozenset()

    def guard_sites(self, head: str, guard: type[object]) -> tuple[str, ...]:
        return ()

    def cache_directory(self) -> Path:
        return self.path / ".cache"

    def source_roots(self) -> tuple[Path, ...]:
        return (self.path,)


PROJECT = _ProbeProject(Path("."))


def _count(code: str) -> int:
    return BroadSwallow.count(PROJECT, code.encode("utf-8"), "sample.py")


def _lines(code: str) -> list[int]:
    return BroadSwallow.lines(PROJECT, code.encode("utf-8"), "sample.py")


def test_rejects_ephemeral_uppercase_wrapper_projection_goodharting() -> None:
    assert _count(
        "try:\n"
        "    work()\n"
        "except Exception as error:\n"
        "    return ZmqToolFailure(error).to_wire()\n"
    ) == 1
    assert _count(
        "try:\n"
        "    work()\n"
        "except RuntimeError as error:\n"
        "    return LoggedRunFailure(log, error).record()\n"
    ) == 1
    assert _count(
        "try:\n"
        "    pickle.dumps(failure)\n"
        "except TypeError as pickle_error:\n"
        "    return UnpicklableWorkerFailure(failure, pickle_error).as_builtin()\n"
    ) == 1


def test_rejects_logged_handler_that_mutates_uncarried_fallback_state() -> None:
    code = (
        "try:\n"
        "    target[key] = CheckoutHistory.capture(checkout)\n"
        "except OSError as error:\n"
        "    logger.debug('deferred: %s', error)\n"
        "    target[key] = CheckoutHistory(checkout)\n"
    )
    assert _count(code) == 1
    assert _lines(code) == [3]


def test_accepts_genuine_nominal_carriers_and_class_factories() -> None:
    assert _count(
        "try:\n"
        "    work()\n"
        "except ValueError as error:\n"
        "    return ToolsCallResult.failed(error)\n"
    ) == 0
    assert _count(
        "try:\n"
        "    target[key] = CheckoutHistory.capture(checkout)\n"
        "except OSError as error:\n"
        "    target[key] = CheckoutHistory(checkout, capture_error=error)\n"
    ) == 0


def test_accepts_chained_exception_note_and_post_fork_exec_pipe_exit() -> None:
    assert _count(
        "try:\n"
        "    pickle.dumps(failure)\n"
        "except TypeError as pickle_error:\n"
        "    named = RuntimeError(str(failure))\n"
        "    named.add_note(f'unpicklable: {pickle_error!r}')\n"
        "    return named\n"
    ) == 0
    assert _count(
        "try:\n"
        "    os.execvp(cmd[0], cmd)\n"
        "except OSError as error:\n"
        "    os.write(error_fd, str(error.errno).encode())\n"
        "    os._exit(126)\n"
    ) == 0


def test_accepts_single_call_stdlib_eafp_probes_without_broadening() -> None:
    assert _count(
        "try:\n"
        "    running = asyncio.get_running_loop()\n"
        "except RuntimeError:\n"
        "    running = None\n"
    ) == 0
    assert _count(
        "try:\n"
        "    tokens = shlex.split(command_line)\n"
        "except ValueError:\n"
        "    return False\n"
    ) == 0
    assert _count(
        "try:\n"
        "    ipaddress.ip_address(host)\n"
        "except ValueError:\n"
        "    return fallback()\n"
    ) == 0
    # Multi-statement try body or broader exception still counts as BroadSwallow
    assert _count(
        "try:\n"
        "    tokens = shlex.split(command_line)\n"
        "    other_work(tokens)\n"
        "except ValueError:\n"
        "    return False\n"
    ) == 1
    assert _count(
        "try:\n"
        "    tokens = shlex.split(command_line)\n"
        "except Exception:\n"
        "    return False\n"
    ) == 1
