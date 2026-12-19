"""Fast top-level `nra` CLI entry point.

Each fast command loads its own payload when selected; other invocations load
`cli.process_main`. `nra --from CHECKOUT ...` delegates to the checkout before
loading command payloads from the installed build.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from importlib import import_module
import os
from pathlib import Path
import sys
from typing import ClassVar, Protocol, cast

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorDraining
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef


class _CliQueryModule(Protocol):
    def run_query_argv(self, argv: Sequence[str], *, use_heavy_run: bool = False) -> int: ...


class _CliVerifyModule(Protocol):
    def run_verify_argv(self, argv: Sequence[str]) -> int: ...


class _CliInstallModule(Protocol):
    def run_install_argv(self, argv: Sequence[str]) -> int: ...
    def run_bootstrap_argv(self, argv: Sequence[str]) -> int: ...
    def run_publish_skills_argv(self, argv: Sequence[str]) -> int: ...


class _CliUpdateModule(Protocol):
    def run_update_argv(self, argv: Sequence[str]) -> int: ...


class _CliProcessMainModule(Protocol):
    def main(self, *, hard_exit_on_deadline: bool = False) -> int: ...
    def flush_family_sqlite_stores(self) -> None: ...
    def process_main(self) -> int: ...


class _CliFixModule(Protocol):
    def run_fix_argv(self, argv: tuple[str, ...]) -> int: ...


class _CliRecoveryModule(Protocol):
    def main(self, argv: Sequence[str]) -> int: ...


class _CliSdkModule(Protocol):
    def run_sdk_argv(self, argv: Sequence[str]) -> int: ...


class _FastSubcommand(ABC, metaclass=AutoRegisterMeta):
    """An `nra NAME ...` subcommand dispatched before the full option parser; one
    that needs the detector engine imports it only when it runs."""

    __registry__: ClassVar[dict[str, type[_FastSubcommand]]]
    __registry_key__ = "name"
    __skip_if_no_key__ = True
    command_prefix: ClassVar[tuple[str, ...]] = ("nra", "cli")
    name: ClassVar[str]

    @classmethod
    def delegate_unmanaged_runtime(cls, running: RuntimeRef, argv: Sequence[str]) -> None:
        _exec_published_runtime_if_installed(running, argv)

    @staticmethod
    @abstractmethod
    def run(argv: Sequence[str]) -> int: ...


class _QuerySubcommand(_FastSubcommand):
    name = "query"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        module = cast(_CliQueryModule, import_module(f"{__package__}.query"))
        return module.run_query_argv(tuple(argv), use_heavy_run=True)


class _VerifySubcommand(_FastSubcommand):
    name = "verify"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        module = cast(_CliVerifyModule, import_module(f"{__package__}.verify"))
        return module.run_verify_argv(argv)


class _RuntimeInstallSubcommand(_FastSubcommand):
    """Commands sharing the runtime publication payload."""

    @classmethod
    def delegate_unmanaged_runtime(cls, running: RuntimeRef, argv: Sequence[str]) -> None:
        del running, argv
        return

    @staticmethod
    def module() -> _CliInstallModule:
        return cast(_CliInstallModule, import_module(f"{__package__}.runtime_install"))


class _InstallSubcommand(_RuntimeInstallSubcommand):
    name = "install"

    @classmethod
    def run(cls, argv: Sequence[str]) -> int:
        return cls.module().run_install_argv(argv)


class _UpdateSubcommand(_FastSubcommand):
    name = "update"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        module = cast(_CliUpdateModule, import_module(f"{__package__}.runtime_update"))
        return module.run_update_argv(argv)


class _BootstrapSubcommand(_RuntimeInstallSubcommand):
    name = "bootstrap"

    @classmethod
    def run(cls, argv: Sequence[str]) -> int:
        return cls.module().run_bootstrap_argv(argv)


class _PublishSkillsSubcommand(_RuntimeInstallSubcommand):
    name = "publish-skills"

    @classmethod
    def run(cls, argv: Sequence[str]) -> int:
        return cls.module().run_publish_skills_argv(argv)


class _RuntimeSubcommand(_FastSubcommand):
    name = "runtime"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        if argv and tuple(argv) != ("--json",):
            raise SystemExit("usage: nra runtime [--json]")
        print(RuntimeRef.running().manifest.to_json())
        return 0


class _OperationSubcommand(_FastSubcommand):
    name = "operation"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        module = cast(
            _CliRecoveryModule,
            import_module(f"{__package__}.operation_recovery"),
        )
        return module.main(argv)


class _SdkSubcommand(_FastSubcommand):
    name = "sdk"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        module = cast(_CliSdkModule, import_module(f"{__package__}.sdk"))
        return module.run_sdk_argv(argv)


class _FromCheckoutSubcommand(_FastSubcommand):
    """`nra --from CHECKOUT ARGS...`: ARGS run by CHECKOUT's NRA, in the current directory.

    Testing a change to NRA used to mean hand-writing
    `python -c "import sys; sys.path.insert(0, ...); from ... import process_main"`.
    """

    name = "--from"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        if not argv:
            raise SystemExit("usage: nra --from CHECKOUT ARGS...")
        checkout = Path(argv[0]).resolve()
        if not (checkout / __package__ / "__init__.py").is_file():
            raise SystemExit(f"nra --from: {checkout} has no {__package__} package")
        os.execv(sys.executable, [sys.executable, "-I", "-c", _RUN_FROM_CHECKOUT, str(checkout), *argv[1:]])


# The child puts the checkout first on its path, drops it from argv, and checks the
# package it imported is the checkout's before running the command.
_RUN_FROM_CHECKOUT = f"""
import sys
from pathlib import Path
checkout = Path(sys.argv.pop(1))
sys.path.insert(0, str(checkout))
import {__package__}.nra_cli as cli
if not Path(cli.__file__).resolve().is_relative_to(checkout):
    raise SystemExit(f"nra --from: imported {{cli.__file__}}, not the checkout's")
sys.exit(cli.process_main())
"""


class _QueryFastSubcommand(_FastSubcommand):
    """Base for fast top-level CLI subcommands forwarding directly to a `query` verb."""

    @classmethod
    def run(cls, argv: Sequence[str]) -> int:
        query_module = cast(_CliQueryModule, import_module(f"{__package__}.query"))
        global_flags = {"--json", "--no-cache", "--include-tests", "--timing"}
        hoisted = [a for a in argv if a in global_flags]
        rest = [a for a in argv if a not in global_flags]
        return query_module.run_query_argv((*hoisted, cls.name, *rest))


class _BoundarySubcommand(_QueryFastSubcommand):
    """`nra boundary --lower L1 --upper L3 [ROOT]`: fast global symbol-level boundary planner."""

    name = "boundary"


class _ImpactSubcommand(_QueryFastSubcommand):
    """`nra impact <Class.method> [ROOT]`: fast override + typed-caller signature matrix."""

    name = "impact"


class _CodemodSubcommand(_FastSubcommand):
    name = "codemod"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        sub = argv[0] if argv and not argv[0].startswith("-") else "help"
        record_ghost_hit(f"nra:codemod:{sub}", repo="NominalRefactorAdvisor")
        return int(import_module(f"{__package__}.codemod_cli").run_codemod_argv(tuple(argv)))


class _FixSubcommand(_FastSubcommand):
    name = "fix"

    @staticmethod
    def run(argv: Sequence[str]) -> int:
        cli_module = cast(_CliFixModule, import_module(f"{__package__}.cli"))
        return cli_module.run_fix_argv(tuple(argv))


_HELP_FLAGS = frozenset({"-h", "--help"})


def _run_full_cli_in_process() -> int:
    cli_module = cast(_CliProcessMainModule, import_module(f"{__package__}.cli"))
    try:
        return cli_module.main(hard_exit_on_deadline=True)
    finally:
        cli_module.flush_family_sqlite_stores()


def _exec_published_runtime_if_installed(
    running: RuntimeRef,
    argv: Sequence[str],
) -> None:
    """Delegate bare `nra` from another app's venv (missing `nra-runtime.json`) to the
    host's published NRA runtime when one is installed.
    """
    if running.manifest_path.is_file():
        return
    if not Path(__file__).resolve().is_relative_to(running.root):
        return
    layout = RuntimeLayout.default()
    if not layout.current.exists():
        return
    published = layout.current_ref()
    if published.root == running.root:
        return
    launcher = published.script("nra")
    if launcher.is_file():
        os.execv(str(launcher), [str(launcher), *argv])


_LAUNCHER_REFRESH_ENV = "NRA_LAUNCHER_REFRESH_COUNT"
_MAX_LAUNCHER_REFRESHES = 2


def _take_launcher_refresh_count() -> int:
    raw = os.environ.pop(_LAUNCHER_REFRESH_ENV, None)
    if raw is None:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return _MAX_LAUNCHER_REFRESHES


def _refresh_published_launcher_on_draining(
    running: RuntimeRef,
    argv: Sequence[str],
    error: CoordinatorDraining,
    refresh_count: int,
) -> bool:
    """Re-exec through the newly published `nra` launcher when promotion happened before submission."""
    if refresh_count >= _MAX_LAUNCHER_REFRESHES:
        return False
    if not Path(__file__).resolve().is_relative_to(running.root):
        return False
    try:
        published = error.published_runtime()
    except OSError:
        return False
    if published.root == running.root:
        return False
    launcher = published.script("nra")
    if not launcher.is_file():
        return False
    print(
        f"nra: runtime changed from {running.root.name} to {published.root.name} "
        "before submission; re-launching through the published nra launcher",
        file=sys.stderr,
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ[_LAUNCHER_REFRESH_ENV] = str(refresh_count + 1)
    os.execv(str(launcher), [str(launcher), *argv])
    return True


def _dispatch_process_main(running: RuntimeRef, raw_argv: tuple[str, ...]) -> int:
    subcommand = _FastSubcommand.__registry__.get(raw_argv[0]) if raw_argv else None
    if subcommand is not None:
        subcommand.delegate_unmanaged_runtime(running, raw_argv)
        record_ghost_hit(f"nra:cli:{subcommand.name}", repo="NominalRefactorAdvisor")
        code = subcommand.run(raw_argv[1:])
        sys.stdout.flush()
        sys.stderr.flush()
        raise SystemExit(code)

    _exec_published_runtime_if_installed(running, raw_argv)
    if (
        not _HELP_FLAGS.intersection(raw_argv)
        and any(token == "--diff-base" or token.startswith("--diff-base=") for token in raw_argv)
    ):
        thin_code: int | None = import_module(
            f"{__package__}.cli_diff_specs"
        ).try_submit_thin_diff_base(
            raw_argv,
            fallback=_run_full_cli_in_process,
        )
        if thin_code is not None:
            record_ghost_hit("nra:cli:diff_base", repo="NominalRefactorAdvisor")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(thin_code)

    cli_module = cast(
        _CliProcessMainModule,
        import_module(f"{__package__}.cli"),
    )
    return cli_module.process_main()


def process_main() -> int:
    """Run a fast subcommand, submit standard `--diff-base` via the thin client, or delegate to the full NRA CLI."""
    raw_argv = tuple(sys.argv[1:])
    refresh_count = _take_launcher_refresh_count()
    running = RuntimeRef.running()
    try:
        return _dispatch_process_main(running, raw_argv)
    except CoordinatorDraining as error:
        if _refresh_published_launcher_on_draining(running, raw_argv, error, refresh_count):
            return 0
        print(f"nra: {error}", file=sys.stderr, flush=True)
        return 1
