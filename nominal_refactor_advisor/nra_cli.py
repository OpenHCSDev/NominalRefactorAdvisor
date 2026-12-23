from __future__ import annotations
from collections.abc import Callable, Sequence
from importlib import import_module
import os
from pathlib import Path
import sys
from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorDraining
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef

_HELP_FLAGS = frozenset({'-h', '--help'})
_QUERY_GLOBAL_FLAGS = frozenset({'--json', '--no-cache', '--include-tests', '--timing'})
_NO_DELEGATE_SUBCOMMANDS = frozenset({'install', 'bootstrap', 'publish-skills'})
_LAUNCHER_REFRESH_ENV = 'NRA_LAUNCHER_REFRESH_COUNT'
_MAX_LAUNCHER_REFRESHES = 2
_RUN_FROM_CHECKOUT = f"""\nimport sys\nfrom pathlib import Path\ncheckout = Path(sys.argv.pop(1))\nsys.path.insert(0, str(checkout))\nimport {__package__}.nra_cli as cli\nif not Path(cli.__file__).resolve().is_relative_to(checkout):\n    raise SystemExit(f"nra --from: imported {{cli.__file__}}, not the checkout's")\nsys.exit(cli.process_main())\n"""

def _run_module_entry(module_name: str, attr: str, argv: Sequence[str], *, as_tuple: bool = False, **kwargs: object) -> int:
    return int(getattr(import_module(f'{__package__}.{module_name}'), attr)(tuple(argv) if as_tuple else argv, **kwargs))

def _run_query_shortcut(verb: str, argv: Sequence[str]) -> int:
    return _run_module_entry('query', 'run_query_argv', (*[a for a in argv if a in _QUERY_GLOBAL_FLAGS], verb, *[a for a in argv if a not in _QUERY_GLOBAL_FLAGS]))

def _run_runtime(argv: Sequence[str]) -> int:
    if argv and tuple(argv) != ('--json',): raise SystemExit('usage: nra runtime [--json]')
    print(RuntimeRef.running().manifest.to_json())
    return 0

def _run_from_checkout(argv: Sequence[str]) -> int:
    if not argv: raise SystemExit('usage: nra --from CHECKOUT ARGS...')
    if not ((checkout := Path(argv[0]).resolve()) / __package__ / '__init__.py').is_file(): raise SystemExit(f'nra --from: {checkout} has no {__package__} package')
    os.execv(sys.executable, [sys.executable, '-I', '-c', _RUN_FROM_CHECKOUT, str(checkout), *argv[1:]])

def _run_codemod(argv: Sequence[str]) -> int:
    record_ghost_hit(f"nra:codemod:{(argv[0] if argv and (not argv[0].startswith('-')) else 'help')}", repo='NominalRefactorAdvisor')
    return _run_module_entry('codemod_cli', 'run_codemod_argv', argv, as_tuple=True)

_FAST_SUBCOMMANDS: dict[str, Callable[[Sequence[str]], int]] = {
    'query': lambda argv: _run_module_entry('query', 'run_query_argv', argv, as_tuple=True, use_heavy_run=True),
    'verify': lambda argv: _run_module_entry('verify', 'run_verify_argv', argv),
    'install': lambda argv: _run_module_entry('runtime_install', 'run_install_argv', argv),
    'update': lambda argv: _run_module_entry('runtime_install', 'run_update_argv', argv),
    'bootstrap': lambda argv: _run_module_entry('runtime_install', 'run_bootstrap_argv', argv),
    'publish-skills': lambda argv: _run_module_entry('runtime_install', 'run_publish_skills_argv', argv),
    'runtime': _run_runtime,
    'operation': lambda argv: _run_module_entry('operation_recovery', 'main', argv),
    'sdk': lambda argv: _run_module_entry('sdk', 'run_sdk_argv', argv),
    '--from': _run_from_checkout,
    'boundary': lambda argv: _run_query_shortcut('boundary', argv),
    'impact': lambda argv: _run_query_shortcut('impact', argv),
    'codemod': _run_codemod,
    'fix': lambda argv: _run_module_entry('cli', 'run_fix_argv', argv, as_tuple=True),
}

def _run_full_cli_in_process() -> int:
    cli_module = import_module(f'{__package__}.cli')
    try: return int(cli_module.main(hard_exit_on_deadline=True))
    finally: cli_module.flush_family_sqlite_stores()

def _exec_published_runtime_if_installed(running: RuntimeRef, argv: Sequence[str]) -> None:
    if running.manifest_path.is_file() or not Path(__file__).resolve().is_relative_to(running.root) or (not (layout := RuntimeLayout.default()).current.exists()) or ((published := layout.current_ref()).root == running.root):
        return
    if (launcher := published.script('nra')).is_file(): os.execv(str(launcher), [str(launcher), *argv])

def _take_launcher_refresh_count() -> int:
    if (raw := os.environ.pop(_LAUNCHER_REFRESH_ENV, None)) is None: return 0
    try: return max(0, int(raw))
    except ValueError: return _MAX_LAUNCHER_REFRESHES

def _refresh_published_launcher_on_draining(running: RuntimeRef, argv: Sequence[str], error: CoordinatorDraining, refresh_count: int) -> bool:
    if refresh_count >= _MAX_LAUNCHER_REFRESHES or not Path(__file__).resolve().is_relative_to(running.root): return False
    try: published = error.published_runtime()
    except OSError: return False
    if published.root == running.root or not (launcher := published.script('nra')).is_file(): return False
    print(f'nra: runtime changed from {running.root.name} to {published.root.name} before submission; re-launching through the published nra launcher', file=sys.stderr, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ[_LAUNCHER_REFRESH_ENV] = str(refresh_count + 1)
    os.execv(str(launcher), [str(launcher), *argv])
    return True

def _dispatch_process_main(running: RuntimeRef, raw_argv: tuple[str, ...]) -> int:
    if raw_argv and (runner := _FAST_SUBCOMMANDS.get(raw_argv[0])) is not None:
        if raw_argv[0] not in _NO_DELEGATE_SUBCOMMANDS: _exec_published_runtime_if_installed(running, raw_argv)
        record_ghost_hit(f'nra:cli:{raw_argv[0]}', repo='NominalRefactorAdvisor')
        code = runner(raw_argv[1:])
        sys.stdout.flush()
        sys.stderr.flush()
        raise SystemExit(code)
    _exec_published_runtime_if_installed(running, raw_argv)
    if not _HELP_FLAGS.intersection(raw_argv) and any((token == '--diff-base' or token.startswith('--diff-base=') for token in raw_argv)) and ((thin_code := import_module(f'{__package__}.cli_diff_specs').try_submit_thin_diff_base(raw_argv, fallback=_run_full_cli_in_process)) is not None):
        record_ghost_hit('nra:cli:diff_base', repo='NominalRefactorAdvisor')
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(thin_code)
    return int(import_module(f'{__package__}.cli').process_main())

def process_main() -> int:
    raw_argv = tuple(sys.argv[1:])
    refresh_count = _take_launcher_refresh_count()
    running = RuntimeRef.running()
    try: return _dispatch_process_main(running, raw_argv)
    except CoordinatorDraining as error:
        if _refresh_published_launcher_on_draining(running, raw_argv, error, refresh_count): return 0
        print(f'nra: {error}', file=sys.stderr, flush=True)
        return 1
