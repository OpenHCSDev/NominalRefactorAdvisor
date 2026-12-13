"""Follow installed NRA main through the existing build and publication owner."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import shlex

from nominal_refactor_advisor.runtime_install import (
    RuntimeBuild, RuntimeBuildSettings, RuntimePublication, _layout_parser,
)
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeWrite


@dataclass(frozen=True)
class RuntimeUpdateOperation(ABC):
    """Every build, activation and updater configuration shares the host writer."""

    layout: RuntimeLayout
    settings: RuntimeBuildSettings

    def run(self) -> int:
        with self.layout.writing() as writer:
            return self.apply(writer)

    @abstractmethod
    def apply(self, writer: RuntimeWrite) -> int: ...


class UpdateRuntime(RuntimeUpdateOperation):
    """One main check/build/activation; failures never move current."""

    def apply(self, writer: RuntimeWrite) -> int:
        previous = self.layout.current_ref()
        result = self.settings.run([
            'git', 'ls-remote', '--exit-code', '--',
            previous.manifest.repository, 'refs/heads/main',
        ], cwd=self.layout.home)
        (line,) = result.splitlines()
        revision, reference = line.split('\t')
        if reference != 'refs/heads/main' or not revision or any(
            character not in '0123456789abcdef' for character in revision
        ):
            raise ValueError(f'Invalid main revision from git: {line!r}')
        if revision == previous.manifest.revision:
            print(f'Runtime unchanged: {revision} at {previous.root}')
            return 0
        self.layout.prune_unreferenced_runtimes(writer)
        build = RuntimeBuild(
            **(asdict(self.settings) | {'revision': revision}),
            layout=self.layout, source=previous.manifest.repository,
        )
        candidate = build.build()
        RuntimePublication(self.layout, candidate, self.settings).publish(writer)
        return 0


class AutomaticRuntimeUpdates(RuntimeUpdateOperation):
    """A user systemd timer; the journal retains failures and current stays usable."""

    interval_seconds = 60

    @property
    def name(self) -> str:
        return f'{self.layout.application_name}-update'

    def unit(self, suffix: str) -> Path:
        return self.layout.updates / f'{self.name}.{suffix}'

    def systemctl(self, *arguments: str | Path) -> None:
        self.settings.run(['systemctl', '--user', *arguments], cwd=self.layout.home)


class EnableAutomaticRuntimeUpdates(AutomaticRuntimeUpdates):
    def apply(self, writer: RuntimeWrite) -> int:
        self.layout.current_ref()
        self.layout.updates.mkdir(parents=True, exist_ok=True)
        command = shlex.join([
            str(self.layout.command('nra')), 'update',
            '--home', str(self.layout.home), '--bin-dir', str(self.layout.launcher_dir),
            '--cache-home', str(self.settings.cache_home),
            '--command-timeout', str(self.settings.command_timeout),
        ]).replace('%', '%%')
        service = (
            '[Unit]\nDescription=Build and activate NRA main when it changes\n'
            '[Service]\nType=oneshot\n'
            f'ExecStart={command}\n'
            'TimeoutStartSec=infinity\nStandardOutput=journal\nStandardError=journal\n'
        )
        timer = (
            '[Unit]\nDescription=Check for NRA main updates\n'
            '[Timer]\nOnBootSec=1s\n'
            f'OnUnitInactiveSec={self.interval_seconds}s\nUnit={self.name}.service\n'
            '[Install]\nWantedBy=timers.target\n'
        )
        for path, content in ((self.unit('service'), service), (self.unit('timer'), timer)):
            temporary = path.with_suffix(f'{path.suffix}.pending')
            temporary.write_text(content, encoding='utf-8')
            temporary.replace(path)
        self.systemctl('link', '--force', self.unit('service'), self.unit('timer'))
        self.systemctl('daemon-reload')
        self.systemctl('enable', '--now', f'{self.name}.timer')
        print(f'Automatic NRA updates enabled; journalctl --user -u {self.name}.service')
        return 0


class DisableAutomaticRuntimeUpdates(AutomaticRuntimeUpdates):
    def apply(self, writer: RuntimeWrite) -> int:
        # Stop future checks, never an in-flight build or an admitted NRA worker.
        self.systemctl('disable', '--now', f'{self.name}.timer')
        return 0


def run_update_argv(argv: Sequence[str]) -> int:
    parser = _layout_parser('Check NRA main and build/activate it without interrupting old work')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--enable', dest='operation', action='store_const', const=EnableAutomaticRuntimeUpdates)
    actions.add_argument('--disable', dest='operation', action='store_const', const=DisableAutomaticRuntimeUpdates)
    parser.set_defaults(operation=UpdateRuntime)
    args = parser.parse_args(argv)
    layout = RuntimeLayout(args.home.expanduser().resolve(), args.bin_dir.expanduser().resolve())
    settings = RuntimeBuildSettings(command_timeout=args.command_timeout, cache_home=args.cache_home)
    return args.operation(layout, settings).run()
