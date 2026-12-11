"""One repository-root argument contract for every query parser."""
from __future__ import annotations

import argparse
from pathlib import Path


class _RootOption(argparse.Action):
    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: object, option_string: str | None = None,
    ) -> None:
        if not isinstance(values, str) or not values:
            raise argparse.ArgumentError(self, 'a repository root must be a path')
        previous = getattr(namespace, self.dest, None)
        if previous is not None and Path(previous).resolve() != Path(values).resolve():
            raise argparse.ArgumentError(self, f'conflicting repository roots: {previous!r} and {values!r}')
        setattr(namespace, self.dest, values)


class QueryRoot:
    """Decode positional/explicit roots once, with no last-option-wins routing."""

    @staticmethod
    def add_option(
        parser: argparse.ArgumentParser, *, dest: str = 'root_override', default: str | None = None,
    ) -> None:
        parser.add_argument(
            '--root', dest=dest, action=_RootOption, default=default,
            metavar='ROOT', help='Repository root (must agree with any positional ROOT)',
        )

    @staticmethod
    def add_positional(parser: argparse.ArgumentParser) -> None:
        parser.add_argument('root', nargs='?', default=None, metavar='ROOT', help='Repository root (default: .)')

    @staticmethod
    def _agree(first: str | None, second: str | None) -> str | None:
        if first == '' or second == '':
            raise ValueError('A repository root must be a nonempty path')
        if first is not None and second is not None and Path(first).resolve() != Path(second).resolve():
            raise ValueError(f'Conflicting repository roots: {first!r} and {second!r}')
        return second if second is not None else first

    @classmethod
    def normalize(cls, args: argparse.Namespace) -> None:
        args.root_override = cls._agree(args.root_before_verb, args.root_override)

    @classmethod
    def resolve(cls, positional: str | None, explicit: str | None) -> Path:
        return Path(cls._agree(positional, explicit) or '.')
