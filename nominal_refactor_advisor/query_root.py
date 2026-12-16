"""One repository-root argument contract for every query parser."""
from __future__ import annotations

import argparse
from pathlib import Path


class _RootOption(argparse.Action):
    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: object, option_string: str | None = None,
    ) -> None:
        text = "" if values is None else str(values)
        if not text:
            raise argparse.ArgumentError(self, 'a repository root must be a path')
        previous = getattr(namespace, self.dest, None)
        if previous is not None and Path(previous).resolve() != Path(text).resolve():
            raise argparse.ArgumentError(self, f'conflicting repository roots: {previous!r} and {text!r}')
        setattr(namespace, self.dest, text)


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
    def has_root(*roots: str | None) -> bool:
        return any(root is not None for root in roots)

    @staticmethod
    def _merge_roots(*roots: str | None) -> str | None:
        present: list[str] = []
        for root in roots:
            if root is None:
                continue
            if not root:
                raise ValueError('A repository root must be a nonempty path')
            present.append(root)
        if not present:
            return None
        chosen = present[0]
        chosen_resolved = Path(chosen).resolve()
        for other in present[1:]:
            if Path(other).resolve() != chosen_resolved:
                raise ValueError(f'Conflicting repository roots: {chosen!r} and {other!r}')
        return present[-1]

    @classmethod
    def normalize(cls, args: argparse.Namespace) -> None:
        args.root_override = cls._merge_roots(args.root_before_verb, args.root_override)

    @classmethod
    def resolve(cls, positional: str | None, explicit: str | None) -> Path:
        return Path(cls._merge_roots(positional, explicit) or '.')

    @staticmethod
    def reject_directory_as_target(verb_name: str, target: str) -> None:
        if target and Path(target).is_dir():
            raise ValueError(
                f"Positional argument {target!r} is a directory, not a `{verb_name}` target; "
                f"pass both target and root: `nra query {verb_name} <TARGET> {target}` "
                f"or `nra query {verb_name} <TARGET> --root {target}` "
                "(or pass `--root .` to query a target with that name)"
            )
