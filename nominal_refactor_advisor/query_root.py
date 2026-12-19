"""One repository-root argument contract for every query parser."""
from __future__ import annotations

import argparse
from pathlib import Path

from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory


class _RootOption(argparse.Action):
    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: object, option_string: str | None = None,
    ) -> None:
        text = "" if values is None else str(values)
        if not text:
            raise argparse.ArgumentError(self, 'a repository root must be a path')
        previous = getattr(namespace, self.dest, None)
        if previous is not None and (
            ExecutionWorkingDirectory.resolve(previous).resolve()
            != ExecutionWorkingDirectory.resolve(text).resolve()
        ):
            raise argparse.ArgumentError(self, f'conflicting repository roots: {previous!r} and {text!r}')
        setattr(namespace, self.dest, text)


def add_option(
    parser: argparse.ArgumentParser, *, dest: str = 'root_override', default: str | None = None,
) -> None:
    parser.add_argument(
        '--root', dest=dest, action=_RootOption, default=default,
        metavar='ROOT', help='Repository root (must agree with any positional ROOT)',
    )

def add_positional(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('root', nargs='?', default=None, metavar='ROOT', help='Repository root (default: .)')

def has_root(*roots: str | None) -> bool:
    return any(root is not None for root in roots)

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
    chosen_resolved = ExecutionWorkingDirectory.resolve(chosen).resolve()
    for other in present[1:]:
        if ExecutionWorkingDirectory.resolve(other).resolve() != chosen_resolved:
            raise ValueError(f'Conflicting repository roots: {chosen!r} and {other!r}')
    return present[-1]

def normalize(args: argparse.Namespace) -> None:
    args.root_override = _merge_roots(args.root_before_verb, args.root_override)

def resolve(positional: str | None, explicit: str | None) -> Path:
    return ExecutionWorkingDirectory.resolve(_merge_roots(positional, explicit) or '.')

def is_directory(path: str) -> bool:
    return bool(path) and ExecutionWorkingDirectory.resolve(path).is_dir()

def is_file(path: str) -> bool:
    return bool(path) and ExecutionWorkingDirectory.resolve(path).is_file()

def reject_directory_as_target(verb_name: str, target: str) -> None:
    if is_directory(target):
        raise ValueError(
            f"Positional argument {target!r} is a directory, not a `{verb_name}` target; "
            f"pass both target and root: `nra query {verb_name} <TARGET> {target}` "
            f"or `nra query {verb_name} <TARGET> --root {target}` "
            "(or pass `--root .` to query a target with that name)"
        )
