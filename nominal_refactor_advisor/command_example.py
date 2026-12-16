"""Render a shell example from the argument declarations that actually parse it."""
from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import cache
import shlex
from typing import ClassVar


CommandValue = str | int | bool | Sequence[str]


class CommandExamples(ABC):
    command_prefix: ClassVar[tuple[str, ...]]
    verb_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def configure_example_parser(cls, parser: argparse.ArgumentParser) -> None: ...

    @classmethod
    @cache
    def example_parser(cls) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog=shlex.join((*cls.command_prefix, cls.verb_name)), add_help=False,
        )
        cls.configure_example_parser(parser)
        return parser

    @classmethod
    def example_command(cls, **values: CommandValue) -> str:
        return parser_command_render(cls.example_parser(), values)


def _parser_command_words(value: CommandValue) -> list[str]:
    if isinstance(value, (str, int, bool)):
        return [str(value)]
    return list(value)


def parser_command_render(parser: argparse.ArgumentParser, values: Mapping[str, CommandValue]) -> str:
    remaining = dict(values)
    words = shlex.split(parser.prog)
    # argparse owns this foreign schema; no consumer keeps positional order or flag spellings.
    for argument in parser._actions:
        if argument.dest == 'help':
            continue
        value = remaining.pop(argument.dest, None)
        if value is None:
            if not argument.required:
                continue
            value = f'<{argument.dest}>'
        if not argument.option_strings:
            words.extend(_parser_command_words(value))
            continue
        option = next((flag for flag in argument.option_strings if flag.startswith('--')), argument.option_strings[0])
        if argument.nargs == 0:
            if not isinstance(value, bool):
                raise ValueError(f'{argument.dest} is a flag, not a valued argument')
            if value:
                words.append(option)
        elif argument.nargs is None:
            for item in _parser_command_words(value):
                words.extend((option, item))
        else:
            words.append(option)
            words.extend(_parser_command_words(value))
    if remaining:
        raise ValueError(f'{parser.prog}: unknown argument names: {sorted(remaining)}')
    return shlex.join(words)
