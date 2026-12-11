"""Original documentation nodes kept separate from executable string references."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
from doctest import DocTestParser

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact


@dataclass(frozen=True)
class ModuleProseDocstrings(ParsedModuleFact):
    """Original Python docstring nodes with no executable doctest examples."""

    constants: frozenset[ast.Constant]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> ModuleProseDocstrings:
        constants: set[ast.Constant] = set()
        parser = DocTestParser()
        for node in ast.walk(parsed_module.module):
            match node:
                case (
                    ast.Module(body=body)
                    | ast.ClassDef(body=body)
                    | ast.FunctionDef(body=body)
                    | ast.AsyncFunctionDef(body=body)
                ):
                    if body:
                        match body[0]:
                            case ast.Expr(value=ast.Constant(value=str() as text) as constant):
                                if not parser.get_examples(text):
                                    constants.add(constant)
        return cls(frozenset(constants))

    def excluding(self, constants: Iterable[ast.Constant]) -> tuple[ast.Constant, ...]:
        """Keep runtime candidates by original node identity, never equal text."""
        return tuple(node for node in constants if node not in self.constants)
