"""Shared query flags for real parsers and parser-owned command examples."""
from __future__ import annotations

import argparse


class QueryOptions:
    @staticmethod
    def configure(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
        def default(value: object) -> object:
            return argparse.SUPPRESS if suppress_defaults else value

        parser.add_argument('--include-tests', action='store_true', default=default(False),
                            help='Include tests/ and test_*.py modules in the query index')
        parser.add_argument('--no-cache', action='store_true', default=default(False),
                            help='Bypass the incremental stat-validated disk cache')
        parser.add_argument('--cache-dir', default=default(''), help='Override the query index cache directory')
        parser.add_argument('--json', action='store_true', default=default(False),
                            help='Emit machine-readable JSON instead of compact text')
        parser.add_argument('--with', dest='with_roots', action='append', default=default([]), metavar='ROOT',
                            help="Include this sibling repository for cross-repo uses and parallel-paths / shared-members unification clustering (repeatable)")
        parser.add_argument('--timing', action='store_true', default=default(False),
                            help='Print cache hit/miss counts and load timing to stderr')
