"""`nra query repeated-measurements`: the same pure measurement taken twice on unchanged values.

The rule and its limits are in `repeated_measurement`; this verb runs it over the whole indexed
repository and lists every repeat with the measurement both calls reach, the owner to memoize.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.structure import SubtreeScopedQueryVerb
from nominal_refactor_advisor.repeated_measurement import (
    MeasurementGraph,
    collect_functions,
    repeated_measurements,
)


class RepeatedMeasurementsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "repeated-measurements"
    help_text = (
        "Pure measurements (inference-mode forward passes) reached twice in one function on the "
        "same unchanged arguments, each with the measurement to memoize"
    )

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        graph = MeasurementGraph(
            collect_functions(
                (
                    index.relpath(module.source_path),
                    module.import_name,
                    ast.parse(Path(module.source_path).read_text()),
                )
                for module in index.modules
            )
        )
        repeats = [
            repeat for repeat in repeated_measurements(graph) if cls.in_scope(args, repeat.file)
        ]
        measurements = sorted(q for q, reached in graph.reaches.items() if reached == {q})
        lines = [
            cls.heading(index, args)
            + f": {len(repeats)} repeat(s); {len(measurements)} measurement(s), "
            f"{len(graph.reaches)} function(s) reaching one",
            *(f"  {repeat.file}:{repeat.second.line}  {repeat.summary}" for repeat in repeats),
            "  measurements: " + (", ".join(measurements) or "(none)"),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "measurements": measurements,
                "repeats": [
                    {
                        "file": repeat.file,
                        "function": repeat.function,
                        "arguments": repeat.argument,
                        "first": repeat.first.line,
                        "second": repeat.second.line,
                        "measurements": list(repeat.measurements),
                    }
                    for repeat in repeats
                ],
            },
        )
