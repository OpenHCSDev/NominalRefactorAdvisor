from __future__ import annotations

from nominal_refactor_advisor.audit.gate import (
    Compared,
    Comparison,
    FileCount,
    MeasureCount,
    Site,
)


class _SampleMeasure(Compared):
    @classmethod
    def parts(cls, repo, base, head, changed, root):
        return ()

    @classmethod
    def combine(cls, results, repo, base, head, changed, root):
        return ({}, {})


def test_comparison_report_serializes_dataclass_measure_keys() -> None:
    file_key = FileCount(_SampleMeasure, "tools/example.py")
    total_key = MeasureCount(_SampleMeasure)
    comparison = Comparison(
        root="tools/",
        base_revision="1" * 40,
        head_revision="2" * 40,
        paths=("tools/example.py",),
        base={file_key: 0, total_key: 1},
        head={file_key: 1, total_key: 1},
        introduced={file_key: [12]},
        found={file_key: [Site("tools/example.py", 12)]},
    )
    assert comparison.report() == {
        "root": "tools/",
        "base_revision": "1" * 40,
        "head_revision": "2" * 40,
        "paths": ["tools/example.py"],
        "base": {"_SampleMeasure:tools/example.py": 0, "_SampleMeasure": 1},
        "head": {"_SampleMeasure:tools/example.py": 1, "_SampleMeasure": 1},
        "delta": {"_SampleMeasure:tools/example.py": 1, "_SampleMeasure": 0},
        "introduced": {"_SampleMeasure:tools/example.py": [12]},
        "found": {"_SampleMeasure:tools/example.py": [{"path": "tools/example.py", "line": 12}]},
        "missing": [],
    }
