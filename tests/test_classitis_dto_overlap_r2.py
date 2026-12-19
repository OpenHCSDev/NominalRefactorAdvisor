"""Tests for Classitis Round 2 dto_overlap hoist promotions."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.state_shapes import (
    DtoOverlapCluster,
    dto_overlap_hoist_steps,
    find_dto_overlap_clusters,
)


def test_dto_overlap_narrows_to_non_defaulted_subset_on_positional_order_conflict(
    tmp_path: Path,
) -> None:
    """When a defaulted shared field would precede a retained required positional field,
    narrow to the non-defaulted shared subset instead of dropping the cluster."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models.py").write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class FamilyCacheKey:
    schema: str
    python_version: str
    implementation: str
    family_name: str
    roots: tuple[str, ...] = ()


@dataclass(frozen=True)
class FullCacheKey:
    schema: str
    python_version: str
    implementation: str
    modules: tuple[str, ...]
    roots: tuple[str, ...] = ()
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    clusters = find_dto_overlap_clusters(index)
    steps = dto_overlap_hoist_steps(
        index,
        clusters,
        import_cache={},
        used_names={rec.short_name for rec in index.classes_by_fqn.values()},
    )
    assert len(steps) == 1
    _dto, verb, step = steps[0]
    assert verb == "extract-mixin"
    members = step[step.index("--members") + 1]
    assert members == "implementation,python_version,schema"


def test_dto_overlap_allows_two_field_adopt_mixin_and_three_class_extract_mixin_only(
    tmp_path: Path,
) -> None:
    """Two-field hoists are emitted for pure-owner adopt-mixin (net 0 classes) and
    >=3-class extract-mixin groups, but NOT for 2-class 2-field extract-mixin."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models.py").write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class SpanBase:
    start_line: int
    end_line: int


@dataclass(frozen=True)
class SpanFinding:
    start_line: int
    end_line: int
    message: str


@dataclass(frozen=True)
class PrepA:
    config: str
    signature: str
    detail: int = 1


@dataclass(frozen=True)
class PrepB:
    config: str
    signature: str
    detail: str = "b"


@dataclass(frozen=True)
class PrepC:
    config: str
    signature: str
    detail: float = 3.0


@dataclass(frozen=True)
class PairOne:
    left_id: str
    right_id: str
    note: int = 1


@dataclass(frozen=True)
class PairTwo:
    left_id: str
    right_id: str
    note: str = "two"
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    clusters = list(find_dto_overlap_clusters(index))
    clusters.append(
        DtoOverlapCluster(
            classes=("pkg.models.SpanBase", "pkg.models.SpanFinding"),
            shared_fields=("start_line", "end_line"),
            differing_fields=("message",),
            jaccard=0.67,
            estimated_removable_loc=4,
            location="pkg/models.py",
        )
    )
    steps = dto_overlap_hoist_steps(
        index,
        clusters,
        import_cache={},
        used_names={rec.short_name for rec in index.classes_by_fqn.values()},
    )

    adopt_steps = [
        (verb, step) for _dto, verb, step in steps if "SpanFinding" in " ".join(step)
    ]
    assert len(adopt_steps) == 1
    assert adopt_steps[0][0] == "adopt-mixin"
    assert adopt_steps[0][1][adopt_steps[0][1].index("--drop-member") + 1] == "start_line,end_line"

    prep_steps = [
        (verb, step) for _dto, verb, step in steps if "PrepA" in " ".join(step)
    ]
    assert len(prep_steps) == 1
    assert prep_steps[0][0] == "extract-mixin"
    assert prep_steps[0][1][prep_steps[0][1].index("--members") + 1] == "config,signature"
    assert "--partial" in prep_steps[0][1]

    # 2-class, 2-field extract-mixin (no pure owner) must still be skipped to prevent mixin bloat.
    pair_steps = [step for _dto, _verb, step in steps if "PairOne" in " ".join(step)]
    assert pair_steps == []
