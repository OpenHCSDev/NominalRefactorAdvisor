from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.refactor_frontier import (
    HorizontalUnificationCandidate,
    RefactorPlanFrontier,
    RefactorPlanSlice,
    collect_horizontal_unification_candidates,
    collect_horizontal_unification_candidates_for_root,
)


def test_collect_horizontal_unification_candidates_ranks_by_removable_loc(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "alpha.py").write_text(
        """
class AlphaRunner:
    def __init__(self, timeout: int, retries: int) -> None:
        self.retry_count = retries
        self.retry_limit = timeout

    def execute(self, payload: dict[str, int]) -> int:
        total = 0
        for key, value in sorted(payload.items()):
            if value > 0:
                total += value * 2
        return total

    def reset(self) -> None:
        self.retry_count = 0
""",
        encoding="utf-8",
    )
    (pkg / "beta.py").write_text(
        """
class BetaRunner:
    def __init__(self, timeout: int, retries: int) -> None:
        self.retry_count = retries
        self.retry_limit = timeout

    def execute(self, payload: dict[str, int]) -> int:
        total = 0
        for key, value in sorted(payload.items()):
            if value > 0:
                total += value * 2
        return total

    def reset(self) -> None:
        self.retry_count = 0
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    candidates = collect_horizontal_unification_candidates(index, limit=5)

    assert candidates, "expected at least one horizontal unification candidate"
    locs = [c.estimated_removable_loc for c in candidates]
    assert locs == sorted(locs, reverse=True)
    assert all(c.estimated_removable_loc > 0 for c in candidates)
    assert collect_horizontal_unification_candidates_for_root(tmp_path, limit=3) == candidates[:3]


def test_frontier_markdown_separates_compression_from_hygiene() -> None:
    cand = HorizontalUnificationCandidate(
        kind="parallel_motif",
        title="pkg.alpha.AlphaRunner.execute",
        estimated_removable_loc=42,
        member_count=3,
        command="nra query parallel-paths .",
        detail="convergent_callers (sim=0.91, 3 file(s))",
    )
    hygiene_slice = RefactorPlanSlice(
        slice_id="slice-hygiene",
        plans=(),
        files=("pkg/a.py",),
        certified_mdl_savings=0,
        in_frontier=False,
    )
    frontier = RefactorPlanFrontier(
        slices=(hygiene_slice,),
        total_certified_savings=0,
        frontier_savings=0,
        unification_candidates=(cand,),
    )

    assert frontier.has_high_leverage_moves()
    assert frontier.total_estimated_unification_loc == 42
    assert frontier.compression_slices == ()
    assert frontier.hygiene_slices == (hygiene_slice,)

    md = "\n".join(frontier.markdown_summary_lines())
    assert "Compression / Unification (-LOC)" in md
    assert "~-42 prod LOC" in md
    assert "nra query parallel-paths ." in md
    assert "Hygiene / Re-layering (~0 LOC)" in md
