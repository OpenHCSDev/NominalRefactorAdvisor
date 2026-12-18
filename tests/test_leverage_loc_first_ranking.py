"""Tests for LOC-first leverage ranking, architectural targets, and [preview proved] rollup."""

from __future__ import annotations

import json
from pathlib import Path

from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.query_verbs.leverage import NetNegativeCollapseItem


def test_rank_key_weights_net_loc_first_with_cls_tiebreaker() -> None:
    high_loc_design = NetNegativeCollapseItem(
        location="pkg/a.py:1",
        estimated_net_loc=-180,
        net_classes=0,
        kind="motif",
        title="big_motif",
        detail="multi-file motif",
        next_command="nra query parallel-paths .",
        executable=False,
    )
    tiny_proved_class = NetNegativeCollapseItem(
        location="pkg/b.py:1",
        estimated_net_loc=-2,
        net_classes=-1,
        kind="collapse_hollow_to_enum",
        title="TinyEnum",
        detail="hollow enum",
        next_command="nra codemod collapse-hollow-to-enum pkg/b.py TinyEnum",
        executable=True,
    )
    same_loc_more_cls = NetNegativeCollapseItem(
        location="pkg/c.py:1",
        estimated_net_loc=-40,
        net_classes=-3,
        kind="collapse_mixin",
        title="ThreeClasses",
        detail="mixin",
        next_command="nra codemod collapse-mixin pkg/c.py ThreeClasses",
        executable=True,
    )
    same_loc_fewer_cls = NetNegativeCollapseItem(
        location="pkg/d.py:1",
        estimated_net_loc=-40,
        net_classes=-1,
        kind="collapse_mixin",
        title="OneClass",
        detail="mixin",
        next_command="nra codemod collapse-mixin pkg/d.py OneClass",
        executable=True,
    )
    ranked = sorted(
        [tiny_proved_class, same_loc_fewer_cls, high_loc_design, same_loc_more_cls],
        key=NetNegativeCollapseItem.rank_key,
    )
    assert [item.title for item in ranked] == [
        "big_motif",
        "ThreeClasses",
        "OneClass",
        "TinyEnum",
    ]


def test_leverage_report_puts_design_targets_first_and_rolls_up_small_proved_targets(
    tmp_path: Path,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("\n".join(f"from .ns_{i} import use_{i}" for i in range(5)) + "\n", encoding="utf-8")

    # Small [preview proved] namespace classes (~-4 LOC each) that used to crowd out headline slots
    for i in range(5):
        (pkg / f"ns_{i}.py").write_text(
            f"""class Helper{i}:
    @staticmethod
    def step(x: int) -> int:
        return x + {i}

def use_{i}(v: int) -> int:
    return Helper{i}.step(v)
""",
            encoding="utf-8",
        )

    # Unrooted contract across 3 disjoint classes in 3 modules
    for i in range(3):
        (pkg / f"worker_{i}.py").write_text(
            f"""class Worker{i}:
    def execute(self, payload: dict[str, int], retries: int) -> int:
        total = 0
        for key, value in payload.items():
            if value > retries:
                total += value + {i}
        return total
""",
            encoding="utf-8",
        )

    assert run_query_argv(["leverage", str(tmp_path)]) == 0
    text_out = capsys.readouterr().out
    sec1_start = text_out.index("1. NET-NEGATIVE COLLAPSE TARGETS")
    sec2_start = text_out.index("2. IMPL-1/2/3 DISPATCH SWITCHES")
    sec1 = text_out[sec1_start:sec2_start]

    assert "[needs design] [unrooted_contract]" in sec1
    assert "preview-proved fast target(s)" in sec1
    assert "--emit-chain --fast-only | nra codemod chain" in sec1
    # Small (<50 LOC) proved namespace classes must NOT steal individual headline rows in Section 1
    assert "[collapse_namespace_class]" not in sec1

    # JSON payload includes rollup metadata and puts higher -LOC targets ahead of tiny proved ones
    assert run_query_argv(["leverage", "--json", str(tmp_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    rollup = payload["preview_proved_rollup"]
    assert rollup["count"] >= 5
    assert rollup["total_estimated_net_loc"] < 0
    assert rollup["headline_min_loc"] == 50
    assert "--emit-chain --fast-only" in rollup["chain_command"]
    kinds = [t["kind"] for t in payload["collapse_targets"]]
    assert "unrooted_contract" in kinds
    assert kinds.index("unrooted_contract") < kinds.index("collapse_namespace_class")
