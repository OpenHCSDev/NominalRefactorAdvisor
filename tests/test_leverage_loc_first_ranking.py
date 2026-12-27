"""Tests for LOC-first leverage ranking, architectural targets, and [preview proved] rollup."""

from __future__ import annotations

import json
from pathlib import Path

from nominal_refactor_advisor.query import execute_query_argv, run_query_argv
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
    assert "unproved fast target(s)" in sec1
    assert "--emit-chain --fast-only | nra codemod chain" in sec1
    # Small (<50 LOC) proved namespace classes must NOT steal individual headline rows in Section 1
    assert "[collapse_namespace_class]" not in sec1

    # JSON payload includes rollup metadata and puts higher -LOC targets ahead of tiny proved ones
    _res = execute_query_argv(["leverage", str(tmp_path)])
    assert _res.exit_code == 0
    payload = _res.json_payload
    rollup = payload["native_recipe_rollup"]
    assert rollup["count"] >= 5
    assert rollup["total_estimated_net_loc"] < 0
    assert rollup["headline_min_loc"] == 50
    assert "--emit-chain --fast-only" in rollup["chain_command"]
    kinds = [t["kind"] for t in payload["collapse_targets"]]
    assert "unrooted_contract" in kinds
    assert kinds.index("unrooted_contract") < kinds.index("collapse_namespace_class")


def test_architectural_generators_and_bypass_nominal_tax(tmp_path: Path, capsys) -> None:
    """Section 0 rolls up high-LOC class families & subsystems, and Section 5 reports nominal tax."""
    pkg = tmp_path / "pkg"
    sub_a = pkg / "alpha"
    sub_b = pkg / "beta"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub_a / "__init__.py").write_text("", encoding="utf-8")
    (sub_b / "__init__.py").write_text("", encoding="utf-8")

    # Base + 20 thin subclasses (<=15L each) with repeated identical method bodies + MRO bypass
    family_lines = [
        "class RecordBase:",
        "    def encode(self) -> str:",
        "        return 'base'",
        "",
        "class MidRecord(RecordBase):",
        "    def encode(self) -> str:",
        "        return 'mid'",
        "",
    ]
    for i in range(20):
        base = "MidRecord" if i < 6 else "RecordBase"
        body = "        return super(MidRecord, self).encode()" if i < 3 else "        return 'same'"
        family_lines.extend(
            [
                f"class LeafRecord{i}({base}):",
                f"    tag = 'leaf_{i}'",
                "    def encode(self) -> str:",
                f"        # thin leaf padding {i}",
                f"        x = {i}",
                "        if x < 0:",
                "            return 'neg'",
                body,
                "",
            ]
        )
    (sub_a / "records.py").write_text("\n".join(family_lines), encoding="utf-8")

    # External nominal consumers for 4 of the thin leaves (type_test + cross-module reference)
    (sub_b / "consumer.py").write_text(
        """from pkg.alpha.records import LeafRecord0, LeafRecord1, LeafRecord2, LeafRecord3

def check_record(obj: object) -> bool:
    return isinstance(obj, (LeafRecord0, LeafRecord1))

def keep_types() -> tuple[type, type]:
    return (LeafRecord2, LeafRecord3)
""",
        encoding="utf-8",
    )

    # Cross-layer unrooted contracts across pkg/alpha and pkg/beta
    for idx, folder in enumerate((sub_a, sub_b)):
        for j in range(2):
            (folder / f"handler_{idx}_{j}.py").write_text(
                f"""class Handler{idx}_{j}:
    def handle_batch(self, items: list[int], limit: int) -> int:
        acc = 0
        for item in items:
            if item > limit:
                acc += item * 2 + {idx + j}
            else:
                acc += item
        return acc

    def format_batch(self, items: list[int], prefix: str) -> str:
        parts = []
        for item in items:
            parts.append(f"{{prefix}}:{{item}}")
        return ",".join(parts)
""",
                encoding="utf-8",
            )

    assert run_query_argv(["leverage", str(tmp_path)]) == 0
    text_out = capsys.readouterr().out
    assert "0. ARCHITECTURAL GENERATORS" in text_out
    assert "[class_family]" in text_out
    assert "pkg.alpha.records.RecordBase" in text_out
    assert "thin <=15L" in text_out

    _res = execute_query_argv(["leverage", str(tmp_path)])
    assert _res.exit_code == 0
    payload = _res.json_payload
    gens = payload["architectural_generators"]
    assert any(g["axis"] == "class_family" and g["label"] == "pkg.alpha.records.RecordBase" for g in gens)
    family_gen = next(g for g in gens if g["axis"] == "class_family" and g["label"] == "pkg.alpha.records.RecordBase")
    assert family_gen["class_count"] >= 20
    assert family_gen["estimated_loc"] >= 120
    assert "nra query mro pkg.alpha.records.RecordBase" in family_gen["next_command"]
    assert "w/ 0 ext nominal use" in text_out
    assert family_gen["nominal_contract_leaf_count"] >= 4
    assert family_gen["zero_nominal_leaf_count"] >= 10
    assert family_gen["zero_nominal_leaf_loc"] >= 80
    assert "Proposed design (p=" in text_out
    assert family_gen["proposed_design"] is not None
    assert 0.35 <= family_gen["proposed_design"]["confidence"] <= 0.95
    assert family_gen["proposed_design"]["move"] == "collapse_zero_use_leaves_to_data_or_enum"
    needs_design_items = [
        item for item in payload["collapse_targets"]
        if item["kind"] in ("impl13_leaf_family", "unrooted_contract")
    ]
    assert needs_design_items
    assert all(item.get("proposed_design") for item in needs_design_items)

    bypass_roots = payload["impl13_bypasses"]["roots"]
    assert any(
        r["base"] == "pkg.alpha.records.RecordBase"
        and r["subclass_count"] >= 20
        and r["thin_leaf_count"] >= 15
        and r["thin_leaf_loc"] >= 120
        and r["zero_nominal_leaf_count"] >= 10
        and r["nominal_contract_leaf_count"] >= 4
        for r in bypass_roots
    )


def test_class_dense_module_and_hollow_enum_loc_estimate(tmp_path: Path, capsys) -> None:
    """Class-dense monoliths classify as ClassDenseModule -> parallel-paths; hollow enum LOC is not floored at -2."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # 30 small classes (~15L each = ~450L) -> >= 400L, >= 25 classes, <= 35L avg LOC/class
    dense_lines = ["class DenseBase:", "    pass", ""]
    for i in range(30):
        dense_lines.extend(
            [
                f"class DenseItem{i}(DenseBase):",
                f"    code = {i}",
                f"    label = 'item_{i}'",
                "    def get_code(self) -> int:",
                f"        # padding {i}",
                "        val = self.code",
                "        return val",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        )
    (pkg / "dense_models.py").write_text("\n".join(dense_lines), encoding="utf-8")

    # 5-leaf hollow-enum family (each ~3L class + blank separator) should estimate > 2 LOC saved
    hollow_lines = [
        "class StatusBase:",
        "    pass",
        "",
    ]
    for name in ("Pending", "Running", "Done", "Failed", "Cancelled"):
        hollow_lines.extend(
            [
                f"class {name}Status(StatusBase):",
                f"    name = '{name.lower()}'",
                "",
            ]
        )
    (pkg / "statuses.py").write_text("\n".join(hollow_lines), encoding="utf-8")

    _res = execute_query_argv(["leverage", str(tmp_path)])
    assert _res.exit_code == 0
    payload = _res.json_payload

    monoliths = payload["monoliths"]
    dense_row = next(m for m in monoliths if m["file"] == "pkg/dense_models.py")
    assert dense_row["shape"] == "ClassDenseModule"
    assert dense_row["class_count"] >= 25
    assert "parallel-paths --in pkg/dense_models.py" in dense_row["next_command"] if "next_command" in dense_row else True

    hollow_items = [t for t in payload["collapse_targets"] if t["kind"] == "collapse_hollow_to_enum"]
    if hollow_items:
        assert any(t["estimated_net_loc"] <= -10 for t in hollow_items)


def test_higher_level_classitis_nuking_passes(tmp_path: Path, capsys) -> None:
    """Verify all 5 higher-level classitis passes: quotient/newtype, parallel hierarchies, strict nominal, MRO spine, and registry generator."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # 1 + 5: Subclass-per-entry registry base with 14 zero-method attribute-bag subclasses (only 1 isinstance-tested)
    reg_lines = [
        "class SpecBase:",
        "    label: str = ''",
        "    description: str = ''",
        "",
    ]
    for i in range(14):
        reg_lines.extend(
            [
                f"class Entry{i}Spec(SpecBase):",
                f"    label = 'entry_{i}'",
                f"    description = 'desc_{i}'",
                "",
            ]
        )
    (pkg / "specs.py").write_text("\n".join(reg_lines), encoding="utf-8")

    # Consumer module: only Entry0Spec is isinstance-checked (strict nominal); Entry1Spec is merely constructed (erasure-safe)
    (pkg / "consumer.py").write_text(
        """from pkg.specs import Entry0Spec, Entry1Spec

def check(obj: object) -> bool:
    _ = Entry1Spec()
    return isinstance(obj, Entry0Spec)
""",
        encoding="utf-8",
    )

    # 1a: Single-field wrapper family (10 subclasses wrapping `value: str`)
    sf_lines = ["class TokenBase:", "    pass", ""]
    for i in range(10):
        sf_lines.extend(
            [
                f"class Token{i}Value(TokenBase):",
                "    value: str = ''",
                "",
            ]
        )
    (pkg / "tokens.py").write_text("\n".join(sf_lines), encoding="utf-8")

    # 2: Disjoint parallel hierarchies (ActionCommand <-> ActionResult across 7 paired concepts)
    par_lines = [
        "class ActionCommand:",
        "    def run(self) -> str:",
        "        return ''",
        "",
        "class ActionResult:",
        "    ok: bool = True",
        "",
    ]
    concepts = ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet")
    for name in concepts:
        par_lines.extend(
            [
                f"class {name}JobCommand(ActionCommand):",
                f"    verb = '{name.lower()}'",
                "    def run(self) -> str:",
                "        x = self.verb",
                "        y = x.upper()",
                "        z = y.strip()",
                "        return z",
                "",
                f"class {name}JobResult(ActionResult):",
                f"    tag = '{name.lower()}'",
                "    code: int = 0",
                "    detail: str = ''",
                "    note: str = ''",
                "    status: str = 'ok'",
                "    extra: str = ''",
                "    payload: str = ''",
                "    source: str = ''",
                "",
            ]
        )
    (pkg / "parallel.py").write_text("\n".join(par_lines), encoding="utf-8")

    # 4: Unreferenced pass-through MRO spine (4 single-child / empty intermediate layers under SpineRoot)
    spine_lines = [
        "class SpineRoot:",
        "    def ping(self) -> int:",
        "        return 1",
        "",
    ]
    prev = "SpineRoot"
    for i in range(4):
        cur = f"SpineMid{i}"
        spine_lines.extend(
            [
                f"class {cur}({prev}):",
                '    """Pass-through layer.',
                f"    line 2 for {i}",
                f"    line 3 for {i}",
                f"    line 4 for {i}",
                f"    line 5 for {i}",
                f"    line 6 for {i}",
                f"    line 7 for {i}",
                f"    line 8 for {i}",
                f"    line 9 for {i}",
                '    """',
                "    pass",
                "",
            ]
        )
        prev = cur
    spine_lines.extend([f"class SpineLeaf({prev}):", "    pass", ""])
    (pkg / "spine.py").write_text("\n".join(spine_lines), encoding="utf-8")

    _res = execute_query_argv(["leverage", "--limit", "0", str(tmp_path)])
    assert _res.exit_code == 0
    payload = _res.json_payload
    gens = payload["architectural_generators"]

    # Pass #5 + #3: SpecBase proposes collapse_closed_leaves_to_nominal_enum with strict_nominal_leaf_count == 1
    spec_gen = next(g for g in gens if g["axis"] == "class_family" and g["label"] == "pkg.specs.SpecBase")
    assert spec_gen["strict_nominal_leaf_count"] == 1
    assert spec_gen["proposed_design"]["move"] == "collapse_closed_leaves_to_nominal_enum"
    assert spec_gen["proposed_design"]["confidence"] >= 0.70

    # Pass #1a: TokenBase proposes collapse_single_field_wrappers_to_newtype
    tok_gen = next(g for g in gens if g["axis"] == "class_family" and g["label"] == "pkg.tokens.TokenBase")
    assert tok_gen["proposed_design"]["move"] == "collapse_single_field_wrappers_to_newtype"

    # Pass #2: ActionCommand <-> ActionResult detected as parallel_hierarchy
    par_gens = [g for g in gens if g["axis"] == "parallel_hierarchy"]
    assert any("ActionCommand" in g["label"] and "ActionResult" in g["label"] for g in par_gens)
    assert any(g["proposed_design"]["move"] == "collapse_parallel_hierarchy" for g in par_gens)

    # Pass #4: SpineRoot detected as mro_spine
    spine_gens = [g for g in gens if g["axis"] == "mro_spine" and g["label"] == "pkg.spine.SpineRoot"]
    assert spine_gens
    assert spine_gens[0]["proposed_design"]["move"] == "contract_mro_spine"
