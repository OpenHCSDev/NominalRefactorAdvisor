from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import textwrap
from typing import cast

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    analyze_detector_types,
    parse_python_module_roots,
)
from nominal_refactor_advisor.codemod_cli import run_codemod_argv

def _run_codemod_in_process(argv: list[str]) -> int:
    with HeavyRun.entered():
        return run_codemod_argv(argv)
from nominal_refactor_advisor.detectors._sibling_steps import SiblingOverrideStepDetector
from nominal_refactor_advisor.heavy_run_client import HeavyRun


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")


def test_intermediate_base_hoist_sibling_step_compresses_and_rejects_negative_mdl_bloat(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "pkg" / "__init__.py", "")
    mod = tmp_path / "pkg" / "compilers.py"
    _write(
        mod,
        """
        from abc import ABC, abstractmethod


        class PairCompiler(ABC):
            @classmethod
            @abstractmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                raise NotImplementedError


        class _ImageGroupBase(PairCompiler):
            @classmethod
            def _extract_inputs(cls, req: dict[str, list[str]]) -> tuple[list[str], list[str]]:
                items = list(req["items"])
                return items, [f"d:{x}" for x in items]

            @classmethod
            def _finalize_group(
                cls,
                tag: str,
                xs: list[str],
                descs: list[str],
                payload: object,
            ) -> tuple[object, ...]:
                return (tag, len(xs), len(descs), payload)


        class _AltImageMixin(_ImageGroupBase):
            @classmethod
            def _extract_inputs(cls, req: dict[str, list[str]]) -> tuple[list[str], list[str]]:
                items = list(req["items"])
                return items, [f"alt:{x}" for x in items]


        class FirstImageCompiler(_ImageGroupBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                if "name" not in req or not req["name"]:
                    raise ValueError("missing name")
                tag = req["name"][0].strip()
                xs, descs = cls._extract_inputs(req)
                if not xs:
                    raise ValueError("empty items")
                vocab = tuple(sorted(set(xs)))
                payload: object = ("cat", vocab, len(vocab))
                out = cls._finalize_group(tag, xs, descs, payload)
                return out


        class AltFirstImageCompiler(_AltImageMixin, FirstImageCompiler):
            pass


        class SecondImageCompiler(_ImageGroupBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                if "name" not in req or not req["name"]:
                    raise ValueError("missing name")
                tag = req["name"][0].strip()
                xs, descs = cls._extract_inputs(req)
                if not xs:
                    raise ValueError("empty items")
                payload: object = ("reg", len(xs))
                out = cls._finalize_group(tag, xs, descs, payload)
                return out


        class ThirdImageCompiler(_ImageGroupBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                if "name" not in req or not req["name"]:
                    raise ValueError("missing name")
                tag = req["name"][0].strip()
                xs, descs = cls._extract_inputs(req)
                if not xs:
                    raise ValueError("empty items")
                payload: object = ("multi", tuple(descs))
                out = cls._finalize_group(tag, xs, descs, payload)
                return out


        class _TinyIntermediateBase(PairCompiler):
            @classmethod
            def _wrap(cls, tag: str, mode: str) -> tuple[object, ...]:
                return (tag, mode)


        class TinyA(_TinyIntermediateBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                return cls._wrap(req["name"][0], mode="a")


        class TinyB(_TinyIntermediateBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                return cls._wrap(req["name"][0], mode="b")


        class UnrelatedTextCompiler(PairCompiler):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                return ("text", req["name"][0])
        """,
    )

    before_lines = len(mod.read_text(encoding="utf-8").splitlines())
    modules = parse_python_module_roots((tmp_path,))
    findings = analyze_detector_types(
        modules,
        DetectorConfig(),
        detector_types=(SiblingOverrideStepDetector,),
    )
    summaries = [f.summary for f in findings]
    assert any("_ImageGroupBase.compile_pair" in s for s in summaries)
    assert not any("_TinyIntermediateBase.compile_pair" in s for s in summaries)

    with HeavyRun.entered():
        rc_tiny = _run_codemod_in_process(
            [
                "hoist-sibling-step",
                "--root",
                str(tmp_path),
                "--apply",
                str(mod),
                "_TinyIntermediateBase",
                "compile_pair",
            ]
        )
        assert rc_tiny != 0
        rc = _run_codemod_in_process(
            [
                "hoist-sibling-step",
                "--root",
                str(tmp_path),
                "--apply",
                str(mod),
                "_ImageGroupBase",
                "compile_pair",
            ]
        )
    assert rc == 0
    rewritten = mod.read_text(encoding="utf-8")
    after_lines = len(rewritten.splitlines())
    assert after_lines < before_lines, f"expected strict LOC reduction, got {before_lines} -> {after_lines}"
    ns: dict[str, object] = {}
    exec(compile(rewritten, str(mod), "exec"), ns)
    req = {"name": ["demo"], "items": ["b", "a", "b"]}
    first_fn = cast(
        Callable[[dict[str, list[str]]], tuple[object, ...]],
        getattr(ns["FirstImageCompiler"], "compile_pair"),
    )
    alt_fn = cast(
        Callable[[dict[str, list[str]]], tuple[object, ...]],
        getattr(ns["AltFirstImageCompiler"], "compile_pair"),
    )
    second_fn = cast(
        Callable[[dict[str, list[str]]], tuple[object, ...]],
        getattr(ns["SecondImageCompiler"], "compile_pair"),
    )
    third_fn = cast(
        Callable[[dict[str, list[str]]], tuple[object, ...]],
        getattr(ns["ThirdImageCompiler"], "compile_pair"),
    )
    assert first_fn(req) == ("demo", 3, 3, ("cat", ("a", "b"), 2))
    assert alt_fn(req) == ("demo", 3, 3, ("cat", ("a", "b"), 2))
    assert second_fn(req) == ("demo", 3, 3, ("reg", 3))
    assert third_fn(req) == ("demo", 3, 3, ("multi", ("d:b", "d:a", "d:b")))


def test_push_type_switch_handles_dunder_class_and_declared_name_tag_cover_and_narrowing_alias(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "pkg" / "__init__.py", "")
    mod = tmp_path / "pkg" / "blocks.py"
    ignore_marker = "# " + "type: ignore[assignment]"
    dunder_cls_attr = "." + "__class__"
    _write(
        mod,
        f"""
        from abc import ABC
        from typing import ClassVar


        class BaseBlock(ABC):
            declared_name: ClassVar[str] = ""


        class DirectBlock(BaseBlock):
            pass


        class GridBlock(DirectBlock):
            declared_name: ClassVar[str] = "grid_sup"

            def build_direct(self, dim: int) -> str:
                return f"grid:{{dim}}"


        class TableBlock(DirectBlock):
            declared_name: ClassVar[str] = "table_sup"

            def build_direct(self, dim: int) -> str:
                return f"table:{{dim}}"


        class PretrainedBlock(BaseBlock):
            declared_name: ClassVar[str] = "seq_sup"

            def build_pretrained(self, backbone: str) -> str:
                return f"seq:{{backbone}}"


        def compile_from_tag(block: BaseBlock, dim: int, backbone: str) -> str:
            kind = str(block.declared_name)
            if kind in ("grid_sup", "table_sup"):
                narrow_direct: DirectBlock = block  {ignore_marker}
                out = narrow_direct.build_direct(dim)
            else:
                narrow_pt: PretrainedBlock = block  {ignore_marker}
                out = narrow_pt.build_pretrained(backbone)
            return f"ok:{{out}}"


        def describe_by_dunder_class(block: BaseBlock) -> str:
            cls = block{dunder_cls_attr}
            if cls in (GridBlock, TableBlock):
                return "direct"
            return "pretrained"
        """,
    )

    tag_if_line = next(
        i
        for i, ln in enumerate(mod.read_text(encoding="utf-8").splitlines(), 1)
        if 'if kind in ("grid_sup", "table_sup"):' in ln
    )
    with HeavyRun.entered():
        rc1 = _run_codemod_in_process(
            [
                "push-type-switch",
                "--root",
                str(tmp_path),
                "--apply",
                str(mod),
                "compile_from_tag",
                str(tag_if_line),
                "--method",
                "compile_backend",
            ]
        )
    assert rc1 == 0

    rewritten1 = mod.read_text(encoding="utf-8")
    assert ignore_marker not in rewritten1
    assert "kind = str(block.declared_name)" not in rewritten1
    assert "block.compile_backend(" in rewritten1
    assert rewritten1.count("def compile_backend(") == 2

    lines = rewritten1.splitlines()
    cls_if_line = next(i for i, ln in enumerate(lines, 1) if "if cls in (GridBlock, TableBlock):" in ln)
    with HeavyRun.entered():
        rc2 = _run_codemod_in_process(
            [
                "push-type-switch",
                "--root",
                str(tmp_path),
                "--apply",
                str(mod),
                "describe_by_dunder_class",
                str(cls_if_line),
                "--method",
                "family_role",
            ]
        )
    assert rc2 == 0
    rewritten2 = mod.read_text(encoding="utf-8")
    assert dunder_cls_attr not in rewritten2
    ns: dict[str, object] = {}
    exec(compile(rewritten2, str(mod), "exec"), ns)
    grid_ctor = cast(Callable[[], object], ns["GridBlock"])
    table_ctor = cast(Callable[[], object], ns["TableBlock"])
    pretrained_ctor = cast(Callable[[], object], ns["PretrainedBlock"])
    compile_fn = cast(Callable[[object, int, str], str], ns["compile_from_tag"])
    describe_fn = cast(Callable[[object], str], ns["describe_by_dunder_class"])
    g = grid_ctor()
    t = table_ctor()
    p = pretrained_ctor()
    assert compile_fn(g, 16, "bb") == "ok:grid:16"
    assert compile_fn(t, 32, "bb") == "ok:table:32"
    assert compile_fn(p, 16, "llama") == "ok:seq:llama"
    assert describe_fn(g) == "direct"
    assert describe_fn(p) == "pretrained"


def test_hoist_sibling_step_admits_two_sibling_multiline_intermediate_base_when_mdl_compresses(tmp_path: Path) -> None:
    mod = tmp_path / "multiline_two_sibling.py"
    source = """from abc import ABC, abstractmethod


class PairCompiler(ABC):
    @abstractmethod
    def compile_pair(self, rows: list[int]) -> dict[str, object]:
        raise NotImplementedError


class _MultilineIntermediateCompiler(PairCompiler):
    def _finalize_bundle(
        self,
        payload: object,
        *,
        rows: list[int],
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        num_workers: int,
        pin_memory: bool,
    ) -> dict[str, object]:
        return {
            "payload": payload,
            "rows": rows,
            "bs": batch_size,
            "shuffle": shuffle,
            "drop_last": drop_last,
            "workers": num_workers,
            "pin": pin_memory,
        }


class AlphaCompiler(_MultilineIntermediateCompiler):
    def compile_pair(self, rows: list[int]) -> dict[str, object]:
        payload = ("alpha", len(rows))
        return self._finalize_bundle(
            payload,
            rows=rows,
            batch_size=32,
            shuffle=True,
            drop_last=False,
            num_workers=4,
            pin_memory=True,
        )


class BetaCompiler(_MultilineIntermediateCompiler):
    def compile_pair(self, rows: list[int]) -> dict[str, object]:
        payload = ("beta", sum(rows))
        return self._finalize_bundle(
            payload,
            rows=rows,
            batch_size=32,
            shuffle=True,
            drop_last=False,
            num_workers=4,
            pin_memory=True,
        )
"""
    mod.write_text(source, encoding="utf-8")
    before_lines = len(source.splitlines())
    rc = _run_codemod_in_process(
        ["hoist-sibling-step", "--root", str(tmp_path), "--apply", str(mod), "_MultilineIntermediateCompiler", "compile_pair"]
    )
    assert rc == 0
    rewritten = mod.read_text(encoding="utf-8")
    after_lines = len(rewritten.splitlines())
    assert after_lines < before_lines
    ns: dict[str, object] = {}
    exec(compile(rewritten, str(mod), "exec"), ns)
    alpha = ns["AlphaCompiler"]()  # type: ignore[operator]
    beta = ns["BetaCompiler"]()  # type: ignore[operator]
    assert alpha.compile_pair([1, 2, 3])["payload"] == ("alpha", 3)
    assert beta.compile_pair([1, 2, 3])["payload"] == ("beta", 6)


def test_trailing_call_chain_hoist_with_branch_prep_commuted_step_and_partial(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "pkg" / "__init__.py", "")
    mod = tmp_path / "pkg" / "chain_compilers.py"
    source = """
from abc import ABC, abstractmethod


def build_csv_block(
    rows: list[str],
    *,
    cat_cols: tuple[str, ...],
    cont_cols: tuple[str, ...],
    y_col: str,
    normalize: bool,
    delimiter: str = ",",
) -> dict[str, object]:
    return {
        "kind": "csv",
        "rows": rows,
        "cat_cols": cat_cols,
        "cont_cols": cont_cols,
        "y_col": y_col,
        "normalize": normalize,
        "delimiter": delimiter,
    }


def build_frame_block(
    rows: list[str],
    *,
    cat_cols: tuple[str, ...],
    cont_cols: tuple[str, ...],
    y_col: str,
    normalize: bool,
) -> dict[str, object]:
    return {
        "kind": "frame",
        "rows": rows,
        "cat_cols": cat_cols,
        "cont_cols": cont_cols,
        "y_col": y_col,
        "normalize": normalize,
    }


class PairCompiler(ABC):
    @classmethod
    @abstractmethod
    def compile_pair(cls, raw_rows: list[str], *, y_col: str) -> dict[str, object]:
        raise NotImplementedError


class _TabularPairBase(PairCompiler):
    @classmethod
    def _resolve_columns(cls, rows: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return (("cat_a",), ("cont_x",))

    @classmethod
    def _finalize_bundle(
        cls,
        block: dict[str, object],
        *,
        rows: list[str],
        batch_size: int,
        shuffle: bool,
        num_workers: int,
    ) -> dict[str, object]:
        return {
            "block": block,
            "count": len(rows),
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
        }


class CsvTabularCompiler(_TabularPairBase):
    @classmethod
    def compile_pair(cls, raw_rows: list[str], *, y_col: str) -> dict[str, object]:
        if not raw_rows:
            raise ValueError("empty")
        else:
            rows = [r.strip() for r in raw_rows]
        cat_cols, cont_cols = cls._resolve_columns(rows)
        delim = ";"
        block = build_csv_block(
            rows,
            cat_cols=cat_cols,
            cont_cols=cont_cols,
            y_col=y_col,
            normalize=True,
            delimiter=delim,
        )
        return cls._finalize_bundle(
            block,
            rows=rows,
            batch_size=32,
            shuffle=True,
            num_workers=2,
        )


class FrameTabularCompiler(_TabularPairBase):
    @classmethod
    def compile_pair(cls, raw_rows: list[str], *, y_col: str) -> dict[str, object]:
        if not raw_rows:
            rows = ["fallback"]
        else:
            rows = list(raw_rows)
        cat_cols, cont_cols = cls._resolve_columns(rows)
        block = build_frame_block(
            rows,
            cat_cols=cat_cols,
            cont_cols=cont_cols,
            y_col=y_col,
            normalize=True,
        )
        return cls._finalize_bundle(
            block,
            rows=rows,
            batch_size=32,
            shuffle=True,
            num_workers=2,
        )
"""
    _write(mod, source)
    before_lines = len(mod.read_text(encoding="utf-8").splitlines())
    rc = _run_codemod_in_process(
        ["hoist-sibling-step", "--root", str(tmp_path), "--apply", str(mod), "_TabularPairBase", "compile_pair"]
    )
    assert rc == 0
    rewritten = mod.read_text(encoding="utf-8")
    after_lines = len(rewritten.splitlines())
    assert after_lines < before_lines
    assert "from functools import partial" in rewritten
    ns: dict[str, object] = {}
    exec(compile(rewritten, str(mod), "exec"), ns)
    csv_cls = ns["CsvTabularCompiler"]
    frame_cls = ns["FrameTabularCompiler"]
    csv_out = csv_cls.compile_pair([" a ", " b "], y_col="target")  # type: ignore[attr-defined]
    frame_out = frame_cls.compile_pair([], y_col="target")  # type: ignore[attr-defined]
    assert csv_out["block"]["delimiter"] == ";"  # type: ignore[index]
    assert csv_out["block"]["rows"] == ["a", "b"]  # type: ignore[index]
    assert frame_out["block"]["rows"] == ["fallback"]  # type: ignore[index]


def test_pseudo_abstract_method_synthesizer_enforces_abc_and_preserves_outer_decorators(
    tmp_path: Path,
) -> None:
    from nominal_refactor_advisor.cli import run_fix_argv

    _write(tmp_path / "pkg" / "__init__.py", "")
    mod = tmp_path / "pkg" / "contracts.py"
    _write(
        mod,
        """
        class LearnerAdapter:
            def fit(self, epochs: int) -> None:
                'Run fit loop.'
                raise NotImplementedError("override fit")

            @classmethod
            def default_name(cls) -> str:
                raise NotImplementedError

            @property
            def metric_key(self) -> str:
                raise NotImplementedError()
        """,
    )
    with HeavyRun.entered():
        rc = run_fix_argv(("--frontier", "--apply", str(tmp_path)))
    assert rc == 0
    rewritten = mod.read_text(encoding="utf-8")
    assert "from abc import ABC, abstractmethod" in rewritten
    assert "class LearnerAdapter(ABC):" in rewritten
    assert "@classmethod\n    @abstractmethod\n    def default_name" in rewritten
    assert "@property\n    @abstractmethod\n    def metric_key" in rewritten
    ns: dict[str, object] = {}
    exec(compile(rewritten, str(mod), "exec"), ns)
    adapter_cls = ns["LearnerAdapter"]
    try:
        adapter_cls()  # type: ignore[operator]
        raised = False
    except TypeError:
        raised = True
    assert raised


def test_literal_dispatch_over_existing_classvar_family_synthesizes_zero_pick_push(
    tmp_path: Path,
) -> None:
    from nominal_refactor_advisor.analysis import DetectorConfig, analyze_modules
    from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluator

    _write(tmp_path / "pkg" / "__init__.py", "")
    mod = tmp_path / "pkg" / "modes.py"
    _write(
        mod,
        """
        from typing import ClassVar


        class SensorMode:
            kind: ClassVar[str] = ""


        class RgbSensorMode(SensorMode):
            kind: ClassVar[str] = "rgb"


        class MonoSensorMode(SensorMode):
            kind: ClassVar[str] = "mono"


        class DepthSensorMode(SensorMode):
            kind: ClassVar[str] = "depth"


        def describe_mode(mode: SensorMode) -> int:
            if mode.kind == "rgb":
                return 3
            if mode.kind == "mono":
                return 1
            if mode.kind == "depth":
                return 4
            return 0
        """,
    )
    with HeavyRun.entered():
        modules = parse_python_module_roots((tmp_path,))
        snapshot = CodemodSourceSnapshot.from_modules(modules)
        report = analyze_modules(modules, DetectorConfig())
        lit_findings = [f for f in report if f.detector_id == "string_kind_dispatch"]
        assert lit_findings
        evaluator = FindingRecipeEvaluator.for_finding(lit_findings[0])
        assert evaluator is not None
        evaluation = evaluator.evaluate_recipe_for_finding(lit_findings[0], snapshot)
        assert evaluation.candidate_recipes, f"Expected zero-pick candidate, got {evaluation.rejection_reason}"
