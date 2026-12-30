from __future__ import annotations

import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import cast

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    analyze_detector_types,
    parse_python_module_roots,
)
from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.detectors._sibling_steps import SiblingOverrideStepDetector
from nominal_refactor_advisor.heavy_run_client import HeavyRun


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


def test_hoist_sibling_step_intermediate_base_and_multislot_return_call(tmp_path: Path) -> None:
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
                req: dict[str, list[str]],
                xs: list[str],
                descs: list[str],
                block: str,
                *,
                vocab: tuple[str, ...],
                count: int,
            ) -> tuple[object, ...]:
                return (req["name"][0], len(xs), len(descs), block, vocab, count)


        class _AltImageMixin(_ImageGroupBase):
            @classmethod
            def _extract_inputs(cls, req: dict[str, list[str]]) -> tuple[list[str], list[str]]:
                items = list(req["items"])
                return items, [f"alt:{x}" for x in items]


        class FirstImageCompiler(_ImageGroupBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                xs, descs = cls._extract_inputs(req)
                vocab = tuple(sorted(set(xs)))
                block = f"cat:{len(vocab)}"
                return cls._finalize_group(req, xs, descs, block, vocab=vocab, count=len(vocab))


        class AltFirstImageCompiler(_AltImageMixin, FirstImageCompiler):
            pass


        class SecondImageCompiler(_ImageGroupBase):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                xs, descs = cls._extract_inputs(req)
                block = f"reg:{len(xs)}"
                return cls._finalize_group(req, xs, descs, block, vocab=(), count=1)


        class UnrelatedTextCompiler(PairCompiler):
            @classmethod
            def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:
                return ("text", req["name"][0])
        """,
    )

    modules = parse_python_module_roots((tmp_path,))
    findings = analyze_detector_types(
        modules,
        DetectorConfig(),
        detector_types=(SiblingOverrideStepDetector,),
    )
    assert len(findings) == 1
    assert "_ImageGroupBase.compile_pair" in findings[0].summary

    with HeavyRun.entered():
        rc = run_codemod_argv(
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
    assert "def compile_pair(cls, req: dict[str, list[str]]) -> tuple[object, ...]:" in rewritten
    assert "block, vocab, count = cls._compile_pair_step(req, xs, descs)" in rewritten
    assert "return cls._finalize_group(req, xs, descs, block, vocab=vocab, count=count)" in rewritten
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
    assert first_fn(req) == ("demo", 3, 3, "cat:2", ("a", "b"), 2)
    assert alt_fn(req) == ("demo", 3, 3, "cat:2", ("a", "b"), 2)
    assert second_fn(req) == ("demo", 3, 3, "reg:3", (), 1)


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
        rc1 = run_codemod_argv(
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
        rc2 = run_codemod_argv(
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
