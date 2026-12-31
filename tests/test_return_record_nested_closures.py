"""Regression tests for IntroduceReturnRecordOperation nested closures, memoizer factories, and nested unpacks."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Callable, TypeVar

from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    _build_codemod_parser,
    _execute_codemod_argv,
    _registered_codemod_verbs,
)

_T = TypeVar("_T")


def _run_return_record(argv: list[str]) -> int:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    verb_cls = _registered_codemod_verbs()[args.verb]
    inv = CodemodInvocation(argv=("codemod", *argv), args=args, verb_cls=verb_cls)
    return _execute_codemod_argv.__wrapped__(inv)


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_return_record_rewrites_nested_closure_callers_and_memoizer_factory(tmp_path: Path) -> None:
    kernels = tmp_path / "kernels.py"
    kernels.write_text(
        "from typing import Callable, TypeVar\n\n"
        "_B = TypeVar('_B')\n"
        "_CACHE: dict[str, object] = {}\n\n"
        "def _cached(key: str, builder: Callable[[], _B]) -> _B:\n"
        "    if key not in _CACHE:\n"
        "        _CACHE[key] = builder()\n"
        "    return _CACHE[key]  # type: ignore[return-value]\n\n"
        "def _grid_tensors(scale: float) -> tuple[float, tuple[int, int], str]:\n"
        "    def _build():\n"
        "        return (scale * 0.5, (4, 8), 'ok')\n"
        "    return _cached(f'k:{scale}', _build)\n\n"
        "def compile_outer(scale: float) -> Callable[[], float]:\n"
        "    def _inner_kernel() -> float:\n"
        "        spacing, (nx, ny), tag = _grid_tensors(scale)\n"
        "        return spacing * (nx + ny) if tag == 'ok' else 0.0\n"
        "    return _inner_kernel\n",
        encoding="utf-8",
    )

    rc = _run_return_record(
        [
            "return-record",
            str(kernels),
            "_grid_tensors",
            "GridTensorBundle",
            "--fields",
            "spacing,dims,tag",
            "--binding-name",
            "grid_bundle",
            "--root",
            str(tmp_path),
            "--apply",
        ]
    )
    assert rc == 0
    out = kernels.read_text(encoding="utf-8")
    assert "@dataclass(frozen=True)\nclass GridTensorBundle:" in out
    assert "def _grid_tensors(scale: float) -> GridTensorBundle:" in out
    assert "return GridTensorBundle(spacing=scale * 0.5, dims=(4, 8), tag='ok')" in out
    assert "grid_bundle = _grid_tensors(scale)" in out
    assert "(nx, ny) = grid_bundle.dims" in out or "nx, ny = grid_bundle.dims" in out

    mod = _load_module("kernels_nested_mod", kernels)
    fn = mod.compile_outer(2.0)
    assert fn() == 12.0


def test_return_record_refuses_unhandled_free_function_non_unpack_call(tmp_path: Path) -> None:
    mod_file = tmp_path / "bad_caller.py"
    original = (
        "def pair(x: int) -> tuple[int, int]:\n"
        "    return (x, x + 1)\n\n"
        "def bad_use(x: int) -> object:\n"
        "    return list(pair(x))\n"
    )
    mod_file.write_text(original, encoding="utf-8")
    rc = _run_return_record(
        [
            "return-record",
            str(mod_file),
            "pair",
            "PairRecord",
            "--fields",
            "left,right",
            "--root",
            str(tmp_path),
            "--apply",
        ]
    )
    assert rc != 0
    assert mod_file.read_text(encoding="utf-8") == original


def test_return_record_retains_closure_captured_bindings_and_rewrites_index_subscripts(tmp_path: Path) -> None:
    mod_path = tmp_path / "closure_and_sub.py"
    mod_path.write_text(
        "class TableOwner:\n"
        "    def export_tables(self) -> tuple[int, int, int]:\n"
        "        return (10, 20, 30)\n\n"
        "def build_evaluator(owner: TableOwner) -> int:\n"
        "    a, captured_b, c = owner.export_tables()\n"
        "    def _inner(x: int) -> int:\n"
        "        return x + captured_b\n"
        "    direct_third = owner.export_tables()[2]\n"
        "    return a + _inner(c) + direct_third\n",
        encoding="utf-8",
    )
    rc = _run_return_record(
        [
            "--root",
            str(tmp_path),
            "return-record",
            "--apply",
            "--fields",
            "first,second,third",
            "--binding-name",
            "tables",
            str(mod_path),
            "TableOwner.export_tables",
            "ExportedTables",
        ]
    )
    assert rc == 0
    mod = _load_module("closure_and_sub", mod_path)
    assert mod.build_evaluator(mod.TableOwner()) == 10 + (30 + 20) + 30
    rewritten = mod_path.read_text(encoding="utf-8")
    assert ".third" in rewritten
    assert "captured_b = tables.second" in rewritten


def test_return_record_fails_closed_on_ununpacked_unique_method_call(tmp_path: Path) -> None:
    mod_path = tmp_path / "method_escape.py"
    original = (
        "class Config:\n"
        "    def resolve_bounds(self) -> tuple[int, int]:\n"
        "        return (1, 9)\n\n"
        "def run_pipeline(cfg: Config) -> int:\n"
        "    bounds = cfg.resolve_bounds()\n"
        "    lo, hi = bounds\n"
        "    return hi - lo\n"
    )
    mod_path.write_text(original, encoding="utf-8")
    rc = _run_return_record(
        [
            "--root",
            str(tmp_path),
            "return-record",
            "--apply",
            "--fields",
            "lower,upper",
            str(mod_path),
            "Config.resolve_bounds",
            "SearchBounds",
        ]
    )
    assert rc != 0
    assert mod_path.read_text(encoding="utf-8") == original
