"""Architectural and regression tests for the incremental codemod wave engine."""

from __future__ import annotations

import builtins
import gc
from pathlib import Path
from typing import cast
import weakref

import pytest

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.class_index import CompactIndexedClass, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_mro import DeclarationMroType
from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
from nominal_refactor_advisor.codemod_call_binding import ChangedCallBindingProof
from nominal_refactor_advisor.codemod_cli import (
    ChainCodemodVerb,
    _build_codemod_parser,
    run_codemod_argv,
    snapshot_from_paths,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb


def test_synthetic_dynamic_class_defs_ast_memoization_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "dyn.py").write_text(
        "from metaclass_registry import declare_record\n"
        "Item = declare_record('Item', __name__, (('x', 'int'), ('y', 'str')))\n",
        encoding="utf-8",
    )
    parsed = parse_python_modules(tmp_path)
    mod = parsed.modules[0]
    stmt = mod.module.body[1]

    first = _synthetic_dynamic_class_defs(stmt)
    assert len(first) == 1
    assert first[0].name == "Item"

    real_compile = builtins.compile
    compile_calls = 0

    def counting_compile(*args: object, **kwargs: object) -> object:
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "compile", counting_compile)
    second = _synthetic_dynamic_class_defs(stmt)
    assert second is first
    assert compile_calls == 0

    mod.release_transient_ast_caches()
    assert "module" not in mod.__dict__
    monkeypatch.setattr(builtins, "compile", real_compile)
    third = _synthetic_dynamic_class_defs(mod.module.body[1])
    assert len(third) == 1 and third[0].name == "Item"


def test_overlap_projection_identity_token_splicing_and_incremental_verdicts(tmp_path: Path) -> None:
    mod_a = tmp_path / "a.py"
    mod_b = tmp_path / "b.py"
    mod_c = tmp_path / "c.py"
    mod_a.write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class AlphaBox:\n"
        "    value: int\n",
        encoding="utf-8",
    )
    mod_b.write_text(
        "from a import AlphaBox\n"
        "class BetaWorker:\n"
        "    def run(self, box: AlphaBox) -> int:\n"
        "        return box.value\n",
        encoding="utf-8",
    )
    mod_c.write_text(
        "UNIQUE_GAMMA_TOKEN = 42\n"
        "class GammaLeaf:\n"
        "    tag: str = 'gamma'\n",
        encoding="utf-8",
    )
    new_a_src = (
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class AlphaBox:\n"
        "    value: int\n"
        "    extra: int = 0\n"
        "ADDED_ALPHA_TOKEN = 99\n"
    )

    def _build_child_and_parent_weakref() -> tuple[
        CodemodSourceSnapshot, weakref.ReferenceType[CodemodSourceSnapshot]
    ]:
        snap = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
        raw_before = {
            p.file_path: p
            for p in CompactModuleClassProjectionFamily.collect_raw_overlap_modules(snap.parsed_modules)
        }
        verdicts_before = snap.class_overlap_verdicts
        gamma_inert_before = verdicts_before.inert("c.GammaLeaf")
        alpha_inert_before = verdicts_before.inert("a.AlphaBox")
        for sym in snap.overlap_class_index.classes_by_symbol:
            _ = verdicts_before.inert(sym)
        _ = verdicts_before.uses
        assert any(m.file_path == str(mod_c) for m in snap.modules_by_identifier_token["UNIQUE_GAMMA_TOKEN"])

        built_child = snap.with_virtual_sources({str(mod_a): new_a_src})
        raw_after = {
            p.file_path: p
            for p in CompactModuleClassProjectionFamily.collect_raw_overlap_modules(built_child.parsed_modules)
        }

        # Unchanged ParsedModules retain exact raw overlap projection object identity
        assert raw_after[str(mod_b)] is raw_before[str(mod_b)]
        assert raw_after[str(mod_c)] is raw_before[str(mod_c)]

        # Unchanged class reuses exact parent DeclarationMroType instance; changed class rebuilds
        assert built_child.class_overlap_verdicts.inert("c.GammaLeaf") is gamma_inert_before
        assert built_child.class_overlap_verdicts.inert("a.AlphaBox") is not alpha_inert_before
        return built_child, weakref.ref(snap)

    child, parent_ref = _build_child_and_parent_weakref()

    # Incremental identifier token splicing handles modified and deleted modules accurately
    assert [m.file_path for m in child.modules_by_identifier_token["ADDED_ALPHA_TOKEN"]] == [str(mod_a)]
    assert [m.file_path for m in child.modules_by_identifier_token["UNIQUE_GAMMA_TOKEN"]] == [str(mod_c)]
    trimmed = child.without_source_paths((str(mod_c),))
    assert "UNIQUE_GAMMA_TOKEN" not in trimmed.modules_by_identifier_token
    del trimmed

    cold = CodemodSourceSnapshot.from_source_mapping(
        {str(mod_a): new_a_src, str(mod_b): mod_b.read_text(encoding="utf-8"), str(mod_c): mod_c.read_text(encoding="utf-8")},
        analysis_roots=(tmp_path,),
    )
    for sym in child.overlap_class_index.classes_by_symbol:
        child_mro = cast(DeclarationMroType[CompactIndexedClass], child.class_overlap_verdicts.inert(sym))
        cold_mro = cast(DeclarationMroType[CompactIndexedClass], cold.class_overlap_verdicts.inert(sym))
        assert child_mro.declarations == cold_mro.declarations

    # Releasing predecessor links drops parent snapshot and parent verdicts so GC reclaims base snapshot
    child.release_predecessor_links()
    gc.collect()
    assert parent_ref() is None


def test_product_flow_and_changed_call_binding_share_unchanged_module_projections(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    callee_py = pkg / "callee.py"
    caller_py = pkg / "caller.py"
    bystander_py = pkg / "bystander.py"
    callee_py.write_text(
        "class Worker:\n    def compute(self, x: int) -> int:\n        return x\n",
        encoding="utf-8",
    )
    caller_py.write_text(
        "from pkg.callee import Worker\ndef use(w: Worker) -> int:\n    return w.compute(3)\n",
        encoding="utf-8",
    )
    bystander_py.write_text("def untouched(a: str) -> str:\n    return a\n", encoding="utf-8")

    with HeavyRun.entered():
        before_snap = snapshot_from_paths(tmp_path, include_tests=False, auto_context=False)
        after_ok = before_snap.with_virtual_sources(
            {str(callee_py): "class Worker:\n    def compute(self, x: int, *, scale: int = 1) -> int:\n        return x\n"}
        )

        # Construct `after_repo` BEFORE evaluating `before_repo` to verify lazy ParsedModule.fact sharing
        before_repo = before_snap.product_flow_repository
        after_repo = after_ok.product_flow_repository
        proof_ok = ChangedCallBindingProof(before_repo, after_repo, after_ok.parsed_modules, before_snap.parsed_modules)
        assert proof_ok.report() is None

        unchanged_mod = next(m for m in after_ok.parsed_modules if m.file_path == str(bystander_py))
        assert before_repo.source_projection(unchanged_mod) is after_repo.source_projection(unchanged_mod)
        assert before_repo.native_reference_environment(unchanged_mod) is after_repo.native_reference_environment(unchanged_mod)

        # Fail-closed soundness check: adding a required parameter breaks `caller.py` and must fail proof
        after_bad = before_snap.with_virtual_sources(
            {str(callee_py): "class Worker:\n    def compute(self, x: int, required_extra: int) -> int:\n        return x\n"}
        )
        proof_bad = ChangedCallBindingProof(
            before_snap.product_flow_repository,
            after_bad.product_flow_repository,
            after_bad.parsed_modules,
            before_snap.parsed_modules,
        )
        report_bad = proof_bad.report()
        assert report_bad is not None
        assert report_bad.status.value == "failed"


def test_ephemeral_operation_scope_evicts_derivations_overlays_and_transient_pfr(tmp_path: Path) -> None:
    mod_py = tmp_path / "m.py"
    mod_py.write_text("def f(x: int) -> int:\n    return x\n", encoding="utf-8")
    snap = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    snap.retained_operation_derivation(("persistent",), lambda: "keep")

    with snap.ephemeral_operation_scope(preserve_product_flow=False):
        snap.retained_operation_derivation(("ephemeral",), lambda: "drop")
        projected_child = snap.with_virtual_sources({str(mod_py): "def f(x: int) -> int:\n    return x + 1\n"})
        _ = snap.product_flow_repository
        assert "product_flow_repository" in snap.__dict__
        assert len(snap._live_pfr) == 1
        assert len(snap._projected_states) == 1
        assert projected_child.sources_by_file_path[str(mod_py)].endswith("x + 1\n")

    assert ("persistent",) in snap._operation_derivations
    assert ("ephemeral",) not in snap._operation_derivations
    assert len(snap._projected_states) == 0
    assert len(snap._live_pfr) == 0
    assert "product_flow_repository" not in snap.__dict__


def test_chain_detaches_intermediate_stage_overlays_and_releases_query_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from pkg.s1 import ConcreteOwnerA\n"
        "from pkg.s2 import ConcreteOwnerB\n"
        "__all__ = ['ConcreteOwnerA', 'ConcreteOwnerB']\n",
        encoding="utf-8",
    )
    (pkg / "s1.py").write_text(
        "class _SingleUseMixinA:\n"
        "    def helper_a(self) -> int:\n"
        "        return 7\n\n"
        "class ConcreteOwnerA(_SingleUseMixinA):\n"
        "    def run_a(self) -> int:\n"
        "        return self.helper_a()\n",
        encoding="utf-8",
    )
    (pkg / "s2.py").write_text(
        "class _SingleUseMixinB:\n"
        "    def helper_b(self) -> int:\n"
        "        return 9\n\n"
        "class ConcreteOwnerB(_SingleUseMixinB):\n"
        "    def run_b(self) -> int:\n"
        "        return self.helper_b()\n",
        encoding="utf-8",
    )

    index_refs: list[weakref.ReferenceType[RepositoryQueryIndex]] = []
    real_load = RepositoryQueryIndex.load

    def tracking_load(*args: object, **kwargs: object) -> RepositoryQueryIndex:
        loaded = real_load(*args, **kwargs)  # type: ignore[arg-type]
        index_refs.append(weakref.ref(loaded))
        return loaded

    monkeypatch.setattr(RepositoryQueryIndex, "load", tracking_load)

    import nominal_refactor_advisor.codemod_cli as cli_mod

    real_cleanup = cli_mod._run_chain_cleanup_passes
    alive_during_cleanup: list[bool] = []

    def checking_cleanup(**kwargs: object) -> tuple[CodemodSourceSnapshot, int]:
        gc.collect()
        alive_during_cleanup.append(any(ref() is not None for ref in index_refs))
        return real_cleanup(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_mod, "_run_chain_cleanup_passes", checking_cleanup)

    with HeavyRun.entered():
        snap = snapshot_from_paths(tmp_path, include_tests=False, auto_context=False)
        args = _build_codemod_parser().parse_args(
            ["--root", str(tmp_path), "chain", "--fixpoint", "--class-only"]
        )
        exec_out = ChainCodemodVerb.execute_on_snapshot(args, snap, apply=False)

    assert len(exec_out.operations) == 2
    for stage_rep in exec_out.result.simulation.stage_reports:
        assert stage_rep.document_simulation.after_snapshot_projection.source_overlay_by_file_path == {}
    assert alive_during_cleanup == [False]


def test_non_python_text_file_rewrite_dry_run_preview_patch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sub1 = tmp_path / "pkg" / "sub1"
    sub2 = tmp_path / "pkg" / "sub2"
    cfg_dir = tmp_path / "cfg"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\nversion = '0.1.0'\n", encoding="utf-8")
    (tmp_path / "pkg" / "__init__.py").write_text("SETTINGS_FILE = 'cfg/settings.toml'\n", encoding="utf-8")
    (sub1 / "__init__.py").write_text("", encoding="utf-8")
    (sub2 / "__init__.py").write_text("", encoding="utf-8")
    loader = sub1 / "loader.py"
    loader.write_text(
        "from pathlib import Path\n"
        "def load_schema() -> str:\n"
        "    return Path(__file__).with_name('schema.txt').read_text(encoding='utf-8')\n",
        encoding="utf-8",
    )
    (sub1 / "schema.txt").write_text("schema_v1\n", encoding="utf-8")
    settings_toml = cfg_dir / "settings.toml"
    settings_toml.write_text("schema = 'pkg/sub1/schema.txt'\n", encoding="utf-8")

    with HeavyRun.entered():
        rc = run_codemod_argv(
            ("--root", str(tmp_path), "--diff", "extract", "--roots", "load_schema", str(loader), str(sub2 / "loader.py"))
        )
    out = capsys.readouterr().out
    assert rc == 0
    assert "+schema = 'pkg/sub2/schema.txt'" in out
    assert "pkg/sub1/schema.txt" in settings_toml.read_text(encoding="utf-8")


def test_leverage_collect_chain_plan_decorator_start_line(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from pkg.models import PublicRecord\n__all__ = ['PublicRecord']\n",
        encoding="utf-8",
    )
    (pkg / "models.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class _InternalBase:\n"
        "    x: int\n"
        "    def double(self) -> int:\n"
        "        return self.x * 2\n\n"
        "@dataclass(frozen=True)\n"
        "class PublicRecord(_InternalBase):\n"
        "    y: int\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths(tmp_path, include_tests=False, auto_context=False)
    idx = RepositoryQueryIndex.load(
        tmp_path, include_tests=False, parsed_modules=snap.parsed_modules, complete_parsed_modules=True
    )
    plan = LeverageQueryVerb.collect_chain_plan(
        idx, min_net_loc=0, allow_internal=True, parsed_modules=snap.parsed_modules
    )
    assert any(step[0] in ("collapse-sole-subclass", "collapse-mixin") for step in plan.steps)
