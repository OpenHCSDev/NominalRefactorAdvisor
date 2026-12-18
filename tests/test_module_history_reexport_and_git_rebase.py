from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.codemod import (
    SourceRewriteTarget,
    CodemodSourceRevision,
    CodemodSourceRevisionError,
    CodemodSourceSnapshot,
    GitDeclarationSource,
    GitModuleSource,
    GitReexportSource,
    RebaseClassOperation,
    ReconcileGitModuleImportsOperation,
    ReconcileGitReexportImportsOperation,
    RecordedGitModuleMove,
    RecordedGitReexportMove,
    RefactorRecipe,
    apply_codemod_simulation,
)
from nominal_refactor_advisor.codemod_cli import snapshot_from_paths


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")


def test_namespace_dependent_dynamic_globals_rejected_on_byte_identical_move() -> None:
    """84814 pt1: globals()[__name__.replace('.', '_')] = object() is namespace-dependent."""
    src = "globals()[__name__.replace('.', '_')] = object()\n"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "provider"
        caller = root / "caller"
        _init_git_repo(provider)
        (provider / "pkg" / "old").mkdir(parents=True)
        (provider / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (provider / "pkg" / "old" / "__init__.py").write_text("", encoding="utf-8")
        (provider / "pkg" / "old" / "dyn.py").write_text(src, encoding="utf-8")
        _git(provider, "add", ".")
        _git(provider, "commit", "-m", "initial")
        base_rev = _git(provider, "rev-parse", "HEAD")

        (provider / "pkg" / "new").mkdir(parents=True)
        (provider / "pkg" / "new" / "__init__.py").write_text("", encoding="utf-8")
        (provider / "pkg" / "old" / "dyn.py").unlink()
        (provider / "pkg" / "new" / "dyn.py").write_text(src, encoding="utf-8")
        _git(provider, "add", "-A")
        _git(provider, "commit", "-m", "move dyn")
        head_rev = _git(provider, "rev-parse", "HEAD")

        (caller / "app").mkdir(parents=True)
        (caller / "app" / "__init__.py").write_text("", encoding="utf-8")
        (caller / "app" / "consumer.py").write_text(
            "from pkg.old.dyn import pkg_old_dyn\n\ndef use() -> object:\n    return pkg_old_dyn\n",
            encoding="utf-8",
        )
        snapshot = snapshot_from_paths((str(caller), str(provider)))
        op = ReconcileGitModuleImportsOperation(
            caller_root=str(caller),
            moves=(
                RecordedGitModuleMove(
                    before=GitModuleSource(str(provider), base_rev, "pkg/old/dyn.py"),
                    after=GitModuleSource(str(provider), head_rev, "pkg/new/dyn.py"),
                ),
            ),
        )
        with pytest.raises(ValueError, match="no recorded provider binding"):
            op.source_edits_from_snapshot(snapshot)


def test_rebase_class_apply_succeeds_with_virtual_git_provider_in_snapshot() -> None:
    """84814 pt2: RebaseClassOperation apply must verify .nra-git-source virtual providers against Git."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "provider"
        caller = root / "caller"
        _init_git_repo(provider)
        (provider / "lib").mkdir(parents=True)
        (provider / "lib" / "__init__.py").write_text("", encoding="utf-8")
        (provider / "lib" / "old_base.py").write_text(
            "class OldBase:\n    def ping(self) -> int:\n        return 1\n",
            encoding="utf-8",
        )
        _git(provider, "add", ".")
        _git(provider, "commit", "-m", "old base")
        old_rev = _git(provider, "rev-parse", "HEAD")

        (provider / "lib" / "old_base.py").unlink()
        (provider / "lib" / "new_base.py").write_text(
            "class NewBase:\n    def ping(self) -> int:\n        return 1\n",
            encoding="utf-8",
        )
        _git(provider, "add", "-A")
        _git(provider, "commit", "-m", "new base")
        new_rev = _git(provider, "rev-parse", "HEAD")

        (caller / "app").mkdir(parents=True)
        (caller / "app" / "__init__.py").write_text("", encoding="utf-8")
        sub_file = caller / "app" / "sub.py"
        sub_file.write_text(
            "from lib.old_base import OldBase\n\nclass Child(OldBase):\n    pass\n",
            encoding="utf-8",
        )

        caller_snapshot = snapshot_from_paths((str(caller),))
        old_git_mod = GitModuleSource(str(provider), old_rev, "lib/old_base.py").parsed_module()
        new_git_mod = GitModuleSource(str(provider), new_rev, "lib/new_base.py").parsed_module()
        combined = CodemodSourceSnapshot.from_modules(
            ParsedModuleSet((*caller_snapshot.parsed_modules, old_git_mod, new_git_mod))
        )
        recipe = RefactorRecipe(
            recipe_id="rebase_with_git_provider",
            operations=(
                RebaseClassOperation(
                    target=SourceRewriteTarget(file_path=str(sub_file), qualname="Child"),
                    old_base="lib.old_base.OldBase",
                    new_base="lib.new_base.NewBase",
                ),
            ),
        )
        report = recipe.simulate(combined)
        apply_codemod_simulation(report.simulation)
        updated = sub_file.read_text(encoding="utf-8")
        assert "from lib.new_base import NewBase" in updated, updated
        assert "class Child(NewBase):" in updated, updated

        tampered = CodemodSourceRevision(
            file_path=old_git_mod.file_path,
            source_hash="0" * 64,
        )
        with pytest.raises(CodemodSourceRevisionError):
            tampered.require_path_state()


def test_reconcile_git_reexport_import_chain_without_relaxing_declaration_source() -> None:
    """86689: immutable re-export import-chain witness without relaxing GitDeclarationSource."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "provider"
        caller = root / "caller"
        _init_git_repo(provider)
        (provider / "artifact_store").mkdir(parents=True)
        (provider / "artifact_store" / "__init__.py").write_text("", encoding="utf-8")
        (provider / "artifact_store" / "runtime_export_models.py").write_text(
            "class RuntimeExportObservation:\n    pass\n",
            encoding="utf-8",
        )
        (provider / "artifact_store" / "runtime_exports.py").write_text(
            "from .runtime_export_models import RuntimeExportObservation\n"
            "KEEP_LOCAL = 1\n",
            encoding="utf-8",
        )
        (provider / "artifact_store" / "facade.py").write_text(
            "from artifact_store.runtime_exports import RuntimeExportObservation\n",
            encoding="utf-8",
        )
        _git(provider, "add", ".")
        _git(provider, "commit", "-m", "old layout")
        old_rev = _git(provider, "rev-parse", "HEAD")

        (provider / "materialization").mkdir(parents=True)
        (provider / "materialization" / "__init__.py").write_text("", encoding="utf-8")
        (provider / "materialization" / "runtime_export_models.py").write_text(
            "class RuntimeExportObservation:\n    pass\n",
            encoding="utf-8",
        )
        (provider / "artifact_store" / "runtime_export_models.py").unlink()
        (provider / "artifact_store" / "runtime_exports.py").write_text("KEEP_LOCAL = 1\n", encoding="utf-8")
        (provider / "artifact_store" / "facade.py").unlink()
        _git(provider, "add", "-A")
        _git(provider, "commit", "-m", "moved declaration to materialization")
        new_rev = _git(provider, "rev-parse", "HEAD")

        old_exports = GitModuleSource(str(provider), old_rev, "artifact_store/runtime_exports.py")
        old_facade = GitModuleSource(str(provider), old_rev, "artifact_store/facade.py")
        old_models = GitModuleSource(str(provider), old_rev, "artifact_store/runtime_export_models.py")
        new_models = GitModuleSource(str(provider), new_rev, "materialization/runtime_export_models.py")

        # GitDeclarationSource remains strict on re-exports
        with pytest.raises(ValueError, match="is not owned by"):
            GitDeclarationSource(module=old_exports, name="RuntimeExportObservation")

        # GitReexportSource rejects direct declarations
        with pytest.raises(ValueError, match="use GitDeclarationSource"):
            GitReexportSource(module=old_models, name="RuntimeExportObservation")

        # 1-hop and 2-hop re-export chains resolve to the same immutable declaration
        one_hop = GitReexportSource(module=old_exports, name="RuntimeExportObservation")
        two_hop = GitReexportSource(module=old_facade, name="RuntimeExportObservation")
        assert one_hop.resolved_declaration == GitDeclarationSource(
            module=old_models, name="RuntimeExportObservation"
        )
        assert two_hop.resolved_declaration == one_hop.resolved_declaration

        (caller / "bench").mkdir(parents=True)
        (caller / "bench" / "__init__.py").write_text("", encoding="utf-8")
        bench_file = caller / "bench" / "run.py"
        bench_file.write_text(
            "from artifact_store.runtime_exports import KEEP_LOCAL, RuntimeExportObservation\n\n"
            "def f() -> tuple[object, int]:\n"
            "    return RuntimeExportObservation, KEEP_LOCAL\n",
            encoding="utf-8",
        )

        snapshot = snapshot_from_paths((str(caller), str(provider)))
        op = ReconcileGitReexportImportsOperation(
            caller_root=str(caller),
            moves=(
                RecordedGitReexportMove(
                    before=one_hop,
                    after=GitDeclarationSource(module=new_models, name="RuntimeExportObservation"),
                ),
            ),
        )
        recipe = RefactorRecipe(recipe_id="reconcile_reexport_86689", operations=(op,))
        report = recipe.simulate(snapshot)
        apply_codemod_simulation(report.simulation)
        updated = bench_file.read_text(encoding="utf-8")
        assert "from materialization.runtime_export_models import RuntimeExportObservation" in updated, updated
        assert "from artifact_store.runtime_exports import KEEP_LOCAL" in updated, updated
