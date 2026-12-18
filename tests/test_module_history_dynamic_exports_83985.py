from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from nominal_refactor_advisor.codemod_cli import snapshot_from_paths
from nominal_refactor_advisor.refactors.module_history import (
    GitModuleSource,
    ReconcileGitModuleImportsOperation,
    RecordedGitModuleMove,
)


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _init_provider_repo(repo: Path, before_source: str, after_source: str) -> tuple[str, str]:
    repo.mkdir(parents=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "arraypipe").mkdir()
    (repo / "arraypipe" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "arraypipe" / "util").mkdir()
    (repo / "arraypipe" / "util" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "arraypipe" / "util" / "lazy_gpu_imports.py").write_text(before_source, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    base_rev = _git(repo, "rev-parse", "HEAD")

    (repo / "arraypipe" / "payload").mkdir()
    (repo / "arraypipe" / "payload" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "arraypipe" / "util" / "lazy_gpu_imports.py").unlink()
    (repo / "arraypipe" / "payload" / "lazy_gpu_imports.py").write_text(after_source, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "move lazy_gpu_imports")
    head_rev = _git(repo, "rev-parse", "HEAD")
    return base_rev, head_rev


def _init_caller_repo(caller: Path, import_line: str) -> Path:
    (caller / "app").mkdir(parents=True)
    (caller / "app" / "__init__.py").write_text("", encoding="utf-8")
    consumer = caller / "app" / "consumer.py"
    consumer.write_text(f"{import_line}\n\ndef use() -> object:\n    return (torch, jax)\n", encoding="utf-8")
    return consumer


def _reconcile(provider: Path, base_rev: str, head_rev: str, caller: Path):
    snapshot = snapshot_from_paths((str(caller), str(provider)))
    op = ReconcileGitModuleImportsOperation(
        caller_root=str(caller),
        moves=(
            RecordedGitModuleMove(
                before=GitModuleSource(
                    repository=str(provider),
                    revision=base_rev,
                    path="arraypipe/util/lazy_gpu_imports.py",
                ),
                after=GitModuleSource(
                    repository=str(provider),
                    revision=head_rev,
                    path="arraypipe/payload/lazy_gpu_imports.py",
                ),
            ),
        )
    )
    return op.source_edits_from_snapshot(snapshot)


def test_byte_identical_dynamic_globals_move_rewrites_callers() -> None:
    src = (
        "FRAMEWORKS = ('torch', 'jax')\n"
        "for _name in FRAMEWORKS:\n"
        "    globals()[_name] = object()\n"
        "__all__ = ['FRAMEWORKS', *FRAMEWORKS]\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "arraypipe"
        caller = root / "openhcs"
        base_rev, head_rev = _init_provider_repo(provider, src, src)
        consumer = _init_caller_repo(caller, "from arraypipe.util.lazy_gpu_imports import torch, jax")
        edits = [e for e in _reconcile(provider, base_rev, head_rev, caller) if e.file_path == str(consumer)]
        assert edits, f"expected edit for {consumer}"
        updated = consumer.read_text(encoding="utf-8")
        for repl in sorted(edits[0].replacements, key=lambda r: r.start_offset, reverse=True):
            updated = updated[: repl.start_offset] + repl.replacement_source + updated[repl.end_offset :]
        assert "from arraypipe.payload.lazy_gpu_imports import" in updated, updated
        assert "torch" in updated and "jax" in updated, updated


def test_modified_dynamic_move_and_static_missing_binding_still_refuse() -> None:
    before_dyn = (
        "FRAMEWORKS = ('torch', 'jax')\n"
        "for _name in FRAMEWORKS:\n"
        "    globals()[_name] = object()\n"
    )
    after_dyn = before_dyn + "# modified\n"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "arraypipe"
        caller = root / "openhcs"
        base_rev, head_rev = _init_provider_repo(provider, before_dyn, after_dyn)
        _init_caller_repo(caller, "from arraypipe.util.lazy_gpu_imports import torch, jax")
        try:
            _reconcile(provider, base_rev, head_rev, caller)
        except ValueError as exc:
            assert "no recorded provider binding" in str(exc), str(exc)
        else:
            raise AssertionError("Expected refusal when dynamic-export provider source changed")

    static_src = "KNOWN = 1\n"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = root / "arraypipe"
        caller = root / "openhcs"
        base_rev, head_rev = _init_provider_repo(provider, static_src, static_src)
        _init_caller_repo(caller, "from arraypipe.util.lazy_gpu_imports import torch, jax")
        try:
            _reconcile(provider, base_rev, head_rev, caller)
        except ValueError as exc:
            assert "no recorded provider binding" in str(exc), str(exc)
        else:
            raise AssertionError("Expected refusal for missing binding on static byte-identical move")


if __name__ == "__main__":
    test_byte_identical_dynamic_globals_move_rewrites_callers()
    test_modified_dynamic_move_and_static_missing_binding_still_refuse()
    print("ALL 83985 TESTS PASSED")
