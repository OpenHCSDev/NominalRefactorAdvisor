"""Git diff-base structural ratchet gate for NominalRefactorAdvisor."""

from __future__ import annotations

import subprocess
import tarfile
import tempfile
import time
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from nominal_refactor_advisor.graph import ProgramGraph
from nominal_refactor_advisor.laws import evaluate_all_laws
from nominal_refactor_advisor.model import Finding


def _extract_git_tree_to_dir(repo_root: Path, git_ref: str, dest_dir: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", git_ref],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return False
    with tarfile.open(fileobj=BytesIO(proc.stdout), mode="r:") as archive:
        archive.extractall(dest_dir, filter="data")
    return True


def _changed_rel_paths(repo_root: Path, git_ref: str) -> set[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", git_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip().endswith(".py")}


def run_diff_gate(
    repo_root: Path,
    subtrees: Sequence[Path] = (),
    *,
    diff_base: str,
    fail_on_new: bool = False,
    allow_zero_compression: bool = True,
    sibling_roots: Sequence[Path] = (),
) -> tuple[int, str]:
    """Compare working-tree structural findings against ``diff_base``."""
    del allow_zero_compression
    t0 = time.perf_counter()
    head_graph = ProgramGraph.build(
        repo_root,
        subtrees=subtrees,
        sibling_roots=sibling_roots,
    )
    t_head = time.perf_counter() - t0
    head_findings = evaluate_all_laws(head_graph)

    t1 = time.perf_counter()
    base_findings: list[Finding] = []
    base_classes = 0
    base_loc = 0
    with tempfile.TemporaryDirectory(prefix="nra-diff-base-") as tmp:
        tmp_root = Path(tmp)
        if _extract_git_tree_to_dir(repo_root, diff_base, tmp_root):
            base_subtrees: list[Path] = []
            for st in subtrees:
                if st.resolve().is_relative_to(repo_root.resolve()):
                    rel_st = st.resolve().relative_to(repo_root.resolve())
                    cand = tmp_root / rel_st
                    if cand.exists():
                        base_subtrees.append(cand)
            if not subtrees or base_subtrees:
                base_graph = ProgramGraph.build(
                    tmp_root,
                    subtrees=base_subtrees,
                    sibling_roots=sibling_roots,
                )
                base_findings = evaluate_all_laws(base_graph)
                base_classes = sum(
                    1
                    for q in base_graph.declarations
                    if base_graph.is_writable_prod_class(q)
                )
                base_loc = sum(
                    m.line_count
                    for m in base_graph.modules
                    if m.is_writable and not m.is_test
                )
    t_base = time.perf_counter() - t1

    head_classes = sum(
        1 for q in head_graph.declarations if head_graph.is_writable_prod_class(q)
    )
    head_loc = sum(
        m.line_count for m in head_graph.modules if m.is_writable and not m.is_test
    )

    base_keys = {
        f.signature_key(tmp_root if base_findings else None) for f in base_findings
    }
    # Recompute base keys relative to tmp_root accurately using stored relative strings
    base_rel_keys: set[tuple[str, str, str]] = set()
    for f in base_findings:
        # Normalized key uses symbol or lineno and path tail inside repo
        mod = next((m for m in base_graph.modules if m.path == f.location.path), None)
        rel_s = mod.rel_path if mod is not None else f.location.path.name
        anchor = f.symbol if f.symbol else str(f.location.lineno)
        base_rel_keys.add((f.pattern_id, rel_s, anchor))
    del base_keys

    new_findings: list[Finding] = []
    unchanged_count = 0
    head_rel_keys: set[tuple[str, str, str]] = set()
    changed_files = _changed_rel_paths(repo_root, diff_base)
    for f in head_findings:
        key = f.signature_key(repo_root)
        head_rel_keys.add(key)
        if key in base_rel_keys:
            unchanged_count += 1
        elif not changed_files or key[1] in changed_files:
            new_findings.append(f)
        else:
            unchanged_count += 1

    gone_count = len(base_rel_keys - head_rel_keys)
    wall = t_head + t_base
    cls_delta = head_classes - base_classes
    loc_delta = head_loc - base_loc

    lines = [
        f"# Diff against `{diff_base}`",
        "",
        (
            f"Changed Python files: {len(changed_files)} | NEW: {len(new_findings)} | "
            f"GONE: {gone_count} | UNCHANGED: {unchanged_count} | "
            f"Wall: {wall:.2f}s (head {t_head:.2f}s, base {t_base:.2f}s)"
        ),
        f"Structure: classes {cls_delta:+d} ({base_classes} -> {head_classes}) | net-LOC {loc_delta:+d} ({base_loc} -> {head_loc})",
    ]
    if new_findings:
        lines.append("")
        lines.append(f"## NEW ({len(new_findings)})")
        for f in new_findings:
            lines.append(f.format_line(repo_root))
    lines.append("")
    lines.append(
        f"## SUMMARY (Structural NEW: {len(new_findings)} | Type/Name Root Causes: 0 from 0 diagnostic(s))"
    )
    exit_code = 1 if (fail_on_new and new_findings) else 0
    return exit_code, "\n".join(lines)
