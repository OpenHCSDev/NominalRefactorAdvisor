"""Git diff-base structural ratchet and compression gate for NominalRefactorAdvisor."""

from __future__ import annotations

import subprocess
import tarfile
import tempfile
import time
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from python_introspect.program_graph import ProgramGraph

from nominal_refactor_advisor.laws import evaluate_all_laws
from nominal_refactor_advisor.model import Finding


def _build_renamed_class_anchors(
    base_graph: ProgramGraph,
    head_graph: ProgramGraph,
) -> dict[tuple[str, str], str]:
    """Map ``(rel_path, old_class_name) -> new_class_name`` for in-file class renames."""
    base_by_rel: dict[str, dict[str, object]] = {}
    for mod in base_graph.modules:
        base_by_rel[mod.rel_path] = {d.simple_name: d for d in mod.declarations}
    head_by_rel: dict[str, dict[str, object]] = {}
    for mod in head_graph.modules:
        head_by_rel[mod.rel_path] = {d.simple_name: d for d in mod.declarations}

    renamed: dict[tuple[str, str], str] = {}
    for rel_s, b_map in base_by_rel.items():
        h_map = head_by_rel.get(rel_s)
        if not h_map:
            continue
        removed = [n for n in b_map if n not in h_map]
        added = [n for n in h_map if n not in b_map]
        if not removed or not added:
            continue
        used_new: set[str] = set()
        for old_n in removed:
            stripped = old_n.replace("Declarations", "").replace("Declaration", "")
            match = ""
            if stripped and stripped in added and stripped not in used_new:
                match = stripped
            elif len(removed) == 1 and len(added) == 1 and added[0] not in used_new:
                match = added[0]
            else:
                b_decl = b_map[old_n]
                b_mems = {m.name for m in getattr(b_decl, "members", ())}
                b_line = int(
                    getattr(b_decl, "lineno", getattr(b_decl, "start_line", 0))
                )
                candidates: list[tuple[int, str]] = []
                for cand_n in added:
                    if cand_n in used_new:
                        continue
                    h_decl = h_map[cand_n]
                    h_mems = {m.name for m in getattr(h_decl, "members", ())}
                    h_line = int(
                        getattr(h_decl, "lineno", getattr(h_decl, "start_line", 0))
                    )
                    if (
                        b_mems
                        and h_mems
                        and len(b_mems & h_mems) * 2 >= max(len(b_mems), len(h_mems))
                    ) or (not b_mems and not h_mems and abs(h_line - b_line) <= 5):
                        candidates.append((abs(h_line - b_line), cand_n))
                if len(candidates) == 1:
                    match = candidates[0][1]
            if match:
                used_new.add(match)
                renamed[(rel_s, old_n)] = match
                old_q = getattr(b_map[old_n], "qualname", "")
                new_q = getattr(h_map[match], "qualname", "")
                if old_q and new_q:
                    renamed[(rel_s, old_q)] = new_q
    return renamed


def _extract_git_tree_to_dir(repo_root: Path, git_ref: str, dest_dir: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", git_ref],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return False
    with tarfile.open(fileobj=BytesIO(proc.stdout), mode="r:") as archive:
        safe_members = [
            m
            for m in archive.getmembers()
            if m.isfile()
            and (m.name.endswith(".py") or m.name.endswith("pyproject.toml"))
        ]
        archive.extractall(dest_dir, members=safe_members, filter="data")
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
    require_compression: bool = False,
    allow_zero_compression: bool = True,
    class_complete: bool = False,
    pattern_classes: frozenset[str] = frozenset(),
    expect_zero: bool = False,
    sibling_roots: Sequence[Path] = (),
) -> tuple[int, str]:
    """Compare working-tree structural findings and class/LOC compression against ``diff_base``."""
    t0 = time.perf_counter()
    head_graph = ProgramGraph.build(
        repo_root,
        subtrees=subtrees,
        sibling_roots=sibling_roots,
    )
    t_head = time.perf_counter() - t0
    head_findings = [
        f
        for f in evaluate_all_laws(head_graph)
        if not pattern_classes or f.pattern_id in pattern_classes
    ]

    t1 = time.perf_counter()
    base_findings: list[Finding] = []
    base_rel_keys: set[tuple[str, str, str]] = set()
    base_classes = 0
    base_loc = 0
    shm_dir = "/dev/shm" if Path("/dev/shm").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="nra-diff-base-", dir=shm_dir) as tmp:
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
                base_findings = [
                    f
                    for f in evaluate_all_laws(base_graph)
                    if not pattern_classes or f.pattern_id in pattern_classes
                ]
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
                renamed_anchors = _build_renamed_class_anchors(base_graph, head_graph)
                global_fqn_renames = {
                    old_sym: new_sym
                    for (_rel, old_sym), new_sym in renamed_anchors.items()
                    if "." in old_sym
                }
                for f in base_findings:
                    mod = base_graph.modules_by_path.get(f.location.path)
                    rel_s = mod.rel_path if mod is not None else f.location.path.name
                    anchor = f.symbol if f.symbol else str(f.location.lineno)
                    mapped_anchor = anchor
                    if f.pattern_id != "meta_syntactic_class_name":
                        if (rel_s, anchor) in renamed_anchors:
                            mapped_anchor = renamed_anchors[(rel_s, anchor)]
                        elif anchor in global_fqn_renames:
                            mapped_anchor = global_fqn_renames[anchor]
                        elif "." in anchor:
                            head_p, tail_p = anchor.rsplit(".", 1)
                            if (rel_s, head_p) in renamed_anchors:
                                mapped_anchor = (
                                    f"{renamed_anchors[(rel_s, head_p)]}.{tail_p}"
                                )
                            elif head_p in global_fqn_renames:
                                mapped_anchor = f"{global_fqn_renames[head_p]}.{tail_p}"
                        elif "::" in anchor:
                            head_p, tail_p = anchor.split("::", 1)
                            if (rel_s, head_p) in renamed_anchors:
                                mapped_anchor = (
                                    f"{renamed_anchors[(rel_s, head_p)]}::{tail_p}"
                                )
                            elif head_p in global_fqn_renames:
                                mapped_anchor = (
                                    f"{global_fqn_renames[head_p]}::{tail_p}"
                                )
                    base_rel_keys.add((f.pattern_id, rel_s, mapped_anchor))
    t_base = time.perf_counter() - t1

    head_classes = sum(
        1 for q in head_graph.declarations if head_graph.is_writable_prod_class(q)
    )
    head_loc = sum(
        m.line_count for m in head_graph.modules if m.is_writable and not m.is_test
    )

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

    gone_keys = base_rel_keys - head_rel_keys
    gone_count = len(gone_keys)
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
        (
            f"Structure: classes {cls_delta:+d} ({base_classes} -> {head_classes}) | "
            f"net-LOC {loc_delta:+d} ({base_loc} -> {head_loc})"
        ),
    ]

    exit_code = 0
    if fail_on_new and new_findings:
        exit_code = 1
    if new_findings:
        lines.append("")
        lines.append(f"## NEW ({len(new_findings)})")
        for f in new_findings:
            lines.append(f.format_line(repo_root))

    if class_complete:
        touched_patterns = {k[0] for k in gone_keys} | pattern_classes
        incomplete = sorted(
            {
                f.pattern_id
                for f in head_findings
                if f.blocks_gate and f.pattern_id in touched_patterns
            }
        )
        if incomplete:
            exit_code = 1
            lines.append("")
            lines.append(
                f"## INCOMPLETE PATTERN CLASSES ({', '.join(incomplete)} still have surviving findings)"
            )

    if expect_zero:
        surviving = [f for f in head_findings if f.blocks_gate]
        if surviving:
            exit_code = 1
            lines.append("")
            lines.append(f"## EXPECT-ZERO FAILED ({len(surviving)} finding(s) remain)")

    if (
        require_compression
        and not allow_zero_compression
        and (cls_delta > 0 or (cls_delta == 0 and loc_delta >= 0))
    ):
        exit_code = 1
        lines.append("")
        lines.append(
            f"## COMPRESSION GATE FAILED (classes {cls_delta:+d}, net-LOC {loc_delta:+d}; "
            "pass --allow-zero-compression when zero structural compression is intentional)"
        )

    lines.append("")
    lines.append(
        f"## SUMMARY (Structural NEW: {len(new_findings)} | "
        f"Type/Name Root Causes: 0 from 0 diagnostic(s))"
    )
    return exit_code, "\n".join(lines)
