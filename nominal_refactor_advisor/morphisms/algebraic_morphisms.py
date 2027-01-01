"""C3-sound algebraic source morphisms powered by pycodify and python-introspect."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shlex
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily
from pycodify import (
    LineSpanEdit,
    apply_line_span_edits,
    ensure_module_imports,
    insert_top_level_declarations,
    remove_nominal_classes,
    rename_member_references,
    rename_module_symbol,
    replace_identifier_tokens,
    rewrite_module_import_paths,
    slice_top_level_declarations,
)
from python_introspect import (
    AttributeMember,
    FieldMember,
    InconsistentC3MroError,
    MethodMember,
    StaticMemberDeclaration,
    StaticResolvedClass,
    verify_class_quotient_soundness,
)
from python_introspect.program_graph import (
    FunctionFact,
    ParsedModule,
    ProgramGraph,
    SharedCapabilityBundle,
)

from nominal_refactor_advisor.laws import (
    CargoCultDeclaredFamilyLaw,
    DeadNominalClassLaw,
    SingleConsumerHierarchyLaw,
)
from nominal_refactor_advisor.laws.structural_laws import (
    _class_is_stateless_meta_carrier,
)
from nominal_refactor_advisor.model import (
    FileEdit,
    MorphismPlan,
    NamedCliVerbMixin,
    derive_declaration_free_class_name,
    has_declaration_class_token,
    strip_declaration_words,
)


class RefactorRecipeOperation(NamedCliVerbMixin, DeclaredFamily, affix="Operation"):
    """Nominal family root for C3-sound algebraic source transformations."""

    aliases: ClassVar[tuple[str, ...]] = ()
    requires_quotient_oracle: ClassVar[bool] = True
    _OPERATIONS: ClassVar[list[type[RefactorRecipeOperation]]] = []

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.verb_name:
            RefactorRecipeOperation._OPERATIONS.append(cls)

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        """Compute a verified ``MorphismPlan`` without mutating disk."""
        del graph, targets
        return MorphismPlan(operation_id=self.verb_name, summary="noop", edits=())


AlgebraicMorphism = RefactorRecipeOperation


def _camel_token(snake_or_ident: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", snake_or_ident) if p]
    if not parts:
        return "Capability"
    return "".join(p[:1].upper() + p[1:] for p in parts)


def _short_ident(expr_txt: str) -> str:
    return expr_txt.split("[", 1)[0].strip().rsplit(".", 1)[-1]


def _snake_token(ident: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", ident.lstrip("_"))
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
    return re.sub(r"[^a-z0-9_]+", "_", s2).strip("_") or "helper"


def _replace_ast_expr_spans(
    source: str,
    replacements: Sequence[tuple[int, int, int, int, str]],
) -> str:
    """Apply non-overlapping ``(start_ln, start_byte_col, end_ln, end_byte_col, text)`` edits."""
    if not replacements:
        return source
    lines = source.splitlines(keepends=True)
    line_starts = [0]
    for ln in lines:
        line_starts.append(line_starts[-1] + len(ln))
    spans: list[tuple[int, int, str]] = []
    for s_ln, s_col, e_ln, e_col, rep_txt in replacements:
        s_line_bytes = lines[s_ln - 1].encode("utf-8")
        e_line_bytes = lines[e_ln - 1].encode("utf-8")
        s_idx = line_starts[s_ln - 1] + len(s_line_bytes[:s_col].decode("utf-8"))
        e_idx = line_starts[e_ln - 1] + len(e_line_bytes[:e_col].decode("utf-8"))
        spans.append((s_idx, e_idx, rep_txt))
    spans.sort(key=lambda item: (-item[0], -item[1]))
    out = source
    last_start = len(out) + 1
    for s_idx, e_idx, rep_txt in spans:
        if e_idx <= last_start:
            out = out[:s_idx] + rep_txt + out[e_idx:]
            last_start = s_idx
    return out


def _statement_decorated_span(
    tree: ast.Module,
    lineno: int,
    end_lineno: int,
) -> tuple[int, int]:
    """Return ``(first_decorator_or_stmt_lineno, end_lineno)`` for a statement in ``tree``."""
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.lineno == lineno
        ):
            start = (
                min(d.lineno for d in node.decorator_list)
                if node.decorator_list
                else node.lineno
            )
            return start, (node.end_lineno or end_lineno)
    return lineno, end_lineno


def _indent_stmt_node(stmt: ast.stmt, body_indent: str) -> str:
    return "\n".join(
        f"{body_indent}{ln}" if ln else "" for ln in ast.unparse(stmt).splitlines()
    )


def _find_classdef_node(
    tree: ast.Module, simple_name: str, lineno: int
) -> ast.ClassDef | None:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ClassDef)
            and node.name == simple_name
            and node.lineno == lineno
        ):
            return node
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == simple_name:
            return node
    return None


def _compose_file_edits(
    initial_sources: Mapping[Path, str],
    current_sources: Mapping[Path, str],
) -> tuple[FileEdit, ...]:
    edits: list[FileEdit] = []
    all_paths = sorted(set(initial_sources) | set(current_sources))
    for path in all_paths:
        before = initial_sources.get(path, "")
        after = current_sources.get(path, "")
        if before != after:
            edits.append(FileEdit(path=path, before_source=before, after_source=after))
    return tuple(edits)


def _resolve_relative_from(
    current_module: str,
    is_package_init: bool,
    level: int,
    raw_mod: str,
) -> str:
    if level <= 0:
        return raw_mod
    parts = (
        current_module.split(".") if is_package_init else current_module.split(".")[:-1]
    )
    prefix = parts[: max(len(parts) - (level - 1), 0)]
    if prefix and raw_mod:
        return ".".join([*prefix, raw_mod])
    return raw_mod or ".".join(prefix)


def _prune_imported_symbols(
    source: str,
    pruned_pairs: set[tuple[str, str]],
    *,
    current_module: str,
    is_package_init: bool,
) -> str:
    """Remove ``(source_module, symbol_name)`` clauses from ``from ... import ...`` statements."""
    if not pruned_pairs:
        return source
    tree = ast.parse(source)
    edits: list[LineSpanEdit] = []
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.ImportFrom):
            continue
        abs_mod = _resolve_relative_from(
            current_module, is_package_init, stmt.level, stmt.module or ""
        )
        kept_aliases = [
            alias for alias in stmt.names if (abs_mod, alias.name) not in pruned_pairs
        ]
        if len(kept_aliases) == len(stmt.names):
            continue
        start = stmt.lineno
        end = stmt.end_lineno or stmt.lineno
        if not kept_aliases:
            edits.append(LineSpanEdit(start, end, ""))
        else:
            indent = " " * stmt.col_offset
            new_imp = ast.fix_missing_locations(
                ast.ImportFrom(module=stmt.module, names=kept_aliases, level=stmt.level)
            )
            edits.append(LineSpanEdit(start, end, f"{indent}{ast.unparse(new_imp)}"))
    if not edits:
        return source
    uniq = list({(e.start_lineno, e.end_lineno): e for e in edits}.values())
    after = apply_line_span_edits(source, uniq)
    return remove_nominal_classes(after, (), prune_empty_type_checking=True)


def _resolve_input_path(
    raw: str, graph: ProgramGraph, *, must_exist: bool = False
) -> Path:
    candidates: list[Path] = [
        (graph.primary_root / raw).resolve(),
        (Path.cwd() / raw).resolve(),
        *((sib / raw).resolve() for sib in graph.sibling_roots),
    ]
    raw_p = Path(raw)
    if raw_p.is_absolute():
        candidates.insert(0, raw_p.resolve())
    for cand in candidates:
        if cand.exists():
            return cand
    if must_exist:
        raise FileNotFoundError(f"Path does not exist: {raw}")
    for cand in candidates:
        for root in (graph.primary_root, *graph.sibling_roots):
            if cand.is_relative_to(root):
                return cand
    return (graph.primary_root / raw).resolve()


def _plan_uses_quotient_oracle(operation_id: str) -> bool:
    op_cls = find_operation_by_verb(operation_id)
    return True if op_cls is None else op_cls.requires_quotient_oracle


def apply_morphism_plan_to_disk(plan: MorphismPlan) -> None:
    """Atomically write all ``FileEdit`` mutations in ``plan`` to disk."""
    for edit in plan.edits:
        if edit.is_deletion:
            if edit.path.exists():
                edit.path.unlink()
        else:
            prev_mtime_ns = edit.path.stat().st_mtime_ns if edit.path.exists() else -1
            edit.path.parent.mkdir(parents=True, exist_ok=True)
            edit.path.write_text(edit.after_source, encoding="utf-8")
            st_now = edit.path.stat()
            if prev_mtime_ns >= 0 and st_now.st_mtime_ns <= prev_mtime_ns:
                os.utime(edit.path, ns=(st_now.st_atime_ns, prev_mtime_ns + 1))


def registered_operations() -> tuple[type[RefactorRecipeOperation], ...]:
    return tuple(sorted(RefactorRecipeOperation._OPERATIONS, key=lambda c: c.verb_name))


def find_operation_by_verb(verb: str) -> type[RefactorRecipeOperation] | None:
    for op_cls in RefactorRecipeOperation._OPERATIONS:
        if verb == op_cls.verb_name or verb in op_cls.aliases:
            return op_cls
    return None


class SyntaxVerifiedMorphism(RefactorRecipeOperation):
    """Nominal sub-family of AST/import/value morphisms verified by syntax & import closure."""

    requires_quotient_oracle = False


def _matches_targets(
    mod: ParsedModule,
    qualname: str,
    targets: Sequence[str],
    graph: ProgramGraph,
) -> bool:
    clean_targets = [t for t in targets if not t.startswith("--")]
    if not clean_targets:
        return True
    simple = qualname.rsplit(".", 1)[-1] if qualname else ""
    for raw in clean_targets:
        clean = raw.split(":", 1)[0]
        if clean in (".", "all"):
            return True
        if qualname and (raw == qualname or raw == simple):
            return True
        cand_paths = [
            (graph.primary_root / clean).resolve(),
            *((sib / clean).resolve() for sib in graph.sibling_roots),
        ]
        cwd_cand = (Path.cwd() / clean).resolve()
        if cwd_cand not in cand_paths and cwd_cand.exists():
            cand_paths.append(cwd_cand)
        if any(mod.path == cp or mod.path.is_relative_to(cp) for cp in cand_paths):
            return True
        if mod.rel_path == clean or mod.module_name == clean:
            return True
    return False


class DynamicNormalizeOperation(RefactorRecipeOperation):
    """Materialize dynamic ``declare_record*`` / ``declare_member*`` factories into ``class`` syntax."""

    verb_name = "normalize-declarations"
    aliases = ("materialize-declarations", "materialize-dynamic-factory")
    summary = "Materialize dynamic class-factory calls into explicit nominal Python class blocks."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        edits: list[FileEdit] = []
        notes: list[str] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            dyn_decls = [
                d
                for d in mod.declarations
                if d.form.is_dynamic
                and _matches_targets(mod, d.qualname, targets, graph)
            ]
            if not dyn_decls:
                continue
            tree = ast.parse(mod.source)
            by_span: dict[tuple[int, int], list[str]] = defaultdict(list)
            needs_dc = False
            needs_classvar = False
            for d in dyn_decls:
                rcls = graph.resolved_classes.get(d.qualname)
                anc_classvars: dict[str, str] = {}
                if rcls is not None:
                    for anc_q in reversed(rcls.mro[1:]):
                        anc_decl = graph.declarations.get(anc_q)
                        if anc_decl is None:
                            continue
                        for am in anc_decl.members:
                            if (
                                isinstance(am, FieldMember)
                                and "ClassVar" in am.annotation
                            ):
                                anc_classvars[am.name] = am.annotation
                render_decl = d
                if anc_classvars:
                    upgraded_members: list[StaticMemberDeclaration] = []
                    upgraded_any = False
                    for mem in d.members:
                        if (
                            isinstance(mem, AttributeMember)
                            and mem.name in anc_classvars
                            and mem.value_expr
                        ):
                            upgraded_members.append(
                                FieldMember(
                                    name=mem.name,
                                    lineno=mem.lineno,
                                    body_digest=mem.body_digest,
                                    annotation=anc_classvars[mem.name],
                                    has_default=True,
                                    default_expr=mem.value_expr,
                                )
                            )
                            upgraded_any = True
                            if "ClassVar" in anc_classvars[mem.name]:
                                needs_classvar = True
                        else:
                            upgraded_members.append(mem)
                    if upgraded_any:
                        render_decl = replace(d, members=tuple(upgraded_members))
                start, end = _statement_decorated_span(tree, d.lineno, d.end_lineno)
                by_span[(start, end)].append(render_decl.render_explicit_class())
                if render_decl.dataclass_policy.is_dataclass:
                    needs_dc = True
                notes.append(f"materialized {d.qualname}")
            span_edits = [
                LineSpanEdit(s, e, "\n\n\n".join(rendered_blocks))
                for (s, e), rendered_blocks in sorted(by_span.items())
            ]
            after = apply_line_span_edits(mod.source, span_edits)
            req_imps: list[tuple[str, str]] = []
            if needs_dc:
                req_imps.append(("dataclasses", "dataclass"))
            if needs_classvar:
                req_imps.append(("typing", "ClassVar"))
            if req_imps:
                after = ensure_module_imports(
                    after,
                    req_imps,
                    current_module=mod.module_name,
                )
            if after != mod.source:
                edits.append(FileEdit(mod.path, mod.source, after))

        candidate = MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Materialized {len(notes)} dynamic class declaration(s) across {len(edits)} file(s).",
            edits=tuple(edits),
            proof_notes=tuple(notes),
        )
        violations = _verify_quotient_or_syntax(graph, candidate)
        if violations:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused unsound declaration normalization: {'; '.join(violations[:3])}",
                edits=(),
                proof_notes=violations,
            )
        return candidate


def _verify_quotient_or_syntax(
    before_graph: ProgramGraph,
    plan: MorphismPlan,
) -> tuple[str, ...]:
    if not plan.edits:
        return ()
    overrides: dict[Path, str] = {}
    for edit in plan.edits:
        if edit.after_source:
            try:
                ast.parse(edit.after_source)
            except SyntaxError as exc:
                return (f"{edit.path}: syntax error after morphism: {exc}",)
        overrides[edit.path] = edit.after_source
    if not _plan_uses_quotient_oracle(plan.operation_id):
        return ()
    try:
        after_decls, after_resolved = before_graph.resolve_classes_with_overrides(
            overrides
        )
    except InconsistentC3MroError as exc:
        return (f"C3 linearization failure: {exc}",)

    before_resolved: dict[str, StaticResolvedClass] = dict(
        before_graph.resolved_classes
    )
    added_set = set(plan.added_classes)
    if added_set:
        for qual, before_cls in list(before_resolved.items()):
            after_cls = after_resolved.get(qual)
            if after_cls is None:
                continue
            after_winners = after_cls.winner_map()
            lifted_winners: list[tuple[str, str]] = []
            changed = False
            for m_name, w_before in before_cls.member_winners:
                w_after = after_winners.get(m_name, "")
                if (
                    w_after in added_set
                    and w_before in before_graph.declarations
                    and w_after in after_decls
                ):
                    b_mem = before_graph.declarations[w_before].member_map().get(m_name)
                    a_mem = after_decls[w_after].member_map().get(m_name)
                    if (
                        b_mem is not None
                        and a_mem is not None
                        and b_mem.body_digest == a_mem.body_digest
                    ):
                        lifted_winners.append((m_name, w_after))
                        changed = True
                        continue
                lifted_winners.append((m_name, w_before))
            if changed:
                before_resolved[qual] = replace(
                    before_cls, member_winners=tuple(lifted_winners)
                )

    raw_violations = verify_class_quotient_soundness(
        before_resolved,
        after_resolved,
        quotient_map=plan.quotient_dict(),
    )
    if not raw_violations:
        return ()
    baseline = before_graph.baseline_quotient_violations()
    return tuple(v for v in raw_violations if v not in baseline)


def _extract_violation_culprits(
    graph: ProgramGraph,
    violations: Sequence[str],
) -> set[str]:
    culprits: set[str] = set()
    for v in violations:
        head = v.split(":", 1)[0].strip()
        if head in graph.declarations:
            culprits.add(head)
            culprits.update(graph.resolved_classes[head].mro)
        elif "." in head:
            cls_part = head.rsplit(".", 1)[0]
            if cls_part in graph.declarations:
                culprits.add(cls_part)
                culprits.update(graph.resolved_classes[cls_part].mro)
        if "'" in v:
            for token in v.split("'")[1::2]:
                if token in graph.declarations:
                    culprits.add(token)
    return culprits


def _rewrite_class_references_across_sources(
    graph: ProgramGraph,
    working_sources: dict[Path, str],
    *,
    renames_by_qual: Mapping[str, tuple[str, str, str, str]],
    dead_pruned_imports: set[tuple[str, str]],
) -> None:
    """Prune dead imports and rewrite ``old_qual -> canon_qual`` references across writable files."""
    if not dead_pruned_imports and not renames_by_qual:
        return
    relevant_dead_names = {s for _, s in dead_pruned_imports}
    relevant_old_names = {info[1] for info in renames_by_qual.values()}
    for mod in graph.modules:
        if not mod.is_writable:
            continue
        has_dead_imp = bool(relevant_dead_names & mod.import_bindings.keys())
        has_rename_cand = (
            bool(relevant_old_names & mod.name_uses.keys())
            or bool(relevant_old_names & mod.import_bindings.keys())
            or any(
                graph._follow_reexports(bt) in renames_by_qual
                for bt in mod.import_bindings.values()
            )
            or any(
                info[0] in mod.import_bindings.values()
                for info in renames_by_qual.values()
            )
        )
        if not has_dead_imp and not has_rename_cand:
            continue
        mod_src = working_sources[mod.path]
        if has_dead_imp:
            mod_src = _prune_imported_symbols(
                mod_src,
                dead_pruned_imports,
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )

        active_renames: list[tuple[str, str, str, str, str]] = []
        for dup_q, (
            dup_mod_name,
            dup_s,
            canon_mod_name,
            canon_s,
        ) in renames_by_qual.items():
            if mod.module_name == dup_mod_name:
                if dup_s in mod.name_uses or dup_s in mod_src:
                    active_renames.append(
                        (dup_s, dup_mod_name, dup_s, canon_mod_name, canon_s)
                    )
                continue
            bound = mod.import_bindings.get(dup_s)
            if bound and graph._follow_reexports(bound) == dup_q:
                active_renames.append(
                    (dup_s, dup_mod_name, dup_s, canon_mod_name, canon_s)
                )
                continue
            for local_alias, b_target in mod.import_bindings.items():
                if graph._follow_reexports(b_target) == dup_q and local_alias != dup_s:
                    active_renames.append(
                        (local_alias, dup_mod_name, dup_s, canon_mod_name, canon_s)
                    )
            if any(bm == dup_mod_name for bm in mod.import_bindings.values()):
                active_renames.append(
                    (dup_s, dup_mod_name, dup_s, canon_mod_name, canon_s)
                )

        if active_renames:
            cross_mod_prunes: set[tuple[str, str]] = set()
            for local_s, dup_mod_name, dup_s, canon_mod_name, _ in active_renames:
                if dup_mod_name != canon_mod_name:
                    cross_mod_prunes.add((dup_mod_name, dup_s))
                    bound_t = mod.import_bindings.get(local_s, "")
                    if "." in bound_t:
                        b_m, b_s = bound_t.rsplit(".", 1)
                        cross_mod_prunes.add((b_m, b_s))
            if cross_mod_prunes:
                mod_src = _prune_imported_symbols(
                    mod_src,
                    cross_mod_prunes,
                    current_module=mod.module_name,
                    is_package_init=mod.is_package_init,
                )
            needed_imports: list[tuple[str, str]] = []
            for (
                local_s,
                dup_mod_name,
                _dup_s,
                canon_mod_name,
                canon_s,
            ) in active_renames:
                same_mod = dup_mod_name == canon_mod_name
                mod_aliases = tuple(
                    local_k
                    for local_k, target_m in mod.import_bindings.items()
                    if target_m == dup_mod_name
                )
                if local_s != canon_s or same_mod or mod_aliases:
                    mod_src = rename_module_symbol(
                        mod_src,
                        local_s,
                        canon_s,
                        module_aliases=mod_aliases,
                        include_declarations=False,
                        rewrite_import_from_modules=(dup_mod_name,) if same_mod else (),
                        current_module=mod.module_name,
                        is_package_init=mod.is_package_init,
                    )
                if (
                    canon_mod_name != mod.module_name
                    and not mod_aliases
                    and all(part.isidentifier() for part in canon_mod_name.split("."))
                ):
                    needed_imports.append((canon_mod_name, canon_s))
            if needed_imports:
                mod_src = ensure_module_imports(
                    mod_src,
                    needed_imports,
                    current_module=mod.module_name,
                )
        working_sources[mod.path] = mod_src


class QuotientMergeOperation(RefactorRecipeOperation):
    """Merge Theorem 4.8 (``m_A = m_B``) duplicate classes and prune dead explicit/dynamic trees."""

    verb_name = "quotient-merge"
    aliases = ("collapse-duplicate", "delete-dead-class", "delete-unused-declaration")
    summary = "Collapse Theorem 4.8 (m_A = m_B) duplicate nominal classes and delete certified dead trees."

    def _build_candidate_for_items(
        self,
        graph: ProgramGraph,
        initial_sources: Mapping[Path, str],
        dead_quals: Sequence[str],
        dup_pairs: Sequence[tuple[str, str]],
    ) -> MorphismPlan:
        working_sources = dict(initial_sources)
        names_to_remove_by_path: dict[Path, list[str]] = defaultdict(list)
        dead_pruned_imports: set[tuple[str, str]] = set()
        renames_by_qual: dict[str, tuple[str, str, str, str]] = {}
        removed: list[str] = []

        for qual in dead_quals:
            decl = graph.declarations[qual]
            mod = graph.class_module[qual]
            names_to_remove_by_path[mod.path].append(decl.simple_name)
            dead_pruned_imports.add((mod.module_name, decl.simple_name))
            removed.append(qual)

        for dup_q, canon_q in dup_pairs:
            dup_decl = graph.declarations[dup_q]
            dup_mod = graph.class_module[dup_q]
            canon_decl = graph.declarations[canon_q]
            names_to_remove_by_path[dup_mod.path].append(dup_decl.simple_name)
            removed.append(dup_q)
            renames_by_qual[dup_q] = (
                dup_mod.module_name,
                dup_decl.simple_name,
                canon_decl.module_name,
                canon_decl.simple_name,
            )

        for path, cls_names in names_to_remove_by_path.items():
            working_sources[path] = remove_nominal_classes(
                working_sources[path],
                cls_names,
                prune_empty_type_checking=True,
            )

        _rewrite_class_references_across_sources(
            graph,
            working_sources,
            renames_by_qual=renames_by_qual,
            dead_pruned_imports=dead_pruned_imports,
        )
        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Collapsed {len(dup_pairs)} duplicate class(es) and pruned "
                f"{len(dead_quals)} dead class(es) across {len(edits)} file(s)."
            ),
            edits=edits,
            quotient_map=tuple(dup_pairs),
            removed_classes=tuple(removed),
        )

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        candidate_dead = {
            f.symbol
            for f in DeadNominalClassLaw().check(graph)
            if f.symbol in graph.declarations
            and _matches_targets(graph.class_module[f.symbol], f.symbol, targets, graph)
        }
        settled = True
        while settled:
            settled = False
            for qual in list(candidate_dead):
                surviving_children = [
                    c
                    for c in graph.direct_subclasses_of.get(qual, ())
                    if c not in candidate_dead
                ]
                if surviving_children:
                    candidate_dead.remove(qual)
                    settled = True
        ordered_dead = sorted(candidate_dead)
        removed_set = set(ordered_dead)

        dup_pairs: list[tuple[str, str]] = []
        for cluster in graph.compute_removable_class_ledger().duplicate_clusters:
            canon_q = cluster.anchor_qualname
            for dup_q in cluster.removable_qualnames:
                if dup_q in removed_set:
                    continue
                dup_decl = graph.declarations[dup_q]
                dup_mod = graph.class_module[dup_q]
                if not _matches_targets(dup_mod, dup_q, targets, graph):
                    continue
                same_mod_collisions = [
                    d
                    for d in dup_mod.declarations
                    if d.simple_name == dup_decl.simple_name
                ]
                if len(same_mod_collisions) > 1:
                    continue
                dup_pairs.append((dup_q, canon_q))
                removed_set.add(dup_q)

        if not ordered_dead and not dup_pairs:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary="Collapsed 0 duplicate class(es) and pruned 0 dead class(es) across 0 file(s).",
                edits=(),
            )

        candidate = self._build_candidate_for_items(
            graph, initial_sources, ordered_dead, dup_pairs
        )
        violations = _verify_quotient_or_syntax(graph, candidate)
        if not violations:
            return candidate

        # 1-shot culprit pruning on offending MRO / quotient symbols
        culprits = _extract_violation_culprits(graph, violations)
        if culprits:
            pruned_dead = [
                q
                for q in ordered_dead
                if q not in culprits
                and not (set(graph.subclasses_of.get(q, ())) & culprits)
            ]
            # Re-settle dead tree invariant after culprit removal
            dead_keep = set(pruned_dead)
            changed = True
            while changed:
                changed = False
                for q in list(dead_keep):
                    if [
                        c
                        for c in graph.direct_subclasses_of.get(q, ())
                        if c not in dead_keep
                    ]:
                        dead_keep.remove(q)
                        changed = True
            pruned_dups = [
                (d_q, c_q)
                for d_q, c_q in dup_pairs
                if d_q not in culprits and c_q not in culprits
            ]
            if pruned_dead or pruned_dups:
                cand2 = self._build_candidate_for_items(
                    graph, initial_sources, sorted(dead_keep), pruned_dups
                )
                if not _verify_quotient_or_syntax(graph, cand2):
                    return cand2

        # Separate dead-only vs dup-bisection fallback
        if ordered_dead:
            cand_dead = self._build_candidate_for_items(
                graph, initial_sources, ordered_dead, ()
            )
            if not _verify_quotient_or_syntax(graph, cand_dead):
                good_dups: list[tuple[str, str]] = []

                def _bisect_dups(
                    chunk: Sequence[tuple[str, str]], depth: int = 0
                ) -> None:
                    if not chunk:
                        return
                    trial_plan = self._build_candidate_for_items(
                        graph, initial_sources, ordered_dead, [*good_dups, *chunk]
                    )
                    if not _verify_quotient_or_syntax(graph, trial_plan):
                        good_dups.extend(chunk)
                        return
                    if len(chunk) == 1 or depth >= 6:
                        return
                    mid = len(chunk) // 2
                    _bisect_dups(chunk[:mid], depth + 1)
                    _bisect_dups(chunk[mid:], depth + 1)

                _bisect_dups(dup_pairs)
                return self._build_candidate_for_items(
                    graph, initial_sources, ordered_dead, good_dups
                )

        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Refused quotient merge due to CPython oracle violation: {'; '.join(violations[:3])}",
            edits=(),
            proof_notes=violations,
        )


class DissolveDataLeafFamilyOperation(SyntaxVerifiedMorphism):
    """Dissolve zero-method explicit and dynamic dataclass leaves into nominal parent instances."""

    verb_name = "dissolve-data-leaves"
    aliases = ("dissolve-constant-leaves", "collapse-data-leaves")
    summary = (
        "Replace zero-method, zero-G^req explicit or dynamic dataclass leaf subclasses "
        "(Thm. 3.2 chi=1, Thm. 4.8 i_L=i_P) with direct immutable instances of their nominal parent."
    )

    def _rewrite_zero_arg_calls(self, source: str, leaf_names: frozenset[str]) -> str:
        """Rewrite 0-argument constructor calls ``LeafName()`` to ``LeafName``."""
        if not leaf_names:
            return source
        tree = ast.parse(source)
        replacements: list[tuple[int, int, int, int, str]] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in leaf_names
                and not node.args
                and not node.keywords
                and node.end_lineno is not None
                and node.end_col_offset is not None
            ):
                replacements.append(
                    (
                        node.lineno,
                        node.col_offset,
                        node.end_lineno,
                        node.end_col_offset,
                        node.func.id,
                    )
                )
        return _replace_ast_expr_spans(source, replacements)

    def _leaf_uses_are_dissolvable(
        self,
        graph: ProgramGraph,
        working_sources: Mapping[Path, str],
        leaf_mod: ParsedModule,
        leaf_simple: str,
        decl_span: tuple[int, int],
        allowed_instance_members: frozenset[str],
    ) -> bool:
        for check_mod in graph.modules:
            if leaf_simple not in check_mod.name_uses:
                continue
            if check_mod.path != leaf_mod.path and not check_mod.is_writable:
                return False
            c_tree = ast.parse(working_sources.get(check_mod.path, check_mod.source))
            parent_map = {
                child: parent
                for parent in ast.walk(c_tree)
                for child in ast.iter_child_nodes(parent)
            }
            for node in ast.walk(c_tree):
                if not (
                    isinstance(node, ast.Name)
                    and node.id == leaf_simple
                    and isinstance(node.ctx, ast.Load)
                ):
                    continue
                if (
                    check_mod.path == leaf_mod.path
                    and decl_span[0] <= node.lineno <= decl_span[1]
                ):
                    continue
                p = parent_map.get(node)
                is_zero_arg_call = (
                    isinstance(p, ast.Call)
                    and p.func is node
                    and not p.args
                    and not p.keywords
                )
                is_inst_attr_read = (
                    isinstance(p, ast.Attribute)
                    and p.value is node
                    and isinstance(p.ctx, ast.Load)
                    and p.attr in allowed_instance_members
                )
                if not (is_zero_arg_call or is_inst_attr_read):
                    return False
        return True

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        dissolved: list[str] = []
        notes: list[str] = []
        dissolved_simple_by_mod: dict[str, set[str]] = defaultdict(set)
        grouped_by_span: dict[Path, dict[tuple[int, int], list[tuple[str, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        imports_by_path: dict[Path, list[tuple[str, str]]] = defaultdict(list)
        trees_by_path: dict[Path, ast.Module] = {}

        for fam in graph.compute_removable_class_ledger().data_leaf_clusters:
            parent_q = fam.anchor_qualname
            if parent_q not in graph.declarations or not graph.is_writable_prod_class(
                parent_q
            ):
                continue
            parent_rcls = graph.resolved_classes[parent_q]
            parent_decl = parent_rcls.declaration
            mro_decls = [
                graph.declarations[a]
                for a in parent_rcls.mro
                if a in graph.declarations
            ]
            parent_is_dc = any(d.dataclass_policy.is_dataclass for d in mro_decls)
            parent_is_frozen = any(
                d.dataclass_policy.is_dataclass and d.dataclass_policy.frozen
                for d in mro_decls
            )
            if (
                not parent_is_dc
                or not parent_is_frozen
                or (
                    parent_decl.dataclass_policy.is_dataclass
                    and not parent_decl.dataclass_policy.init
                )
                or parent_rcls.has_registration_contract
                or parent_rcls.effective_abstract_methods
                or "__init__" in parent_rcls.winner_map()
            ):
                continue
            parent_mod = graph.class_module[parent_q]
            allowed_fields: dict[str, FieldMember] = {}
            for anc_q in reversed(parent_rcls.mro):
                if anc_q in graph.declarations:
                    for m in graph.declarations[anc_q].members:
                        if isinstance(m, FieldMember) and m.is_init:
                            allowed_fields[m.name] = m
            required_no_default = {
                fname for fname, fm in allowed_fields.items() if not fm.has_default
            }
            allowed_inst_members = frozenset(allowed_fields) | frozenset(
                parent_rcls.winner_map()
            )

            for leaf_q in fam.removable_qualnames:
                leaf_decl = graph.declarations[leaf_q]
                leaf_mod = graph.class_module[leaf_q]
                if not (
                    _matches_targets(leaf_mod, leaf_q, targets, graph)
                    or _matches_targets(parent_mod, parent_q, targets, graph)
                ):
                    continue
                kw_bindings: list[tuple[str, str]] = []
                valid_leaf = True
                bound_names: set[str] = set()
                for mem in leaf_decl.members:
                    if isinstance(mem, AttributeMember):
                        if mem.name not in allowed_fields or not mem.value_expr:
                            valid_leaf = False
                            break
                        kw_bindings.append((mem.name, mem.value_expr))
                        bound_names.add(mem.name)
                    elif (
                        isinstance(mem, FieldMember)
                        and mem.has_default
                        and mem.default_expr
                    ):
                        if mem.name not in allowed_fields:
                            valid_leaf = False
                            break
                        kw_bindings.append((mem.name, mem.default_expr))
                        bound_names.add(mem.name)
                    else:
                        valid_leaf = False
                        break
                if not valid_leaf or not (required_no_default <= bound_names):
                    continue

                mod_tree = trees_by_path.get(leaf_mod.path)
                if mod_tree is None:
                    mod_tree = ast.parse(working_sources[leaf_mod.path])
                    trees_by_path[leaf_mod.path] = mod_tree
                start_ln, end_ln = _statement_decorated_span(
                    mod_tree, leaf_decl.lineno, leaf_decl.end_lineno
                )
                if not self._leaf_uses_are_dissolvable(
                    graph,
                    working_sources,
                    leaf_mod,
                    leaf_decl.simple_name,
                    (start_ln, end_ln),
                    allowed_inst_members,
                ):
                    continue

                indent = " " * leaf_decl.col_offset
                kw_txt = ", ".join(f"{k}={v}" for k, v in kw_bindings)
                inst_stmt = f"{indent}{leaf_decl.simple_name} = {parent_decl.simple_name}({kw_txt})"
                grouped_by_span[leaf_mod.path][(start_ln, end_ln)].append(
                    (leaf_decl.simple_name, inst_stmt)
                )
                if parent_mod.module_name != leaf_mod.module_name:
                    imports_by_path[leaf_mod.path].append(
                        (parent_mod.module_name, parent_decl.simple_name)
                    )
                dissolved.append(leaf_q)
                dissolved_simple_by_mod[leaf_mod.module_name].add(leaf_decl.simple_name)
                notes.append(
                    f"dissolved {leaf_q} -> {parent_decl.simple_name}({kw_txt})"
                )

        for mod_path, span_map in grouped_by_span.items():
            src_lines = working_sources[mod_path].splitlines()
            p_edits: list[LineSpanEdit] = []
            for (start_ln, end_ln), items in sorted(span_map.items()):
                orig_slice = "\n".join(src_lines[start_ln - 1 : end_ln])
                rem_stmt = remove_nominal_classes(
                    orig_slice + "\n",
                    [item[0] for item in items],
                    prune_empty_type_checking=False,
                ).rstrip("\n")
                inst_block = "\n".join(item[1] for item in items)
                rep = f"{rem_stmt}\n{inst_block}" if rem_stmt.strip() else inst_block
                p_edits.append(LineSpanEdit(start_ln, end_ln, rep))
            updated = apply_line_span_edits(working_sources[mod_path], p_edits)
            if imports_by_path[mod_path]:
                m_obj = graph.modules_by_path[mod_path]
                updated = ensure_module_imports(
                    updated, imports_by_path[mod_path], current_module=m_obj.module_name
                )
            working_sources[mod_path] = updated

        if dissolved:
            dissolved_set = set(dissolved)
            all_dissolved_simples = frozenset(
                s for s_set in dissolved_simple_by_mod.values() for s in s_set
            )
            for mod in graph.modules:
                if not mod.is_writable:
                    continue
                candidate_simples: set[str] = set()
                for s_name in all_dissolved_simples:
                    if s_name in dissolved_simple_by_mod.get(mod.module_name, set()):
                        candidate_simples.add(s_name)
                    elif s_name in mod.import_bindings:
                        followed = graph._follow_reexports(mod.import_bindings[s_name])
                        if followed in dissolved_set:
                            candidate_simples.add(s_name)
                if candidate_simples:
                    working_sources[mod.path] = self._rewrite_zero_arg_calls(
                        working_sources[mod.path], frozenset(candidate_simples)
                    )

        edits = _compose_file_edits(initial_sources, working_sources)
        candidate = MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Dissolved {len(dissolved)} zero-method dataclass leaf class(es) into "
                f"direct nominal parent instances across {len(edits)} file(s)."
            ),
            edits=edits,
            removed_classes=tuple(dissolved),
            proof_notes=tuple(notes),
        )
        violations = _verify_quotient_or_syntax(graph, candidate)
        if violations:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused data-leaf dissolution: {'; '.join(violations[:3])}",
                edits=(),
                proof_notes=violations,
            )
        return candidate


class _TypeExprSubstituter(ast.NodeTransformer):
    def __init__(self, subst: Mapping[str, ast.expr]) -> None:
        self._subst = subst

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in self._subst:
            return copy.deepcopy(self._subst[node.id])
        return node


class _MemberAnnotationTypeVarRewriter(ast.NodeTransformer):
    def __init__(self, subst: Mapping[str, ast.expr]) -> None:
        self._expr_sub = _TypeExprSubstituter(subst)

    def _sub_ann(self, ann: ast.expr | None) -> ast.expr | None:
        if ann is None:
            return None
        out = self._expr_sub.visit(copy.deepcopy(ann))
        assert isinstance(out, ast.expr)
        return out

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = self._sub_ann(node.annotation)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        self.generic_visit(node)
        node.returns = self._sub_ann(node.returns)
        return node

    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> ast.AsyncFunctionDef:
        self.generic_visit(node)
        node.returns = self._sub_ann(node.returns)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        self.generic_visit(node)
        adapted = self._sub_ann(node.annotation)
        if adapted is not None:
            node.annotation = adapted
        return node


def _substitute_typevars_in_folded_members(
    raw_lines: Sequence[str], type_arg_map: Mapping[str, str]
) -> list[str]:
    if not type_arg_map or not raw_lines:
        return list(raw_lines)
    subst: dict[str, ast.expr] = {}
    for k, v in type_arg_map.items():
        if k == v:
            continue
        try:
            subst[k] = ast.parse(v, mode="eval").body
        except SyntaxError:
            return list(raw_lines)
    if not subst:
        return list(raw_lines)
    wrapper = "class _FoldedCarrier:\n" + "\n".join(raw_lines)
    try:
        mod_tree = ast.parse(wrapper)
    except SyntaxError:
        return list(raw_lines)
    cls_node = mod_tree.body[0]
    if not isinstance(cls_node, ast.ClassDef):
        return list(raw_lines)
    rewritten = _MemberAnnotationTypeVarRewriter(subst).visit(cls_node)
    ast.fix_missing_locations(rewritten)
    return ast.unparse(rewritten).splitlines()[1:]


class CollapseHierarchyOperation(RefactorRecipeOperation):
    """Collapse certified single-consumer parent/mixin classes into their sole child (#1837)."""

    verb_name = "collapse-hierarchy"
    aliases = (
        "collapse-mixin",
        "collapse-sole-subclass",
        "collapse-field-subset-mixin",
    )
    summary = (
        "Collapse single-consumer base/mixin classes into their sole subclass with exact "
        "C3 diamond left-shadowing and G^req registration proofs."
    )

    def _fold_into_explicit_child(
        self,
        working_graph: ProgramGraph,
        working_sources: Mapping[Path, str],
        parent_q: str,
        child_q: str,
    ) -> dict[Path, str] | None:
        parent_rcls = working_graph.resolved_classes[parent_q]
        child_rcls = working_graph.resolved_classes[child_q]
        parent_decl = parent_rcls.declaration
        child_decl = child_rcls.declaration
        parent_mod = working_graph.class_module[parent_q]
        child_mod = working_graph.class_module[child_q]

        if parent_q not in child_rcls.mro:
            return None
        p_idx = child_rcls.mro.index(parent_q)
        left_ancestors = set(child_rcls.mro[:p_idx])
        shadowed_members = {
            m.name
            for anc_q in left_ancestors
            if anc_q in working_graph.declarations
            for m in working_graph.declarations[anc_q].members
        }
        members_to_fold = [
            m
            for m in parent_decl.members
            if m.name not in shadowed_members and m.name != "__slots__"
        ]
        if (
            not parent_rcls.uses_abc_meta
            and child_rcls.uses_abc_meta
            and any(
                isinstance(m, MethodMember) and m.is_abstract for m in members_to_fold
            )
        ):
            return None

        extra_imports: list[tuple[str, str]] = []
        replacement_bases: list[str] = []
        for b_expr in parent_decl.base_exprs:
            b_clean = b_expr.strip()
            if b_clean == "object":
                continue
            b_qual = working_graph.resolve_symbol(parent_mod.module_name, b_clean)
            if parent_mod.module_name != child_mod.module_name:
                if b_qual in working_graph.declarations:
                    b_decl = working_graph.declarations[b_qual]
                    b_mod = working_graph.class_module[b_qual]
                    if b_mod.module_name != child_mod.module_name:
                        extra_imports.append((b_mod.module_name, b_decl.simple_name))
                    b_sub = ("[" + b_clean.split("[", 1)[1]) if "[" in b_clean else ""
                    if b_sub:
                        for sub_id in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", b_sub):
                            if (
                                sub_id in parent_mod.import_bindings
                                and sub_id not in child_mod.import_bindings
                            ):
                                t_s = parent_mod.import_bindings[sub_id]
                                if "." in t_s:
                                    extra_imports.append(tuple(t_s.rsplit(".", 1)))  # type: ignore[arg-type]
                            elif (
                                f"{parent_mod.module_name}.{sub_id}"
                                in working_graph.declarations
                            ):
                                extra_imports.append((parent_mod.module_name, sub_id))
                    b_clean = b_decl.simple_name + b_sub
                else:
                    short_b = _short_ident(b_clean)
                    if short_b in parent_mod.import_bindings:
                        target_sym = parent_mod.import_bindings[short_b]
                        if "." in target_sym:
                            m_part, s_part = target_sym.rsplit(".", 1)
                            extra_imports.append((m_part, s_part))
            replacement_bases.append(b_clean)

        if parent_mod.module_name != child_mod.module_name and members_to_fold:
            folded_lines: list[str] = []
            for m in members_to_fold:
                m.emit_lines(folded_lines)
            folded_ast = ast.parse("class _Tmp:\n" + "\n".join(folded_lines))
            used_idents = {
                n.id
                for n in ast.walk(folded_ast)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            top_fn_names = {
                f.name
                for f in parent_mod.functions
                if not f.is_method and not f.is_nested
            }
            for ident in sorted(used_idents):
                if (
                    ident in parent_mod.import_bindings
                    and ident not in child_mod.import_bindings
                ):
                    t_sym = parent_mod.import_bindings[ident]
                    if "." in t_sym:
                        m_part, s_part = t_sym.rsplit(".", 1)
                        if s_part == ident:
                            extra_imports.append((m_part, s_part))
                else:
                    local_q = f"{parent_mod.module_name}.{ident}"
                    if local_q != parent_q and (
                        local_q in working_graph.declarations or ident in top_fn_names
                    ):
                        extra_imports.append((parent_mod.module_name, ident))

        child_src = working_sources[child_mod.path]
        child_tree = ast.parse(child_src)
        cls_node = _find_classdef_node(
            child_tree, child_decl.simple_name, child_decl.lineno
        )
        if cls_node is None:
            return None

        new_bases: list[str] = []
        replaced_any = False
        resolved_type_arg_map: dict[str, str] = {}
        parent_generic_params: list[str] = []
        for pb_raw in parent_decl.base_exprs:
            if (
                _short_ident(pb_raw) == "Generic"
                and "[" in pb_raw
                and pb_raw.endswith("]")
            ):
                parent_generic_params = [
                    x.strip()
                    for x in pb_raw.split("[", 1)[1][:-1].split(",")
                    if x.strip()
                ]
                break
        for b_node in cls_node.bases:
            b_txt = ast.unparse(b_node).strip()
            if _short_ident(b_txt) == parent_decl.simple_name:
                replaced_any = True
                type_arg_map: dict[str, str] = {}
                if parent_generic_params and isinstance(b_node, ast.Subscript):
                    sl = b_node.slice
                    arg_txts = (
                        [ast.unparse(e).strip() for e in sl.elts]
                        if isinstance(sl, ast.Tuple)
                        else [ast.unparse(sl).strip()]
                    )
                    if len(arg_txts) == len(parent_generic_params):
                        type_arg_map = dict(
                            zip(parent_generic_params, arg_txts, strict=True)
                        )
                        resolved_type_arg_map = dict(type_arg_map)
                for rb in replacement_bases:
                    rb_inst = rb
                    if type_arg_map:
                        for tp_k, tp_v in type_arg_map.items():
                            rb_inst = re.sub(rf"\b{re.escape(tp_k)}\b", tp_v, rb_inst)
                        if _short_ident(rb_inst) == "Generic" and "[" in rb_inst:
                            # Keep Generic[...] only for type arguments that remain TypeVars (not builtin/concrete classes in graph)
                            g_args = [
                                x.strip()
                                for x in rb_inst.split("[", 1)[1][:-1].split(",")
                                if x.strip()
                            ]
                            free_tvs = [
                                ga
                                for ga in g_args
                                if ga.isidentifier()
                                and ga
                                not in (
                                    "int",
                                    "str",
                                    "float",
                                    "bool",
                                    "bytes",
                                    "object",
                                    "None",
                                )
                                and working_graph.resolve_symbol(
                                    child_mod.module_name, ga
                                )
                                not in working_graph.declarations
                            ]
                            if not free_tvs:
                                continue
                            rb_inst = f"Generic[{', '.join(free_tvs)}]"
                            if (
                                "Generic" not in child_mod.import_bindings
                                and "typing" not in child_mod.import_bindings
                            ):
                                extra_imports.append(("typing", "Generic"))
                    if rb_inst not in new_bases:
                        new_bases.append(rb_inst)
            else:
                if b_txt not in new_bases:
                    new_bases.append(b_txt)
        if not replaced_any:
            return None

        kw_parts = [
            f"{kw.arg}={ast.unparse(kw.value)}"
            if kw.arg
            else f"**{ast.unparse(kw.value)}"
            for kw in cls_node.keywords
        ]
        all_header_args = [*new_bases, *kw_parts]
        bases_clause = f"({', '.join(all_header_args)})" if all_header_args else ""
        indent = " " * cls_node.col_offset
        body_indent = " " * (cls_node.col_offset + 4)

        body_first = cls_node.body[0]
        new_header = f"{indent}class {cls_node.name}{bases_clause}:"
        reindented = ""
        if members_to_fold:
            emitted_raw: list[str] = []
            for m in members_to_fold:
                m.emit_lines(emitted_raw)
            if resolved_type_arg_map:
                emitted_raw = _substitute_typevars_in_folded_members(
                    emitted_raw, resolved_type_arg_map
                )
            reindented = "\n".join(
                f"{body_indent}{ln[4:]}"
                if ln.startswith("    ")
                else (f"{body_indent}{ln}" if ln else "")
                for ln in emitted_raw
            )

        child_edits: list[LineSpanEdit] = []
        if body_first.lineno <= cls_node.lineno:
            block_lines = [new_header]
            kept_body: list[str] = []
            doc_line = ""
            for idx_b, st in enumerate(cls_node.body):
                is_doc_st = (
                    idx_b == 0
                    and isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Constant)
                    and isinstance(st.value.value, str)
                )
                is_placeholder = isinstance(st, ast.Pass) or (
                    isinstance(st, ast.Expr) and ast.unparse(st.value).strip() == "..."
                )
                if is_doc_st:
                    doc_line = _indent_stmt_node(st, body_indent)
                elif not (is_placeholder and reindented):
                    kept_body.append(_indent_stmt_node(st, body_indent))
            if doc_line:
                block_lines.append(doc_line)
            if reindented:
                block_lines.append(reindented)
            if kept_body:
                block_lines.extend(kept_body)
            elif not reindented:
                block_lines.append(f"{body_indent}pass")
            child_edits.append(
                LineSpanEdit(
                    cls_node.lineno,
                    cls_node.end_lineno or cls_node.lineno,
                    "\n".join(block_lines),
                )
            )
        else:
            header_end = body_first.lineno - 1
            child_edits.append(LineSpanEdit(cls_node.lineno, header_end, new_header))
            if reindented:
                has_doc = (
                    isinstance(body_first, ast.Expr)
                    and isinstance(body_first.value, ast.Constant)
                    and isinstance(body_first.value.value, str)
                )
                child_src_lines = child_src.splitlines()
                if has_doc:
                    doc_end = body_first.end_lineno or body_first.lineno
                    rest_is_pass = len(cls_node.body) == 2 and isinstance(
                        cls_node.body[1], ast.Pass
                    )
                    doc_text = "\n".join(
                        child_src_lines[body_first.lineno - 1 : doc_end]
                    )
                    span_end = (
                        (cls_node.body[1].end_lineno or cls_node.body[1].lineno)
                        if rest_is_pass
                        else doc_end
                    )
                    child_edits.append(
                        LineSpanEdit(
                            body_first.lineno, span_end, f"{doc_text}\n{reindented}"
                        )
                    )
                elif len(cls_node.body) == 1 and (
                    isinstance(body_first, ast.Pass)
                    or (
                        isinstance(body_first, ast.Expr)
                        and ast.unparse(body_first.value).strip() == "..."
                    )
                ):
                    b_end = body_first.end_lineno or body_first.lineno
                    child_edits.append(
                        LineSpanEdit(body_first.lineno, b_end, reindented)
                    )
                else:
                    first_line_txt = child_src_lines[body_first.lineno - 1]
                    child_edits.append(
                        LineSpanEdit(
                            body_first.lineno,
                            body_first.lineno,
                            f"{reindented}\n{first_line_txt}",
                        )
                    )

        trial = dict(working_sources)
        updated_child = apply_line_span_edits(child_src, child_edits)
        if parent_mod.path == child_mod.path:
            updated_child = remove_nominal_classes(
                updated_child,
                (parent_decl.simple_name,),
                prune_empty_type_checking=True,
            )
        else:
            trial[parent_mod.path] = remove_nominal_classes(
                trial[parent_mod.path],
                (parent_decl.simple_name,),
                prune_empty_type_checking=True,
            )
            updated_child = _prune_imported_symbols(
                updated_child,
                {(parent_mod.module_name, parent_decl.simple_name)},
                current_module=child_mod.module_name,
                is_package_init=child_mod.is_package_init,
            )
            if extra_imports:
                updated_child = ensure_module_imports(
                    updated_child,
                    extra_imports,
                    current_module=child_mod.module_name,
                )
        trial[child_mod.path] = updated_child
        if working_graph.qual_non_base_use_counts.get(parent_q, 0) > 0 or (
            parent_decl.simple_name in updated_child
        ):
            _rewrite_class_references_across_sources(
                working_graph,
                trial,
                renames_by_qual={
                    parent_q: (
                        parent_mod.module_name,
                        parent_decl.simple_name,
                        child_mod.module_name,
                        child_decl.simple_name,
                    )
                },
                dead_pruned_imports=set(),
            )
        return trial

    def _fold_empty_parent_into_dynamic_child(
        self,
        working_graph: ProgramGraph,
        working_sources: Mapping[Path, str],
        parent_q: str,
        child_q: str,
    ) -> dict[Path, str] | None:
        parent_decl = working_graph.declarations[parent_q]
        if parent_decl.members or len(parent_decl.base_exprs) != 1:
            return None
        parent_mod = working_graph.class_module[parent_q]
        child_mod = working_graph.class_module[child_q]
        base_expr = parent_decl.base_exprs[0].strip()
        if base_expr == "object":
            return None
        base_qual = working_graph.resolve_symbol(parent_mod.module_name, base_expr)
        replacement_simple = (
            working_graph.declarations[base_qual].simple_name
            if base_qual in working_graph.declarations
            else _short_ident(base_expr)
        )
        trial = dict(working_sources)
        child_src = trial[child_mod.path]
        if parent_mod.path != child_mod.path:
            child_src = _prune_imported_symbols(
                child_src,
                {(parent_mod.module_name, parent_decl.simple_name)},
                current_module=child_mod.module_name,
                is_package_init=child_mod.is_package_init,
            )
        child_src = rename_module_symbol(
            child_src,
            parent_decl.simple_name,
            replacement_simple,
            include_declarations=False,
            current_module=child_mod.module_name,
            is_package_init=child_mod.is_package_init,
        )
        if base_qual in working_graph.declarations:
            b_mod = working_graph.class_module[base_qual]
            if b_mod.module_name != child_mod.module_name:
                child_src = ensure_module_imports(
                    child_src,
                    [(b_mod.module_name, replacement_simple)],
                    current_module=child_mod.module_name,
                )
        if parent_mod.path == child_mod.path:
            child_src = remove_nominal_classes(child_src, (parent_decl.simple_name,))
            trial[child_mod.path] = child_src
        else:
            trial[child_mod.path] = child_src
            trial[parent_mod.path] = remove_nominal_classes(
                trial[parent_mod.path], (parent_decl.simple_name,)
            )
        return trial

    def _apply_pair_batch(
        self,
        working_graph: ProgramGraph,
        base_sources: Mapping[Path, str],
        batch: Sequence[tuple[str, str]],
    ) -> tuple[dict[Path, str], list[tuple[str, str]]] | None:
        cur_sources = dict(base_sources)
        applied_pairs: list[tuple[str, str]] = []
        for parent_q, child_q in batch:
            child_decl = working_graph.declarations[child_q]
            try:
                if child_decl.form.is_dynamic:
                    nxt = self._fold_empty_parent_into_dynamic_child(
                        working_graph, cur_sources, parent_q, child_q
                    )
                else:
                    nxt = self._fold_into_explicit_child(
                        working_graph, cur_sources, parent_q, child_q
                    )
            except (SyntaxError, ValueError):
                nxt = None
            if nxt is None:
                continue
            cur_sources = nxt
            applied_pairs.append((parent_q, child_q))
        if not applied_pairs:
            return None
        return cur_sources, applied_pairs

    def _bisect_collapse_chunk(
        self,
        working_graph: ProgramGraph,
        base_sources: dict[Path, str],
        chunk: Sequence[tuple[str, str]],
        depth: int = 0,
    ) -> tuple[dict[Path, str], list[tuple[str, str]]]:
        if not chunk:
            return base_sources, []
        res = self._apply_pair_batch(working_graph, base_sources, chunk)
        if res is None:
            return base_sources, []
        trial_src, applied = res
        step_edits = _compose_file_edits(base_sources, trial_src)
        if not step_edits:
            return base_sources, []
        step_plan = MorphismPlan(
            operation_id=self.verb_name,
            summary=f"fold {len(applied)} pair(s)",
            edits=step_edits,
            quotient_map=tuple(applied),
            removed_classes=tuple(p for p, _ in applied),
        )
        violations = _verify_quotient_or_syntax(working_graph, step_plan)
        if not violations:
            return trial_src, list(applied)
        if len(applied) == 1 or depth >= 6:
            return base_sources, []
        culprits = _extract_violation_culprits(working_graph, violations)
        if culprits:
            clean_sub = [
                (p_q, c_q)
                for p_q, c_q in applied
                if p_q not in culprits and c_q not in culprits
            ]
            if 0 < len(clean_sub) < len(applied):
                return self._bisect_collapse_chunk(
                    working_graph, base_sources, clean_sub, depth + 1
                )
        mid = len(applied) // 2
        mid_sources, left_pairs = self._bisect_collapse_chunk(
            working_graph, base_sources, applied[:mid], depth + 1
        )
        end_sources, right_pairs = self._bisect_collapse_chunk(
            working_graph, mid_sources, applied[mid:], depth + 1
        )
        return end_sources, [*left_pairs, *right_pairs]

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        working_graph = graph
        removed: list[str] = []
        quotient_acc: dict[str, str] = {}
        notes: list[str] = []

        for _ in range(4):
            findings = SingleConsumerHierarchyLaw().check(working_graph)
            eligible_pairs: list[tuple[str, str]] = []
            claimed_files_and_classes: set[str] = set()
            for finding in findings:
                parent_q = finding.symbol
                if parent_q not in working_graph.declarations:
                    continue
                children = working_graph.direct_subclasses_of.get(parent_q, ())
                if len(children) != 1:
                    continue
                child_q = children[0]
                p_mod = working_graph.class_module[parent_q]
                c_mod = working_graph.class_module[child_q]
                if not (
                    _matches_targets(p_mod, parent_q, targets, working_graph)
                    or _matches_targets(c_mod, child_q, targets, working_graph)
                ):
                    continue
                # Vertex- and file-disjoint per batch pass so AST line spans never shift mid-batch;
                # any same-file second collapse runs cleanly on the next pass (<=4 passes total).
                file_keys = {
                    f"cls:{parent_q}",
                    f"cls:{child_q}",
                    f"path:{p_mod.path}",
                    f"path:{c_mod.path}",
                }
                if file_keys & claimed_files_and_classes:
                    continue
                claimed_files_and_classes.update(file_keys)
                eligible_pairs.append((parent_q, child_q))

            if not eligible_pairs:
                break

            committed_sources, committed_pairs = self._bisect_collapse_chunk(
                working_graph,
                dict(working_sources),
                eligible_pairs,
            )
            if not committed_pairs:
                break

            pass_edits = _compose_file_edits(working_sources, committed_sources)
            if not pass_edits:
                break
            working_sources = committed_sources
            working_graph = working_graph.with_file_overrides(
                {e.path: e.after_source for e in pass_edits}
            )
            for parent_q, child_q in committed_pairs:
                removed.append(parent_q)
                for prev_k, prev_v in list(quotient_acc.items()):
                    if prev_v == parent_q:
                        quotient_acc[prev_k] = child_q
                quotient_acc[parent_q] = child_q
                notes.append(f"collapsed {parent_q} -> {child_q}")

        final_edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Collapsed {len(removed)} single-consumer base/mixin class(es) across "
                f"{len(final_edits)} file(s) (net LOC {sum(e.net_loc_delta for e in final_edits):+d})."
            ),
            edits=final_edits,
            quotient_map=tuple(quotient_acc.items()),
            removed_classes=tuple(removed),
            proof_notes=tuple(notes),
        )


class C3ProviderFactorOperation(RefactorRecipeOperation):
    """Factor shared and crossing capability bicliques into C3 multiple-inheritance mixins."""

    verb_name = "factor-c3-providers"
    aliases = ("hoist-mixin", "adopt-mixin", "factor-crossing-product")
    summary = (
        "Factor shared and crossing capability bundles (M x N -> M + N) into C3 provider "
        "mixins with zero Figure 3 RoutedA field forwarding."
    )

    def _derive_mixin_name(
        self,
        graph: ProgramGraph,
        bundle: SharedCapabilityBundle,
        taken_names: set[str],
    ) -> str:
        cap_part = "".join(_camel_token(c.name) for c in bundle.capabilities[:2])
        base_name = f"{cap_part}ProviderMixin"
        name = base_name
        counter = 2
        while name in graph.classes_by_short_name or name in taken_names:
            name = f"{base_name}{counter}"
            counter += 1
        taken_names.add(name)
        return name

    def _rewrite_class_header_with_mixin(
        self,
        source_lines: list[str],
        cls_node: ast.ClassDef,
        mixin_name: str,
    ) -> LineSpanEdit:
        """Append ``mixin_name`` to ``cls_node``'s base list while preserving decorators & body."""
        body_start_lineno = cls_node.body[0].lineno
        header_start = cls_node.lineno
        header_end = body_start_lineno - 1
        existing_bases = [ast.unparse(b) for b in cls_node.bases]
        new_bases = [mixin_name, *existing_bases]
        kw_parts = [
            f"{kw.arg}={ast.unparse(kw.value)}"
            if kw.arg
            else f"**{ast.unparse(kw.value)}"
            for kw in cls_node.keywords
        ]
        indent = " " * cls_node.col_offset
        joined = ", ".join([*new_bases, *kw_parts])
        orig_line = source_lines[header_start - 1]
        comment = ""
        if "#" in orig_line and header_start == header_end:
            comment = "  #" + orig_line.split("#", 1)[1]
        return LineSpanEdit(
            header_start,
            header_end,
            f"{indent}class {cls_node.name}({joined}):{comment}",
        )

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_graph = graph
        working_sources = dict(initial_sources)
        added_mixins: list[str] = []
        notes: list[str] = []
        taken_names: set[str] = set()

        bundles = working_graph.compute_removable_class_ledger().biclique_bundles
        claimed_class_headers: set[str] = set()
        claimed_class_members: set[tuple[str, str]] = set()

        for bundle in bundles:
            participating = [
                q
                for q in bundle.class_qualnames
                if working_graph.is_writable_prod_class(q)
                and not working_graph.declarations[q].form.is_dynamic
                and q not in claimed_class_headers
            ]
            if len(participating) < 2:
                continue
            if not any(
                _matches_targets(
                    working_graph.class_module[q], q, targets, working_graph
                )
                for q in participating
            ):
                continue
            cap_digests = {c.name: c.body_digest for c in bundle.capabilities}
            cap_names = set(cap_digests)
            participating = [
                q
                for q in participating
                if not any((q, cname) in claimed_class_members for cname in cap_names)
                and not any(
                    anc in working_graph.declarations
                    and cname in working_graph.declarations[anc].member_map()
                    and working_graph.declarations[anc].member_map()[cname].body_digest
                    != cap_digests[cname]
                    for anc in working_graph.resolved_classes[q].mro[1:]
                    for cname in cap_names
                )
            ]
            if len(participating) < 2:
                continue

            ordered_mods = sorted(
                {working_graph.class_module[q].module_name for q in participating}
            )
            host_mod_name = ordered_mods[0]
            host_mod = working_graph.modules_by_name[host_mod_name]
            mixin_name = self._derive_mixin_name(working_graph, bundle, taken_names)
            mixin_qual = f"{host_mod_name}.{mixin_name}"

            any_slotted = any(
                working_graph.declarations[q].slots_layout.is_slotted
                or working_graph.declarations[q].dataclass_policy.slots
                for q in participating
            )
            mixin_lines = [
                f"class {mixin_name}:",
                f'    """Shared C3 capability provider for {", ".join(sorted(cap_names))}."""',
            ]
            if any_slotted:
                mixin_lines.append("    __slots__ = ()")
            for cap in bundle.capabilities:
                mixin_lines.append("")
                for ln in cap.rendered_source.splitlines():
                    mixin_lines.append(
                        ln if (not ln or ln.startswith("    ")) else f"    {ln}"
                    )
            mixin_code = "\n".join(mixin_lines)

            trial_sources = dict(working_sources)
            by_mod_quals: dict[Path, list[str]] = defaultdict(list)
            for q in participating:
                by_mod_quals[working_graph.class_module[q].path].append(q)

            possible = True
            for mod_path, mod_quals in by_mod_quals.items():
                src = trial_sources[mod_path]
                src_lines = src.splitlines()
                tree = ast.parse(src)
                mod_edits: list[LineSpanEdit] = []
                for q in mod_quals:
                    decl = working_graph.declarations[q]
                    cls_node = _find_classdef_node(tree, decl.simple_name, decl.lineno)
                    if cls_node is None:
                        possible = False
                        break
                    removable_stmts: list[ast.stmt] = []
                    kept_stmts: list[ast.stmt] = []
                    kept_count = 0
                    for idx, stmt in enumerate(cls_node.body):
                        is_doc = (
                            idx == 0
                            and isinstance(stmt, ast.Expr)
                            and isinstance(stmt.value, ast.Constant)
                            and isinstance(stmt.value.value, str)
                        )
                        stmt_member_name = ""
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            stmt_member_name = stmt.name
                        elif isinstance(stmt, ast.AnnAssign) and isinstance(
                            stmt.target, ast.Name
                        ):
                            stmt_member_name = stmt.target.id
                        elif (
                            isinstance(stmt, ast.Assign)
                            and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name)
                        ):
                            stmt_member_name = stmt.targets[0].id
                        if stmt_member_name in cap_names:
                            removable_stmts.append(stmt)
                        else:
                            kept_stmts.append(stmt)
                            if not is_doc:
                                kept_count += 1
                    if len(removable_stmts) != len(cap_names):
                        possible = False
                        break
                    shares_line = cls_node.body[0].lineno <= cls_node.lineno or len(
                        {st.lineno for st in cls_node.body}
                    ) < len(cls_node.body)
                    if shares_line:
                        existing_bases = [ast.unparse(b) for b in cls_node.bases]
                        new_bases = [mixin_name, *existing_bases]
                        kw_parts = [
                            f"{kw.arg}={ast.unparse(kw.value)}"
                            if kw.arg
                            else f"**{ast.unparse(kw.value)}"
                            for kw in cls_node.keywords
                        ]
                        c_indent = " " * cls_node.col_offset
                        b_indent = " " * (cls_node.col_offset + 4)
                        header_ln = f"{c_indent}class {cls_node.name}({', '.join([*new_bases, *kw_parts])}):"
                        body_lns = [
                            _indent_stmt_node(st, b_indent) for st in kept_stmts
                        ]
                        if kept_count == 0:
                            body_lns.append(f"{b_indent}pass")
                        mod_edits.append(
                            LineSpanEdit(
                                cls_node.lineno,
                                cls_node.end_lineno or cls_node.lineno,
                                "\n".join([header_ln, *body_lns]),
                            )
                        )
                    else:
                        mod_edits.append(
                            self._rewrite_class_header_with_mixin(
                                src_lines, cls_node, mixin_name
                            )
                        )
                        for idx_r, r_stmt in enumerate(removable_stmts):
                            r_start = (
                                min(d.lineno for d in r_stmt.decorator_list)
                                if isinstance(
                                    r_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)
                                )
                                and r_stmt.decorator_list
                                else r_stmt.lineno
                            )
                            r_end = r_stmt.end_lineno or r_stmt.lineno
                            rep = (
                                f"{' ' * (cls_node.col_offset + 4)}pass"
                                if (kept_count == 0 and idx_r == 0)
                                else ""
                            )
                            mod_edits.append(LineSpanEdit(r_start, r_end, rep))
                if not possible:
                    break
                edited_src = apply_line_span_edits(src, mod_edits)
                mod_obj = working_graph.modules_by_path[mod_path]
                if mod_obj.module_name != host_mod_name:
                    edited_src = ensure_module_imports(
                        edited_src,
                        [(host_mod_name, mixin_name)],
                        current_module=mod_obj.module_name,
                    )
                trial_sources[mod_path] = edited_src

            if not possible:
                continue

            trial_sources[host_mod.path] = insert_top_level_declarations(
                trial_sources[host_mod.path],
                [mixin_code],
            )
            trial_edits = _compose_file_edits(working_sources, trial_sources)
            step_plan = MorphismPlan(
                operation_id=self.verb_name,
                summary=f"factor {mixin_qual}",
                edits=trial_edits,
                added_classes=(mixin_qual,),
            )
            if _verify_quotient_or_syntax(working_graph, step_plan):
                continue

            working_sources = trial_sources
            added_mixins.append(mixin_qual)
            for q in participating:
                claimed_class_headers.add(q)
                for cname in cap_names:
                    claimed_class_members.add((q, cname))
            notes.append(
                f"factored {mixin_qual} ({', '.join(sorted(cap_names))}) across {len(participating)} classes"
            )

        final_edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Factored {len(added_mixins)} C3 provider mixin(s) across {len(final_edits)} file(s) "
                f"(net LOC {sum(e.net_loc_delta for e in final_edits):+d})."
            ),
            edits=final_edits,
            added_classes=tuple(added_mixins),
            proof_notes=tuple(notes),
        )


class PolymorphicDescentOperation(RefactorRecipeOperation):
    """Fold top-level ``isinstance`` return ladders over first-party classes into virtual methods."""

    verb_name = "descend-type-switch"
    aliases = ("fold-isinstance",)
    summary = "Descend closed top-level isinstance return ladders onto virtual methods of the tested classes."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        notes: list[str] = []

        for mod in graph.modules:
            if not mod.is_writable or mod.is_test or not mod.type_switches:
                continue
            if not _matches_targets(mod, "", targets, graph):
                continue
            tree = ast.parse(working_sources[mod.path])
            for stmt in tree.body:
                if not isinstance(stmt, ast.FunctionDef) or len(stmt.args.args) != 1:
                    continue
                if len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.If):
                    continue
                arg_name = stmt.args.args[0].arg
                method_name = stmt.name.lstrip("_") or "apply"
                branches: list[tuple[str, str]] = []
                cur: ast.If | None = stmt.body[0]
                valid = True
                while cur is not None:
                    if not (
                        isinstance(cur.test, ast.Call)
                        and len(cur.test.args) == 2
                        and ast.unparse(cur.test.args[0]) == arg_name
                        and isinstance(cur.test.args[1], ast.Name)
                        and len(cur.body) == 1
                        and isinstance(cur.body[0], ast.Return)
                        and cur.body[0].value is not None
                    ):
                        valid = False
                        break
                    target_q = graph.resolve_symbol(
                        mod.module_name, cur.test.args[1].id
                    )
                    if (
                        not graph.is_writable_prod_class(target_q)
                        or graph.declarations[target_q].form.is_dynamic
                    ):
                        valid = False
                        break
                    if method_name in graph.resolved_classes[target_q].winner_map():
                        valid = False
                        break
                    ret_expr = replace_identifier_tokens(
                        ast.unparse(cur.body[0].value),
                        {arg_name: "self"},
                        validate_syntax=False,
                    )
                    branches.append((target_q, ret_expr))
                    if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                        cur = cur.orelse[0]
                    elif not cur.orelse:
                        cur = None
                    else:
                        valid = False
                        break
                if not valid or len(branches) < 2:
                    continue
                by_target_path: dict[Path, list[LineSpanEdit]] = defaultdict(list)
                for target_q, ret_expr in branches:
                    t_decl = graph.declarations[target_q]
                    t_mod = graph.class_module[target_q]
                    t_src = working_sources[t_mod.path]
                    t_lines = t_src.splitlines()
                    t_tree = ast.parse(t_src)
                    t_cls = _find_classdef_node(
                        t_tree, t_decl.simple_name, t_decl.lineno
                    )
                    indent = " " * (t_decl.col_offset + 4)
                    ret_ann = (
                        f" -> {ast.unparse(stmt.returns)}"
                        if stmt.returns is not None
                        else ""
                    )
                    if t_cls is not None and t_cls.body[0].lineno <= t_cls.lineno:
                        c_indent = " " * t_cls.col_offset
                        b_args = [ast.unparse(b) for b in t_cls.bases] + [
                            f"{kw.arg}={ast.unparse(kw.value)}"
                            if kw.arg
                            else f"**{ast.unparse(kw.value)}"
                            for kw in t_cls.keywords
                        ]
                        b_clause = f"({', '.join(b_args)})" if b_args else ""
                        kept_lns = [
                            _indent_stmt_node(st, indent)
                            for st in t_cls.body
                            if not isinstance(st, ast.Pass)
                            and not (
                                isinstance(st, ast.Expr)
                                and ast.unparse(st.value).strip() == "..."
                            )
                        ]
                        full_cls = "\n".join(
                            [
                                f"{c_indent}class {t_cls.name}{b_clause}:",
                                *kept_lns,
                                f"{indent}def {method_name}(self){ret_ann}:",
                                f"{indent}    return {ret_expr}",
                            ]
                        )
                        by_target_path[t_mod.path].append(
                            LineSpanEdit(
                                t_cls.lineno, t_cls.end_lineno or t_cls.lineno, full_cls
                            )
                        )
                    else:
                        new_method = (
                            f"{t_lines[t_decl.end_lineno - 1]}\n\n"
                            f"{indent}def {method_name}(self){ret_ann}:\n"
                            f"{indent}    return {ret_expr}"
                        )
                        by_target_path[t_mod.path].append(
                            LineSpanEdit(
                                t_decl.end_lineno, t_decl.end_lineno, new_method
                            )
                        )
                fn_indent = " " * stmt.col_offset
                ret_ann_fn = (
                    f" -> {ast.unparse(stmt.returns)}"
                    if stmt.returns is not None
                    else ""
                )
                arg_unparsed = ast.unparse(stmt.args)
                delegated_fn = (
                    f"{fn_indent}def {stmt.name}({arg_unparsed}){ret_ann_fn}:\n"
                    f"{fn_indent}    return {arg_name}.{method_name}()"
                )
                by_target_path[mod.path].append(
                    LineSpanEdit(
                        stmt.lineno, stmt.end_lineno or stmt.lineno, delegated_fn
                    )
                )
                trial = dict(working_sources)
                ok = True
                for p, p_edits in by_target_path.items():
                    try:
                        trial[p] = apply_line_span_edits(trial[p], p_edits)
                    except (ValueError, SyntaxError):
                        ok = False
                        break
                if ok:
                    working_sources = trial
                    notes.append(
                        f"descended {mod.module_name}.{stmt.name} onto {len(branches)} classes"
                    )
                    break

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Descended {len(notes)} type-switch function(s) across {len(edits)} file(s).",
            edits=edits,
            proof_notes=tuple(notes),
        )


def _merge_moved_into_existing_source(existing_dst: str, moved_src: str) -> str:
    """Append top-level imports and declarations from ``moved_src`` into ``existing_dst``."""
    moved_tree = ast.parse(moved_src)
    moved_lines = moved_src.splitlines()
    import_pairs: list[tuple[str, str]] = []
    decl_blocks: list[str] = []
    for idx, stmt in enumerate(moved_tree.body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
            if stmt.module != "__future__":
                for alias in stmt.names:
                    if alias.name != "*" and alias.asname is None:
                        import_pairs.append((stmt.module, alias.name))
                    else:
                        decl_blocks.append(
                            "\n".join(
                                moved_lines[
                                    stmt.lineno - 1 : (stmt.end_lineno or stmt.lineno)
                                ]
                            )
                        )
            continue
        start = _statement_decorated_span(
            moved_tree, stmt.lineno, stmt.end_lineno or stmt.lineno
        )[0]
        end = stmt.end_lineno or stmt.lineno
        decl_blocks.append("\n".join(moved_lines[start - 1 : end]))
    merged = existing_dst
    if import_pairs:
        merged = ensure_module_imports(merged, import_pairs)
    if decl_blocks:
        merged = insert_top_level_declarations(merged, decl_blocks)
    return merged


class MoveModuleOperation(SyntaxVerifiedMorphism):
    """Move a Python module (single-repo or ``--mutate-siblings``) and rewrite all import edges."""

    verb_name = "move"
    aliases = ("move-module",)
    summary = (
        "Relocate or merge (--into-existing) a module file and update all import edges."
    )

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        into_existing = "--into-existing" in targets
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) < 2:
            raise ValueError("move requires <src_module_path> <dst_module_path>")
        src_path = _resolve_input_path(pos_targets[0], graph, must_exist=True)
        dst_path = _resolve_input_path(pos_targets[1], graph, must_exist=False)
        if dst_path.is_file() and not into_existing:
            raise FileExistsError(
                f"Destination exists: {dst_path} (pass --into-existing to merge into it)"
            )

        src_mod = graph.modules_by_path.get(src_path)
        src_source = (
            src_mod.source
            if src_mod is not None
            else src_path.read_text(encoding="utf-8")
        )
        old_dotted, src_is_init, _ = graph.dotted_module_for_path(src_path)
        new_dotted, _, _ = graph.dotted_module_for_path(dst_path)
        renames = {old_dotted: new_dotted}

        moved_source = rewrite_module_import_paths(
            src_source,
            renames,
            current_module=old_dotted,
            is_package_init=src_is_init,
        )
        dst_before = ""
        if dst_path.is_file():
            dst_mod = graph.modules_by_path.get(dst_path)
            dst_before = (
                dst_mod.source
                if dst_mod is not None
                else dst_path.read_text(encoding="utf-8")
            )
            dst_after = _merge_moved_into_existing_source(dst_before, moved_source)
        else:
            dst_after = moved_source

        edits: list[FileEdit] = [
            FileEdit(path=src_path, before_source=src_source, after_source=""),
            FileEdit(path=dst_path, before_source=dst_before, after_source=dst_after),
        ]
        for mod in graph.modules:
            if not mod.is_writable or mod.path in (src_path, dst_path):
                continue
            rewritten = rewrite_module_import_paths(
                mod.source,
                renames,
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )
            if rewritten != mod.source:
                edits.append(
                    FileEdit(
                        path=mod.path, before_source=mod.source, after_source=rewritten
                    )
                )

        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Move `{old_dotted}` -> `{new_dotted}` ({len(edits)} file edit(s)).",
            edits=tuple(edits),
            proof_notes=(f"{old_dotted} -> {new_dotted}",),
        )


class MovePackageOperation(SyntaxVerifiedMorphism):
    """Atomically relocate an entire Python package across directories or sibling repositories."""

    verb_name = "move-package"
    aliases = ("relocate-package",)
    summary = "Relocate a package subtree atomically (including --into-existing and --mutate-siblings)."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        into_existing = "--into-existing" in targets
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) < 2:
            raise ValueError(
                "move-package requires <src_package_dir> <dst_package_dir>"
            )
        src_dir = _resolve_input_path(pos_targets[0], graph, must_exist=True)
        dst_dir = _resolve_input_path(pos_targets[1], graph, must_exist=False)
        if not src_dir.is_dir():
            raise NotADirectoryError(f"Source package must be a directory: {src_dir}")

        src_files = sorted(
            p.resolve() for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts
        )
        if not src_files:
            raise ValueError(f"No Python modules found under {src_dir}")

        old_pkg_dotted, _, _ = graph.dotted_module_for_path(src_dir / "__init__.py")
        new_pkg_dotted, _, _ = graph.dotted_module_for_path(dst_dir / "__init__.py")
        renames: dict[str, str] = {old_pkg_dotted: new_pkg_dotted}
        relocated_pairs: list[tuple[Path, Path, str, bool]] = []

        for src_fp in src_files:
            rel_sub = src_fp.relative_to(src_dir)
            dst_fp = (dst_dir / rel_sub).resolve()
            if dst_fp.is_file() and not into_existing:
                raise FileExistsError(
                    f"Destination module already exists: {dst_fp} (pass --into-existing to merge)"
                )
            old_mod, is_init, _ = graph.dotted_module_for_path(src_fp)
            new_mod, _, _ = graph.dotted_module_for_path(dst_fp)
            renames[old_mod] = new_mod
            relocated_pairs.append((src_fp, dst_fp, old_mod, is_init))

        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        moved_paths: set[Path] = set()

        for src_fp, dst_fp, old_mod, is_init in relocated_pairs:
            moved_paths.add(src_fp)
            moved_paths.add(dst_fp)
            before_src = working_sources.get(src_fp) or src_fp.read_text(
                encoding="utf-8"
            )
            initial_sources.setdefault(src_fp, before_src)
            rewritten_moved = rewrite_module_import_paths(
                before_src,
                renames,
                current_module=old_mod,
                is_package_init=is_init,
            )
            working_sources[src_fp] = ""
            if dst_fp.is_file():
                dst_before = working_sources.get(dst_fp) or dst_fp.read_text(
                    encoding="utf-8"
                )
                initial_sources.setdefault(dst_fp, dst_before)
                dst_rewritten = rewrite_module_import_paths(
                    dst_before,
                    renames,
                    current_module=renames[old_mod],
                    is_package_init=dst_fp.name == "__init__.py",
                )
                if dst_rewritten.strip() == rewritten_moved.strip():
                    working_sources[dst_fp] = dst_rewritten
                else:
                    working_sources[dst_fp] = _merge_moved_into_existing_source(
                        dst_rewritten, rewritten_moved
                    )
            else:
                initial_sources.setdefault(dst_fp, "")
                working_sources[dst_fp] = rewritten_moved

        for mod in graph.modules:
            if not mod.is_writable or mod.path in moved_paths:
                continue
            updated = rewrite_module_import_paths(
                working_sources[mod.path],
                renames,
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )
            working_sources[mod.path] = updated

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Relocated package `{old_pkg_dotted}` -> `{new_pkg_dotted}` "
                f"({len(relocated_pairs)} module(s), {len(edits)} file edit(s))."
            ),
            edits=edits,
            proof_notes=(
                f"{old_pkg_dotted} -> {new_pkg_dotted} ({len(relocated_pairs)} modules)",
            ),
        )


class MoveSymbolOperation(SyntaxVerifiedMorphism):
    """Carve top-level symbols (and exclusive private closure) to another module and rewrite imports."""

    verb_name = "move-symbol"
    aliases = ("extract-symbol",)
    summary = "Carve top-level declaration(s) and exclusive private helpers to a destination module."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) < 3:
            raise ValueError(
                "move-symbol requires <src_file> <Symbol[,Symbol2...]> <dst_file>"
            )
        src_path = _resolve_input_path(pos_targets[0], graph, must_exist=True)
        seed_symbols = [s.strip() for s in pos_targets[1].split(",") if s.strip()]
        dst_path = _resolve_input_path(pos_targets[2], graph, must_exist=False)

        src_mod = graph.modules_by_path.get(src_path)
        src_before = (
            src_mod.source
            if src_mod is not None
            else src_path.read_text(encoding="utf-8")
        )
        src_dotted, src_is_init, _ = graph.dotted_module_for_path(src_path)
        dst_dotted, dst_is_init, _ = graph.dotted_module_for_path(dst_path)

        sliced = slice_top_level_declarations(src_before, seed_symbols)
        if not sliced.moved_symbols:
            raise ValueError(
                f"Symbols {seed_symbols!r} not found as top-level declarations in {src_path}"
            )

        src_after = sliced.remaining_source
        if sliced.remaining_needs_from_moved:
            src_after = ensure_module_imports(
                src_after,
                [(dst_dotted, sym) for sym in sliced.remaining_needs_from_moved],
                current_module=src_dotted,
            )

        dst_before = ""
        if dst_path.is_file():
            dst_mod = graph.modules_by_path.get(dst_path)
            dst_before = (
                dst_mod.source
                if dst_mod is not None
                else dst_path.read_text(encoding="utf-8")
            )
            dst_after = dst_before
        else:
            header_lines = ["from __future__ import annotations", ""]
            header_lines.extend(sliced.required_import_lines)
            dst_after = "\n".join(header_lines).rstrip() + "\n"

        if dst_before and sliced.required_import_lines:
            parsed_reqs: list[tuple[str, str]] = []
            for imp_ln in sliced.required_import_lines:
                imp_stmt = ast.parse(imp_ln).body[0]
                if isinstance(imp_stmt, ast.ImportFrom) and imp_stmt.module:
                    abs_m = _resolve_relative_from(
                        src_dotted, src_is_init, imp_stmt.level, imp_stmt.module
                    )
                    for al in imp_stmt.names:
                        if al.asname is None:
                            parsed_reqs.append((abs_m, al.name))
            if parsed_reqs:
                dst_after = ensure_module_imports(
                    dst_after, parsed_reqs, current_module=dst_dotted
                )
        if sliced.moved_needs_from_remaining:
            dst_after = ensure_module_imports(
                dst_after,
                [(src_dotted, sym) for sym in sliced.moved_needs_from_remaining],
                current_module=dst_dotted,
            )
        dst_after = insert_top_level_declarations(dst_after, sliced.extracted_blocks)

        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        initial_sources.setdefault(src_path, src_before)
        initial_sources.setdefault(dst_path, dst_before)
        working_sources = dict(initial_sources)
        working_sources[src_path] = src_after
        working_sources[dst_path] = dst_after

        moved_set = set(sliced.moved_symbols)
        for mod in graph.modules:
            if not mod.is_writable or mod.path in (src_path, dst_path):
                continue
            imported_moved = [
                sym
                for sym in moved_set
                if mod.import_bindings.get(sym) == f"{src_dotted}.{sym}"
            ]
            if not imported_moved:
                continue
            pruned = _prune_imported_symbols(
                working_sources[mod.path],
                {(src_dotted, sym) for sym in imported_moved},
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )
            updated = ensure_module_imports(
                pruned,
                [(dst_dotted, sym) for sym in sorted(imported_moved)],
                current_module=mod.module_name,
            )
            working_sources[mod.path] = updated

        edits = _compose_file_edits(initial_sources, working_sources)
        del dst_is_init
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Moved {len(sliced.moved_symbols)} symbol(s) ({', '.join(sliced.moved_symbols)}) "
                f"from `{src_dotted}` -> `{dst_dotted}` across {len(edits)} file(s)."
            ),
            edits=edits,
            proof_notes=(
                f"moved: {', '.join(sliced.moved_symbols)}",
                f"src->dst deps: {', '.join(sliced.remaining_needs_from_moved) or '(none)'}",
                f"dst->src deps: {', '.join(sliced.moved_needs_from_remaining) or '(none)'}",
            ),
        )


class RenameSymbolOperation(SyntaxVerifiedMorphism):
    """Lexical-scope-aware module symbol rename across explicit/dynamic declarations and consumers."""

    verb_name = "rename-symbol"
    aliases = ("rename-class", "rename")
    summary = "Rename a module-level class, function, or variable across declarations and importers."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) == 3:
            src_path = _resolve_input_path(pos_targets[0], graph, must_exist=True)
            decl_mod = graph.modules_by_path.get(src_path)
            if decl_mod is None:
                raise ValueError(f"Module not indexed in graph: {src_path}")
            old_name, new_name = pos_targets[1], pos_targets[2]
        elif len(pos_targets) == 2:
            raw_old, new_name = pos_targets[0], pos_targets[1]
            cls_matches = graph.find_classes_matching(raw_old)
            if len(cls_matches) == 1:
                decl_mod = graph.class_module[cls_matches[0]]
                old_name = graph.declarations[cls_matches[0]].simple_name
            elif "." in raw_old and raw_old.rsplit(".", 1)[0] in graph.modules_by_name:
                mod_part, old_name = raw_old.rsplit(".", 1)
                decl_mod = graph.modules_by_name[mod_part]
            else:
                fn_matches = [
                    (m, fn)
                    for m, fn in graph.find_functions_matching(raw_old)
                    if not fn.is_method and not fn.is_nested
                ]
                if len(fn_matches) != 1:
                    raise ValueError(
                        f"Ambiguous or unknown symbol {raw_old!r}; pass <file_path> <OldName> <NewName>"
                    )
                decl_mod = fn_matches[0][0]
                old_name = fn_matches[0][1].name
        else:
            raise ValueError("rename-symbol requires [<file_path>] <OldName> <NewName>")

        if not decl_mod.is_writable:
            raise ValueError(f"Declaring module {decl_mod.module_name} is read-only")

        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)

        working_sources[decl_mod.path] = rename_module_symbol(
            working_sources[decl_mod.path],
            old_name,
            new_name,
            include_declarations=True,
            current_module=decl_mod.module_name,
            is_package_init=decl_mod.is_package_init,
        )

        target_qual = f"{decl_mod.module_name}.{old_name}"
        working_sources[decl_mod.path] = _rewrite_ast_annotation_strings(
            working_sources[decl_mod.path], old_name, new_name
        )
        exporting_mods: set[str] = {decl_mod.module_name}
        for mod in graph.modules:
            for bound_target in mod.import_bindings.values():
                if (
                    graph._follow_reexports(bound_target) == target_qual
                    and "." in bound_target
                ):
                    exporting_mods.add(bound_target.rsplit(".", 1)[0])
                    if mod.is_package_init:
                        exporting_mods.add(mod.module_name)

        for mod in graph.modules:
            if not mod.is_writable or mod.path == decl_mod.path:
                continue
            mod_aliases = tuple(
                alias_k
                for alias_k, bound_m in mod.import_bindings.items()
                if bound_m == decl_mod.module_name
            )
            src_now = working_sources[mod.path]
            if old_name not in src_now and not mod_aliases:
                continue
            has_matching_bind = bool(mod_aliases) or any(
                graph._follow_reexports(b) == target_qual
                for b in mod.import_bindings.values()
            )
            if not has_matching_bind and not _has_local_import_from(
                src_now, old_name, exporting_mods
            ):
                continue
            pre_local = _rewrite_local_import_uses_and_annotations(
                src_now, old_name, new_name, exporting_mods
            )
            after = rename_module_symbol(
                pre_local,
                old_name,
                new_name,
                module_aliases=mod_aliases,
                include_declarations=mod.is_package_init
                and old_name in mod.explicit_all,
                rewrite_import_from_modules=tuple(sorted(exporting_mods)),
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )
            working_sources[mod.path] = after

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Renamed `{decl_mod.module_name}.{old_name}` -> `{new_name}` "
                f"across {len(edits)} file(s)."
            ),
            edits=edits,
            proof_notes=(f"{decl_mod.module_name}.{old_name} -> {new_name}",),
        )


class RenameMemberOperation(SyntaxVerifiedMorphism):
    """Family-aware class method/field rename across explicit/dynamic owners, attributes, and kwargs."""

    verb_name = "rename-member"
    aliases = ("rename-field", "rename-method")
    summary = "Rename a class field, attribute, or method across its nominal family and call sites."
    requires_quotient_oracle = False

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) == 4:
            cls_query, old_member, new_member = (
                pos_targets[1],
                pos_targets[2],
                pos_targets[3],
            )
        elif len(pos_targets) == 3:
            cls_query, old_member, new_member = (
                pos_targets[0],
                pos_targets[1],
                pos_targets[2],
            )
        else:
            raise ValueError(
                "rename-member requires [<file_path>] <ClassSymbol> <old_member> <new_member>"
            )

        matches = graph.find_classes_matching(cls_query)
        if not matches:
            raise ValueError(f"Unknown class {cls_query!r}")
        root_q = matches[0]
        rcls = graph.resolved_classes[root_q]

        declaring_ancs = [
            anc
            for anc in rcls.mro
            if anc in graph.declarations
            and old_member in graph.declarations[anc].member_map()
        ]
        seed_owners = declaring_ancs if declaring_ancs else [root_q]
        family_quals: set[str] = set()
        for seed in seed_owners:
            family_quals.add(seed)
            family_quals.update(graph.subclasses_of.get(seed, ()))

        owner_short_names = {
            graph.declarations[q].simple_name
            for q in family_quals
            if q in graph.declarations
        }

        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)

        for mod in graph.modules:
            if not mod.is_writable:
                continue
            mod_owners = [
                d.simple_name for d in mod.declarations if d.qualname in family_quals
            ]
            has_attr_hit = (
                old_member in mod.attribute_reads or old_member in mod.attribute_writes
            )
            has_kw_callee = any(sn in mod.name_uses for sn in owner_short_names)
            if not mod_owners and not has_attr_hit and not has_kw_callee:
                continue

            excluded_lines: set[int] = set()
            all_attr_lines: set[int] = set(
                mod.attribute_reads.get(old_member, ())
            ) | set(mod.attribute_writes.get(old_member, ()))
            for site in mod.typed_attributes:
                if site.attr_name != old_member or not site.receiver_type:
                    continue
                resolved_recv = graph.resolve_symbol(
                    mod.module_name, site.receiver_type
                )
                if (
                    graph.is_first_party_class(resolved_recv)
                    and resolved_recv not in family_quals
                    and not (
                        set(graph.resolved_classes[resolved_recv].mro) & family_quals
                    )
                ):
                    excluded_lines.add(site.lineno)
            eligible_lines = all_attr_lines - excluded_lines
            line_arg: tuple[int, ...] = ()
            if excluded_lines:
                line_arg = tuple(sorted(eligible_lines)) if eligible_lines else (-1,)

            working_sources[mod.path] = rename_member_references(
                working_sources[mod.path],
                old_member,
                new_member,
                owner_classes=mod_owners,
                target_attr_lines=line_arg,
                keyword_callees=owner_short_names,
            )

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Renamed member `{old_member}` -> `{new_member}` across "
                f"{len(family_quals)} family class(es) and {len(edits)} file(s)."
            ),
            edits=edits,
            proof_notes=(
                f"{root_q}.{old_member} -> {new_member} ({len(family_quals)} classes)",
            ),
        )


def _append_methods_to_explicit_class(
    source: str,
    cls_simple: str,
    cls_lineno: int,
    method_blocks: Sequence[str],
) -> str | None:
    """Append ``method_blocks`` (already indented to class body) onto ``cls_simple``."""
    tree = ast.parse(source)
    cls_node = _find_classdef_node(tree, cls_simple, cls_lineno)
    if cls_node is None:
        return None
    body_indent = " " * (cls_node.col_offset + 4)
    joined_methods = "\n\n".join(method_blocks)
    if cls_node.body[0].lineno <= cls_node.lineno:
        c_indent = " " * cls_node.col_offset
        b_args = [ast.unparse(b) for b in cls_node.bases] + [
            f"{kw.arg}={ast.unparse(kw.value)}"
            if kw.arg
            else f"**{ast.unparse(kw.value)}"
            for kw in cls_node.keywords
        ]
        b_clause = f"({', '.join(b_args)})" if b_args else ""
        kept = [
            _indent_stmt_node(st, body_indent)
            for st in cls_node.body
            if not isinstance(st, ast.Pass)
            and not (
                isinstance(st, ast.Expr) and ast.unparse(st.value).strip() == "..."
            )
        ]
        full = "\n".join(
            [f"{c_indent}class {cls_node.name}{b_clause}:", *kept, joined_methods]
        )
        return apply_line_span_edits(
            source,
            [
                LineSpanEdit(
                    cls_node.lineno, cls_node.end_lineno or cls_node.lineno, full
                )
            ],
        )
    if len(cls_node.body) == 1 and (
        isinstance(cls_node.body[0], ast.Pass)
        or (
            isinstance(cls_node.body[0], ast.Expr)
            and ast.unparse(cls_node.body[0].value).strip() == "..."
        )
    ):
        p_st = cls_node.body[0]
        return apply_line_span_edits(
            source,
            [LineSpanEdit(p_st.lineno, p_st.end_lineno or p_st.lineno, joined_methods)],
        )
    src_lines = source.splitlines()
    end_ln = cls_node.end_lineno or cls_node.lineno
    return apply_line_span_edits(
        source,
        [LineSpanEdit(end_ln, end_ln, f"{src_lines[end_ln - 1]}\n\n{joined_methods}")],
    )


_ast_parent_cache: dict[
    tuple[Path, str], tuple[ast.Module, dict[ast.AST, ast.AST]]
] = {}


def _cached_ast_and_parents(
    path: Path, src: str
) -> tuple[ast.Module, dict[ast.AST, ast.AST]]:
    key = (path, hashlib.sha256(src.encode("utf-8")).hexdigest())
    hit = _ast_parent_cache.get(key)
    if hit is not None:
        return hit
    tree = ast.parse(src)
    pmap = {ch: par for par in ast.walk(tree) for ch in ast.iter_child_nodes(par)}
    if len(_ast_parent_cache) > 512:
        _ast_parent_cache.clear()
    _ast_parent_cache[key] = (tree, pmap)
    return (tree, pmap)


class DissolveSingleOwnerOperation(SyntaxVerifiedMorphism):
    """Auto-dissolve Paper 1 Theorem 4.6 stateless namespace classes and single-receiver wrappers."""

    verb_name = "dissolve-single-owner"
    aliases = ("dissolve-namespace", "collapse-wrapper")
    summary = (
        "Dissolve Theorem 4.6 stateless namespace classes into module functions and push "
        "single-receiver action wrappers W(r: T) ->> T directly onto T."
    )

    def _try_dissolve_stateless_namespace(
        self,
        working_graph: ProgramGraph,
        working_sources: Mapping[Path, str],
        qual: str,
    ) -> tuple[dict[Path, str], str] | None:
        decl = working_graph.declarations[qual]
        if decl.form.is_dynamic:
            return None
        c_mod = working_graph.class_module[qual]
        methods = [m for m in decl.members if isinstance(m, MethodMember)]
        if not methods or len(methods) != len(decl.members):
            return None
        if any(m.is_property or m.is_abstract for m in methods):
            return None
        method_by_name = {m.name: m for m in methods}
        cls_simple = decl.simple_name

        # Locate all modules referencing cls_simple and verify every use is Cls().m(...) or Cls.m(...)
        consumer_mods: list[ParsedModule] = [c_mod]
        for mod in working_graph.modules:
            if mod.path == c_mod.path:
                continue
            has_ref = cls_simple in mod.name_uses or any(
                working_graph._follow_reexports(b) == qual
                for b in mod.import_bindings.values()
            )
            if not has_ref:
                continue
            if not mod.is_writable:
                return None
            if mod.import_bindings.get(cls_simple) is None or (
                working_graph._follow_reexports(mod.import_bindings[cls_simple]) != qual
            ):
                return None
            consumer_mods.append(mod)

        c_tree = ast.parse(working_sources[c_mod.path])
        decl_start, decl_end = _statement_decorated_span(
            c_tree, decl.lineno, decl.end_lineno
        )

        taken_names: set[str] = set()
        for mod in consumer_mods:
            taken_names.update(mod.import_bindings.keys())
            taken_names.update(
                d.simple_name for d in mod.declarations if d.qualname != qual
            )
            taken_names.update(
                fn.name for fn in mod.functions if not fn.is_method and not fn.is_nested
            )
            taken_names.update(mod.name_uses.keys())

        hoisted_names: dict[str, str] = {}
        for m in methods:
            cand = (
                m.name
                if m.name not in taken_names
                else f"_{_snake_token(cls_simple)}_{m.name}"
            )
            suffix = 2
            base_cand = cand
            while cand in taken_names:
                cand = f"{base_cand}_{suffix}"
                suffix += 1
            taken_names.add(cand)
            hoisted_names[m.name] = cand

        hoisted_blocks: list[str] = []
        top_indent = " " * decl.col_offset
        for m in methods:
            fn_mod = ast.parse(m.source_text)
            if len(fn_mod.body) != 1 or not isinstance(
                fn_mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                return None
            fn_node = fn_mod.body[0]
            fn_node.decorator_list = [
                d
                for d in fn_node.decorator_list
                if _short_ident(ast.unparse(d).split("(", 1)[0])
                not in ("staticmethod", "classmethod")
            ]
            recv_param = ""
            if not m.is_staticmethod:
                if fn_node.args.posonlyargs:
                    recv_param = fn_node.args.posonlyargs.pop(0).arg
                elif fn_node.args.args:
                    recv_param = fn_node.args.args.pop(0).arg
                else:
                    return None
            fn_node.name = hoisted_names[m.name]
            if recv_param:
                # Rewrite internal self.sib(...) / cls.sib(...) calls to hoisted sibling functions
                for p_node in ast.walk(fn_node):
                    if (
                        isinstance(p_node, ast.Call)
                        and isinstance(p_node.func, ast.Attribute)
                        and isinstance(p_node.func.value, ast.Name)
                        and p_node.func.value.id == recv_param
                        and p_node.func.attr in hoisted_names
                    ):
                        p_node.func = ast.Name(
                            id=hoisted_names[p_node.func.attr], ctx=ast.Load()
                        )
                if any(
                    isinstance(sub, ast.Name) and sub.id == recv_param
                    for sub in ast.walk(fn_node)
                ):
                    return None
            rendered_fn = ast.unparse(ast.fix_missing_locations(fn_node))
            hoisted_blocks.append(
                "\n".join(
                    f"{top_indent}{ln}" if ln else "" for ln in rendered_fn.splitlines()
                )
            )

        call_spans_by_path: dict[Path, list[tuple[int, int, int, int, str]]] = (
            defaultdict(list)
        )
        imported_fns_by_path: dict[Path, set[str]] = defaultdict(set)
        for mod in consumer_mods:
            m_src = working_sources[mod.path]
            m_tree, parent_map = _cached_ast_and_parents(mod.path, m_src)
            for node in ast.walk(m_tree):
                if not (
                    isinstance(node, ast.Name)
                    and node.id == cls_simple
                    and isinstance(node.ctx, ast.Load)
                ):
                    continue
                if mod.path == c_mod.path and decl_start <= node.lineno <= decl_end:
                    continue
                p = parent_map.get(node)
                attr_node: ast.Attribute | None = None
                if (
                    isinstance(p, ast.Call)
                    and p.func is node
                    and not p.args
                    and not p.keywords
                ):
                    gp = parent_map.get(p)
                    if (
                        isinstance(gp, ast.Attribute)
                        and gp.value is p
                        and isinstance(gp.ctx, ast.Load)
                        and gp.attr in method_by_name
                    ):
                        ggp = parent_map.get(gp)
                        if isinstance(ggp, ast.Call) and ggp.func is gp:
                            attr_node = gp
                elif (
                    isinstance(p, ast.Attribute)
                    and p.value is node
                    and isinstance(p.ctx, ast.Load)
                    and p.attr in method_by_name
                    and (
                        method_by_name[p.attr].is_staticmethod
                        or method_by_name[p.attr].is_classmethod
                    )
                ):
                    gp = parent_map.get(p)
                    if isinstance(gp, ast.Call) and gp.func is p:
                        attr_node = p
                if (
                    attr_node is None
                    or attr_node.end_lineno is None
                    or attr_node.end_col_offset is None
                ):
                    return None
                target_fn = hoisted_names[attr_node.attr]
                call_spans_by_path[mod.path].append(
                    (
                        attr_node.lineno,
                        attr_node.col_offset,
                        attr_node.end_lineno,
                        attr_node.end_col_offset,
                        target_fn,
                    )
                )
                if mod.path != c_mod.path:
                    imported_fns_by_path[mod.path].add(target_fn)

        trial = dict(working_sources)
        for mod in consumer_mods:
            updated = _replace_ast_expr_spans(
                trial[mod.path], call_spans_by_path[mod.path]
            )
            if mod.path == c_mod.path:
                m_tree2 = ast.parse(updated)
                s2, e2 = _statement_decorated_span(
                    m_tree2, decl.lineno, decl.end_lineno
                )
                updated = apply_line_span_edits(
                    updated,
                    [LineSpanEdit(s2, e2, "\n\n\n".join(hoisted_blocks))],
                )
            else:
                updated = _prune_imported_symbols(
                    updated,
                    {(c_mod.module_name, cls_simple)},
                    current_module=mod.module_name,
                    is_package_init=mod.is_package_init,
                )
                if imported_fns_by_path[mod.path]:
                    updated = ensure_module_imports(
                        updated,
                        [
                            (c_mod.module_name, fn_n)
                            for fn_n in sorted(imported_fns_by_path[mod.path])
                        ],
                        current_module=mod.module_name,
                    )
            trial[mod.path] = updated

        fn_list = ", ".join(hoisted_names.values())
        return trial, f"dissolved stateless namespace {qual} -> [{fn_list}]"

    def _try_dissolve_single_receiver_wrapper(
        self,
        working_graph: ProgramGraph,
        working_sources: Mapping[Path, str],
        qual: str,
        target_q: str,
    ) -> tuple[dict[Path, str], str] | None:
        if target_q not in working_graph.declarations or qual == target_q:
            return None
        w_decl = working_graph.declarations[qual]
        t_decl = working_graph.declarations[target_q]
        if w_decl.form.is_dynamic or t_decl.form.is_dynamic:
            return None
        if not (w_decl.dataclass_policy.is_dataclass and w_decl.dataclass_policy.init):
            return None
        w_mod = working_graph.class_module[qual]
        t_mod = working_graph.class_module[target_q]
        if w_mod.path != t_mod.path:
            return None

        own_fields = [m for m in w_decl.members if isinstance(m, FieldMember)]
        own_methods = [m for m in w_decl.members if isinstance(m, MethodMember)]
        if (
            len(own_fields) != 1
            or own_fields[0].has_default
            or not own_methods
            or len(own_fields) + len(own_methods) != len(w_decl.members)
        ):
            return None
        if any(
            m.is_property
            or m.is_abstract
            or m.is_staticmethod
            or m.is_classmethod
            or (m.name.startswith("__") and m.name.endswith("__"))
            for m in own_methods
        ):
            return None
        wrap_field = own_fields[0].name
        own_method_names = {m.name for m in own_methods}
        if own_method_names & working_graph.family_declared_members(target_q):
            return None

        body_indent = " " * (t_decl.col_offset + 4)
        pushed_blocks: list[str] = []
        for m in own_methods:
            fn_mod = ast.parse(m.source_text)
            if len(fn_mod.body) != 1 or not isinstance(
                fn_mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                return None
            fn_node = fn_mod.body[0]
            pos_args = [*fn_node.args.posonlyargs, *fn_node.args.args]
            if not pos_args or pos_args[0].arg != "self":
                return None
            all_params = {
                *(a.arg for a in pos_args[1:]),
                *(a.arg for a in fn_node.args.kwonlyargs),
                *([fn_node.args.vararg.arg] if fn_node.args.vararg else []),
                *([fn_node.args.kwarg.arg] if fn_node.args.kwarg else []),
            }
            if wrap_field in all_params:
                return None
            p_map = {
                child: parent
                for parent in ast.walk(fn_node)
                for child in ast.iter_child_nodes(parent)
            }
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Name) and sub.id == "self":
                    par = p_map.get(sub)
                    if not (
                        isinstance(par, ast.Attribute)
                        and par.value is sub
                        and isinstance(par.ctx, ast.Load)
                        and (par.attr == wrap_field or par.attr in own_method_names)
                    ):
                        return None
            # Replace self.<wrap_field> with self across fn_node
            for par in ast.walk(fn_node):
                for field_name, field_val in ast.iter_fields(par):
                    if isinstance(field_val, list):
                        for idx_i, item in enumerate(field_val):
                            if (
                                isinstance(item, ast.Attribute)
                                and isinstance(item.value, ast.Name)
                                and item.value.id == "self"
                                and item.attr == wrap_field
                            ):
                                field_val[idx_i] = ast.Name(id="self", ctx=ast.Load())
                    elif (
                        isinstance(field_val, ast.Attribute)
                        and isinstance(field_val.value, ast.Name)
                        and field_val.value.id == "self"
                        and field_val.attr == wrap_field
                    ):
                        setattr(par, field_name, ast.Name(id="self", ctx=ast.Load()))
            rendered_m = ast.unparse(ast.fix_missing_locations(fn_node))
            pushed_blocks.append(
                "\n".join(
                    f"{body_indent}{ln}" if ln else "" for ln in rendered_m.splitlines()
                )
            )

        w_simple = w_decl.simple_name
        consumer_mods: list[ParsedModule] = [w_mod]
        for mod in working_graph.modules:
            if mod.path == w_mod.path:
                continue
            has_ref = w_simple in mod.name_uses or any(
                working_graph._follow_reexports(b) == qual
                for b in mod.import_bindings.values()
            )
            if not has_ref:
                continue
            if not mod.is_writable:
                return None
            if mod.import_bindings.get(w_simple) is None or (
                working_graph._follow_reexports(mod.import_bindings[w_simple]) != qual
            ):
                return None
            consumer_mods.append(mod)

        w_tree = ast.parse(working_sources[w_mod.path])
        w_start, w_end = _statement_decorated_span(
            w_tree, w_decl.lineno, w_decl.end_lineno
        )
        call_spans_by_path: dict[Path, list[tuple[int, int, int, int, str]]] = (
            defaultdict(list)
        )

        for mod in consumer_mods:
            m_src = working_sources[mod.path]
            m_tree, p_map = _cached_ast_and_parents(mod.path, m_src)
            for node in ast.walk(m_tree):
                if not (
                    isinstance(node, ast.Name)
                    and node.id == w_simple
                    and isinstance(node.ctx, ast.Load)
                ):
                    continue
                if mod.path == w_mod.path and w_start <= node.lineno <= w_end:
                    continue
                p = p_map.get(node)
                if not isinstance(p, ast.Call) or p.func is not node:
                    return None
                arg_node: ast.expr | None = None
                if len(p.args) == 1 and not p.keywords:
                    arg_node = p.args[0]
                elif (
                    not p.args
                    and len(p.keywords) == 1
                    and p.keywords[0].arg == wrap_field
                ):
                    arg_node = p.keywords[0].value
                if arg_node is None or isinstance(arg_node, ast.Starred):
                    return None
                gp = p_map.get(p)
                if not (
                    isinstance(gp, ast.Attribute)
                    and gp.value is p
                    and isinstance(gp.ctx, ast.Load)
                    and gp.attr in own_method_names
                    and gp.end_lineno is not None
                    and gp.end_col_offset is not None
                ):
                    return None
                ggp = p_map.get(gp)
                if not (isinstance(ggp, ast.Call) and ggp.func is gp):
                    return None
                arg_txt = ast.unparse(arg_node)
                if not isinstance(
                    arg_node, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)
                ):
                    arg_txt = f"({arg_txt})"
                call_spans_by_path[mod.path].append(
                    (
                        gp.lineno,
                        gp.col_offset,
                        gp.end_lineno,
                        gp.end_col_offset,
                        f"{arg_txt}.{gp.attr}",
                    )
                )

        trial = dict(working_sources)
        for mod in consumer_mods:
            updated = _replace_ast_expr_spans(
                trial[mod.path], call_spans_by_path[mod.path]
            )
            if mod.path != w_mod.path:
                updated = _prune_imported_symbols(
                    updated,
                    {(w_mod.module_name, w_simple)},
                    current_module=mod.module_name,
                    is_package_init=mod.is_package_init,
                )
            trial[mod.path] = updated

        with_methods = _append_methods_to_explicit_class(
            trial[t_mod.path],
            t_decl.simple_name,
            t_decl.lineno,
            pushed_blocks,
        )
        if with_methods is None:
            return None
        trial[t_mod.path] = remove_nominal_classes(
            with_methods, (w_simple,), prune_empty_type_checking=True
        )
        return trial, f"pushed wrapper {qual} -> {target_q}"

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        working_graph = graph
        removed: list[str] = []
        notes: list[str] = []

        for cluster in list(
            working_graph.compute_removable_class_ledger().single_owner_clusters
        ):
            if cluster.subkind not in (
                "stateless_namespace",
                "single_receiver_wrapper",
            ):
                continue
            for qual in cluster.removable_qualnames:
                if qual not in working_graph.declarations:
                    continue
                mod = working_graph.class_module[qual]
                if not _matches_targets(mod, qual, targets, working_graph):
                    continue
                outcome: tuple[dict[Path, str], str] | None = None
                if cluster.subkind == "stateless_namespace":
                    outcome = self._try_dissolve_stateless_namespace(
                        working_graph, working_sources, qual
                    )
                elif cluster.subkind == "single_receiver_wrapper":
                    outcome = self._try_dissolve_single_receiver_wrapper(
                        working_graph, working_sources, qual, cluster.anchor_qualname
                    )
                if outcome is None:
                    continue
                trial, note = outcome
                step_edits = _compose_file_edits(working_sources, trial)
                if not step_edits:
                    continue
                step_plan = MorphismPlan(
                    operation_id=self.verb_name,
                    summary=note,
                    edits=step_edits,
                    removed_classes=(qual,),
                )
                if _verify_quotient_or_syntax(working_graph, step_plan):
                    continue
                try:
                    working_graph = working_graph.with_file_overrides(
                        {e.path: e.after_source for e in step_edits}
                    )
                except InconsistentC3MroError:
                    continue
                working_sources = trial
                removed.append(qual)
                notes.append(note)

        final_edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Dissolved {len(removed)} Theorem 4.6 single-owner class(es) across "
                f"{len(final_edits)} file(s) (net LOC {sum(e.net_loc_delta for e in final_edits):+d})."
            ),
            edits=final_edits,
            removed_classes=tuple(removed),
            proof_notes=tuple(notes),
        )


class RebaseClassOperation(RefactorRecipeOperation):
    """Replace a direct base class with C3 linearization, conflict, and winner-digest proofs."""

    verb_name = "rebase-class"
    aliases = ("replace-base",)
    summary = (
        "Replace <OldBase> with <NewBase> on <TargetClass>, verifying C3 linearization, "
        "zero new lookup conflicts, dataclass field order, and member-winner preservation."
    )
    requires_quotient_oracle = False

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) == 4:
            cls_query, raw_old_base, raw_new_base = (
                pos_targets[1],
                pos_targets[2],
                pos_targets[3],
            )
        elif len(pos_targets) == 3:
            cls_query, raw_old_base, raw_new_base = (
                pos_targets[0],
                pos_targets[1],
                pos_targets[2],
            )
        else:
            raise ValueError(
                "rebase-class requires [<file_path>] <TargetClass> <OldBase> <NewBase>"
            )

        matches = graph.find_classes_matching(cls_query)
        if not matches:
            raise ValueError(f"Unknown target class {cls_query!r}")
        target_q = matches[0]
        t_mod = graph.class_module[target_q]
        if not t_mod.is_writable:
            raise ValueError(f"Target class module {t_mod.module_name} is read-only")
        t_rcls = graph.resolved_classes[target_q]
        t_decl = t_rcls.declaration

        old_resolved = graph.resolve_symbol(t_mod.module_name, raw_old_base)
        old_matches = graph.find_classes_matching(raw_old_base)
        if old_resolved not in graph.declarations and len(old_matches) == 1:
            old_resolved = old_matches[0]
        new_resolved = graph.resolve_symbol(t_mod.module_name, raw_new_base)
        new_matches = graph.find_classes_matching(raw_new_base)
        if new_resolved not in graph.declarations and len(new_matches) == 1:
            new_resolved = new_matches[0]

        if new_resolved == target_q or (
            new_resolved in graph.resolved_classes
            and target_q in graph.resolved_classes[new_resolved].mro
        ):
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused cyclic rebase of `{target_q}` onto `{new_resolved}`.",
                edits=(),
                proof_notes=(f"inheritance cycle: {target_q} in MRO({new_resolved})",),
            )
        if new_resolved in t_rcls.resolved_bases or _short_ident(raw_new_base) in {
            _short_ident(b) for b in t_decl.base_exprs
        }:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused rebase: `{raw_new_base}` is already a direct base of `{target_q}`.",
                edits=(),
                proof_notes=(
                    f"{raw_new_base} already listed in direct bases of {target_q}",
                ),
            )

        new_simple = (
            graph.declarations[new_resolved].simple_name
            if new_resolved in graph.declarations
            else _short_ident(raw_new_base)
        )
        old_short = (
            graph.declarations[old_resolved].simple_name
            if old_resolved in graph.declarations
            else _short_ident(raw_old_base)
        )

        src = t_mod.source
        tree = ast.parse(src)
        updated_src = ""
        if not t_decl.form.is_dynamic:
            cls_node = _find_classdef_node(tree, t_decl.simple_name, t_decl.lineno)
            if cls_node is None:
                return MorphismPlan(
                    operation_id=self.verb_name,
                    summary="Class AST not found.",
                    edits=(),
                )
            target_b_node: ast.expr | None = None
            for b_node in cls_node.bases:
                b_unparsed = ast.unparse(b_node).strip()
                b_res = graph.resolve_symbol(
                    t_mod.module_name, b_unparsed.split("[", 1)[0].strip()
                )
                if b_res == old_resolved or _short_ident(b_unparsed) == old_short:
                    target_b_node = b_node
                    break
            if (
                target_b_node is None
                or target_b_node.end_lineno is None
                or target_b_node.end_col_offset is None
            ):
                return MorphismPlan(
                    operation_id=self.verb_name,
                    summary=f"Refused rebase: `{raw_old_base}` is not a direct base of `{target_q}`.",
                    edits=(),
                    proof_notes=(
                        f"{raw_old_base} not in direct bases {t_decl.base_exprs}",
                    ),
                )
            updated_src = _replace_ast_expr_spans(
                src,
                [
                    (
                        target_b_node.lineno,
                        target_b_node.col_offset,
                        target_b_node.end_lineno,
                        target_b_node.end_col_offset,
                        new_simple,
                    )
                ],
            )
        else:
            # Dynamic declaration base replacement within [t_decl.lineno, t_decl.end_lineno]
            matched_node: ast.Name | None = None
            for sub in ast.walk(tree):
                if (
                    isinstance(sub, ast.Name)
                    and sub.id == old_short
                    and isinstance(sub.ctx, ast.Load)
                    and t_decl.lineno <= sub.lineno <= t_decl.end_lineno
                    and sub.end_lineno is not None
                    and sub.end_col_offset is not None
                ):
                    matched_node = sub
                    break
            if (
                matched_node is None
                or matched_node.end_lineno is None
                or matched_node.end_col_offset is None
            ):
                return MorphismPlan(
                    operation_id=self.verb_name,
                    summary=f"Refused rebase: `{raw_old_base}` not found in `{target_q}` bases.",
                    edits=(),
                )
            updated_src = _replace_ast_expr_spans(
                src,
                [
                    (
                        matched_node.lineno,
                        matched_node.col_offset,
                        matched_node.end_lineno,
                        matched_node.end_col_offset,
                        new_simple,
                    )
                ],
            )

        if new_resolved in graph.declarations:
            new_mod = graph.class_module[new_resolved]
            if new_mod.module_name != t_mod.module_name:
                updated_src = ensure_module_imports(
                    updated_src,
                    [(new_mod.module_name, new_simple)],
                    current_module=t_mod.module_name,
                )

        # Prune old_short import if no remaining Name references exist in updated_src
        if old_resolved in graph.declarations:
            old_mod = graph.class_module[old_resolved]
            if old_mod.module_name != t_mod.module_name:
                post_tree = ast.parse(updated_src)
                still_used = any(
                    isinstance(n, ast.Name) and n.id == old_short
                    for n in ast.walk(post_tree)
                )
                if not still_used:
                    updated_src = _prune_imported_symbols(
                        updated_src,
                        {(old_mod.module_name, old_short)},
                        current_module=t_mod.module_name,
                        is_package_init=t_mod.is_package_init,
                    )

        try:
            after_graph = graph.with_file_overrides({t_mod.path: updated_src})
        except InconsistentC3MroError as exc:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused rebase due to inconsistent C3 MRO: {exc}",
                edits=(),
                proof_notes=(str(exc),),
            )

        violations: list[str] = []
        affected_quals = (target_q, *after_graph.subclasses_of.get(target_q, ()))
        for aff_q in affected_quals:
            before_cls = graph.resolved_classes.get(aff_q)
            after_cls = after_graph.resolved_classes.get(aff_q)
            if before_cls is None or after_cls is None:
                continue
            if (
                after_cls.dataclass_field_order_error
                and not before_cls.dataclass_field_order_error
            ):
                violations.append(f"{aff_q}: {after_cls.dataclass_field_order_error}")
            before_confs = {
                (c.member_name, c.winning_provider, c.shadowed_provider)
                for c in before_cls.lookup_conflicts
            }
            for c in after_cls.lookup_conflicts:
                if (
                    c.member_name,
                    c.winning_provider,
                    c.shadowed_provider,
                ) not in before_confs:
                    violations.append(
                        f"{aff_q}.{c.member_name}: new C3 conflict ({c.winning_provider} vs {c.shadowed_provider})"
                    )
            after_winners = after_cls.winner_map()
            for m_name, w_before in before_cls.member_winners:
                w_after = after_winners.get(m_name, "")
                if not w_after:
                    violations.append(
                        f"{aff_q}.{m_name}: lost inherited member from {w_before}"
                    )
                    continue
                if w_after != w_before:
                    b_decl = graph.declarations.get(w_before)
                    a_decl = after_graph.declarations.get(w_after)
                    b_mem = b_decl.member_map().get(m_name) if b_decl else None
                    a_mem = a_decl.member_map().get(m_name) if a_decl else None
                    if (
                        b_mem is None
                        or a_mem is None
                        or b_mem.body_digest != a_mem.body_digest
                    ):
                        violations.append(
                            f"{aff_q}.{m_name}: winner changed from {w_before} to incompatible {w_after}"
                        )

        if violations:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused unsound rebase-class: {'; '.join(violations[:3])}",
                edits=(),
                proof_notes=tuple(violations),
            )

        edit = FileEdit(path=t_mod.path, before_source=src, after_source=updated_src)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Rebased `{target_q}` from `{old_short}` onto `{new_simple}`.",
            edits=(edit,) if src != updated_src else (),
            proof_notes=(
                f"{target_q}: {old_short} -> {new_simple} (C3 & winner-verified)",
            ),
        )


class DeleteMemberOperation(SyntaxVerifiedMorphism):
    """Delete an unreferenced field, attribute, or method after whole-repo read/kwarg proof."""

    verb_name = "delete-member"
    aliases = ("remove-member", "delete-field", "delete-method")
    summary = (
        "Delete a non-dunder class member and pure self.<member> initializers after proving "
        "zero remaining typed/untyped reads, getattr probes, or constructor kwargs."
    )

    def _collect_class_deletion_edits(
        self,
        tree: ast.Module,
        cls_simple: str,
        cls_lineno: int,
        member_name: str,
    ) -> tuple[list[LineSpanEdit], list[tuple[int, int]], str]:
        cls_node = _find_classdef_node(tree, cls_simple, cls_lineno)
        if cls_node is None:
            return ([], [], f"Class `{cls_simple}` AST not found")
        if cls_node.body[0].lineno <= cls_node.lineno:
            return (
                [],
                [],
                f"Single-line class `{cls_simple}` requires multi-line block for member surgery",
            )

        edits: list[LineSpanEdit] = []
        deleted_spans: list[tuple[int, int]] = []
        kept_top_count = 0

        for idx, stmt in enumerate(cls_node.body):
            is_doc = (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
            matched_decl = False
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == member_name
                or (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == member_name
                )
                or (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == member_name
                )
            ):
                matched_decl = True

            if matched_decl:
                s_ln, e_ln = _statement_decorated_span(
                    tree, stmt.lineno, stmt.end_lineno or stmt.lineno
                )
                deleted_spans.append((s_ln, e_ln))
                edits.append(LineSpanEdit(s_ln, e_ln, ""))
                continue

            if not is_doc:
                kept_top_count += 1

            # Also check __init__ / __post_init__ for pure `self.<member_name> = <expr>` writes
            if isinstance(stmt, ast.FunctionDef) and stmt.name in (
                "__init__",
                "__post_init__",
            ):
                fn_deleted = 0
                fn_non_doc = 0
                first_del_edit_idx = -1
                for b_idx, b_st in enumerate(stmt.body):
                    b_is_doc = (
                        b_idx == 0
                        and isinstance(b_st, ast.Expr)
                        and isinstance(b_st.value, ast.Constant)
                        and isinstance(b_st.value.value, str)
                    )
                    if not b_is_doc:
                        fn_non_doc += 1
                    is_self_write = False
                    rhs_expr: ast.expr | None = None
                    if (
                        isinstance(b_st, ast.Assign)
                        and len(b_st.targets) == 1
                        and isinstance(b_st.targets[0], ast.Attribute)
                        and isinstance(b_st.targets[0].value, ast.Name)
                        and b_st.targets[0].value.id == "self"
                        and b_st.targets[0].attr == member_name
                    ) or (
                        isinstance(b_st, ast.AnnAssign)
                        and isinstance(b_st.target, ast.Attribute)
                        and isinstance(b_st.target.value, ast.Name)
                        and b_st.target.value.id == "self"
                        and b_st.target.attr == member_name
                    ):
                        is_self_write = True
                        rhs_expr = b_st.value
                    if is_self_write:
                        if rhs_expr is not None and any(
                            isinstance(
                                sub, (ast.Call, ast.NamedExpr, ast.Yield, ast.Await)
                            )
                            for sub in ast.walk(rhs_expr)
                        ):
                            return (
                                [],
                                [],
                                f"Initializer `self.{member_name} = ...` in `{cls_simple}.{stmt.name}` has call expression",
                            )
                        bs_ln = b_st.lineno
                        be_ln = b_st.end_lineno or b_st.lineno
                        deleted_spans.append((bs_ln, be_ln))
                        if first_del_edit_idx < 0:
                            first_del_edit_idx = len(edits)
                        edits.append(LineSpanEdit(bs_ln, be_ln, ""))
                        fn_deleted += 1
                if (
                    fn_deleted > 0
                    and fn_deleted == fn_non_doc
                    and first_del_edit_idx >= 0
                ):
                    old_e = edits[first_del_edit_idx]
                    edits[first_del_edit_idx] = LineSpanEdit(
                        old_e.start_lineno,
                        old_e.end_lineno,
                        f"{' ' * (stmt.col_offset + 4)}pass",
                    )

        if edits and kept_top_count == 0:
            first_e = edits[0]
            edits[0] = LineSpanEdit(
                first_e.start_lineno,
                first_e.end_lineno,
                f"{' ' * (cls_node.col_offset + 4)}pass",
            )
        return (edits, deleted_spans, "")

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        pos_targets = [t for t in targets if not t.startswith("--")]
        if len(pos_targets) == 3:
            cls_query, member_name = pos_targets[1], pos_targets[2]
        elif len(pos_targets) == 2:
            cls_query, member_name = pos_targets[0], pos_targets[1]
        else:
            raise ValueError(
                "delete-member requires [<file_path>] <ClassSymbol> <member_name>"
            )

        if member_name.startswith("__"):
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused delete-member: dunder/mangled name `{member_name}` is not eligible.",
                edits=(),
                proof_notes=(f"dunder or mangled member `{member_name}` refused",),
            )

        matches = graph.find_classes_matching(cls_query)
        if not matches:
            raise ValueError(f"Unknown class {cls_query!r}")
        root_q = matches[0]
        rcls = graph.resolved_classes[root_q]

        anc_declaring = [
            anc
            for anc in rcls.mro
            if anc in graph.declarations
            and (
                member_name in graph.declarations[anc].member_map()
                or member_name
                in graph.class_module[anc].class_instance_attrs.get(anc, ())
            )
        ]
        if not anc_declaring:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Member `{member_name}` is not declared on `{root_q}` or its C3 MRO.",
                edits=(),
            )
        top_owners = [
            anc
            for anc in anc_declaring
            if not any(
                other != anc and other in graph.resolved_classes[anc].mro
                for other in anc_declaring
            )
        ]
        if len(top_owners) > 1:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=(
                    f"Refused delete-member: `{member_name}` is declared on incomparable C3 "
                    f"ancestors ({', '.join(top_owners)})."
                ),
                edits=(),
                proof_notes=tuple(f"incomparable C3 owner: {o}" for o in top_owners),
            )

        top_q = top_owners[0]
        family_all = {top_q, *graph.subclasses_of.get(top_q, ())}
        declaring_quals = [
            q
            for q in sorted(family_all)
            if q in graph.declarations
            and (
                member_name in graph.declarations[q].member_map()
                or member_name in graph.class_module[q].class_instance_attrs.get(q, ())
            )
        ]
        for q in declaring_quals:
            if (
                not graph.class_module[q].is_writable
                or graph.declarations[q].form.is_dynamic
            ):
                return MorphismPlan(
                    operation_id=self.verb_name,
                    summary=f"Refused delete-member: owner `{q}` is dynamic or read-only.",
                    edits=(),
                )

        edits_by_path: dict[Path, list[LineSpanEdit]] = defaultdict(list)
        deleted_spans_by_path: dict[Path, list[tuple[int, int]]] = defaultdict(list)
        trees_by_path: dict[Path, ast.Module] = {}

        for q in declaring_quals:
            c_mod = graph.class_module[q]
            c_decl = graph.declarations[q]
            c_tree = trees_by_path.get(c_mod.path)
            if c_tree is None:
                c_tree = ast.parse(c_mod.source)
                trees_by_path[c_mod.path] = c_tree
            c_edits, c_spans, err = self._collect_class_deletion_edits(
                c_tree, c_decl.simple_name, c_decl.lineno, member_name
            )
            if err:
                return MorphismPlan(
                    operation_id=self.verb_name,
                    summary=f"Refused delete-member: {err}.",
                    edits=(),
                    proof_notes=(err,),
                )
            edits_by_path[c_mod.path].extend(c_edits)
            deleted_spans_by_path[c_mod.path].extend(c_spans)

        def _in_deleted_span(path: Path, lineno: int) -> bool:
            return any(
                lo <= lineno <= hi for lo, hi in deleted_spans_by_path.get(path, ())
            )

        # Whole-repo zero-read, zero-kwarg, and zero-getattr proof across ALL modules
        family_simples = {
            graph.declarations[q].simple_name
            for q in family_all
            if q in graph.declarations
        }
        blocking_refs: list[str] = []
        for mod in graph.modules:
            for ln in mod.attribute_reads.get(member_name, ()):
                if _in_deleted_span(mod.path, ln):
                    continue
                sites_at_ln = [
                    s
                    for s in mod.typed_attributes
                    if not s.is_write and s.lineno == ln and s.attr_name == member_name
                ]
                if not sites_at_ln:
                    blocking_refs.append(f"untyped read at {mod.rel_path}:{ln}")
                    continue
                for s in sites_at_ln:
                    if not s.receiver_type:
                        blocking_refs.append(
                            f"untyped read `{s.receiver_expr}.{member_name}` at {mod.rel_path}:{ln}"
                        )
                        continue
                    recv_q = graph.resolve_symbol(mod.module_name, s.receiver_type)
                    if not graph.is_first_party_class(recv_q):
                        blocking_refs.append(
                            f"unresolved receiver `{s.receiver_expr}.{member_name}` at {mod.rel_path}:{ln}"
                        )
                        continue
                    recv_fam = set(graph.resolved_classes[recv_q].mro) | set(
                        graph.subclasses_of.get(recv_q, ())
                    )
                    if recv_fam & family_all:
                        blocking_refs.append(
                            f"live family read `{s.receiver_expr}.{member_name}` ({recv_q}) at {mod.rel_path}:{ln}"
                        )

            if member_name in mod.source:
                m_tree = trees_by_path.get(mod.path) or ast.parse(mod.source)
                for node in ast.walk(m_tree):
                    if not isinstance(node, ast.Call) or _in_deleted_span(
                        mod.path, node.lineno
                    ):
                        continue
                    c_short = _short_ident(ast.unparse(node.func))
                    if c_short in family_simples and any(
                        kw.arg == member_name for kw in node.keywords
                    ):
                        blocking_refs.append(
                            f"constructor keyword `{c_short}(..., {member_name}=...)` at {mod.rel_path}:{node.lineno}"
                        )
                    elif (
                        c_short in ("getattr", "hasattr", "setattr", "delattr")
                        and len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and node.args[1].value == member_name
                    ):
                        blocking_refs.append(
                            f"dynamic `{c_short}(..., {member_name!r})` at {mod.rel_path}:{node.lineno}"
                        )

        if blocking_refs:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=(
                    f"Refused delete-member `{top_q}.{member_name}`: "
                    f"{len(blocking_refs)} live reference(s) remain ({blocking_refs[0]})."
                ),
                edits=(),
                proof_notes=tuple(blocking_refs[:10]),
            )

        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)
        for mod_path, p_edits in edits_by_path.items():
            if p_edits:
                working_sources[mod_path] = apply_line_span_edits(
                    working_sources[mod_path], p_edits
                )

        edits = _compose_file_edits(initial_sources, working_sources)
        if not edits:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"No edits required for `{top_q}.{member_name}`.",
                edits=(),
            )
        try:
            after_graph = graph.with_file_overrides(
                {e.path: e.after_source for e in edits}
            )
        except InconsistentC3MroError as exc:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused delete-member due to C3 error: {exc}",
                edits=(),
                proof_notes=(str(exc),),
            )
        for q in family_all:
            a_cls = after_graph.resolved_classes.get(q)
            b_cls = graph.resolved_classes.get(q)
            if (
                a_cls is not None
                and b_cls is not None
                and a_cls.dataclass_field_order_error
                and not b_cls.dataclass_field_order_error
            ):
                return MorphismPlan(
                    operation_id=self.verb_name,
                    summary=f"Refused delete-member: {a_cls.dataclass_field_order_error}",
                    edits=(),
                    proof_notes=(a_cls.dataclass_field_order_error,),
                )

        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Deleted unreferenced member `{member_name}` across {len(declaring_quals)} "
                f"declaring class(es) in `{top_q}`'s family ({len(edits)} file(s))."
            ),
            edits=edits,
            proof_notes=(
                f"deleted {top_q}.{member_name} (0 remaining reads or kwargs)",
            ),
        )


def verify_morphism_plan(
    before_graph: ProgramGraph,
    plan: MorphismPlan,
) -> tuple[str, ...]:
    """Verify AST syntax and (when applicable) CPython C3 / MRO / LookupConflict soundness."""
    return _verify_quotient_or_syntax(before_graph, plan)


def _has_local_import_from(
    source: str, sym: str, allowed_mods: frozenset[str] | set[str]
) -> bool:
    return any(
        isinstance(n, ast.ImportFrom)
        and n.lineno > 0
        and (n.module or "") in allowed_mods
        and any(a.name == sym for a in n.names)
        for n in ast.walk(ast.parse(source))
    )


def _rewrite_ast_annotation_strings(source: str, old_name: str, new_name: str) -> str:
    pat = re.compile(rf"\b{re.escape(old_name)}\b")
    if old_name not in source:
        return source
    reps: list[tuple[int, int, int, int, str]] = []

    def _scan(e: ast.expr | None) -> None:
        if e is None:
            return
        for sub in ast.walk(e):
            if (
                isinstance(sub, ast.Constant)
                and isinstance(sub.value, str)
                and pat.search(sub.value)
                and sub.end_lineno is not None
                and sub.end_col_offset is not None
            ):
                reps.append(
                    (
                        sub.lineno,
                        sub.col_offset,
                        sub.end_lineno,
                        sub.end_col_offset,
                        repr(pat.sub(new_name, sub.value)),
                    )
                )

    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.AnnAssign):
            _scan(n.annotation)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan(n.returns)
            for a in (
                *n.args.posonlyargs,
                *n.args.args,
                *n.args.kwonlyargs,
                *([n.args.vararg] if n.args.vararg else []),
                *([n.args.kwarg] if n.args.kwarg else []),
            ):
                _scan(a.annotation)
    return _replace_ast_expr_spans(source, reps) if reps else source


def _rewrite_local_import_uses_and_annotations(
    source: str, old_name: str, new_name: str, allowed_mods: frozenset[str] | set[str]
) -> str:
    out = _rewrite_ast_annotation_strings(source, old_name, new_name)
    tree = ast.parse(out)
    reps: list[tuple[int, int, int, int, str]] = []
    for fn in [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]:
        bound = False
        for ch in ast.walk(fn):
            if isinstance(ch, ast.ImportFrom) and (ch.module or "") in allowed_mods:
                for al in ch.names:
                    if al.name == old_name:
                        bound = bound or al.asname is None
                        if (
                            al.asname is not None
                            and al.end_lineno is not None
                            and al.end_col_offset is not None
                        ):
                            reps.append(
                                (
                                    al.lineno,
                                    al.col_offset,
                                    al.end_lineno,
                                    al.end_col_offset,
                                    new_name
                                    if al.asname == new_name
                                    else f"{new_name} as {al.asname}",
                                )
                            )
        if bound:
            for ch in ast.walk(fn):
                if (
                    isinstance(ch, ast.Name)
                    and ch.id == old_name
                    and ch.end_lineno is not None
                    and ch.end_col_offset is not None
                ):
                    reps.append(
                        (
                            ch.lineno,
                            ch.col_offset,
                            ch.end_lineno,
                            ch.end_col_offset,
                            new_name,
                        )
                    )
    return _replace_ast_expr_spans(out, reps) if reps else out


def _is_type_checking_if_stmt(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    t = stmt.test
    return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
        isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
    )


def _top_level_stmt_bound_names(stmt: ast.stmt) -> set[str]:
    if _is_type_checking_if_stmt(stmt):
        return set()
    if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return {stmt.name}
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return {
            a.asname or a.name.split(".", 1)[0] for a in stmt.names if a.name != "*"
        }
    if isinstance(stmt, ast.Assign):
        return {
            t.id
            for tgt in stmt.targets
            for t in ast.walk(tgt)
            if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
        }
    if isinstance(stmt, ast.AnnAssign):
        return {
            t.id
            for t in ast.walk(stmt.target)
            if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
        }
    if stmt.__class__.__name__ == "TypeAlias":
        nm = getattr(stmt, "name", None)
        return {nm.id} if isinstance(nm, ast.Name) else set()
    out: set[str] = set()
    for sub in ast.walk(stmt):
        if isinstance(sub, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(sub.name)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            out.add(sub.id)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                if a.name != "*":
                    out.add(a.asname or a.name.split(".", 1)[0])
    return out


def _eager_eval_loaded_names(node: ast.AST, postponed_ann: bool) -> set[str]:
    out: set[str] = set()

    def _visit(cur: ast.AST | None) -> None:
        if cur is None:
            return
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
            out.add(cur.id)
            return
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in cur.decorator_list:
                _visit(dec)
            for d in cur.args.defaults:
                _visit(d)
            for kd in cur.args.kw_defaults:
                _visit(kd)
            for tp in getattr(cur, "type_params", ()):
                _visit(tp)
            if not postponed_ann:
                _visit(cur.returns)
                for arg in (
                    *cur.args.posonlyargs,
                    *cur.args.args,
                    *cur.args.kwonlyargs,
                    *([cur.args.vararg] if cur.args.vararg else []),
                    *([cur.args.kwarg] if cur.args.kwarg else []),
                ):
                    _visit(arg.annotation)
            return
        if isinstance(cur, ast.Lambda):
            for d in cur.args.defaults:
                _visit(d)
            for kd in cur.args.kw_defaults:
                _visit(kd)
            return
        if isinstance(cur, ast.AnnAssign):
            _visit(cur.target)
            _visit(cur.value)
            if not postponed_ann:
                _visit(cur.annotation)
            return
        for ch in ast.iter_child_nodes(cur):
            _visit(ch)

    _visit(node)
    return out


def _hoist_forward_base_declarations(
    source: str, class_name: str, new_base_expr: str
) -> str | None:
    tree = ast.parse(source)
    cls_idx = next(
        (
            idx
            for idx, n in enumerate(tree.body)
            if isinstance(n, ast.ClassDef) and n.name == class_name
        ),
        -1,
    )
    if cls_idx < 0:
        return None
    try:
        base_ast = ast.parse(new_base_expr, mode="eval")
    except SyntaxError:
        return None
    base_names = {
        sub.id
        for sub in ast.walk(base_ast)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }
    if not base_names:
        return source
    stmt_defs = [_top_level_stmt_bound_names(st) for st in tree.body]
    runtime_before: set[str] = set()
    for defs in stmt_defs[:cls_idx]:
        runtime_before.update(defs)
    unresolved = base_names - runtime_before
    if not unresolved:
        return source
    tc_defs: set[str] = set()
    for st in tree.body:
        if _is_type_checking_if_stmt(st):
            for sub in ast.walk(st):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    for a in sub.names:
                        if a.name != "*":
                            tc_defs.add(a.asname or a.name.split(".", 1)[0])
                elif isinstance(
                    sub, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    tc_defs.add(sub.name)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    tc_defs.add(sub.id)
    later_indices = [
        idx for idx in range(cls_idx + 1, len(tree.body)) if stmt_defs[idx] & unresolved
    ]
    still_missing = (
        unresolved - set().union(*(stmt_defs[i] for i in later_indices))
        if later_indices
        else unresolved
    )
    if still_missing & tc_defs:
        return None
    if not later_indices:
        return source
    postponed = any(
        isinstance(st, ast.ImportFrom)
        and st.module == "__future__"
        and any(a.name == "annotations" for a in st.names)
        for st in tree.body
    )
    to_hoist: set[int] = set(later_indices)
    changed = True
    while changed:
        changed = False
        if cls_idx in to_hoist:
            return None
        for h_idx in sorted(to_hoist):
            h_stmt = tree.body[h_idx]
            if h_stmt.end_lineno is None or not (
                isinstance(
                    h_stmt,
                    (
                        ast.ClassDef,
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.Assign,
                        ast.AnnAssign,
                        ast.Import,
                        ast.ImportFrom,
                    ),
                )
                or h_stmt.__class__.__name__ == "TypeAlias"
            ):
                return None
            loads = _eager_eval_loaded_names(h_stmt, postponed) - stmt_defs[h_idx]
            for k in range(cls_idx, h_idx):
                if k not in to_hoist and (stmt_defs[k] & loads):
                    if k == cls_idx:
                        return None
                    to_hoist.add(k)
                    changed = True
    src_lines = source.splitlines()
    cls_n = tree.body[cls_idx]
    cls_first = min(
        [cls_n.lineno, *(d.lineno for d in getattr(cls_n, "decorator_list", ()))]
    )
    blocks: list[str] = []
    removals: list[LineSpanEdit] = []
    for h_idx in sorted(to_hoist):
        h_stmt = tree.body[h_idx]
        h_first = min(
            [h_stmt.lineno, *(d.lineno for d in getattr(h_stmt, "decorator_list", ()))]
        )
        assert h_stmt.end_lineno is not None
        blocks.append("\n".join(src_lines[h_first - 1 : h_stmt.end_lineno]))
        removals.append(LineSpanEdit(h_first, h_stmt.end_lineno, ""))
    trimmed = apply_line_span_edits(source, removals, validate_syntax=False)
    t_lines = trimmed.splitlines()
    insert_lines = [*("\n\n".join(blocks).splitlines()), "", ""]
    t_lines[cls_first - 1 : cls_first - 1] = insert_lines
    hoisted = "\n".join(t_lines) + ("\n" if source.endswith("\n") else "")
    ast.parse(hoisted)
    return hoisted


def _splice_base_into_class_header(
    source: str, class_name: str, new_base_expr: str
) -> str | None:
    hoisted_src = _hoist_forward_base_declarations(source, class_name, new_base_expr)
    if hoisted_src is None:
        return None
    source = hoisted_src
    cls_n = next(
        (
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.ClassDef) and n.name == class_name
        ),
        None,
    )
    if cls_n is None:
        return None
    existing = [ast.unparse(b) for b in cls_n.bases]
    if new_base_expr in existing:
        return source
    kws = [
        f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
        for kw in cls_n.keywords
    ]
    joined = ", ".join(
        [
            *(b for b in existing if b not in ("ABC", "abc.ABC")),
            new_base_expr,
            *(b for b in existing if b in ("ABC", "abc.ABC")),
            *kws,
        ]
    )
    lines = source.splitlines(keepends=True)
    body0 = min(
        [
            cls_n.body[0].lineno,
            *(d.lineno for d in getattr(cls_n.body[0], "decorator_list", ())),
        ]
    )
    hdr = "".join(lines[cls_n.lineno - 1 : body0 - 1])
    c_idx = hdr.rfind(":")
    return (
        "".join(
            [
                *lines[: cls_n.lineno - 1],
                f"{' ' * cls_n.col_offset}class {class_name}({joined}){hdr[c_idx:]}"
                if c_idx >= 0
                else hdr,
                *lines[body0 - 1 :],
            ]
        )
        if c_idx >= 0
        else None
    )


def _append_member_nodes_to_class(
    target_source: str,
    target_class: str,
    donor_source: str,
    donor_class: str,
    skip_names: frozenset[str] | set[str],
    ptr_attr: str = "",
) -> str | None:
    t_cls = next(
        (
            n
            for n in ast.parse(target_source).body
            if isinstance(n, ast.ClassDef) and n.name == target_class
        ),
        None,
    )
    d_cls = next(
        (
            n
            for n in ast.parse(donor_source).body
            if isinstance(n, ast.ClassDef) and n.name == donor_class
        ),
        None,
    )
    if t_cls is None or d_cls is None or t_cls.end_lineno is None:
        return None
    t_ind, d_lines, blocks = " " * (t_cls.col_offset + 4), donor_source.splitlines(), []
    ptr_p, self_p = (
        (re.compile(rf"\bcls\.{re.escape(ptr_attr)}\b") if ptr_attr else None),
        re.compile(r"([\"'])" + re.escape(donor_class) + r"\1"),
    )
    for idx, st in enumerate(d_cls.body):
        if (
            idx == 0
            and isinstance(st, ast.Expr)
            and isinstance(st.value, ast.Constant)
            and isinstance(st.value.value, str)
        ):
            continue
        mn = (
            st.name
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
            else st.target.id
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)
            else st.targets[0].id
            if isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            else ""
        )
        if not mn or mn in skip_names or st.end_lineno is None:
            continue
        s0 = min([st.lineno, *(d.lineno for d in getattr(st, "decorator_list", ()))])
        for rl in d_lines[s0 - 1 : st.end_lineno]:
            s = self_p.sub(
                f'"{target_class}"',
                rl[st.col_offset :]
                if len(rl) >= st.col_offset and not rl[: st.col_offset].strip()
                else rl.lstrip(),
            )
            s = ptr_p.sub("cls", s) if ptr_p else s
            blocks.append(f"{t_ind}{s}\n" if s.strip() else "\n")
    tl = target_source.splitlines(keepends=True)
    ins = (
        t_cls.body[0].lineno - 1
        if len(t_cls.body) == 1 and isinstance(t_cls.body[0], ast.Pass)
        else t_cls.end_lineno
    )
    if ins < t_cls.end_lineno:
        tl.pop(ins)
    for off, blk in enumerate(blocks):
        tl.insert(ins + off, blk)
    return "".join(tl)


def _transitively_imports(
    graph: ProgramGraph, src: str, dst: str, ignore: tuple[str, str]
) -> bool:
    seen, stack = {src}, [] if src == dst else [src]
    while stack:
        cur = stack.pop()
        for imp in m.imported_modules if (m := graph.modules_by_name.get(cur)) else ():
            if (cur, imp) != ignore and imp == dst:
                return True
            if (
                (cur, imp) != ignore
                and imp in graph.modules_by_name
                and imp not in seen
            ):
                seen.add(imp)
                stack.append(imp)
    return False


class EliminateMetaAffixOperation(SyntaxVerifiedMorphism):
    """Fold unary companions, detached @classmethod twins, and 1-field identity boxes; strip *Declaration*."""

    verb_name = "eliminate-declaration-classes"
    aliases = (
        "fold-companion-hierarchy",
        "strip-declaration-affixes",
        "nuke-declarations",
    )
    summary = "Collapse cycle-free unary sidecars, detached class namespaces, and 1-field identity boxes; strip *Declaration*."

    @staticmethod
    def _matches(
        qual: str, mod_path: Path, targets: Sequence[str], graph: ProgramGraph
    ) -> bool:
        pos = [t for t in targets if not t.startswith("--")]
        if not pos:
            return True
        for raw in pos:
            cp = _resolve_input_path(raw, graph, must_exist=False)
            if (
                (cp.exists() and (mod_path == cp or mod_path.is_relative_to(cp)))
                or qual == raw
                or qual.endswith(f".{raw}")
            ):
                return True
        return False

    @staticmethod
    def _redirect_and_delete(
        wg: ProgramGraph, ws: dict[Path, str], old_qual: str, target_qual: str
    ) -> tuple[ProgramGraph, dict[Path, str]] | None:
        sd, sm = wg.declarations[old_qual], wg.class_module[old_qual]
        td, tm = wg.declarations[target_qual], wg.class_module[target_qual]
        ns = dict(ws)
        exp = {sm.module_name}
        for mod in wg.modules:
            for b in mod.import_bindings.values():
                if wg._follow_reexports(b) == old_qual and "." in b:
                    exp.add(b.rsplit(".", 1)[0])
                    if mod.is_package_init:
                        exp.add(mod.module_name)
        for mod in wg.modules:
            if (
                not mod.is_writable
                or mod.path == sm.path
                or sd.simple_name not in ns[mod.path]
            ):
                continue
            if not any(
                wg._follow_reexports(b) == old_qual
                for b in mod.import_bindings.values()
            ):
                continue
            after = rename_module_symbol(
                ns[mod.path],
                sd.simple_name,
                td.simple_name,
                include_declarations=mod.is_package_init
                and sd.simple_name in mod.explicit_all,
                rewrite_import_from_modules=tuple(sorted(exp)),
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )
            after = _rewrite_ast_annotation_strings(
                after, sd.simple_name, td.simple_name
            )
            after = re.sub(
                rf"\b{re.escape(td.simple_name)}\s*,\s*{re.escape(td.simple_name)}\b",
                td.simple_name,
                after,
            )
            after = re.sub(
                rf"(['\"]){re.escape(td.simple_name)}\1\s*,\s*\1{re.escape(td.simple_name)}\1",
                rf"\g<1>{td.simple_name}\g<1>",
                after,
            )
            ns[mod.path] = after
        rem = remove_nominal_classes(ns[sm.path], frozenset({sd.simple_name}))
        if sd.simple_name in rem:
            rem = rename_module_symbol(
                rem,
                sd.simple_name,
                td.simple_name,
                include_declarations=True,
                current_module=sm.module_name,
                is_package_init=sm.is_package_init,
            )
            rem = _rewrite_ast_annotation_strings(rem, sd.simple_name, td.simple_name)
            if tm.path != sm.path:
                rem = ensure_module_imports(
                    rem,
                    [(tm.module_name, td.simple_name)],
                    current_module=sm.module_name,
                )
        ns[sm.path] = rem
        changed = {p: s for p, s in ns.items() if s != ws.get(p)}
        for s in changed.values():
            ast.parse(s)
        return wg.with_file_overrides(changed), ns

    def _try_fold_unary_sidecar(
        self, wg: ProgramGraph, ws: dict[Path, str], targets: Sequence[str] = ()
    ) -> tuple[ProgramGraph, dict[Path, str], str, str, str] | None:
        pos = [t for t in targets if not t.startswith("--")]
        for qual, decl in sorted(wg.declarations.items()):
            sm = wg.class_module.get(qual)
            if (
                sm is None
                or not sm.is_writable
                or sm.is_test
                or decl.form.is_dynamic
                or wg.direct_subclasses_of.get(qual)
                or not _class_is_stateless_meta_carrier(wg, qual)
                or (not pos and not has_declaration_class_token(decl.simple_name))
                or (pos and not self._matches(qual, sm.path, targets, wg))
            ):
                continue
            rcls = wg.resolved_classes.get(qual)
            parents = [
                p
                for p in (rcls.resolved_bases if rcls is not None else ())
                if p in wg.declarations
            ]
            if (
                len(parents) != 1
                or not wg.class_module[parents[0]].is_writable
                or wg.declarations[parents[0]].explicit_metaclass
            ):
                continue
            pq, pd, pm = (
                parents[0],
                wg.declarations[parents[0]],
                wg.class_module[parents[0]],
            )
            ptrs: list[tuple[str, str]] = []
            for m in decl.members:
                ex = (
                    m.value_expr.strip()
                    if isinstance(m, AttributeMember) and m.value_expr
                    else (
                        m.default_expr.strip()
                        if isinstance(m, FieldMember)
                        and m.is_classvar
                        and m.default_expr
                        else ""
                    )
                )
                if ex and ex.isidentifier() and not m.name.startswith("_"):
                    tq = wg.resolve_symbol(sm.module_name, ex)
                    if (
                        tq in wg.declarations
                        and tq != qual
                        and pq
                        not in (
                            wg.resolved_classes[tq].mro
                            if tq in wg.resolved_classes
                            else (tq,)
                        )
                    ):
                        ptrs.append((m.name, tq))
            if len(ptrs) != 1:
                continue
            pname, tq = ptrs[0]
            td, tm = wg.declarations[tq], wg.class_module[tq]
            if (
                not tm.is_writable
                or td.form.is_dynamic
                or td.explicit_metaclass
                or any(
                    isinstance(m, MethodMember) and m.is_abstract
                    for m in (*pd.members, *decl.members)
                )
                or _transitively_imports(
                    wg, pm.module_name, tm.module_name, (pm.module_name, tm.module_name)
                )
            ):
                continue
            tmro = wg.resolved_classes[tq].mro if tq in wg.resolved_classes else (tq,)
            tmem = {
                m.name
                for a in tmro
                if a in wg.declarations
                for m in wg.declarations[a].members
            }
            if any(m.name in tmem for m in decl.members if m.name != pname):
                continue
            ts = (
                ensure_module_imports(
                    ws[tm.path],
                    [(pm.module_name, pd.simple_name)],
                    current_module=tm.module_name,
                )
                if pm.path != tm.path
                else ws[tm.path]
            )
            sp = _splice_base_into_class_header(ts, td.simple_name, pd.simple_name)
            mg = (
                _append_member_nodes_to_class(
                    sp,
                    td.simple_name,
                    sp if sm.path == tm.path else ws[sm.path],
                    decl.simple_name,
                    frozenset({pname}),
                    pname,
                )
                if sp
                else None
            )
            if mg is None:
                continue
            st = {**ws, tm.path: mg}
            rd = self._redirect_and_delete(wg, st, qual, tq)
            if rd is not None:
                return (
                    rd[0],
                    rd[1],
                    qual,
                    tq,
                    f"Folded unary companion `{qual}` -> `{tq}`",
                )
        return None

    def _try_fold_detached_namespace(
        self, wg: ProgramGraph, ws: dict[Path, str], targets: Sequence[str] = ()
    ) -> tuple[ProgramGraph, dict[Path, str], str, str, str] | None:
        pos = [t for t in targets if not t.startswith("--")]
        for qual, decl in sorted(wg.declarations.items()):
            sm = wg.class_module.get(qual)
            if (
                sm is None
                or not sm.is_writable
                or sm.is_test
                or decl.form.is_dynamic
                or decl.explicit_metaclass
                or wg.direct_subclasses_of.get(qual)
                or not _class_is_stateless_meta_carrier(wg, qual)
                or (not pos and not has_declaration_class_token(decl.simple_name))
                or (pos and not self._matches(qual, sm.path, targets, wg))
            ):
                continue
            pfx, kept = strip_declaration_words(decl.simple_name)
            stem = f"{pfx}{''.join(kept)}"
            tq = f"{sm.module_name}.{stem}" if stem and stem != decl.simple_name else ""
            if tq not in wg.declarations:
                rets = {
                    f"{sm.module_name}.{tok}"
                    for m in decl.members
                    if isinstance(m, MethodMember)
                    and m.is_classmethod
                    and m.return_annotation
                    for tok in re.findall(
                        r"[A-Za-z_][A-Za-z0-9_]*", m.return_annotation
                    )
                    if f"{sm.module_name}.{tok}" in wg.declarations
                    and f"{sm.module_name}.{tok}" != qual
                }
                if (
                    len(rets) == 1
                    and wg.declarations[next(iter(rets))].dataclass_policy.is_dataclass
                ):
                    tq = next(iter(rets))
            if (
                tq not in wg.declarations
                or wg.declarations[tq].form.is_dynamic
                or wg.declarations[tq].explicit_metaclass
            ):
                continue
            td = wg.declarations[tq]
            tmro = wg.resolved_classes[tq].mro if tq in wg.resolved_classes else (tq,)
            if any(
                m.name
                in {
                    x.name
                    for a in tmro
                    if a in wg.declarations
                    for x in wg.declarations[a].members
                }
                for m in decl.members
            ):
                continue
            ts: str | None = ws[sm.path]
            for be in decl.base_exprs:
                if be not in ("object", "ABC") and ts is not None:
                    ts = _splice_base_into_class_header(ts, td.simple_name, be)
            mg = (
                _append_member_nodes_to_class(
                    ts, td.simple_name, ts, decl.simple_name, frozenset()
                )
                if ts
                else None
            )
            if mg is None:
                continue
            rd = self._redirect_and_delete(wg, {**ws, sm.path: mg}, qual, tq)
            if rd is not None:
                return (
                    rd[0],
                    rd[1],
                    qual,
                    tq,
                    f"Folded detached class namespace `{qual}` -> `{tq}`",
                )
        return None

    def _try_dissolve_identity_box(
        self, wg: ProgramGraph, ws: dict[Path, str], targets: Sequence[str] = ()
    ) -> tuple[ProgramGraph, dict[Path, str], str, str, str] | None:
        pos = [t for t in targets if not t.startswith("--")]
        for qual, decl in sorted(wg.declarations.items()):
            wm = wg.class_module.get(qual)
            if (
                wm is None
                or not wm.is_writable
                or wm.is_test
                or decl.form.is_dynamic
                or wg.direct_subclasses_of.get(qual)
                or not decl.dataclass_policy.is_dataclass
                or (not pos and not has_declaration_class_token(decl.simple_name))
                or (pos and not self._matches(qual, wm.path, targets, wg))
            ):
                continue
            rcls = wg.resolved_classes.get(qual)
            parents = [
                p
                for p in (rcls.resolved_bases if rcls is not None else ())
                if p in wg.declarations
            ]
            fields = [
                m
                for m in decl.members
                if isinstance(m, FieldMember) and not m.is_classvar
            ]
            methods = [
                m
                for m in decl.members
                if isinstance(m, MethodMember) and not m.name.startswith("__")
            ]
            if (
                len(parents) != 1
                or len(fields) != 1
                or len(methods) != 1
                or len(decl.members) != 2
            ):
                continue
            fm, mm = fields[0], methods[0]
            if not fm.annotation or not fm.annotation.strip().isidentifier():
                continue
            tq = wg.resolve_symbol(wm.module_name, fm.annotation.strip())
            if (
                tq not in wg.declarations
                or tq == qual
                or wg.class_module[tq].path != wm.path
                or wg.declarations[tq].explicit_metaclass
            ):
                continue
            fn_node = ast.parse(mm.source_text).body[0]
            if not isinstance(fn_node, ast.FunctionDef):
                continue
            stmts = [
                st
                for st in fn_node.body
                if not isinstance(st, ast.Delete)
                and not (
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Constant)
                    and isinstance(st.value.value, str)
                )
            ]
            if (
                len(stmts) != 1
                or not isinstance(stmts[0], ast.Return)
                or not (
                    isinstance(stmts[0].value, ast.Attribute)
                    and isinstance(stmts[0].value.value, ast.Name)
                    and stmts[0].value.value.id == "self"
                    and stmts[0].value.attr == fm.name
                )
            ):
                continue
            td = wg.declarations[tq]
            tmro = wg.resolved_classes[tq].mro if tq in wg.resolved_classes else (tq,)
            if mm.name in {
                x.name
                for a in tmro
                if a in wg.declarations
                for x in wg.declarations[a].members
            }:
                continue
            p_mod = wg.class_module[parents[0]]
            p_decl = wg.declarations[parents[0]]
            idbox_src = (
                ensure_module_imports(
                    ws[wm.path],
                    [(p_mod.module_name, p_decl.simple_name)],
                    current_module=wm.module_name,
                )
                if p_mod.path != wm.path
                else ws[wm.path]
            )
            sp = _splice_base_into_class_header(
                idbox_src, td.simple_name, p_decl.simple_name
            )
            t_cls = (
                next(
                    (
                        n
                        for n in ast.parse(sp).body
                        if isinstance(n, ast.ClassDef) and n.name == td.simple_name
                    ),
                    None,
                )
                if sp
                else None
            )
            if sp is None or t_cls is None or t_cls.end_lineno is None:
                continue
            id_m = re.sub(
                rf"\breturn\s+self\.{re.escape(fm.name)}\b",
                "return self",
                mm.source_text,
            )
            tl = sp.splitlines(keepends=True)
            ind = " " * (t_cls.col_offset + 4)
            for off, ln in enumerate(
                [
                    "\n",
                    *(f"{ind}{x}\n" if x.strip() else "\n" for x in id_m.splitlines()),
                ]
            ):
                tl.insert(t_cls.end_lineno + off, ln)
            st = {**ws, wm.path: "".join(tl)}
            for mod in wg.modules:
                if (
                    not mod.is_writable
                    or decl.simple_name not in st[mod.path]
                    or (
                        mod.path != wm.path
                        and not any(
                            wg._follow_reexports(b) == qual
                            for b in mod.import_bindings.values()
                        )
                    )
                ):
                    continue
                ce: list[tuple[int, int, int, int, str]] = []
                for sub in ast.walk(ast.parse(st[mod.path])):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == decl.simple_name
                        and sub.end_lineno is not None
                        and sub.end_col_offset is not None
                    ):
                        an = (
                            sub.args[0]
                            if len(sub.args) == 1 and not sub.keywords
                            else (
                                sub.keywords[0].value
                                if not sub.args
                                and len(sub.keywords) == 1
                                and sub.keywords[0].arg == fm.name
                                else None
                            )
                        )
                        if an is not None:
                            ce.append(
                                (
                                    sub.lineno,
                                    sub.col_offset,
                                    sub.end_lineno,
                                    sub.end_col_offset,
                                    ast.unparse(an),
                                )
                            )
                if ce and all(sl == el for sl, _, el, _, _ in ce):
                    ml = st[mod.path].splitlines(keepends=True)
                    for sl, sc, _, ec, rep in sorted(ce, reverse=True):
                        ml[sl - 1] = ml[sl - 1][:sc] + rep + ml[sl - 1][ec:]
                    st[mod.path] = "".join(ml)
            rd = self._redirect_and_delete(wg, st, qual, tq)
            if rd is not None:
                return (
                    rd[0],
                    rd[1],
                    qual,
                    tq,
                    f"Dissolved 1-field identity box `{qual}` -> `{tq}`",
                )
        return None

    def plan(self, graph: ProgramGraph, targets: Sequence[str] = ()) -> MorphismPlan:
        init_s: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        ws, wg = dict(init_s), graph
        notes, removed, added, qmap = [], [], [], []
        renamer = RenameSymbolOperation()

        for _ in range(32):
            step = (
                self._try_fold_unary_sidecar(wg, ws, targets)
                or self._try_fold_detached_namespace(wg, ws, targets)
                or self._try_dissolve_identity_box(wg, ws, targets)
            )
            if step is None:
                break
            wg, ws, sq, tq, note = step
            removed.append(sq)
            qmap.append((sq, tq))
            notes.append(note)

        skipped: set[str] = set()
        for _ in range(64):
            cands = sorted(
                (
                    len(
                        wg.resolved_classes[q].mro if q in wg.resolved_classes else (q,)
                    ),
                    q,
                )
                for q, d in wg.declarations.items()
                if q not in skipped
                and not d.form.is_dynamic
                and has_declaration_class_token(d.simple_name)
                and (m := wg.class_module.get(q)) is not None
                and m.is_writable
                and self._matches(q, m.path, targets, wg)
            )
            if not cands:
                break
            wave_ov: dict[Path, str] = {}
            wave_reserved: dict[Path, set[str]] = defaultdict(set)
            for _, tq in cands:
                decl, dm = wg.declarations[tq], wg.class_module[tq]
                if dm.path in wave_ov:
                    continue
                taken = {
                    d.simple_name
                    for q, d in wg.declarations.items()
                    if q != tq and wg.class_module[q].repo_root == dm.repo_root
                } | wave_reserved[dm.repo_root]
                taken.update(dm.import_bindings.keys())
                taken.update(
                    fn.name
                    for fn in dm.functions
                    if not fn.is_method and not fn.is_nested
                )
                taken.update(dm.name_uses.keys())
                for mod in wg.modules:
                    if mod.is_writable and any(
                        wg._follow_reexports(b) == tq
                        for b in mod.import_bindings.values()
                    ):
                        taken.update(mod.import_bindings.keys())
                        taken.update(d.simple_name for d in mod.declarations)
                rcls = wg.resolved_classes.get(tq)
                bases = tuple(
                    wg.declarations[b].simple_name
                    for b in (rcls.resolved_bases if rcls is not None else ())
                    if b in wg.declarations
                )
                new_n = derive_declaration_free_class_name(
                    decl.simple_name,
                    base_simple_names=bases,
                    module_name=dm.module_name,
                    taken_names=taken,
                )
                if not new_n or new_n == decl.simple_name:
                    skipped.add(tq)
                    continue
                sp = renamer.plan(wg, (str(dm.path), decl.simple_name, new_n))
                if not sp.edits:
                    skipped.add(tq)
                    continue
                touched = {e.path for e in sp.edits}
                if touched & wave_ov.keys():
                    continue
                for e in sp.edits:
                    wave_ov[e.path] = e.after_source
                wave_reserved[dm.repo_root].add(new_n)
                nq = f"{dm.module_name}.{new_n}"
                removed.append(tq)
                added.append(nq)
                qmap.append((tq, nq))
                notes.append(f"{tq} -> {new_n}")
            if not wave_ov:
                break
            ws.update(wave_ov)
            wg = wg.with_file_overrides(wave_ov)

        edits = _compose_file_edits(init_s, ws)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Collapsed/eliminated {len(notes)} companion/declaration pattern(s) across {len(edits)} file(s)."
            if edits
            else "No foldable companions or unambiguous *Declaration* classes found.",
            edits=edits,
            removed_classes=tuple(removed),
            added_classes=tuple(added),
            quotient_map=tuple(qmap),
            proof_notes=tuple(notes),
        )


class StripCargoCultRegistryOperation(SyntaxVerifiedMorphism):
    """Strip unused ``DeclaredFamily`` / ``AutoRegisterMeta`` machinery from 0/1-child non-queried roots."""

    verb_name = "strip-cargo-cult-registry"
    aliases = ("strip-unused-registry", "remove-cargo-cult-family")
    summary = (
        "Remove unused DeclaredFamily/AutoRegisterMeta bases and affix keywords on classes "
        "with <=1 subclass and zero registry consumers (Paper 1 §6.7)."
    )

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        notes: list[str] = []
        by_path_quals: dict[Path, list[str]] = defaultdict(list)

        for finding in CargoCultDeclaredFamilyLaw().check(graph):
            qual = finding.symbol
            if (
                qual not in graph.declarations
                or graph.declarations[qual].form.is_dynamic
            ):
                continue
            mod = graph.class_module[qual]
            if _matches_targets(mod, qual, targets, graph):
                by_path_quals[mod.path].append(qual)

        for mod_path, quals in by_path_quals.items():
            mod = graph.modules_by_path[mod_path]
            cur_src = working_sources[mod_path]
            cur_lines = cur_src.splitlines()
            tree = ast.parse(cur_src)
            mod_edits: list[LineSpanEdit] = []
            for qual in quals:
                decl = graph.declarations[qual]
                cls_node = _find_classdef_node(tree, decl.simple_name, decl.lineno)
                if cls_node is None or cls_node.body[0].lineno <= cls_node.lineno:
                    continue
                kept_bases = [
                    ast.unparse(b)
                    for b in cls_node.bases
                    if _short_ident(ast.unparse(b))
                    not in ("DeclaredFamily", "AutoRegisterMeta")
                ]
                kept_kws = [
                    f"{kw.arg}={ast.unparse(kw.value)}"
                    if kw.arg
                    else f"**{ast.unparse(kw.value)}"
                    for kw in cls_node.keywords
                    if kw.arg not in ("affix", "register", "abstract", "declared_name")
                    and not (
                        kw.arg == "metaclass"
                        and _short_ident(ast.unparse(kw.value))
                        in ("DeclaredFamily", "AutoRegisterMeta")
                    )
                ]
                header_args = [*kept_bases, *kept_kws]
                clause = f"({', '.join(header_args)})" if header_args else ""
                indent = " " * cls_node.col_offset
                header_end = cls_node.body[0].lineno - 1
                orig_line = cur_lines[cls_node.lineno - 1]
                comment = ""
                if "#" in orig_line and cls_node.lineno == header_end:
                    comment = "  #" + orig_line.split("#", 1)[1]
                mod_edits.append(
                    LineSpanEdit(
                        cls_node.lineno,
                        header_end,
                        f"{indent}class {cls_node.name}{clause}:{comment}",
                    )
                )
                notes.append(f"stripped unused registry base from {qual}")

            if not mod_edits:
                continue
            updated = apply_line_span_edits(cur_src, mod_edits)
            post_tree = ast.parse(updated)
            remaining_names = {
                n.id for n in ast.walk(post_tree) if isinstance(n, ast.Name)
            }
            unused_reg_imports: set[tuple[str, str]] = set()
            for sym in ("DeclaredFamily", "AutoRegisterMeta"):
                if sym not in remaining_names and sym in mod.import_bindings:
                    bound_t = mod.import_bindings[sym]
                    if "." in bound_t:
                        m_p, s_p = bound_t.rsplit(".", 1)
                        unused_reg_imports.add((m_p, s_p))
            if unused_reg_imports:
                updated = _prune_imported_symbols(
                    updated,
                    unused_reg_imports,
                    current_module=mod.module_name,
                    is_package_init=mod.is_package_init,
                )
            working_sources[mod_path] = updated

        edits = _compose_file_edits(initial_sources, working_sources)
        if not edits:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary="Stripped 0 cargo-cult registry declaration(s).",
                edits=(),
            )
        try:
            graph.resolve_classes_with_overrides(
                {e.path: e.after_source for e in edits}
            )
        except InconsistentC3MroError as exc:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused strip-cargo-cult-registry due to C3 error: {exc}",
                edits=(),
                proof_notes=(str(exc),),
            )
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Stripped {len(notes)} cargo-cult registry root(s) across {len(edits)} file(s).",
            edits=edits,
            proof_notes=tuple(notes),
        )


class HoistRestatedPayloadOperation(SyntaxVerifiedMorphism):
    """Hoist identical restated dataclass fields from all direct subclasses onto their @dataclass parent."""

    verb_name = "hoist-restated-payload"
    aliases = ("hoist-shared-fields",)
    summary = (
        "Hoist identical typed fields restated across all direct subclasses onto their "
        "shared @dataclass parent (Paper 1 Thm. 4.3 e_H -> 0 & Thm. 4.14 b = 1)."
    )

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        notes: list[str] = []

        for parent_q, raw_children in sorted(graph.direct_subclasses_of.items()):
            if parent_q not in graph.declarations or not graph.is_writable_prod_class(
                parent_q
            ):
                continue
            parent_decl = graph.declarations[parent_q]
            if (
                parent_decl.form.is_dynamic
                or not parent_decl.dataclass_policy.is_dataclass
            ):
                continue
            if len(raw_children) < 2:
                continue
            if not all(
                graph.is_writable_prod_class(c)
                and not graph.declarations[c].form.is_dynamic
                and graph.declarations[c].dataclass_policy.is_dataclass
                and graph.declarations[c].dataclass_policy.kw_only
                == parent_decl.dataclass_policy.kw_only
                for c in raw_children
            ):
                continue
            parent_mod = graph.class_module[parent_q]
            if not (
                _matches_targets(parent_mod, parent_q, targets, graph)
                or any(
                    _matches_targets(graph.class_module[c], c, targets, graph)
                    for c in raw_children
                )
            ):
                continue

            parent_rcls = graph.resolved_classes[parent_q]
            inherited_names = {
                m.name
                for anc_q in parent_rcls.mro
                if anc_q in graph.declarations
                for m in graph.declarations[anc_q].members
            }
            children = sorted(raw_children)
            first_fields = [
                m
                for m in graph.declarations[children[0]].members
                if isinstance(m, FieldMember)
                and not m.name.startswith("_")
                and "ClassVar" not in m.annotation
                and m.name not in inherited_names
            ]
            if not first_fields:
                continue

            shared_fields: list[FieldMember] = []
            for fm in first_fields:
                sig = (
                    fm.name,
                    fm.annotation.strip(),
                    fm.has_default,
                    fm.default_expr.strip(),
                )
                if all(
                    any(
                        isinstance(cm, FieldMember)
                        and (
                            cm.name,
                            cm.annotation.strip(),
                            cm.has_default,
                            cm.default_expr.strip(),
                        )
                        == sig
                        for cm in graph.declarations[c_q].members
                    )
                    for c_q in children[1:]
                ):
                    shared_fields.append(fm)
            if not shared_fields:
                continue

            hoisted_names = {fm.name for fm in shared_fields}
            edits_by_path: dict[Path, list[LineSpanEdit]] = defaultdict(list)
            needed_parent_imports: list[tuple[str, str]] = []
            trees_by_path: dict[Path, ast.Module] = {
                parent_mod.path: ast.parse(working_sources[parent_mod.path])
            }
            p_tree = trees_by_path[parent_mod.path]
            p_cls = _find_classdef_node(
                p_tree, parent_decl.simple_name, parent_decl.lineno
            )
            if p_cls is None or p_cls.body[0].lineno <= p_cls.lineno:
                continue
            p_indent = " " * (p_cls.col_offset + 4)
            emitted_parent_fields: list[str] = []
            for fm in shared_fields:
                raw_lns: list[str] = []
                fm.emit_lines(raw_lns)
                for r_ln in raw_lns:
                    emitted_parent_fields.append(
                        f"{p_indent}{r_ln[4:]}"
                        if r_ln.startswith("    ")
                        else f"{p_indent}{r_ln}"
                    )
            joined_p_fields = "\n".join(emitted_parent_fields)

            if len(p_cls.body) == 1 and (
                isinstance(p_cls.body[0], ast.Pass)
                or (
                    isinstance(p_cls.body[0], ast.Expr)
                    and ast.unparse(p_cls.body[0].value).strip() == "..."
                )
            ):
                st0 = p_cls.body[0]
                edits_by_path[parent_mod.path].append(
                    LineSpanEdit(
                        st0.lineno, st0.end_lineno or st0.lineno, joined_p_fields
                    )
                )
            else:
                insert_after_stmt = p_cls.body[0]
                for st in p_cls.body:
                    if isinstance(st, ast.AnnAssign) or (
                        st is p_cls.body[0]
                        and isinstance(st, ast.Expr)
                        and isinstance(st.value, ast.Constant)
                        and isinstance(st.value.value, str)
                    ):
                        insert_after_stmt = st
                    elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        break
                ins_end = insert_after_stmt.end_lineno or insert_after_stmt.lineno
                if isinstance(insert_after_stmt, ast.Pass):
                    edits_by_path[parent_mod.path].append(
                        LineSpanEdit(insert_after_stmt.lineno, ins_end, joined_p_fields)
                    )
                else:
                    p_lines = working_sources[parent_mod.path].splitlines()
                    edits_by_path[parent_mod.path].append(
                        LineSpanEdit(
                            ins_end,
                            ins_end,
                            f"{p_lines[ins_end - 1]}\n{joined_p_fields}",
                        )
                    )

            valid_children = True
            for c_q in children:
                c_mod = graph.class_module[c_q]
                c_decl = graph.declarations[c_q]
                if c_mod.path not in trees_by_path:
                    trees_by_path[c_mod.path] = ast.parse(working_sources[c_mod.path])
                c_tree = trees_by_path[c_mod.path]
                c_cls = _find_classdef_node(c_tree, c_decl.simple_name, c_decl.lineno)
                if c_cls is None or c_cls.body[0].lineno <= c_cls.lineno:
                    valid_children = False
                    break
                matched_stmts: list[ast.stmt] = []
                kept_non_doc = 0
                for idx_s, st in enumerate(c_cls.body):
                    is_doc = (
                        idx_s == 0
                        and isinstance(st, ast.Expr)
                        and isinstance(st.value, ast.Constant)
                        and isinstance(st.value.value, str)
                    )
                    if (
                        isinstance(st, ast.AnnAssign)
                        and isinstance(st.target, ast.Name)
                        and st.target.id in hoisted_names
                    ):
                        matched_stmts.append(st)
                    elif not is_doc:
                        kept_non_doc += 1
                if len(matched_stmts) != len(hoisted_names):
                    valid_children = False
                    break
                for idx_m, m_st in enumerate(matched_stmts):
                    rep = (
                        f"{' ' * (c_cls.col_offset + 4)}pass"
                        if (kept_non_doc == 0 and idx_m == 0)
                        else ""
                    )
                    edits_by_path[c_mod.path].append(
                        LineSpanEdit(m_st.lineno, m_st.end_lineno or m_st.lineno, rep)
                    )
                if c_mod.module_name != parent_mod.module_name:
                    for fm in shared_fields:
                        for sub in ast.walk(ast.parse(fm.annotation, mode="eval")):
                            if (
                                isinstance(sub, ast.Name)
                                and sub.id in c_mod.import_bindings
                            ):
                                bt = c_mod.import_bindings[sub.id]
                                if (
                                    "." in bt
                                    and sub.id not in parent_mod.import_bindings
                                ):
                                    mp, sp = bt.rsplit(".", 1)
                                    if sp == sub.id:
                                        needed_parent_imports.append((mp, sp))

            if not valid_children:
                continue

            trial = dict(working_sources)
            try:
                for p_path, p_edits in edits_by_path.items():
                    trial[p_path] = apply_line_span_edits(trial[p_path], p_edits)
                if needed_parent_imports:
                    trial[parent_mod.path] = ensure_module_imports(
                        trial[parent_mod.path],
                        needed_parent_imports,
                        current_module=parent_mod.module_name,
                    )
                _, after_res = graph.resolve_classes_with_overrides(
                    {p: trial[p] for p in edits_by_path}
                )
            except (SyntaxError, ValueError, InconsistentC3MroError):
                continue

            baseline_errs = graph.baseline_quotient_violations()
            raw_v = verify_class_quotient_soundness(graph.resolved_classes, after_res)
            # Filter out intentional winner shifts from child -> parent_q for hoisted_names
            real_v = [
                v
                for v in raw_v
                if v not in baseline_errs
                and not any(
                    f".{hn}: MRO winner shifted" in v and f"to {parent_q}" in v
                    for hn in hoisted_names
                )
            ]
            if real_v:
                continue

            working_sources = trial
            notes.append(
                f"hoisted [{', '.join(sorted(hoisted_names))}] from {len(children)} subclasses onto {parent_q}"
            )

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Hoisted restated payload fields onto {len(notes)} parent class(es) across {len(edits)} file(s).",
            edits=edits,
            proof_notes=tuple(notes),
        )


def _metavar_to_ident(pattern_text: str) -> tuple[str, dict[str, str]]:
    """Replace ``$VAR`` metavariables with valid Python identifiers ``__nra_mv_VAR__``."""
    mapping: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        var = match.group(1)
        ident = f"__nra_mv_{var}__"
        mapping[ident] = var
        return ident

    rewritten = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", _repl, pattern_text)
    return rewritten, mapping


def _unify_ast_expr(
    pattern_node: ast.AST,
    target_node: ast.AST,
    metavar_map: Mapping[str, str],
    bindings: dict[str, ast.expr],
) -> bool:
    """Structurally unify ``pattern_node`` against ``target_node``, binding ``$VAR`` subtrees."""
    if isinstance(pattern_node, ast.Name) and pattern_node.id in metavar_map:
        if not isinstance(target_node, ast.expr):
            return False
        var_name = metavar_map[pattern_node.id]
        if var_name == "_":
            return True
        prev = bindings.get(var_name)
        if prev is not None:
            return ast.dump(prev, include_attributes=False) == ast.dump(
                target_node, include_attributes=False
            )
        bindings[var_name] = target_node
        return True
    if type(pattern_node) is not type(target_node):
        return False
    for field_name, p_val in ast.iter_fields(pattern_node):
        if field_name in ("ctx", "type_comment"):
            continue
        t_val = getattr(target_node, field_name, None)
        if isinstance(p_val, list):
            if not isinstance(t_val, list) or len(p_val) != len(t_val):
                return False
            for p_item, t_item in zip(p_val, t_val, strict=True):
                if isinstance(p_item, ast.AST):
                    if not isinstance(t_item, ast.AST) or not _unify_ast_expr(
                        p_item, t_item, metavar_map, bindings
                    ):
                        return False
                elif p_item != t_item:
                    return False
        elif isinstance(p_val, ast.AST):
            if not isinstance(t_val, ast.AST) or not _unify_ast_expr(
                p_val, t_val, metavar_map, bindings
            ):
                return False
        elif p_val != t_val:
            return False
    return True


def _substitute_metavars_in_expr(
    template_src: str,
    metavar_map: Mapping[str, str],
    bindings: Mapping[str, ast.expr],
) -> ast.expr:
    templ_ast = ast.parse(template_src, mode="eval").body

    def _subst(node: ast.AST) -> ast.AST:
        if isinstance(node, ast.Name) and node.id in metavar_map:
            bound = bindings.get(metavar_map[node.id])
            if bound is not None:
                return copy.deepcopy(bound)
        for f_name, f_val in ast.iter_fields(node):
            if isinstance(f_val, list):
                setattr(
                    node,
                    f_name,
                    [_subst(x) if isinstance(x, ast.AST) else x for x in f_val],
                )
            elif isinstance(f_val, ast.AST):
                setattr(node, f_name, _subst(f_val))
        return node

    replaced = _subst(templ_ast)
    assert isinstance(replaced, ast.expr)
    ast.fix_missing_locations(replaced)
    return replaced


def _prune_invalidated_del_statements(
    source: str, newly_read_names: frozenset[str]
) -> str:
    """When ``--drop-dead-del`` is active, drop ``del x`` lines that precede a read of ``x`` in the same body."""
    if not newly_read_names:
        return source
    tree = ast.parse(source)
    drop_spans: list[tuple[int, int]] = []

    def _check_body(stmts: Sequence[ast.stmt]) -> None:
        for idx, stmt in enumerate(stmts):
            for child_field in ast.iter_fields(stmt):
                val = child_field[1]
                if (
                    isinstance(val, list)
                    and val
                    and all(isinstance(x, ast.stmt) for x in val)
                ):
                    _check_body(val)
            if (
                isinstance(stmt, ast.Delete)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                d_name = stmt.targets[0].id
                if d_name not in newly_read_names:
                    continue
                later_reads = any(
                    isinstance(n, ast.Name)
                    and n.id == d_name
                    and isinstance(n.ctx, ast.Load)
                    for later in stmts[idx + 1 :]
                    for n in ast.walk(later)
                )
                if later_reads:
                    drop_spans.append((stmt.lineno, stmt.end_lineno or stmt.lineno))

    _check_body(tree.body)
    if not drop_spans:
        return source
    lines = source.splitlines(keepends=True)
    to_skip = {ln for s, e in drop_spans for ln in range(s, e + 1)}
    kept = [ln for idx, ln in enumerate(lines, 1) if idx not in to_skip]
    out = "".join(kept)
    ast.parse(out)
    return out


class ReplacePatternOperation(SyntaxVerifiedMorphism):
    """AST-structural ``$VAR`` expression template rewriter across repository modules."""

    verb_name = "replace-pattern"
    aliases = ("rewrite-pattern",)
    summary = "Rewrite matching AST expression shapes using $VAR metavariables (--add-import, --drop-dead-del)."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        add_imports: list[tuple[str, str]] = []
        drop_dead_del = False
        pos: list[str] = []
        idx = 0
        t_list = list(targets)
        while idx < len(t_list):
            tok = t_list[idx]
            if tok == "--drop-dead-del":
                drop_dead_del = True
                idx += 1
            elif tok == "--add-import" and idx + 1 < len(t_list):
                spec = t_list[idx + 1]
                if ":" in spec:
                    m_name, s_name = spec.split(":", 1)
                elif "." in spec:
                    m_name, s_name = spec.rsplit(".", 1)
                else:
                    raise ValueError(
                        f"--add-import expects 'pkg.mod:sym', got {spec!r}"
                    )
                add_imports.append((m_name.strip(), s_name.strip()))
                idx += 2
            elif tok.startswith("--add-import="):
                spec = tok.split("=", 1)[1]
                m_name, s_name = (
                    spec.split(":", 1) if ":" in spec else spec.rsplit(".", 1)
                )
                add_imports.append((m_name.strip(), s_name.strip()))
                idx += 1
            elif tok.startswith("--"):
                idx += 1
            else:
                pos.append(tok)
                idx += 1

        if len(pos) < 2:
            raise ValueError(
                "replace-pattern requires <pattern_expr> <replacement_expr> [paths...]"
            )

        pattern_raw, replacement_raw = pos[0], pos[1]
        scope_targets = pos[2:]
        pat_py, pat_vars = _metavar_to_ident(pattern_raw)
        rep_py, rep_vars = _metavar_to_ident(replacement_raw)
        all_metavars = {**pat_vars, **rep_vars}
        pattern_ast = ast.parse(pat_py, mode="eval").body
        rep_static_tree = ast.parse(rep_py, mode="eval").body
        newly_introduced_names = frozenset(
            n.id
            for n in ast.walk(rep_static_tree)
            if isinstance(n, ast.Name) and n.id not in all_metavars
        )

        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)
        total_matches = 0

        for mod in graph.modules:
            if not mod.is_writable or not _matches_targets(
                mod, mod.module_name, scope_targets, graph
            ):
                continue
            src = working_sources[mod.path]
            tree = ast.parse(src)
            line_starts = [0]
            for ln in src.splitlines(keepends=True):
                line_starts.append(line_starts[-1] + len(ln))

            src_lines = src.splitlines(keepends=True)

            replacements: list[tuple[int, int, str]] = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.expr):
                    continue
                bindings: dict[str, ast.expr] = {}
                if _unify_ast_expr(pattern_ast, node, all_metavars, bindings):
                    span = _expr_span_offsets(node, src_lines, line_starts)
                    if span is None:
                        continue
                    new_expr = _substitute_metavars_in_expr(
                        rep_py, all_metavars, bindings
                    )
                    replacements.append((span[0], span[1], ast.unparse(new_expr)))

            if not replacements:
                continue
            # Keep outermost non-overlapping spans
            replacements.sort(key=lambda r: (r[0], -(r[1] - r[0])))
            non_overlapping: list[tuple[int, int, str]] = []
            last_end = -1
            for s_off, e_off, rep_txt in replacements:
                if s_off >= last_end:
                    non_overlapping.append((s_off, e_off, rep_txt))
                    last_end = e_off

            updated = src
            for s_off, e_off, rep_txt in reversed(non_overlapping):
                updated = updated[:s_off] + rep_txt + updated[e_off:]
            if drop_dead_del:
                updated = _prune_invalidated_del_statements(
                    updated, newly_introduced_names
                )
            if add_imports:
                updated = ensure_module_imports(
                    updated, add_imports, current_module=mod.module_name
                )
            ast.parse(updated)
            working_sources[mod.path] = updated
            total_matches += len(non_overlapping)

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Rewrote {total_matches} AST match(es) for `{pattern_raw}` -> `{replacement_raw}` across {len(edits)} file(s).",
            edits=edits,
        )


def _expr_span_offsets(
    node: ast.expr, src_lines: Sequence[str], line_starts: Sequence[int]
) -> tuple[int, int] | None:
    if node.end_lineno is None or node.end_col_offset is None:
        return None
    line_b = src_lines[node.lineno - 1].encode("utf-8")
    end_line_b = src_lines[node.end_lineno - 1].encode("utf-8")
    s_off = line_starts[node.lineno - 1] + len(
        line_b[: node.col_offset].decode("utf-8")
    )
    e_off = line_starts[node.end_lineno - 1] + len(
        end_line_b[: node.end_col_offset].decode("utf-8")
    )
    return (s_off, e_off)


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
    )


def _resolve_import_from_module(
    current_module: str, is_package_init: bool, node: ast.ImportFrom
) -> str:
    if node.level == 0:
        return node.module or ""
    parts = current_module.split(".")
    base_parts = parts if is_package_init else parts[:-1]
    ascend = node.level - 1
    if ascend > len(base_parts):
        return node.module or ""
    prefix = base_parts[: len(base_parts) - ascend]
    if node.module:
        return ".".join([*prefix, node.module])
    return ".".join(prefix)


def _can_promote_import_stmt(
    stmt: ast.stmt,
    mod: ParsedModule,
    graph: ProgramGraph,
    local_names_bound_at_top: set[str],
) -> bool:
    if isinstance(stmt, ast.ImportFrom):
        if any(a.name == "*" or a.asname is not None for a in stmt.names):
            return False
        if any((a.asname or a.name) in local_names_bound_at_top for a in stmt.names):
            return False
        target_m = _resolve_import_from_module(
            mod.module_name, mod.is_package_init, stmt
        )
        if not target_m:
            return False
        if target_m in graph.modules_by_name:
            if target_m == mod.module_name:
                return False
            return not bool(
                graph.shortest_top_level_import_path(
                    target_m, frozenset({mod.module_name})
                )
            )
        root_pkg = target_m.split(".", 1)[0]
        return root_pkg in sys.stdlib_module_names
    if isinstance(stmt, ast.Import):
        if any(
            a.asname is not None or a.name in local_names_bound_at_top
            for a in stmt.names
        ):
            return False
        for alias in stmt.names:
            t_m = alias.name
            if t_m in graph.modules_by_name:
                if t_m == mod.module_name or graph.shortest_top_level_import_path(
                    t_m, frozenset({mod.module_name})
                ):
                    return False
            elif t_m.split(".", 1)[0] not in sys.stdlib_module_names:
                return False
        return True
    return False


def _record_promoted_import(
    stmt: ast.stmt,
    mod: ParsedModule,
    lines_to_delete: set[int],
    imports_to_ensure: list[tuple[str, str]],
    plain_imports_to_insert: list[str],
) -> int:
    end_ln = stmt.end_lineno or stmt.lineno
    for ln in range(stmt.lineno, end_ln + 1):
        lines_to_delete.add(ln)
    if isinstance(stmt, ast.ImportFrom):
        target_m = _resolve_import_from_module(
            mod.module_name, mod.is_package_init, stmt
        )
        for alias in stmt.names:
            imports_to_ensure.append((target_m, alias.name))
    elif isinstance(stmt, ast.Import):
        for alias in stmt.names:
            plain_imports_to_insert.append(f"import {alias.name}")
    return 1


class PromoteLocalImportsOperation(SyntaxVerifiedMorphism):
    """Promote cycle-free function-local and ``if TYPE_CHECKING:`` imports to module top (#155649)."""

    verb_name = "promote-local-imports"
    aliases = ("promote-guarded-import", "promote-imports")
    summary = "Promote cycle-free function-local and TYPE_CHECKING imports to module top and prune emptied TYPE_CHECKING blocks."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        include_guarded = "--no-guarded" not in targets
        pos_targets = [t for t in targets if not t.startswith("--")]
        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)
        promoted_count = 0

        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                if not (
                    pos_targets
                    and _matches_targets(mod, mod.module_name, pos_targets, graph)
                ):
                    continue
            elif pos_targets and not _matches_targets(
                mod, mod.module_name, pos_targets, graph
            ):
                continue

            src = working_sources[mod.path]
            tree = ast.parse(src)
            top_stmt_ids = {id(s) for s in tree.body}
            local_names_bound_at_top: set[str] = set()
            for s in tree.body:
                if isinstance(s, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    local_names_bound_at_top.add(s.name)
                elif isinstance(s, ast.Assign):
                    for t in s.targets:
                        if isinstance(t, ast.Name):
                            local_names_bound_at_top.add(t.id)

            lines_to_delete: set[int] = set()
            imports_to_ensure: list[tuple[str, str]] = []
            plain_imports_to_insert: list[str] = []

            # 1. Inspect top-level `if TYPE_CHECKING:` blocks (#155649-safe!)
            if include_guarded:
                for top_s in tree.body:
                    if (
                        isinstance(top_s, ast.If)
                        and _is_type_checking_guard(top_s.test)
                        and not top_s.orelse
                    ):
                        promotable = [
                            sub
                            for sub in top_s.body
                            if _can_promote_import_stmt(
                                sub, mod, graph, local_names_bound_at_top
                            )
                        ]
                        if not promotable:
                            continue
                        non_inert_left = [
                            sub
                            for sub in top_s.body
                            if sub not in promotable and not isinstance(sub, ast.Pass)
                        ]
                        for sub in promotable:
                            promoted_count += _record_promoted_import(
                                sub,
                                mod,
                                lines_to_delete,
                                imports_to_ensure,
                                plain_imports_to_insert,
                            )
                        if not non_inert_left:
                            for ln in range(
                                top_s.lineno, (top_s.end_lineno or top_s.lineno) + 1
                            ):
                                lines_to_delete.add(ln)

            # 2. Inspect function-local imports (only inside FunctionDef/AsyncFunctionDef bodies, never nested If/Try)
            for fn_node in ast.walk(tree):
                if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                non_import_left = [
                    sub
                    for sub in fn_node.body
                    if not (
                        isinstance(sub, (ast.Import, ast.ImportFrom))
                        and id(sub) not in top_stmt_ids
                    )
                ]
                for idx_s, sub in enumerate(fn_node.body):
                    if id(sub) in top_stmt_ids or not isinstance(
                        sub, (ast.Import, ast.ImportFrom)
                    ):
                        continue
                    if not _can_promote_import_stmt(
                        sub, mod, graph, local_names_bound_at_top
                    ):
                        continue
                    # Do not leave a function body empty if the import was its sole statement
                    if not non_import_left and idx_s == len(fn_node.body) - 1:
                        continue
                    promoted_count += _record_promoted_import(
                        sub,
                        mod,
                        lines_to_delete,
                        imports_to_ensure,
                        plain_imports_to_insert,
                    )

            if not lines_to_delete:
                continue

            kept_lines = [
                ln
                for idx_ln, ln in enumerate(src.splitlines(keepends=True), 1)
                if idx_ln not in lines_to_delete
            ]
            updated = "".join(kept_lines)
            if imports_to_ensure:
                updated = ensure_module_imports(
                    updated, imports_to_ensure, current_module=mod.module_name
                )
            if plain_imports_to_insert:
                insert_block = "".join(
                    f"{imp}\n"
                    for imp in sorted(set(plain_imports_to_insert))
                    if imp not in updated
                )
                if insert_block:
                    u_tree = ast.parse(updated)
                    ins_idx = 0
                    u_lines = updated.splitlines(keepends=True)
                    for st in u_tree.body:
                        if (
                            isinstance(st, ast.Expr)
                            and isinstance(st.value, ast.Constant)
                            and isinstance(st.value.value, str)
                            or isinstance(st, ast.ImportFrom)
                            and st.module == "__future__"
                        ):
                            ins_idx = st.end_lineno or st.lineno
                        else:
                            break
                    u_lines.insert(ins_idx, insert_block)
                    updated = "".join(u_lines)

            # #155649: If TYPE_CHECKING has zero remaining Load uses in the module, prune it from typing imports
            post_tree = ast.parse(updated)
            tc_Still_used = any(
                isinstance(n, ast.Name)
                and n.id == "TYPE_CHECKING"
                and isinstance(n.ctx, ast.Load)
                for n in ast.walk(post_tree)
            )
            if not tc_Still_used and "TYPE_CHECKING" in updated:
                updated = _prune_imported_symbols(
                    updated,
                    {
                        ("typing", "TYPE_CHECKING"),
                        ("typing_extensions", "TYPE_CHECKING"),
                    },
                    current_module=mod.module_name,
                    is_package_init=mod.is_package_init,
                )
            ast.parse(updated)
            working_sources[mod.path] = updated

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Promoted {promoted_count} cycle-free local/guarded import(s) across {len(edits)} file(s).",
            edits=edits,
        )


def _resolve_callable_family_targets(
    graph: ProgramGraph,
    file_hint: Path | None,
    target_spec: str,
) -> tuple[str, str | None, tuple[tuple[ParsedModule, FunctionFact], ...]]:
    """Resolve ``FuncName`` or ``Class.method`` to all participating ``(ParsedModule, FunctionFact)`` defs."""
    if "." in target_spec:
        owner_part, meth_name = target_spec.rsplit(".", 1)
        cls_matches = graph.find_classes_matching(owner_part)
        if file_hint is not None:
            cls_matches = tuple(
                q for q in cls_matches if graph.class_module[q].path == file_hint
            )
        if len(cls_matches) == 1:
            root_q = cls_matches[0]
            family_quals = {
                root_q,
                *graph.subclasses_of.get(root_q, ()),
                *(
                    anc
                    for anc in graph.resolved_classes[root_q].mro[1:]
                    if anc in graph.declarations
                    and meth_name in graph.declarations[anc].member_map()
                ),
            }
            defs: list[tuple[ParsedModule, FunctionFact]] = []
            for fq in sorted(family_quals):
                c_mod = graph.class_module.get(fq)
                if c_mod is None or not c_mod.is_writable:
                    continue
                for fn in c_mod.functions:
                    if fn.enclosing_class == fq and fn.name == meth_name:
                        defs.append((c_mod, fn))
            if defs:
                return (meth_name, root_q, tuple(defs))

    fn_matches = [
        (m, fn)
        for m, fn in graph.find_functions_matching(target_spec)
        if not fn.is_method
        and (file_hint is None or m.path == file_hint)
        and m.is_writable
    ]
    if len(fn_matches) == 1:
        return (fn_matches[0][1].name, None, (fn_matches[0],))
    raise ValueError(
        f"Could not uniquely resolve callable or Class.method {target_spec!r}; pass [<file.py>] <FuncOrClass.method>"
    )


def _rewrite_function_param_in_source(
    source: str,
    fn_lineno: int,
    fn_name: str,
    old_param: str,
    new_param: str,
) -> tuple[str, bool]:
    """Rename ``old_param`` -> ``new_param`` in the function at ``fn_lineno`` and its lexical body."""
    tree = ast.parse(source)
    target_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == fn_name
            and node.lineno == fn_lineno
        ):
            target_fn = node
            break
    if target_fn is None:
        return (source, False)

    all_arg_nodes = [
        *target_fn.args.posonlyargs,
        *target_fn.args.args,
        *target_fn.args.kwonlyargs,
    ]
    if target_fn.args.vararg:
        all_arg_nodes.append(target_fn.args.vararg)
    if target_fn.args.kwarg:
        all_arg_nodes.append(target_fn.args.kwarg)

    matched_arg = next((a for a in all_arg_nodes if a.arg == old_param), None)
    if matched_arg is None:
        return (source, False)

    lines = source.splitlines(keepends=True)
    line_starts = [0]
    for ln in lines:
        line_starts.append(line_starts[-1] + len(ln))

    def _byte_col_to_char_offset(lineno: int, byte_col: int) -> int:
        raw_b = lines[lineno - 1].encode("utf-8")
        return line_starts[lineno - 1] + len(raw_b[:byte_col].decode("utf-8"))

    spans: list[tuple[int, int]] = []
    # Arg token starts directly at matched_arg.lineno / matched_arg.col_offset
    arg_start = _byte_col_to_char_offset(matched_arg.lineno, matched_arg.col_offset)
    if source[arg_start : arg_start + len(old_param)] == old_param:
        spans.append((arg_start, arg_start + len(old_param)))
    elif (
        source[arg_start : arg_start + len(old_param) + 2].lstrip("*")[: len(old_param)]
        == old_param
    ):
        stars = len(source[arg_start : arg_start + 2]) - len(
            source[arg_start : arg_start + 2].lstrip("*")
        )
        spans.append((arg_start + stars, arg_start + stars + len(old_param)))

    def _collect_body_uses(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                inner_args = {
                    a.arg
                    for a in (
                        *child.args.posonlyargs,
                        *child.args.args,
                        *child.args.kwonlyargs,
                        *([child.args.vararg] if child.args.vararg else []),
                        *([child.args.kwarg] if child.args.kwarg else []),
                    )
                }
                for d_expr in (
                    *child.args.defaults,
                    *(d for d in child.args.kw_defaults if d is not None),
                ):
                    _collect_body_uses(d_expr)
                if old_param in inner_args:
                    continue
            elif isinstance(
                child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                comp_targets = {
                    n.id
                    for gen in child.generators
                    for n in ast.walk(gen.target)
                    if isinstance(n, ast.Name)
                }
                if old_param in comp_targets:
                    continue
            if isinstance(child, ast.Name) and child.id == old_param:
                s_off = _byte_col_to_char_offset(child.lineno, child.col_offset)
                if source[s_off : s_off + len(old_param)] == old_param:
                    spans.append((s_off, s_off + len(old_param)))
            _collect_body_uses(child)

    for stmt in target_fn.body:
        _collect_body_uses(stmt)

    if not spans:
        return (source, False)
    updated = source
    for s_off, e_off in sorted(set(spans), reverse=True):
        updated = updated[:s_off] + new_param + updated[e_off:]
    ast.parse(updated)
    return (updated, True)


class RenameParamOperation(SyntaxVerifiedMorphism):
    """Rename a parameter across a function or nominal method family and all resolved keyword call sites."""

    verb_name = "rename-param"
    summary = "Rename a parameter across a function or method family (MRO + subclasses) and keyword callers."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        pos = [t for t in targets if not t.startswith("--")]
        if len(pos) == 4:
            file_hint: Path | None = _resolve_input_path(pos[0], graph, must_exist=True)
            callable_spec, old_param, new_param = pos[1], pos[2], pos[3]
        elif len(pos) == 3:
            file_hint = None
            callable_spec, old_param, new_param = pos[0], pos[1], pos[2]
        else:
            raise ValueError(
                "rename-param requires [<file_path>] <FuncOrClass.method> <old_param> <new_param>"
            )

        callee_name, family_root_q, defs = _resolve_callable_family_targets(
            graph, file_hint, callable_spec
        )
        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)

        defs_by_path: dict[Path, list[FunctionFact]] = defaultdict(list)
        for d_mod, fn in defs:
            defs_by_path[d_mod.path].append(fn)

        renamed_defs = 0
        for path, fn_list in defs_by_path.items():
            src = working_sources[path]
            for fn in sorted(fn_list, key=lambda f: f.lineno, reverse=True):
                src, ok = _rewrite_function_param_in_source(
                    src, fn.lineno, fn.name, old_param, new_param
                )
                if ok:
                    renamed_defs += 1
            working_sources[path] = src

        target_fn_quals = {fn.qualname for _, fn in defs}
        family_quals = (
            {family_root_q, *graph.subclasses_of.get(family_root_q, ())}
            if family_root_q is not None
            else set()
        )
        rewritten_calls = 0

        for mod in graph.modules:
            if not mod.is_writable or old_param not in working_sources[mod.path]:
                continue
            src = working_sources[mod.path]
            tree = ast.parse(src)
            lines = src.splitlines(keepends=True)
            line_starts = [0]
            for ln in lines:
                line_starts.append(line_starts[-1] + len(ln))

            kw_spans: list[tuple[int, int]] = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                matched_call = False
                if family_root_q is None:
                    if isinstance(node.func, ast.Name) and node.func.id == callee_name:
                        resolved_c = graph.resolve_symbol(mod.module_name, callee_name)
                        matched_call = (
                            resolved_c in target_fn_quals or mod.path in defs_by_path
                        )
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == callee_name
                    ):
                        resolved_c = graph.resolve_symbol(
                            mod.module_name, ast.unparse(node.func)
                        )
                        matched_call = resolved_c in target_fn_quals
                else:
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == callee_name
                    ):
                        recv_txt = ast.unparse(node.func.value)
                        if recv_txt in ("self", "cls") or recv_txt.startswith("super("):
                            matched_call = mod.path in defs_by_path or any(
                                graph.class_module.get(fq) == mod for fq in family_quals
                            )
                        else:
                            # Check typed receiver or constructor receiver
                            if isinstance(node.func.value, ast.Call):
                                ctor_q = graph.resolve_symbol(
                                    mod.module_name, ast.unparse(node.func.value.func)
                                )
                                matched_call = ctor_q in family_quals
                            else:
                                for ta in mod.typed_attributes:
                                    if (
                                        ta.lineno == node.lineno
                                        and ta.attr_name == callee_name
                                        and ta.receiver_type
                                    ):
                                        rq = graph.resolve_symbol(
                                            mod.module_name, ta.receiver_type
                                        )
                                        if rq in family_quals:
                                            matched_call = True
                                            break
                                if not matched_call:
                                    # Unambiguous method name owned exclusively by this family
                                    other_owners = [
                                        q
                                        for q, d in graph.declarations.items()
                                        if q not in family_quals
                                        and callee_name in d.member_map()
                                    ]
                                    if not other_owners:
                                        matched_call = True
                if not matched_call:
                    continue
                for kw in node.keywords:
                    if kw.arg == old_param:
                        raw_b = lines[kw.lineno - 1].encode("utf-8")
                        s_off = line_starts[kw.lineno - 1] + len(
                            raw_b[: kw.col_offset].decode("utf-8")
                        )
                        if src[s_off : s_off + len(old_param)] == old_param:
                            kw_spans.append((s_off, s_off + len(old_param)))

            if kw_spans:
                updated = src
                for s_off, e_off in sorted(set(kw_spans), reverse=True):
                    updated = updated[:s_off] + new_param + updated[e_off:]
                ast.parse(updated)
                working_sources[mod.path] = updated
                rewritten_calls += len(set(kw_spans))

        edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Renamed parameter `{old_param}` -> `{new_param}` across {renamed_defs} definition(s) "
                f"and {rewritten_calls} keyword call site(s) in {len(edits)} file(s)."
            ),
            edits=edits,
        )


def _splice_added_or_required_param(
    source: str,
    fn_lineno: int,
    fn_name: str,
    param_name: str,
    *,
    annotation: str,
    default_expr: str,
    kw_only: bool,
    require_existing: bool,
) -> tuple[str, bool]:
    """Add ``param_name`` (or strip default when ``require_existing``) on function ``fn_name`` at ``fn_lineno``."""
    tree = ast.parse(source)
    target_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == fn_name
            and node.lineno == fn_lineno
        ):
            target_fn = node
            break
    if target_fn is None:
        return (source, False)

    # Build clean updated parameter list via AST arguments reconstruction
    args = target_fn.args
    existing_names = {
        a.arg
        for a in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *([args.vararg] if args.vararg else []),
            *([args.kwarg] if args.kwarg else []),
        )
    }
    if require_existing:
        if param_name not in existing_names:
            return (source, False)
        changed = False
        # Check kwonlyargs first
        for idx_k, kw_a in enumerate(args.kwonlyargs):
            if kw_a.arg == param_name and args.kw_defaults[idx_k] is not None:
                args.kw_defaults[idx_k] = None
                changed = True
        # Check positional args with defaults
        n_no_def = len(args.args) - len(args.defaults)
        for idx_p, pos_a in enumerate(args.args):
            if pos_a.arg == param_name and idx_p >= n_no_def:
                def_idx = idx_p - n_no_def
                # Move required param before any remaining defaulted positional params
                args.args.pop(idx_p)
                args.defaults.pop(def_idx)
                new_n_no_def = len(args.args) - len(args.defaults)
                args.args.insert(new_n_no_def, pos_a)
                changed = True
                break
        if not changed:
            return (source, False)
    else:
        if param_name in existing_names:
            return (source, False)
        ann_node = ast.parse(annotation, mode="eval").body if annotation else None
        def_node = ast.parse(default_expr, mode="eval").body if default_expr else None
        new_arg = ast.arg(arg=param_name, annotation=ann_node)
        if kw_only or args.kwonlyargs or args.vararg is not None:
            args.kwonlyargs.append(new_arg)
            args.kw_defaults.append(def_node)
        elif def_node is not None:
            args.args.append(new_arg)
            args.defaults.append(def_node)
        else:
            n_no_def = len(args.args) - len(args.defaults)
            args.args.insert(n_no_def, new_arg)

    # Render updated `def ...:` header cleanly preserving body verbatim!
    fn_cls = (
        ast.AsyncFunctionDef
        if isinstance(target_fn, ast.AsyncFunctionDef)
        else ast.FunctionDef
    )
    header_fn = fn_cls(
        name=target_fn.name,
        args=args,
        body=[ast.Pass()],
        decorator_list=[],
        returns=target_fn.returns,
        type_params=getattr(target_fn, "type_params", []),
    )
    ast.fix_missing_locations(header_fn)
    rendered_header = ast.unparse(header_fn).splitlines()[0]  # `def foo(...)-> ret:`
    indent = " " * target_fn.col_offset
    body_first_ln = target_fn.body[0].lineno
    lines = source.splitlines(keepends=True)
    # Check if first body statement is on the same line (`def f(x): return x`)
    if body_first_ln == target_fn.lineno:
        stmt_src = ast.unparse(target_fn.body[0])
        lines[target_fn.lineno - 1] = f"{indent}{rendered_header} {stmt_src}\n"
    else:
        lines[target_fn.lineno - 1 : body_first_ln - 1] = [
            f"{indent}{rendered_header}\n"
        ]
    updated = "".join(lines)
    ast.parse(updated)
    return (updated, True)


class AddParamOperation(SyntaxVerifiedMorphism):
    """Add a parameter (or make an optional parameter required) across a function/method family and callers."""

    verb_name = "add-param"
    aliases = ("require-param",)
    summary = "Add a parameter (or strip = None default via --require) across a function/method family and update callers (--at-callers EXPR)."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        annotation = ""
        default_expr = ""
        at_callers = ""
        kw_only = False
        require_existing = False
        pos: list[str] = []
        idx = 0
        t_list = list(targets)
        while idx < len(t_list):
            tok = t_list[idx]
            if tok == "--kw-only":
                kw_only = True
                idx += 1
            elif tok == "--require":
                require_existing = True
                idx += 1
            elif tok in ("--annotation", "--type") and idx + 1 < len(t_list):
                annotation = t_list[idx + 1]
                idx += 2
            elif tok == "--default" and idx + 1 < len(t_list):
                default_expr = t_list[idx + 1]
                idx += 2
            elif tok == "--at-callers" and idx + 1 < len(t_list):
                at_callers = t_list[idx + 1]
                idx += 2
            elif tok.startswith("--"):
                idx += 1
            else:
                pos.append(tok)
                idx += 1

        file_hint: Path | None = None
        if len(pos) == 4:
            file_hint = _resolve_input_path(pos[0], graph, must_exist=True)
            callable_spec, param_raw = pos[1], pos[2]
            if not default_expr:
                default_expr = pos[3]
        elif len(pos) == 3:
            cand_path = _resolve_input_path(pos[0], graph, must_exist=False)
            if cand_path.is_file():
                file_hint = cand_path
                callable_spec, param_raw = pos[1], pos[2]
            else:
                callable_spec, param_raw = pos[0], pos[1]
                if not default_expr:
                    default_expr = pos[2]
        elif len(pos) == 2:
            callable_spec, param_raw = pos[0], pos[1]
        else:
            raise ValueError(
                "add-param requires [<file_path>] <FuncOrClass.method> <param[:type][=default]> [<default>] [--annotation TYPE] [--default EXPR] [--at-callers EXPR]"
            )

        param_name = param_raw.strip()
        if ":" in param_name or "=" in param_name:
            parsed_sig = ast.parse(f"def _sig({param_name}): pass").body[0]
            assert isinstance(parsed_sig, ast.FunctionDef)
            p_arg = parsed_sig.args.args[0]
            param_name = p_arg.arg
            if p_arg.annotation is not None and not annotation:
                annotation = ast.unparse(p_arg.annotation)
            if parsed_sig.args.defaults and not default_expr:
                default_expr = ast.unparse(parsed_sig.args.defaults[0])

        callee_name, family_root_q, defs = _resolve_callable_family_targets(
            graph, file_hint, callable_spec
        )
        initial_sources = {m.path: m.source for m in graph.modules if m.is_writable}
        working_sources = dict(initial_sources)

        defs_by_path: dict[Path, list[FunctionFact]] = defaultdict(list)
        for d_mod, fn in defs:
            defs_by_path[d_mod.path].append(fn)

        updated_defs = 0
        for path, fn_list in defs_by_path.items():
            src = working_sources[path]
            for fn in sorted(fn_list, key=lambda f: f.lineno, reverse=True):
                src, ok = _splice_added_or_required_param(
                    src,
                    fn.lineno,
                    fn.name,
                    param_name,
                    annotation=annotation,
                    default_expr=default_expr,
                    kw_only=kw_only,
                    require_existing=require_existing,
                )
                if ok:
                    updated_defs += 1
            working_sources[path] = src

        updated_calls = 0
        if at_callers:
            ast.parse(at_callers, mode="eval")
            target_fn_quals = {fn.qualname for _, fn in defs}
            family_quals = (
                {family_root_q, *graph.subclasses_of.get(family_root_q, ())}
                if family_root_q is not None
                else set()
            )
            for mod in graph.modules:
                if not mod.is_writable or callee_name not in working_sources[mod.path]:
                    continue
                src = working_sources[mod.path]
                tree = ast.parse(src)
                lines = src.splitlines(keepends=True)
                line_starts = [0]
                for ln in lines:
                    line_starts.append(line_starts[-1] + len(ln))

                insertions: list[tuple[int, str]] = []
                for node in ast.walk(tree):
                    if (
                        not isinstance(node, ast.Call)
                        or node.end_lineno is None
                        or node.end_col_offset is None
                    ):
                        continue
                    if any(kw.arg == param_name for kw in node.keywords):
                        continue
                    matched_call = False
                    if family_root_q is None:
                        if (
                            isinstance(node.func, ast.Name)
                            and node.func.id == callee_name
                        ):
                            resolved_c = graph.resolve_symbol(
                                mod.module_name, callee_name
                            )
                            matched_call = (
                                resolved_c in target_fn_quals
                                or mod.path in defs_by_path
                            )
                        elif (
                            isinstance(node.func, ast.Attribute)
                            and node.func.attr == callee_name
                        ):
                            matched_call = (
                                graph.resolve_symbol(
                                    mod.module_name, ast.unparse(node.func)
                                )
                                in target_fn_quals
                            )
                    elif (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == callee_name
                    ):
                        other_owners = [
                            q
                            for q, d in graph.declarations.items()
                            if q not in family_quals and callee_name in d.member_map()
                        ]
                        matched_call = not other_owners or mod.path in defs_by_path
                    if not matched_call:
                        continue
                    end_b = lines[node.end_lineno - 1].encode("utf-8")
                    close_paren_off = (
                        line_starts[node.end_lineno - 1]
                        + len(end_b[: node.end_col_offset].decode("utf-8"))
                        - 1
                    )
                    if src[close_paren_off] != ")":
                        continue
                    has_prior_args = bool(node.args or node.keywords)
                    before_close = src[:close_paren_off].rstrip()
                    needs_comma = has_prior_args and not before_close.endswith(",")
                    prefix = (
                        ", " if needs_comma else ("" if not has_prior_args else " ")
                    )
                    insertions.append(
                        (close_paren_off, f"{prefix}{param_name}={at_callers}")
                    )

                if insertions:
                    updated = src
                    for ins_off, payload in sorted(set(insertions), reverse=True):
                        updated = updated[:ins_off] + payload + updated[ins_off:]
                    ast.parse(updated)
                    working_sources[mod.path] = updated
                    updated_calls += len(set(insertions))

        edits = _compose_file_edits(initial_sources, working_sources)
        action_word = "Required" if require_existing else "Added"
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"{action_word} parameter `{param_name}` across {updated_defs} definition(s) "
                f"and {updated_calls} call site(s) in {len(edits)} file(s)."
            ),
            edits=edits,
        )


class ChainFixpointOperation(RefactorRecipeOperation):
    """Run QuotientMerge -> CollapseHierarchy -> DissolveDataLeaf -> C3ProviderFactor -> Descent."""

    verb_name = "chain"
    aliases = ("fixpoint",)
    summary = (
        "Compose quotient-merge, collapse-hierarchy, dissolve-data-leaves, "
        "dissolve-single-owner, factor-c3-providers, and descend-type-switch to fixpoint."
    )

    def plan_fixpoint(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        max_rounds: int = 6,
        normalize_dynamic: bool = False,
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        working_graph = graph
        removed: list[str] = []
        added: list[str] = []
        quotient_acc: dict[str, str] = {}
        notes: list[str] = []

        stages: list[RefactorRecipeOperation] = []
        if normalize_dynamic:
            stages.append(DynamicNormalizeOperation())
        stages.extend(
            [
                StripCargoCultRegistryOperation(),
                QuotientMergeOperation(),
                CollapseHierarchyOperation(),
                DissolveDataLeafFamilyOperation(),
                DissolveSingleOwnerOperation(),
                HoistRestatedPayloadOperation(),
                C3ProviderFactorOperation(),
                PolymorphicDescentOperation(),
                EliminateMetaAffixOperation(),
            ]
        )

        for round_idx in range(1, max_rounds + 1):
            round_changed = False
            for op in stages:
                sub_plan = op.plan(working_graph, targets)
                if not sub_plan.edits:
                    continue
                round_changed = True
                overrides = {e.path: e.after_source for e in sub_plan.edits}
                for p, after_s in overrides.items():
                    working_sources[p] = after_s
                working_graph = working_graph.with_file_overrides(overrides)
                for k, v in sub_plan.quotient_map:
                    for prev_k, prev_v in list(quotient_acc.items()):
                        if prev_v == k:
                            quotient_acc[prev_k] = v
                    quotient_acc[k] = v
                for add_q in sub_plan.added_classes:
                    if add_q not in added:
                        added.append(add_q)
                for rem_q in sub_plan.removed_classes:
                    if rem_q in added:
                        added.remove(rem_q)
                        quotient_acc.pop(rem_q, None)
                    elif rem_q not in removed:
                        removed.append(rem_q)
                notes.append(f"[round {round_idx} {op.verb_name}] {sub_plan.summary}")
            if not round_changed:
                break

        final_edits = _compose_file_edits(initial_sources, working_sources)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Fixpoint chain converged across {len(final_edits)} file(s): "
                f"classes {len(added) - len(removed):+d} (+{len(added)} / -{len(removed)}), "
                f"net LOC {sum(e.net_loc_delta for e in final_edits):+d}."
            ),
            edits=final_edits,
            quotient_map=tuple(quotient_acc.items()),
            removed_classes=tuple(removed),
            added_classes=tuple(added),
            proof_notes=tuple(notes),
        )

    @staticmethod
    def parse_explicit_steps(
        plan_arg: str, step_args: Sequence[str]
    ) -> list[tuple[str, list[str]]]:
        parsed_steps: list[tuple[str, list[str]]] = []
        if plan_arg:
            if plan_arg == "-":
                raw_plan = sys.stdin.read()
            elif Path(plan_arg).is_file():
                raw_plan = Path(plan_arg).read_text(encoding="utf-8")
            else:
                raw_plan = plan_arg
            loaded = json.loads(raw_plan or "[]")
            entries = loaded.get("steps", []) if isinstance(loaded, dict) else loaded
            if isinstance(entries, list):
                for step in entries:
                    if isinstance(step, dict):
                        raw_t = (
                            step.get("targets")
                            if "targets" in step
                            else step.get("args", ())
                        )
                        parsed_steps.append(
                            (
                                str(step.get("verb", "")),
                                [
                                    str(x)
                                    for x in (raw_t if isinstance(raw_t, list) else ())
                                ],
                            )
                        )
                    elif isinstance(step, list) and step:
                        parsed_steps.append((str(step[0]), [str(x) for x in step[1:]]))
        for raw_step in step_args:
            stripped = raw_step.strip()
            if not stripped:
                continue
            if stripped.startswith(("[", "{")):
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    raw_t = (
                        obj.get("targets") if "targets" in obj else obj.get("args", ())
                    )
                    parsed_steps.append(
                        (
                            str(obj.get("verb", "")),
                            [
                                str(x)
                                for x in (raw_t if isinstance(raw_t, list) else ())
                            ],
                        )
                    )
                elif isinstance(obj, list) and obj:
                    parsed_steps.append((str(obj[0]), [str(x) for x in obj[1:]]))
            else:
                toks = shlex.split(stripped)
                if toks:
                    parsed_steps.append((toks[0], toks[1:]))
        return parsed_steps

    def plan_steps(
        self,
        graph: ProgramGraph,
        explicit_steps: Sequence[tuple[str, Sequence[str]]],
    ) -> MorphismPlan:
        initial_by_path: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        current_by_path: dict[Path, str] = dict(initial_by_path)
        cur_graph = graph
        notes: list[str] = []
        for s_verb, raw_targets in explicit_steps:
            step_cls = find_operation_by_verb(s_verb)
            if step_cls is None:
                raise ValueError(f"Unknown chain step verb {s_verb!r}")
            s_targets = list(raw_targets)
            if s_verb == "require-param" and "--require" not in s_targets:
                s_targets.append("--require")
            s_plan = step_cls().plan(cur_graph, s_targets)
            if not s_plan.edits:
                continue
            notes.append(s_plan.summary)
            overrides: dict[Path, str] = {}
            for e in s_plan.edits:
                initial_by_path.setdefault(e.path, e.before_source)
                current_by_path[e.path] = e.after_source
                overrides[e.path] = e.after_source
            cur_graph = cur_graph.with_file_overrides(overrides)
        merged_edits = _compose_file_edits(initial_by_path, current_by_path)
        return MorphismPlan(
            operation_id=self.verb_name,
            summary=f"Executed {len(explicit_steps)} chain step(s) producing {len(merged_edits)} file edit(s).",
            edits=merged_edits,
            proof_notes=tuple(notes),
        )

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        t_list = list(targets)
        plan_arg = ""
        step_args: list[str] = []
        filtered: list[str] = []
        idx = 0
        while idx < len(t_list):
            tok = t_list[idx]
            if tok == "--plan" and idx + 1 < len(t_list):
                plan_arg = t_list[idx + 1]
                idx += 2
            elif tok == "--step" and idx + 1 < len(t_list):
                step_args.append(t_list[idx + 1])
                idx += 2
            else:
                filtered.append(tok)
                idx += 1
        if plan_arg or step_args:
            return self.plan_steps(
                graph, self.parse_explicit_steps(plan_arg, step_args)
            )
        return self.plan_fixpoint(graph, filtered)
