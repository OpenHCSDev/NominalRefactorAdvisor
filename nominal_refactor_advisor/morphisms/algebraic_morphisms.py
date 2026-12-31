"""C3-sound algebraic source morphisms powered by pycodify and python-introspect."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from pycodify import (
    Assignment,
    ClassDeclaration,
    CodeBlock,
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
    to_source,
)
from pycodify.core import FormatContext, SourceFragment
from pycodify.declarations import SourceDeclaration
from python_introspect import (
    InconsistentC3MroError,
    MethodMember,
    StaticResolvedClass,
    verify_class_quotient_soundness,
)

from nominal_refactor_advisor.graph import (
    ParsedModule,
    ProgramGraph,
    SharedCapabilityBundle,
)
from nominal_refactor_advisor.laws import (
    DeadNominalClassLaw,
    SingleConsumerHierarchyLaw,
)
from nominal_refactor_advisor.model import (
    FileEdit,
    MorphismPlan,
    RefactorRecipeOperation,
)


def _camel_token(snake_or_ident: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", snake_or_ident) if p]
    if not parts:
        return "Capability"
    return "".join(p[:1].upper() + p[1:] for p in parts)


def _short_ident(expr_txt: str) -> str:
    return expr_txt.split("[", 1)[0].strip().rsplit(".", 1)[-1]


@dataclass(frozen=True, slots=True)
class _VerbatimMemberDeclaration(SourceDeclaration):
    """Nominal pycodify SourceDeclaration wrapping an indented member block."""

    dedented_source: str

    def format_declaration(self, context: FormatContext) -> SourceFragment:
        ind = context.indent_str
        lines = [f"{ind}{ln}" if ln else "" for ln in self.dedented_source.splitlines()]
        return SourceFragment("\n".join(lines))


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


def verify_morphism_plan(
    before_graph: ProgramGraph,
    plan: MorphismPlan,
) -> tuple[str, ...]:
    """Verify AST syntax and CPython C3 / MRO / LookupConflict soundness for ``plan``."""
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
    try:
        after_graph = before_graph.with_file_overrides(overrides)
    except InconsistentC3MroError as exc:
        return (f"C3 linearization failure: {exc}",)

    before_resolved: dict[str, StaticResolvedClass] = dict(
        before_graph.resolved_classes
    )
    added_set = set(plan.added_classes)
    if added_set:
        for qual, before_cls in list(before_resolved.items()):
            after_cls = after_graph.resolved_classes.get(qual)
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
                    and w_after in after_graph.declarations
                ):
                    b_mem = before_graph.declarations[w_before].member_map().get(m_name)
                    a_mem = after_graph.declarations[w_after].member_map().get(m_name)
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

    return verify_class_quotient_soundness(
        before_resolved,
        after_graph.resolved_classes,
        quotient_map=plan.quotient_dict(),
    )


def apply_morphism_plan_to_disk(plan: MorphismPlan) -> None:
    """Atomically write all ``FileEdit`` mutations in ``plan`` to disk."""
    for edit in plan.edits:
        if edit.is_deletion:
            if edit.path.exists():
                edit.path.unlink()
        else:
            edit.path.parent.mkdir(parents=True, exist_ok=True)
            edit.path.write_text(edit.after_source, encoding="utf-8")


class AlgebraicMorphism(RefactorRecipeOperation):
    """Registered algebraic codemod family over ``ProgramGraph``."""

    _OPERATIONS: ClassVar[list[type[AlgebraicMorphism]]] = []

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.verb_name:
            AlgebraicMorphism._OPERATIONS.append(cls)

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        """Compute a verified ``MorphismPlan`` without mutating disk."""
        del graph, targets
        return MorphismPlan(operation_id=self.verb_name, summary="noop", edits=())


def registered_operations() -> tuple[type[AlgebraicMorphism], ...]:
    return tuple(sorted(AlgebraicMorphism._OPERATIONS, key=lambda c: c.verb_name))


def find_operation_by_verb(verb: str) -> type[AlgebraicMorphism] | None:
    for op_cls in AlgebraicMorphism._OPERATIONS:
        if verb == op_cls.verb_name or verb in op_cls.aliases:
            return op_cls
    return None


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


class DeclarationNormalizeOperation(AlgebraicMorphism):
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
            for d in dyn_decls:
                start, end = _statement_decorated_span(tree, d.lineno, d.end_lineno)
                by_span[(start, end)].append(d.render_explicit_class())
                if d.dataclass_policy.is_dataclass:
                    needs_dc = True
                notes.append(f"materialized {d.qualname}")
            span_edits = [
                LineSpanEdit(s, e, "\n\n\n".join(rendered_blocks))
                for (s, e), rendered_blocks in sorted(by_span.items())
            ]
            after = apply_line_span_edits(mod.source, span_edits)
            if needs_dc:
                after = ensure_module_imports(
                    after,
                    [("dataclasses", "dataclass")],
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
        violations = verify_morphism_plan(graph, candidate)
        if violations:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused unsound declaration normalization: {'; '.join(violations[:3])}",
                edits=(),
                proof_notes=violations,
            )
        return candidate


class QuotientMergeOperation(AlgebraicMorphism):
    """Merge Theorem 4.8 (``m_A = m_B``) duplicate classes and prune dead explicit/dynamic classes."""

    verb_name = "quotient-merge"
    aliases = ("collapse-duplicate", "delete-dead-class", "delete-unused-declaration")
    summary = "Collapse Theorem 4.8 (m_A = m_B) duplicate nominal classes and delete certified dead classes."

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        initial_sources: dict[Path, str] = {
            m.path: m.source for m in graph.modules if m.is_writable
        }
        working_sources = dict(initial_sources)
        names_to_remove_by_path: dict[Path, list[str]] = defaultdict(list)
        quotient_pairs: list[tuple[str, str]] = []
        removed: list[str] = []
        # old_simple -> (dup_module, canon_module, canon_simple)
        renames: dict[str, tuple[str, str, str]] = {}

        # 1. Certified dead classes (both explicit ClassDef and dynamic declare_*/@register_*)
        for finding in DeadNominalClassLaw().check(graph):
            qual = finding.symbol
            if qual not in graph.declarations:
                continue
            decl = graph.declarations[qual]
            mod = graph.class_module[qual]
            if not _matches_targets(mod, qual, targets, graph):
                continue
            names_to_remove_by_path[mod.path].append(decl.simple_name)
            removed.append(qual)

        # 2. Theorem 4.8 exact m_A = m_B duplicate groups (both explicit and dynamic)
        removed_set = set(removed)
        for group in graph.compute_quotient_equivalence_groups():
            canon_q = group.canonical_qualname
            canon_decl = graph.declarations[canon_q]
            for dup_q in group.duplicate_qualnames:
                if dup_q in removed_set:
                    continue
                dup_decl = graph.declarations[dup_q]
                dup_mod = graph.class_module[dup_q]
                if not _matches_targets(dup_mod, dup_q, targets, graph):
                    continue
                if len(graph.classes_by_short_name.get(dup_decl.simple_name, ())) > 1:
                    continue
                names_to_remove_by_path[dup_mod.path].append(dup_decl.simple_name)
                quotient_pairs.append((dup_q, canon_q))
                removed.append(dup_q)
                removed_set.add(dup_q)
                renames[dup_decl.simple_name] = (
                    dup_mod.module_name,
                    canon_decl.module_name,
                    canon_decl.simple_name,
                )

        for path, cls_names in names_to_remove_by_path.items():
            working_sources[path] = remove_nominal_classes(
                working_sources[path],
                cls_names,
                prune_empty_type_checking=True,
            )

        if renames:
            for mod in graph.modules:
                if not mod.is_writable:
                    continue
                used_old = [
                    old_s
                    for old_s in renames
                    if old_s in mod.name_uses or old_s in mod.import_bindings
                ]
                if not used_old:
                    continue
                src = working_sources[mod.path]
                cross_mod_prunes = {
                    (renames[k][0], k)
                    for k in used_old
                    if renames[k][0] != renames[k][1]
                }
                if cross_mod_prunes:
                    src = _prune_imported_symbols(
                        src,
                        cross_mod_prunes,
                        current_module=mod.module_name,
                        is_package_init=mod.is_package_init,
                    )
                for old_s in used_old:
                    dup_mod_name, canon_mod_name, new_s = renames[old_s]
                    same_mod = dup_mod_name == canon_mod_name
                    aliases = tuple(
                        local_k
                        for local_k, target_m in mod.import_bindings.items()
                        if target_m == dup_mod_name and same_mod
                    )
                    src = rename_module_symbol(
                        src,
                        old_s,
                        new_s,
                        module_aliases=aliases,
                        include_declarations=False,
                        rewrite_import_from_modules=(dup_mod_name,) if same_mod else (),
                        current_module=mod.module_name,
                        is_package_init=mod.is_package_init,
                    )
                needed_imports = [
                    (renames[k][1], renames[k][2])
                    for k in used_old
                    if renames[k][1] != mod.module_name
                ]
                if needed_imports:
                    src = ensure_module_imports(
                        src,
                        needed_imports,
                        current_module=mod.module_name,
                    )
                working_sources[mod.path] = src

        edits = _compose_file_edits(initial_sources, working_sources)
        candidate = MorphismPlan(
            operation_id=self.verb_name,
            summary=(
                f"Collapsed {len(quotient_pairs)} duplicate class(es) and pruned "
                f"{len(removed) - len(quotient_pairs)} dead class(es) across {len(edits)} file(s)."
            ),
            edits=edits,
            quotient_map=tuple(quotient_pairs),
            removed_classes=tuple(removed),
        )
        violations = verify_morphism_plan(graph, candidate)
        if violations:
            return MorphismPlan(
                operation_id=self.verb_name,
                summary=f"Refused quotient merge due to CPython oracle violation: {'; '.join(violations[:3])}",
                edits=(),
                proof_notes=violations,
            )
        return candidate


class CollapseHierarchyOperation(AlgebraicMorphism):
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
        # #1837: Only members declared on child or ancestors strictly LEFT of parent in child.__mro__ shadow parent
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
        # #153920: Never activate dormant @abstractmethod on non-ABCMeta parent into ABCMeta child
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
                    b_clean = b_decl.simple_name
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
                        local_q in working_graph.declarations
                        or any(f.name == ident for f in parent_mod.top_functions)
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
        for b_node in cls_node.bases:
            b_txt = ast.unparse(b_node).strip()
            if _short_ident(b_txt) == parent_decl.simple_name:
                replaced_any = True
                for rb in replacement_bases:
                    if rb not in new_bases:
                        new_bases.append(rb)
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
        header_end = body_first.lineno - 1
        new_header = f"{indent}class {cls_node.name}{bases_clause}:"
        child_edits: list[LineSpanEdit] = [
            LineSpanEdit(cls_node.lineno, header_end, new_header)
        ]

        if members_to_fold:
            emitted_raw: list[str] = []
            for m in members_to_fold:
                m.emit_lines(emitted_raw)
            reindented = "\n".join(
                f"{body_indent}{ln[4:]}"
                if ln.startswith("    ")
                else (f"{body_indent}{ln}" if ln else "")
                for ln in emitted_raw
            )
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
                doc_text = "\n".join(child_src_lines[body_first.lineno - 1 : doc_end])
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
                child_edits.append(LineSpanEdit(body_first.lineno, b_end, reindented))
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
            folded_in_pass = False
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
                child_decl = working_graph.declarations[child_q]
                if child_decl.form.is_dynamic:
                    trial = self._fold_empty_parent_into_dynamic_child(
                        working_graph, working_sources, parent_q, child_q
                    )
                else:
                    trial = self._fold_into_explicit_child(
                        working_graph, working_sources, parent_q, child_q
                    )
                if trial is None:
                    continue
                step_edits = _compose_file_edits(working_sources, trial)
                if not step_edits:
                    continue
                step_plan = MorphismPlan(
                    operation_id=self.verb_name,
                    summary=f"fold {parent_q} -> {child_q}",
                    edits=step_edits,
                    quotient_map=((parent_q, child_q),),
                    removed_classes=(parent_q,),
                )
                if verify_morphism_plan(working_graph, step_plan):
                    continue
                working_sources = trial
                working_graph = working_graph.with_file_overrides(
                    {e.path: e.after_source for e in step_edits}
                )
                removed.append(parent_q)
                # Compose transitive quotient chains P1 -> P2, P2 -> C => P1 -> C
                for prev_k, prev_v in list(quotient_acc.items()):
                    if prev_v == parent_q:
                        quotient_acc[prev_k] = child_q
                quotient_acc[parent_q] = child_q
                notes.append(f"collapsed {parent_q} -> {child_q}")
                folded_in_pass = True
            if not folded_in_pass:
                break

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


class C3ProviderFactorOperation(AlgebraicMorphism):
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
        if existing_bases and existing_bases[-1] in ("ABC", "abc.ABC"):
            new_bases = [*existing_bases[:-1], mixin_name, existing_bases[-1]]
        else:
            new_bases = [*existing_bases, mixin_name]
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

        bundles = working_graph.compute_biclique_bundles()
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
            cap_names = {c.name for c in bundle.capabilities}
            if any(
                (q, cname) in claimed_class_members
                for q in participating
                for cname in cap_names
            ):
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
            body_items: list[object] = []
            if any_slotted:
                body_items.append(Assignment("__slots__", ()))
            for cap in bundle.capabilities:
                dedented = "\n".join(
                    ln.removeprefix("    ") for ln in cap.rendered_source.splitlines()
                )
                body_items.append(_VerbatimMemberDeclaration(dedented))

            mixin_decl = ClassDeclaration(
                name=mixin_name,
                docstring=f"Shared C3 capability provider for {', '.join(sorted(cap_names))}.",
                body_items=tuple(body_items),
            )
            mixin_code = to_source(CodeBlock.from_items([mixin_decl])).code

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
                    mod_edits.append(
                        self._rewrite_class_header_with_mixin(
                            src_lines, cls_node, mixin_name
                        )
                    )
                    removable_stmts: list[ast.stmt] = []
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
                        elif not is_doc:
                            kept_count += 1
                    if len(removable_stmts) != len(cap_names):
                        possible = False
                        break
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
            if verify_morphism_plan(working_graph, step_plan):
                continue
            after_g = working_graph.with_file_overrides(
                {e.path: e.after_source for e in trial_edits}
            )

            working_sources = trial_sources
            working_graph = after_g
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


class PolymorphicDescentOperation(AlgebraicMorphism):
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
                    t_lines = working_sources[t_mod.path].splitlines()
                    indent = " " * (t_decl.col_offset + 4)
                    ret_ann = (
                        f" -> {ast.unparse(stmt.returns)}"
                        if stmt.returns is not None
                        else ""
                    )
                    new_method = (
                        f"{t_lines[t_decl.end_lineno - 1]}\n\n"
                        f"{indent}def {method_name}(self){ret_ann}:\n"
                        f"{indent}    return {ret_expr}"
                    )
                    by_target_path[t_mod.path].append(
                        LineSpanEdit(t_decl.end_lineno, t_decl.end_lineno, new_method)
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


class MoveModuleOperation(AlgebraicMorphism):
    """Move a Python module (single-repo or ``--mutate-siblings``) and rewrite all import edges."""

    verb_name = "move"
    aliases = ("move-module",)
    summary = (
        "Relocate or merge (--into-existing) a module file and update all import edges."
    )
    requires_quotient_oracle = False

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


class MovePackageOperation(AlgebraicMorphism):
    """Atomically relocate an entire Python package across directories or sibling repositories."""

    verb_name = "move-package"
    aliases = ("relocate-package",)
    summary = "Relocate a package subtree atomically (including --into-existing and --mutate-siblings)."
    requires_quotient_oracle = False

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
                # If dst already matches moved file (e.g. pre-copied #155703), keep rewritten dst cleanly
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


class MoveSymbolOperation(AlgebraicMorphism):
    """Carve top-level symbols (and exclusive private closure) to another module and rewrite imports."""

    verb_name = "move-symbol"
    aliases = ("extract-symbol",)
    summary = "Carve top-level declaration(s) and exclusive private helpers to a destination module."
    requires_quotient_oracle = False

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


class RenameSymbolOperation(AlgebraicMorphism):
    """Lexical-scope-aware module symbol rename across explicit/dynamic declarations and consumers."""

    verb_name = "rename-symbol"
    aliases = ("rename-class", "rename")
    summary = "Rename a module-level class, function, or variable across declarations and importers."
    requires_quotient_oracle = False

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
        for mod in graph.modules:
            if not mod.is_writable or mod.path == decl_mod.path:
                continue
            direct_bind = mod.import_bindings.get(old_name)
            followed_bind = graph._follow_reexports(direct_bind) if direct_bind else ""
            mod_aliases = tuple(
                alias_k
                for alias_k, bound_m in mod.import_bindings.items()
                if bound_m == decl_mod.module_name
            )
            reexport_mods = [decl_mod.module_name]
            if direct_bind and followed_bind == target_qual and "." in direct_bind:
                reexport_mods.append(direct_bind.rsplit(".", 1)[0])
            if followed_bind != target_qual and not mod_aliases:
                continue
            working_sources[mod.path] = rename_module_symbol(
                working_sources[mod.path],
                old_name,
                new_name,
                module_aliases=mod_aliases,
                include_declarations=mod.is_package_init
                and old_name in mod.explicit_all,
                rewrite_import_from_modules=reexport_mods,
                current_module=mod.module_name,
                is_package_init=mod.is_package_init,
            )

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


class RenameMemberOperation(AlgebraicMorphism):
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

        # Connected nominal family: ancestors declaring old_member + all subclasses of declaring roots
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

            # Exclude attribute lines statically typed to an unrelated first-party class outside family_quals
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
            # Pass explicit line filter when excluded_lines exist; when all attr sites are excluded, pass (-1,)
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


class ChainFixpointOperation(AlgebraicMorphism):
    """Run QuotientMerge -> CollapseHierarchy -> C3ProviderFactor -> PolymorphicDescent to fixpoint."""

    verb_name = "chain"
    aliases = ("fixpoint",)
    summary = (
        "Compose quotient-merge, collapse-hierarchy, factor-c3-providers, "
        "and descend-type-switch to fixpoint."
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

        stages: list[AlgebraicMorphism] = []
        if normalize_dynamic:
            stages.append(DeclarationNormalizeOperation())
        stages.extend(
            [
                QuotientMergeOperation(),
                CollapseHierarchyOperation(),
                C3ProviderFactorOperation(),
                PolymorphicDescentOperation(),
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

    def plan(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
    ) -> MorphismPlan:
        return self.plan_fixpoint(graph, targets)
