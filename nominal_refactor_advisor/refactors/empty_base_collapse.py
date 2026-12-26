"""Merge standalone 1-detector FindingRecipeSynthesizer leaf classes onto their sole IssueDetector via C3 MI."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.class_overlap import InconsistentDeclaredC3
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_field_subset_mixin import _delete_class_span
from nominal_refactor_advisor.refactors.collapse_mixin import _partial_c3_mro
from nominal_refactor_advisor.refactors.collapse_shadow_enum import _module_all_exported_names
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority

_SYNTH_DROP_ATTRS: frozenset[str] = frozenset({'target_detector_classes', 'target_detector_names', 'target_detector_types'})


def standalone_synthesizer_target_detector_name(node: ast.ClassDef) -> str | None:
    """If ``node`` declares ``target_detector_classes = (SoleDetector,)`` or ``target_detector_types -> (SoleDetector,)``, return ``'SoleDetector'``."""
    if node.decorator_list or node.keywords:
        return None
    target_det: str | None = None
    has_other_member = False
    for stmt in node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.FunctionDef) and stmt.name == 'target_detector_types':
            if (
                len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Return)
                and isinstance(stmt.body[0].value, ast.Tuple)
                and len(stmt.body[0].value.elts) == 1
                and isinstance(stmt.body[0].value.elts[0], ast.Name)
            ):
                target_det = stmt.body[0].value.elts[0].id
                continue
            return None
        attr_name: str | None = None
        val_node: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            attr_name = stmt.targets[0].id
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            attr_name = stmt.target.id
            val_node = stmt.value
        if attr_name == 'target_detector_names':
            return None
        if attr_name == 'target_detector_classes':
            if (
                isinstance(val_node, ast.Tuple)
                and len(val_node.elts) == 1
                and isinstance(val_node.elts[0], ast.Name)
            ):
                target_det = val_node.elts[0].id
                continue
            return None
        has_other_member = True
    return target_det if has_other_member else None


def _declared_body_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
    return frozenset(names)


@dataclass(frozen=True, kw_only=True)
class MergeDetectorSynthesizerOperation(RepositorySourceReprovedOperation):
    """Merge a standalone 1-detector ``*RecipeSynthesizer`` leaf class directly onto its sole ``*Detector`` via C3 MI."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        try:
            synth = OverlapClass.require(snapshot, self.target)
        except ValueError as exc:
            raise NeedsInput(f'`{self.target.qualname}` is not a top-level class ({exc}).', NeededInput.OPERATION) from exc

        NeedsInput.fail_if('.' in synth.qualname, f'`{synth.qualname}` must be a top-level class.', NeededInput.PROOF)
        det_name = standalone_synthesizer_target_detector_name(synth.node)
        NeedsInput.fail_if(
            not det_name,
            f'`{synth.qualname}` does not declare a sole local `target_detector_classes = (Detector,)` binding.',
            NeededInput.PROOF,
        )
        assert det_name is not None

        index = snapshot.overlap_class_index
        NeedsInput.fail_if(
            bool(index.descendant_symbols(synth.symbol)),
            f'`{synth.qualname}` has subclasses and cannot be merged.',
            NeededInput.PROOF,
        )
        anc_tails = {a.rsplit('.', 1)[-1] for a in index.ancestor_symbols(synth.symbol)}
        NeedsInput.fail_if(
            'FindingRecipeEvaluator' not in anc_tails or 'IssueDetector' in anc_tails,
            f'`{synth.qualname}` must be a standalone FindingRecipeEvaluator (not already an IssueDetector).',
            NeededInput.PROOF,
        )

        parsed = snapshot.parsed_module_for_source_path(synth.file_path)
        mod = parsed.module
        assert isinstance(mod, ast.Module)
        det_sym = f'{parsed.module_name}.{det_name}'
        NeedsInput.fail_if(
            det_sym not in index.classes_by_symbol,
            f'Target detector `{det_name}` is not declared in `{parsed.module_name}`.',
            NeededInput.PROOF,
        )
        det = OverlapClass.for_symbol(snapshot, det_sym)
        det_anc_tails = {a.rsplit('.', 1)[-1] for a in index.ancestor_symbols(det.symbol)}
        NeedsInput.fail_if(
            'IssueDetector' not in det_anc_tails or 'FindingRecipeEvaluator' in det_anc_tails,
            f'Target `{det.qualname}` must be an IssueDetector that does not already inherit FindingRecipeEvaluator.',
            NeededInput.PROOF,
        )

        # Ensure synth has zero references anywhere outside its own class body (including __all__ and other modules)
        synth_simple = synth.facts.simple_name
        inside_synth = {id(n) for n in ast.walk(synth.node)}
        for n in ast.walk(mod):
            if isinstance(n, ast.Name) and n.id == synth_simple and id(n) not in inside_synth:
                raise NeedsInput(f'`{synth.qualname}` is referenced inside `{parsed.module_name}` at line {n.lineno}.', NeededInput.PROOF)
        NeedsInput.fail_if(
            synth_simple in _module_all_exported_names(mod),
            f'`{synth.qualname}` is exported in `__all__`.',
            NeededInput.PROOF,
        )
        for other_mod in snapshot.parsed_modules:
            if other_mod.file_path == synth.file_path or synth_simple not in other_mod.source:
                continue
            for n in ast.walk(other_mod.module):
                if (isinstance(n, ast.Name) and n.id == synth_simple) or (isinstance(n, ast.Attribute) and n.attr == synth_simple):
                    raise NeedsInput(
                        f'`{synth.qualname}` is referenced in `{other_mod.module_name}`.',
                        NeededInput.PROOF,
                    )
                if isinstance(n, ast.ImportFrom) and any(a.name == synth_simple for a in n.names):
                    raise NeedsInput(
                        f'`{synth.qualname}` is imported in `{other_mod.module_name}`.',
                        NeededInput.PROOF,
                    )

        synth_members = _declared_body_names(synth.node) - _SYNTH_DROP_ATTRS
        det_mro_members = set(_declared_body_names(det.node))
        for anc_sym in index.ancestor_symbols(det.symbol):
            if anc_facts := index.classes_by_symbol.get(anc_sym):
                det_mro_members.update(anc_facts.method_names)
                det_mro_members.update(d.name for d in anc_facts.direct_member_declarations)
        collisions = synth_members & det_mro_members
        NeedsInput.fail_if(
            bool(collisions),
            f'Merging `{synth.qualname}` onto `{det.qualname}` collides on member(s): {sorted(collisions)}.',
            NeededInput.PROOF,
        )

        # Check C3 MRO consistency when appending synth bases onto det bases
        det_base_syms = list(det.facts.resolved_base_symbols)
        synth_base_syms = [b for b in synth.facts.resolved_base_symbols if b not in det_base_syms]
        merged_base_syms = tuple([*det_base_syms, *synth_base_syms])
        try:
            _partial_c3_mro(snapshot, det.symbol, {det.symbol: merged_base_syms})
        except InconsistentDeclaredC3 as exc:
            raise NeedsInput(
                f'Merging `{synth.qualname}` bases onto `{det.qualname}` produces inconsistent C3 MRO ({exc}).',
                NeededInput.PROOF,
            ) from exc

        source = snapshot.sources_by_file_path[synth.file_path]
        src_lines = source.splitlines(keepends=True)
        det_header = ClassHeaderSpanSourceAuthority.of(det.node, source)
        synth_header = ClassHeaderSpanSourceAuthority.of(synth.node, source)

        existing_base_srcs = [det_header.item_source_in(det_header.source, b) for b in det.node.bases]
        added_base_srcs = [
            synth_header.item_source_in(synth_header.source, b)
            for b in synth.node.bases
            if synth_header.item_source_in(synth_header.source, b) not in existing_base_srcs
        ]
        rebuilt_bases = tuple([*existing_base_srcs, *added_base_srcs])
        det_kws = tuple(det_header.item_source_in(det_header.source, k) for k in det.node.keywords)
        new_hdr_lines = det_header.with_items(rebuilt_bases, det_kws) if det_kws else det_header.with_base_items(rebuilt_bases)

        # Extract kept body lines from synth.node (re-indented if needed; both are top-level col_offset == 0)
        moved_lines: list[str] = []
        for idx, stmt in enumerate(synth.node.body):
            if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in _SYNTH_DROP_ATTRS:
                continue
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id in _SYNTH_DROP_ATTRS:
                continue
            if isinstance(stmt, ast.FunctionDef) and stmt.name == 'target_detector_types':
                continue
            s_ln = statement_start_line(stmt)
            e_ln = stmt.end_lineno or stmt.lineno
            if moved_lines and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                moved_lines.append('\n')
            for raw_ln in src_lines[s_ln - 1 : e_ln]:
                moved_lines.append(raw_ln if raw_ln.endswith('\n') else raw_ln + '\n')

        NeedsInput.fail_if(not moved_lines, f'`{synth.qualname}` has no movable body statements.', NeededInput.PROOF)

        rationale = self.rationale_text(
            f'Merges standalone 1-detector recipe synthesizer `{synth.qualname}` onto `{det.qualname}` via C3 multiple inheritance and deletes `{synth.qualname}`.'
        )
        edits: list[NominalSourceEdit] = []
        det_end = det.node.end_lineno or det.node.lineno
        inline_pass_det = (
            len(det.node.body) == 1
            and isinstance(det.node.body[0], ast.Pass)
            and det.node.body[0].lineno <= det_header.end_line
        )
        if inline_pass_det:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=det.file_path,
                    start_line=det_header.start_line,
                    end_line=det_header.end_line,
                    replacement_lines=(*new_hdr_lines, *moved_lines),
                    rationale=rationale,
                )
            )
        else:
            edits.extend(det_header.source_edits(new_hdr_lines, file_path=det.file_path, rationale=rationale))
            last_det_line = src_lines[det_end - 1]
            if not last_det_line.endswith('\n'):
                last_det_line = last_det_line + '\n'
            # Handle 1-line `class Foo(...): attr = ...` header+body on same line
            if det_end == det_header.end_line:
                raise NeedsInput(f'`{det.qualname}` has an inline non-pass single-line body.', NeededInput.PROOF)
            if len(det.node.body) == 1 and isinstance(det.node.body[0], ast.Pass):
                pass_ln = det.node.body[0].lineno
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=det.file_path,
                        start_line=pass_ln,
                        end_line=det_end,
                        replacement_lines=tuple(moved_lines),
                        rationale=rationale,
                    )
                )
            else:
                sep = ('\n',) if isinstance(synth.node.body[-1], (ast.FunctionDef, ast.AsyncFunctionDef)) or any(isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) for s in det.node.body) else ()
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=det.file_path,
                        start_line=det_end,
                        end_line=det_end,
                        replacement_lines=(last_det_line, *sep, *moved_lines),
                        rationale=rationale,
                    )
                )

        del_s, del_e = _delete_class_span(source, synth.node)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=synth.file_path,
                start_line=del_s,
                end_line=del_e,
                replacement_lines=(),
                rationale=rationale,
            )
        )
        return tuple(edits)


__all__ = (
    'MergeDetectorSynthesizerOperation',
    'standalone_synthesizer_target_detector_name',
)
