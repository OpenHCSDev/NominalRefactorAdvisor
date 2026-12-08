"""Fold provably-absent `getattr(..., default)`, `hasattr(...)`, and `vars().get(...)` probes.

When closed-world static type checking and the repository class graph prove that no
concrete reachable class of a pure receiver binds or stores the probed attribute name
(and no `__getattr__`/`__getattribute__` hook exists), the probe's runtime result is
fixed: `hasattr(obj, 'ghost')` is `False` (and a dead `if hasattr(...)` collapses),
while `getattr(obj, 'ghost', default)` and `vars(obj).get('ghost', default)` always
evaluate to `default`. Likely typos (close matches against declared members) and
2-argument `getattr(obj, 'ghost')` stop cleanly with `NeededInput.PROOF`.
"""

from __future__ import annotations

import ast
import difflib
import itertools
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ReceiverSpan
from nominal_refactor_advisor.refactor_concepts import AbsentAttributeProbeConcept
from nominal_refactor_advisor.refactors.direct_attribute_access import (
    _ATOMIC_RECEIVER_TYPES,
    _NONE_WORD_RE,
    _AttributeProbeOperation,
    _AttributeProbeProof,
    _ResolvedAttributeCall,
    _class_def_for_symbol,
    _class_provably_lacks_attribute,
    _collect_attribute_calls,
    name_is_shadowed_in_scope,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
)
from nominal_refactor_advisor.refactors.latent_roster import (
    is_effectively_abstract_class,
)
from nominal_refactor_advisor.type_checker_session import InferredReceiverType

_ABSENT_SUMMARY_GROUP_RE = re.compile(r"^`([^`]+)` in ")
_HASATTR_BUILTIN = "hasattr"
_GETATTR_BUILTIN = "getattr"
_TYPO_CUTOFF = 0.8


def _is_pure_receiver(expr: ast.expr) -> bool:
    match expr:
        case ast.Name():
            return True
        case ast.Attribute(value=inner):
            return _is_pure_receiver(inner)
    return False


def _known_member_names_for_classes(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    symbols: Sequence[str],
) -> frozenset[str]:
    names: set[str] = set()
    for symbol in symbols:
        mro = class_index.mro_authority.resolve(symbol).mro_type
        if mro is None:
            continue
        for declaration in mro.declarations:
            indexed = class_index.class_for(declaration.symbol)
            if indexed is None:
                continue
            class_node = _class_def_for_symbol(snapshot, indexed)
            if class_node is None:
                continue
            for stmt in class_node.body:
                match stmt:
                    case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                        if not name.startswith("__"):
                            names.add(name)
                    case ast.AnnAssign(target=ast.Name(id=name)):
                        names.add(name)
                    case ast.Assign(targets=targets):
                        for target in targets:
                            if isinstance(target, ast.Name):
                                names.add(target.id)
            for node in ast.walk(class_node):
                match node:
                    case ast.Attribute(value=ast.Name(id="self"), attr=attr, ctx=ast.Store()):
                        names.add(attr)
    return frozenset(names)


def _verify_provably_absent_attribute(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    receiver_source: str,
    attr_name: str,
    line_number: int,
    answer: object,
) -> None:
    if not isinstance(answer, InferredReceiverType):
        raise NeedsInput(
            f"receiver `{receiver_source}` has no inferred type at line {line_number}",
            NeededInput.PROOF,
        )
    if not answer.instances or _NONE_WORD_RE.search(answer.spelled):
        raise NeedsInput(
            f"receiver `{receiver_source}` has inferred type `{answer.spelled}`, "
            "which is not a closed non-None scanned instance",
            NeededInput.PROOF,
        )
    if not answer.classes or any(
        sym not in class_index.classes_by_symbol for sym in answer.classes
    ):
        raise NeedsInput(
            f"receiver `{receiver_source}` has inferred type `{answer.spelled}` outside the scanned graph",
            NeededInput.PROOF,
        )
    reachable = tuple(
        sorted(
            {
                reached
                for sym in answer.classes
                for reached in (sym, *class_index.descendant_symbols(sym))
            }
        )
    )
    concrete = tuple(
        sym
        for sym in reachable
        if (indexed := class_index.class_for(sym)) is not None
        and not is_effectively_abstract_class(class_index, indexed)
    )
    checked = concrete or reachable
    if not all(
        _class_provably_lacks_attribute(snapshot, class_index, sym, attr_name)
        for sym in checked
    ):
        raise NeedsInput(
            f"attribute `{attr_name}` is not provably absent from every concrete class of `{answer.spelled}`",
            NeededInput.PROOF,
        )
    known = _known_member_names_for_classes(snapshot, class_index, checked)
    close = difflib.get_close_matches(attr_name, sorted(known), n=1, cutoff=_TYPO_CUTOFF)
    if close:
        raise NeedsInput(
            f"absent attribute `{attr_name}` on `{receiver_source}` closely matches declared member "
            f"`{close[0]}`; fix the attribute name or confirm deletion in source",
            NeededInput.PROOF,
        )


_STMT_LIST_FIELDS = frozenset({"body", "orelse", "finalbody"})


def _enclosing_if_with_sole_test(
    scope_nodes: Sequence[ast.AST],
    call_node: ast.Call,
) -> tuple[ast.If, list[ast.stmt]] | None:
    """Find an `if <call_node>:` statement and its containing statement list if present."""

    for node in scope_nodes:
        for field_name, stmts in ast.iter_fields(node):
            if field_name not in _STMT_LIST_FIELDS or not isinstance(stmts, list):
                continue
            for stmt in stmts:
                if isinstance(stmt, ast.If) and stmt.test is call_node:
                    return stmt, stmts
    return None


def _fold_dead_if_statement(
    geometry: SourceTextGeometry,
    if_node: ast.If,
    parent_stmts: list[ast.stmt],
) -> tuple[int, int, str] | None:
    offsets = geometry.node_offsets(if_node)
    if offsets is None:
        return None
    start, end = offsets
    line_start = geometry.source.rfind("\n", 0, start) + 1
    indent = geometry.source[line_start:start]
    if not if_node.orelse:
        if len(parent_stmts) == 1:
            return (start, end, "pass")
        line_end = geometry.source.find("\n", end)
        delete_end = line_end + 1 if line_end != -1 else end
        return (line_start, delete_end, "")
    # Non-empty else branch (not an elif)
    if len(if_node.orelse) == 1 and isinstance(if_node.orelse[0], ast.If):
        first_else = if_node.orelse[0]
        else_offsets = geometry.node_offsets(first_else)
        if else_offsets is not None:
            else_line = geometry.source[
                geometry.source.rfind("\n", 0, else_offsets[0]) + 1 : else_offsets[0] + 4
            ]
            if else_line.lstrip().startswith("elif"):
                return None
    first_offsets = geometry.node_offsets(if_node.orelse[0])
    last_offsets = geometry.node_offsets(if_node.orelse[-1])
    if first_offsets is None or last_offsets is None:
        return None
    else_block_start = geometry.source.rfind("\n", 0, first_offsets[0]) + 1
    raw_else = geometry.source[else_block_start : last_offsets[1]]
    dedented = textwrap.dedent(raw_else)
    reindented = textwrap.indent(dedented, indent)
    return (line_start, end, reindented)


def _format_default_replacement(
    geometry: SourceTextGeometry,
    default_expr: ast.expr,
) -> str:
    match default_expr:
        case ast.expr(lineno=int()):
            segment = geometry.segment_for_node(default_expr)
            text = segment if segment is not None else ast.unparse(default_expr)
        case _:
            return ast.unparse(default_expr)
    match default_expr:
        case ast.Name() | ast.Attribute() | ast.Call() | ast.Subscript() | ast.Constant():
            return text
    return f"({text})"


@dataclass(frozen=True)
class FoldAbsentAttributeProbeProof(_AttributeProbeProof):
    """Source-reproved fold of provably-absent literal attribute probes."""

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        receiver_source: str,
        site_lines: tuple[int, ...],
    ) -> FoldAbsentAttributeProbeProof:
        if not site_lines:
            raise NeedsInput(
                "absent attribute probe folding requires at least one site line",
                NeededInput.PROOF,
            )
        _target_id, digest, target_node = snapshot.target_node_for_rewrite_target(target)
        file_path = digest.file_path
        module_node = snapshot.module_nodes_by_file_path.get(file_path)
        source_text = snapshot.sources_by_file_path.get(file_path)
        if module_node is None or source_text is None:
            raise NeedsInput(
                f"source for {file_path} is unavailable",
                NeededInput.PROOF,
            )
        enclosing_func = (
            target_node
            if isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else None
        )
        scope_nodes: tuple[ast.AST, ...] = (
            (enclosing_func, *walk_function_body_nodes(enclosing_func.body))
            if enclosing_func is not None
            else tuple(ast.walk(module_node))
        )
        calls = _collect_attribute_calls(
            scope_nodes,
            receiver_source,
            frozenset(site_lines),
        )
        if not calls:
            raise NeedsInput(
                f"no literal attribute probe on `{receiver_source}` matched at line(s) {site_lines}",
                NeededInput.PROOF,
            )
        for shadowed in sorted(
            {
                builtin
                for call in calls
                if (builtin := call.shadow_checked_builtin) is not None
            }
        ):
            if name_is_shadowed_in_scope(module_node, enclosing_func, shadowed):
                raise NeedsInput(
                    f"`{shadowed}` is shadowed in scope",
                    NeededInput.SOURCE_CHANGE,
                )

        spans = tuple(ReceiverSpan.of(file_path, call.receiver_node) for call in calls)
        inferred_map = snapshot.type_checker.receiver_types(spans)
        class_index = snapshot.overlap_class_index
        geometry = SourceTextGeometry(source_text)
        offset_replacements: list[tuple[int, int, str]] = []
        attributes: list[str] = []

        for call, span in zip(calls, spans, strict=True):
            if not _is_pure_receiver(call.receiver_node):
                raise NeedsInput(
                    f"receiver `{receiver_source}` at line {call.call_node.lineno} may have side effects; "
                    "cannot fold probe automatically",
                    NeededInput.SOURCE_CHANGE,
                )
            _verify_provably_absent_attribute(
                snapshot,
                class_index,
                receiver_source,
                call.attr_name,
                call.call_node.lineno,
                inferred_map.get(span),
            )
            replacement = cls._replacement_for_call(geometry, scope_nodes, call, receiver_source)
            offset_replacements.append(replacement)
            attributes.append(call.attr_name)

        offset_replacements.sort(key=lambda item: (item[0], item[1]))
        for prev, nxt in itertools.pairwise(offset_replacements):
            if prev[1] > nxt[0]:
                raise NeedsInput(
                    f"nested absent attribute probes on `{receiver_source}` overlap in source span",
                    NeededInput.SOURCE_CHANGE,
                )
        replacements = tuple(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=text,
            )
            for start, end, text in offset_replacements
        )
        return cls(
            file_path=file_path,
            receiver_source=receiver_source,
            replacements=replacements,
            attributes=tuple(dict.fromkeys(attributes)),
        )

    @classmethod
    def _replacement_for_call(
        cls,
        geometry: SourceTextGeometry,
        scope_nodes: Sequence[ast.AST],
        call: _ResolvedAttributeCall,
        receiver_source: str,
    ) -> tuple[int, int, str]:
        call_offsets = geometry.node_offsets(call.call_node)
        if call_offsets is None:
            raise NeedsInput(
                f"could not locate source span for absent probe at line {call.call_node.lineno}",
                NeededInput.PROOF,
            )
        if call.builtin_name == _HASATTR_BUILTIN:
            enclosing_if = _enclosing_if_with_sole_test(scope_nodes, call.call_node)
            if enclosing_if is not None:
                folded = _fold_dead_if_statement(geometry, enclosing_if[0], enclosing_if[1])
                if folded is not None:
                    return folded
            return (call_offsets[0], call_offsets[1], "False")
        default_expr = call.default_arg()
        if default_expr is None:
            if call.builtin_name == _GETATTR_BUILTIN:
                raise NeedsInput(
                    f"2-argument `getattr({receiver_source}, {call.attr_name!r})` on an absent attribute "
                    "always raises AttributeError; fix the attribute name or remove the call in source",
                    NeededInput.PROOF,
                )
            raise NeedsInput(
                f"absent probe `{call.builtin_name}` on `{receiver_source}` has no foldable fallback value",
                NeededInput.SOURCE_CHANGE,
            )
        return (
            call_offsets[0],
            call_offsets[1],
            _format_default_replacement(geometry, default_expr),
        )

    def rationale(self) -> str:
        attrs = ", ".join(repr(name) for name in self.attributes)
        return (
            f"Fold provably-absent attribute probe(s) ({attrs}) on `{self.receiver_source}` "
            "whose closed receiver family never binds or stores the attribute."
        )


@dataclass(frozen=True, kw_only=True)
class FoldAbsentAttributeProbeOperation(_AttributeProbeOperation):
    """Fold provably-absent literal attribute probes to their fixed runtime outcome."""

    operation_key_value: ClassVar[str] = "fold_absent_attribute_probe"

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = FoldAbsentAttributeProbeProof.proved(
            snapshot,
            self.target,
            self.receiver_source,
            self._parsed_site_lines(),
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class AbsentAttributeProbeFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    AbsentAttributeProbeConcept,
):
    """Synthesize dead-probe fold codemods for `absent_attribute_probe` findings."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "absent attribute probe folding needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        match = _ABSENT_SUMMARY_GROUP_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not extract receiver expression from absent_attribute_probe summary",
                (NeededInput.PROOF,),
            )
        receiver_source = match.group(1)
        primary = finding.evidence[0]
        file_path = primary.file_path
        site_lines = tuple(
            dict.fromkeys(
                loc.line for loc in finding.evidence if loc.file_path == file_path
            )
        )
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            min(site_lines),
            max(site_lines),
        )
        target = (
            SourceRewriteTarget(target_id=enclosing.target_id)
            if enclosing is not None
            else SourceRewriteTarget(file_path=file_path)
        )
        site_lines_csv = ",".join(str(line) for line in site_lines)
        try:
            proof = FoldAbsentAttributeProbeProof.proved(
                snapshot,
                target,
                receiver_source,
                site_lines,
            )
            operation = FoldAbsentAttributeProbeOperation(
                target=target,
                receiver_source=receiver_source,
                site_lines_csv=site_lines_csv,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "AbsentAttributeProbeFindingRecipeSynthesizer",
    "FoldAbsentAttributeProbeOperation",
    "FoldAbsentAttributeProbeProof",
)
