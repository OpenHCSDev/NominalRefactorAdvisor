"""Replace literal ``getattr(obj, 'attr'[, default])`` with direct ``obj.attr`` access.

When static type checking and the repository class graph prove that every concrete
class a receiver can be unconditionally binds an attribute (dataclass field, class
attribute, property, or method) with no ``__getattr__`` / ``__getattribute__``
hook, ``getattr(obj, 'attr')`` and ``getattr(obj, 'attr', default)`` are provably
equivalent to ``obj.attr`` (BOUND-7). When every reachable class of a closed
scanned receiver lacks the attribute, surface the ghost attribute as a typed
``PROOF`` stop rather than a silent fallback. Foreign or unclosed receivers, and
``hasattr`` / ``setattr`` / ``delattr`` probes, report a typed ``SOURCE_CHANGE``
stop naming the boundary contract needed.
"""

from __future__ import annotations

import ast
import itertools
import keyword
import re
from abc import ABC
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.class_index import (
    ClassMemberAnswersABC,
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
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
from nominal_refactor_advisor.refactor_concepts import NamedAttributeConcept
from nominal_refactor_advisor.refactors.dataclass_projection import (
    DataclassPayloadAuthorityTarget,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.latent_roster import (
    is_effectively_abstract_class,
)
from nominal_refactor_advisor.restated_fact_observations import is_dunder
from nominal_refactor_advisor.type_checker_session import InferredReceiverType

_ATTRIBUTE_BUILTINS = frozenset({"getattr", "hasattr", "setattr", "delattr"})
_LOOKUP_HOOKS = ("__getattr__", "__getattribute__")
_ATOMIC_RECEIVER_TYPES = (
    ast.Name,
    ast.Attribute,
    ast.Call,
    ast.Subscript,
    ast.Constant,
)
_NONE_WORD_RE = re.compile(r"\bNone\b")
_SUMMARY_GROUP_RE = re.compile(r"^`([^`]+)` is reached by attribute name")


class _UnboundMemberAnswer(ClassMemberAnswersABC[bool]):
    """Whether a lookup proves that no class in a closed MRO binds the member."""

    def assigned(self, owner: object, declaration: object) -> bool:
        return False

    def annotated_property(self, owner: object, declaration: object) -> bool:
        return False

    def annotated_method(self, owner: object, declaration: object) -> bool:
        return False

    def unannotated_callable(self, owner: object, declaration: object) -> bool:
        return False

    def missing(self) -> bool:
        return True

    def ambiguous(self) -> bool:
        return False

    def open(self) -> bool:
        return False


_UNBOUND_MEMBER = _UnboundMemberAnswer()


def _class_def_for_symbol(
    snapshot: CodemodSourceSnapshot,
    indexed: CompactIndexedClass,
) -> ast.ClassDef | None:
    module_node = snapshot.module_nodes_by_file_path.get(indexed.file_path)
    if module_node is None:
        return None
    for node in ast.walk(module_node):
        if (
            isinstance(node, ast.ClassDef)
            and node.name == indexed.simple_name
            and abs(node.lineno - indexed.line) <= 5
        ):
            return node
    return None


def _class_body_guarantees_attribute(
    class_node: ast.ClassDef,
    attr_name: str,
) -> bool:
    is_dc = DataclassPayloadAuthorityTarget.node_is_dataclass(class_node)
    for stmt in class_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == attr_name:
                return True
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == attr_name:
                    return True
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id != attr_name:
                continue
            if stmt.value is not None:
                return True
            if is_dc and "InitVar" not in {
                child.id
                for child in ast.walk(stmt.annotation)
                if isinstance(child, ast.Name)
            }:
                return True
    return False


def _class_stores_attr_on_self(
    class_node: ast.ClassDef,
    attr_name: str,
) -> bool:
    for node in ast.walk(class_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr == attr_name
                ):
                    return True
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr == attr_name
            ):
                return True
    return False


def _class_guarantees_attribute(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    symbol: str,
    attr_name: str,
) -> bool:
    """Whether an instance of `symbol` is guaranteed to bind `attr_name` at runtime."""

    mro = class_index.mro_authority.resolve(symbol).mro_type
    if mro is None:
        return False
    for hook in _LOOKUP_HOOKS:
        if not class_index.member_in_mro(symbol, hook).answer(_UNBOUND_MEMBER):
            return False
    for declaration in mro.declarations:
        indexed = class_index.class_for(declaration.symbol)
        if indexed is None:
            continue
        class_node = _class_def_for_symbol(snapshot, indexed)
        if class_node is None:
            continue
        if _class_body_guarantees_attribute(class_node, attr_name):
            return True
    return False


def _class_provably_lacks_attribute(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    symbol: str,
    attr_name: str,
) -> bool:
    """Whether a closed MRO proves `symbol` neither binds nor stores `attr_name`."""

    mro = class_index.mro_authority.resolve(symbol).mro_type
    if mro is None:
        return False
    for member in (attr_name, *_LOOKUP_HOOKS):
        if not class_index.member_in_mro(symbol, member).answer(_UNBOUND_MEMBER):
            return False
    for declaration in mro.declarations:
        indexed = class_index.class_for(declaration.symbol)
        if indexed is None:
            return False
        class_node = _class_def_for_symbol(snapshot, indexed)
        if class_node is None:
            return False
        if _class_stores_attr_on_self(class_node, attr_name):
            return False
    return True


def verify_guaranteed_receiver_attribute(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    receiver_source: str,
    attr_name: str,
    line_number: int,
    answer: object,
) -> None:
    """Verify `answer` proves every concrete reachable scanned class unconditionally binds `attr_name`."""

    if not isinstance(answer, InferredReceiverType):
        raise NeedsInput(
            f"receiver `{receiver_source}` has no inferred type at line {line_number}; "
            "annotate the receiver or decode foreign objects through a ForeignAdapter",
            NeededInput.SOURCE_CHANGE,
        )
    if not answer.instances or _NONE_WORD_RE.search(answer.spelled):
        raise NeedsInput(
            f"receiver `{receiver_source}` has inferred type `{answer.spelled}`, "
            "which is not a non-None scanned instance; decode it at the boundary",
            NeededInput.SOURCE_CHANGE,
        )
    if not answer.classes or any(
        sym not in class_index.classes_by_symbol for sym in answer.classes
    ):
        raise NeedsInput(
            f"receiver `{receiver_source}` has inferred type `{answer.spelled}` outside the "
            "scanned class graph; wrap it in a ForeignAdapter or capability base",
            NeededInput.SOURCE_CHANGE,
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
    if all(
        _class_guarantees_attribute(snapshot, class_index, sym, attr_name)
        for sym in checked
    ):
        return
    if all(
        _class_provably_lacks_attribute(snapshot, class_index, sym, attr_name)
        for sym in checked
    ):
        raise NeedsInput(
            f"probed attribute `{attr_name}` is absent from every reachable class of "
            f"`{receiver_source}` ({answer.spelled}); fix the attribute name or remove the dead fallback",
            NeededInput.PROOF,
        )
    raise NeedsInput(
        f"attribute `{attr_name}` is only declared on a subset of `{answer.spelled}` "
        "or stored dynamically; declare it on the shared base or split the capability",
        NeededInput.SOURCE_CHANGE,
    )


def name_is_shadowed_in_scope(
    module_node: ast.Module,
    enclosing_func: ast.FunctionDef | ast.AsyncFunctionDef | None,
    name: str,
) -> bool:
    def _stmts_bind_name(stmts: Sequence[ast.stmt]) -> bool:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name == name:
                    return True
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound == name:
                        return True
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name) and sub.id == name:
                            return True
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == name
            ):
                return True
        return False

    if _stmts_bind_name(module_node.body):
        return True
    if enclosing_func is not None:
        param_names = {
            arg.arg
            for arg in (
                *enclosing_func.args.posonlyargs,
                *enclosing_func.args.args,
                *enclosing_func.args.kwonlyargs,
            )
        }
        if enclosing_func.args.vararg is not None:
            param_names.add(enclosing_func.args.vararg.arg)
        if enclosing_func.args.kwarg is not None:
            param_names.add(enclosing_func.args.kwarg.arg)
        if name in param_names:
            return True
        for node in walk_function_body_nodes(enclosing_func.body):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and node.id == name
            ):
                return True
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == name
            ):
                return True
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if (alias.asname or alias.name.split(".")[0]) == name:
                        return True
            if isinstance(node, ast.ExceptHandler) and node.name == name:
                return True
    return False


def _format_direct_attribute(receiver_node: ast.expr, receiver_source: str, attr_name: str) -> str:
    if isinstance(receiver_node, _ATOMIC_RECEIVER_TYPES):
        return f"{receiver_source}.{attr_name}"
    return f"({receiver_source}).{attr_name}"


@dataclass(frozen=True)
class _ResolvedAttributeCall:
    call_node: ast.Call
    builtin_name: str
    receiver_node: ast.expr
    attr_name: str


def _collect_attribute_calls(
    scope_nodes: Iterable[ast.AST],
    receiver_source: str,
    site_lines: frozenset[int],
) -> tuple[_ResolvedAttributeCall, ...]:
    matched: list[_ResolvedAttributeCall] = []
    seen_ids: set[int] = set()
    for node in scope_nodes:
        if not isinstance(node, ast.Call):
            continue
        if id(node) in seen_ids or node.lineno not in site_lines:
            continue
        if not isinstance(node.func, ast.Name) or node.func.id not in _ATTRIBUTE_BUILTINS:
            continue
        if len(node.args) < 2 or node.keywords:
            continue
        attr_arg = node.args[1]
        if not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
            continue
        if ast.unparse(node.args[0]) != receiver_source:
            continue
        seen_ids.add(id(node))
        matched.append(
            _ResolvedAttributeCall(
                call_node=node,
                builtin_name=node.func.id,
                receiver_node=node.args[0],
                attr_name=attr_arg.value,
            )
        )
    matched.sort(key=lambda item: (item.call_node.lineno, item.call_node.col_offset))
    return tuple(matched)


@dataclass(frozen=True)
class DirectAttributeAccessProof:
    """Source-reproved direct-attribute replacement plan for literal `getattr` calls."""

    file_path: str
    receiver_source: str
    replacements: tuple[SourceTextSpanReplacement, ...]
    attributes: tuple[str, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        receiver_source: str,
        site_lines: tuple[int, ...],
    ) -> DirectAttributeAccessProof:
        if not site_lines:
            raise NeedsInput(
                "direct attribute access requires at least one site line",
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
        scope_nodes: Iterable[ast.AST] = (
            walk_function_body_nodes(enclosing_func.body)
            if enclosing_func is not None
            else ast.walk(module_node)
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
        non_getattr = sorted({call.builtin_name for call in calls if call.builtin_name != "getattr"})
        if non_getattr:
            raise NeedsInput(
                f"`{receiver_source}` uses {', '.join(non_getattr)} by attribute name; "
                "declare a nominal capability method or adapter boundary instead of probing attributes",
                NeededInput.SOURCE_CHANGE,
            )
        if name_is_shadowed_in_scope(module_node, enclosing_func, "getattr"):
            raise NeedsInput(
                "`getattr` is shadowed in scope",
                NeededInput.SOURCE_CHANGE,
            )
        for call in calls:
            if (
                not call.attr_name.isidentifier()
                or keyword.iskeyword(call.attr_name)
                or is_dunder(call.attr_name)
            ):
                raise NeedsInput(
                    f"attribute name {call.attr_name!r} is not a plain identifier",
                    NeededInput.SOURCE_CHANGE,
                )
            if len(call.call_node.args) not in (2, 3):
                raise NeedsInput(
                    f"`getattr` call on `{receiver_source}` has unsupported arity {len(call.call_node.args)}",
                    NeededInput.PROOF,
                )

        spans = tuple(ReceiverSpan.of(file_path, call.receiver_node) for call in calls)
        inferred_map = snapshot.type_checker.receiver_types(spans)
        class_index = snapshot.overlap_class_index
        geometry = SourceTextGeometry(source_text)
        offset_replacements: list[tuple[int, int, str]] = []
        attributes: list[str] = []

        for call, span in zip(calls, spans, strict=True):
            verify_guaranteed_receiver_attribute(
                snapshot,
                class_index,
                receiver_source,
                call.attr_name,
                call.call_node.lineno,
                inferred_map.get(span),
            )
            call_offsets = geometry.node_offsets(call.call_node)
            recv_segment = geometry.segment_for_node(call.receiver_node)
            if call_offsets is None or recv_segment is None:
                raise NeedsInput(
                    f"could not locate source span for `getattr` at line {call.call_node.lineno}",
                    NeededInput.PROOF,
                )
            replacement_expr = _format_direct_attribute(
                call.receiver_node,
                recv_segment,
                call.attr_name,
            )
            offset_replacements.append(
                (call_offsets[0], call_offsets[1], replacement_expr)
            )
            attributes.append(call.attr_name)

        offset_replacements.sort(key=lambda item: (item[0], item[1]))
        for prev, nxt in itertools.pairwise(offset_replacements):
            if prev[1] > nxt[0]:
                raise NeedsInput(
                    f"nested `getattr` calls on `{receiver_source}` overlap in source span",
                    NeededInput.SOURCE_CHANGE,
                )

        replacements = tuple(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=replacement_expr,
            )
            for start, end, replacement_expr in offset_replacements
        )
        return cls(
            file_path=file_path,
            receiver_source=receiver_source,
            replacements=replacements,
            attributes=tuple(dict.fromkeys(attributes)),
        )

    def rationale(self) -> str:
        attrs = ", ".join(f".{name}" for name in self.attributes)
        return (
            f"Replace provably-present literal `getattr({self.receiver_source}, ...)` "
            f"with direct attribute access ({attrs})."
        )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.file_path])
        return (
            geometry.nominal_edit(
                file_path=self.file_path,
                replacements=self.replacements,
                rationale=rationale,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DirectAttributeAccessOperation(RepositorySourceReprovedOperation):
    """Replace provably-present literal `getattr(obj, 'attr'[, default])` with `obj.attr`."""

    operation_key_value: ClassVar[str] = "direct_attribute_access"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    receiver_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    site_lines_csv: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        try:
            parsed_lines = tuple(
                int(part.strip())
                for part in self.site_lines_csv.split(",")
                if part.strip()
            )
        except ValueError as error:
            raise NeedsInput(
                f"invalid site lines {self.site_lines_csv!r}",
                NeededInput.PROOF,
            ) from error
        proof = DirectAttributeAccessProof.proved(
            snapshot,
            self.target,
            self.receiver_source,
            parsed_lines,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class NamedAttributeFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    NamedAttributeConcept,
    ABC,
):
    """Synthesize direct-attribute access codemods for provably-present `named_attribute` probes."""

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        del findings
        _ = snapshot.type_checker

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "direct attribute access needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        match = _SUMMARY_GROUP_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not extract receiver expression from named_attribute finding summary",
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
        if enclosing is not None:
            target = SourceRewriteTarget(target_id=enclosing.target_id)
        else:
            target = SourceRewriteTarget(file_path=file_path)
        site_lines_csv = ",".join(str(line) for line in site_lines)
        try:
            proof = DirectAttributeAccessProof.proved(
                snapshot,
                target,
                receiver_source,
                site_lines,
            )
            operation = DirectAttributeAccessOperation(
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
    "DirectAttributeAccessOperation",
    "DirectAttributeAccessProof",
    "NamedAttributeFindingRecipeSynthesizer",
    "name_is_shadowed_in_scope",
    "verify_guaranteed_receiver_attribute",
)
