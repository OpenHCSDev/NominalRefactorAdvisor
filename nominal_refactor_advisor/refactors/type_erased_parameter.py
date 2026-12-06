"""Detect and tighten type-erased `object`/`Any` parameters narrowed by `assert isinstance(...)`."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, TypeAlias

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
)
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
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
from nominal_refactor_advisor.refactor_concepts import TypeErasedParameterConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef
_ERASED_TYPE_NAMES = frozenset({"object", "Any"})


@dataclass(frozen=True)
class TypeErasedParameterSite:
    """One `param: object|Any` narrowed at function entry by `assert isinstance(p, OwnClass)`."""

    file_path: str
    function_symbol: str
    function: FunctionNode
    param_name: str
    annotation: ast.expr
    assert_stmt: ast.Assert
    asserted_type_expr: ast.expr
    asserted_type_source: str
    resolved_class_symbol: str
    enclosing_class_symbol: str | None


def _annotation_is_erased(annotation: ast.expr | None) -> bool:
    match annotation:
        case ast.Name(id=name) if name in _ERASED_TYPE_NAMES:
            return True
        case ast.Constant(value=str() as name) if name in _ERASED_TYPE_NAMES:
            return True
    return False


def _is_dunder_name(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _function_erased_parameters(function: FunctionNode) -> dict[str, ast.arg]:
    erased: dict[str, ast.arg] = {}
    for arg in (
        *function.args.posonlyargs,
        *function.args.args,
        *function.args.kwonlyargs,
    ):
        if _annotation_is_erased(arg.annotation):
            erased[arg.arg] = arg
    return erased


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _leading_narrowing_asserts(
    function: FunctionNode,
    erased_params: dict[str, ast.arg],
) -> list[tuple[ast.arg, ast.Assert, ast.expr]]:
    """Find unconditional entry `assert isinstance(p_or_alias, ClassExpr)` statements."""

    aliases: dict[str, str] = {name: name for name in erased_params}
    rebound: set[str] = set()
    hits: list[tuple[ast.arg, ast.Assert, ast.expr]] = []
    seen_params: set[str] = set()
    for idx, stmt in enumerate(function.body):
        if idx == 0 and _is_docstring_expr(stmt):
            continue
        match stmt:
            case ast.Delete():
                continue
            case ast.Assign(
                targets=[ast.Name(id=target_name)],
                value=ast.Name(id=source_name),
            ) if source_name in erased_params and source_name not in rebound:
                if target_name not in erased_params:
                    aliases[target_name] = source_name
                continue
            case ast.Assert(
                test=ast.Call(
                    func=ast.Name(id="isinstance"),
                    args=[
                        ast.Name(id=tested),
                        (ast.Name() | ast.Attribute()) as class_expr,
                    ],
                    keywords=[],
                )
            ) if tested in aliases:
                origin = aliases[tested]
                if origin not in rebound and origin not in seen_params:
                    seen_params.add(origin)
                    hits.append((erased_params[origin], stmt, class_expr))
                continue
            case ast.Assert():
                continue
            case _:
                break
    return hits


def _ancestor_declares_method(
    class_index: CompactClassFamilyIndex,
    enclosing_class_symbol: str,
    method_name: str,
) -> bool:
    """Whether any scanned ancestor class declares `method_name` (so overriding its param type could break LSP)."""

    for ancestor_symbol in class_index.ancestor_symbols(enclosing_class_symbol):
        ancestor = class_index.classes_by_symbol.get(ancestor_symbol)
        if ancestor is not None and method_name in ancestor.method_names:
            return True
    return False


def find_type_erased_parameters_in_module(
    module: ParsedModule,
    class_index: CompactClassFamilyIndex,
    class_resolver: CompactClassReferenceResolver,
) -> list[TypeErasedParameterSite]:
    """Return every provably type-erased parameter narrowed by an own-class `assert isinstance`."""

    sites: list[TypeErasedParameterSite] = []

    def visit_block(
        statements: Sequence[ast.stmt],
        class_stack: tuple[str, ...],
        prefix: str,
    ) -> None:
        enclosing_class_symbol = (
            f"{module.module_name}.{'.'.join(class_stack)}" if class_stack else None
        )
        for stmt in statements:
            if isinstance(stmt, ast.ClassDef):
                visit_block(
                    stmt.body,
                    (*class_stack, stmt.name),
                    f"{prefix}{stmt.name}.",
                )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not _is_dunder_name(stmt.name):
                    erased = _function_erased_parameters(stmt)
                    if erased:
                        for param_arg, assert_stmt, class_expr in _leading_narrowing_asserts(
                            stmt, erased
                        ):
                            assert param_arg.annotation is not None
                            expr_source = ast.unparse(class_expr)
                            resolved = class_resolver.symbol_for(
                                module_name=module.module_name,
                                reference_parts=tuple(expr_source.split(".")),
                            )
                            if (
                                resolved is None
                                or resolved not in class_index.classes_by_symbol
                            ):
                                continue
                            sites.append(
                                TypeErasedParameterSite(
                                    file_path=module.file_path,
                                    function_symbol=f"{prefix}{stmt.name}",
                                    function=stmt,
                                    param_name=param_arg.arg,
                                    annotation=param_arg.annotation,
                                    assert_stmt=assert_stmt,
                                    asserted_type_expr=class_expr,
                                    asserted_type_source=expr_source,
                                    resolved_class_symbol=resolved,
                                    enclosing_class_symbol=enclosing_class_symbol,
                                )
                            )
                visit_block(stmt.body, class_stack, f"{prefix}{stmt.name}.")

    visit_block(module.module.body, (), "")
    return sites


def _full_line_delete_replacement(
    geometry: SourceTextGeometry,
    assert_stmt: ast.Assert,
    function: FunctionNode,
) -> SourceTextSpanReplacement:
    start, end = geometry.required_node_offsets(assert_stmt)
    line_start = geometry.source.rfind("\n", 0, start) + 1
    non_doc_stmts = [
        s for idx, s in enumerate(function.body) if not (idx == 0 and _is_docstring_expr(s))
    ]
    if len(non_doc_stmts) == 1 and non_doc_stmts[0] is assert_stmt:
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start,
            end_offset=end,
            replacement_source="pass",
        )
    line_end = geometry.source.find("\n", end)
    delete_end = line_end + 1 if line_end != -1 else end
    return SourceTextSpanReplacement.from_offsets(
        start_offset=line_start,
        end_offset=delete_end,
        replacement_source="",
    )


@dataclass(frozen=True)
class TightenTypeErasedParameterProof:
    """Source-reproved tightening of `param: object|Any` -> `param: OwnClass` and removal of `assert isinstance`."""

    site: TypeErasedParameterSite
    span_replacements: tuple[SourceTextSpanReplacement, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        param_name: str,
        assert_line: int,
    ) -> TightenTypeErasedParameterProof:
        _target_id, digest, target_node = snapshot.target_node_for_rewrite_target(target)
        file_path = digest.file_path
        parsed = snapshot.parsed_module_for_source_path(file_path)
        class_index = snapshot.compact_class_index
        class_resolver = CompactClassReferenceResolver.from_index(
            snapshot.compact_class_projections,
            class_index,
        )
        matches = [
            site
            for site in find_type_erased_parameters_in_module(
                parsed, class_index, class_resolver
            )
            if site.param_name == param_name
            and site.assert_stmt.lineno == assert_line
            and (
                not isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                or site.function.lineno == target_node.lineno
            )
        ]
        if len(matches) != 1:
            raise NeedsInput(
                f"expected one type-erased parameter `{param_name}` asserted at "
                f"{file_path}:{assert_line}, found {len(matches)}",
                NeededInput.PROOF,
            )
        site = matches[0]
        if (
            site.enclosing_class_symbol is not None
            and _ancestor_declares_method(
                class_index, site.enclosing_class_symbol, site.function.name
            )
        ):
            raise NeedsInput(
                f"`{site.function_symbol}` overrides a base method declaring `{param_name}`; "
                f"tighten the base and override signatures together to `{site.asserted_type_source}`",
                NeededInput.SOURCE_CHANGE,
            )
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
        ann_start, ann_end = geometry.required_node_offsets(site.annotation)
        ann_replacement = SourceTextSpanReplacement.from_offsets(
            start_offset=ann_start,
            end_offset=ann_end,
            replacement_source=site.asserted_type_source,
        )
        assert_replacement = _full_line_delete_replacement(
            geometry, site.assert_stmt, site.function
        )
        return cls(
            site=site,
            span_replacements=(ann_replacement, assert_replacement),
        )

    def render_edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.site.file_path])
        return (
            geometry.nominal_edit(
                file_path=self.site.file_path,
                replacements=self.span_replacements,
                rationale=rationale,
            ),
        )

    def rationale(self) -> str:
        return (
            f"Tighten `{self.site.function_symbol}` parameter `{self.site.param_name}` to "
            f"`{self.site.asserted_type_source}` and remove redundant `assert isinstance`."
        )


@dataclass(frozen=True, kw_only=True)
class TightenTypeErasedParameterOperation(RepositorySourceReprovedOperation):
    """Tighten a type-erased `object`/`Any` parameter to its asserted own class."""

    operation_key_value: ClassVar[str] = "tighten_type_erased_parameter"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    param_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    assert_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = TightenTypeErasedParameterProof.proved(
            snapshot,
            self.target,
            self.param_name,
            self.assert_line,
        )
        return proof.render_edits(snapshot, self.rationale_text(proof.rationale()))


class TypeErasedParameterFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    TypeErasedParameterConcept,
):
    """Synthesize parameter-tightening codemods for `type_erased_parameter` findings."""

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
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "type-erased parameter synthesis needs source context and signature/assert locations",
                (NeededInput.PROOF,),
            )
        param_loc = finding.evidence[0]
        assert_loc = finding.evidence[1]
        file_path = param_loc.file_path
        param_name = param_loc.symbol.rsplit(".", 1)[-1]
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            param_loc.line,
            assert_loc.line,
        )
        if enclosing is not None:
            target = SourceRewriteTarget(target_id=enclosing.target_id)
        else:
            target = SourceRewriteTarget(file_path=file_path)
        try:
            proof = TightenTypeErasedParameterProof.proved(
                snapshot,
                target,
                param_name,
                assert_loc.line,
            )
            operation = TightenTypeErasedParameterOperation(
                target=target,
                param_name=param_name,
                assert_line=assert_loc.line,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
            return self.executable_evaluation(recipe)
        except ValueError as error:
            return self.stopped_evaluation(error)


__all__ = (
    "TightenTypeErasedParameterOperation",
    "TightenTypeErasedParameterProof",
    "TypeErasedParameterFindingRecipeSynthesizer",
    "TypeErasedParameterSite",
    "find_type_erased_parameters_in_module",
)
