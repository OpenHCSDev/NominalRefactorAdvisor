"""High-recall source leads; no inferred owner or executable migration."""

from __future__ import annotations

import ast
import builtins
import inspect
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self, TypeVar

from nominal_refactor_advisor.ast_projection import (
    AstNameFamily,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ModuleSyntaxIndex,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjectionFamily,
    module_import_aliases,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import (
    CANDIDATE_COLLECTION_AUTHORITY,
    CompactMultiModuleProjectionDetectorMixin,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    PerModuleIssueDetector,
    RequireAnyTargetProjectionMixin,
    finding_spec_template,
)
from nominal_refactor_advisor.models import (
    AggregateSiteCountMetrics,
    ForeignTypeSwitchMetrics,
    RefactorFinding,
    RepeatedModuleExpressionMetrics,
)
from nominal_refactor_advisor.observation_families import (
    ModuleExpressionShapeFamily,
    TypeTestModuleFamily,
)
from nominal_refactor_advisor.observation_shapes import (
    DeclaredClassScope,
    ModuleExpressionShape,
    TypeTestModule,
    TypeTestShape,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import (
    SourceDesignLeadRecipeSynthesizer,
)
from nominal_refactor_advisor.semantic_algebra import UndirectedGraph, VertexIndexEdge
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.repeated_literal_roster import DeriveRepeatedLiteralRosterOperation
from nominal_refactor_advisor.refactors.repeated_literal_roster import DeriveRepeatedLiteralRosterProof
from nominal_refactor_advisor.refactors.repeated_literal_roster import ExtractRepeatedLiteralRosterOperation
from nominal_refactor_advisor.refactors.repeated_literal_roster import ExtractRepeatedLiteralRosterProof
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactor_concepts import RepeatedLiteralRosterConcept
from nominal_refactor_advisor.refactors.repeated_literal_roster import _LiteralRosterContainerKind
from nominal_refactor_advisor.refactors.repeated_literal_roster import _choose_roster_constant_name
from nominal_refactor_advisor.refactors.repeated_literal_roster import _parent_map
from nominal_refactor_advisor.refactors.repeated_literal_roster import _resolve_finding_roster
import json
from nominal_refactor_advisor.refactors.exact_key_set import matching_dataclass_authorities
from nominal_refactor_advisor.refactors.exact_key_set import matching_declared_family_authorities
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactor_concepts import RepeatedModuleExpressionConcept
from nominal_refactor_advisor.refactors.repeated_module_expression import ReuseModuleExpressionConstantOperation
from nominal_refactor_advisor.refactors.repeated_module_expression import ReuseModuleExpressionConstantProof
from nominal_refactor_advisor.refactors.repeated_module_expression import _resolve_expression_key_from_finding
from nominal_refactor_advisor.refactors.repeated_module_expression import _top_level_constant_declarations_for_expression
from nominal_refactor_advisor.detectors._base import CompactModuleProjectionDetectorMixin
from nominal_refactor_advisor.detectors._base import GroupKeyT
from nominal_refactor_advisor.detectors._base import GroupedShapeIssueDetector
from nominal_refactor_advisor.detectors._base import ShapeT

T = TypeVar("T")

# Findings list this many type sets or divergence pairs; the rest are counted.
DIVERGENCE_LISTING_LIMIT = 8

_UNAMBIGUOUS_JIT_KERNEL_DECORATORS = AstNameFamily.from_names(
    frozenset({"njit", "guvectorize", "cfunc", "stencil"})
)

_QUALIFIED_JIT_KERNEL_DECORATORS: frozenset[str] = frozenset(
    {
        "numba.jit",
        "numba.njit",
        "numba.vectorize",
        "numba.guvectorize",
        "numba.cfunc",
        "numba.stencil",
        "numba.cuda.jit",
        "triton.jit",
        "jax.jit",
        "taichi.kernel",
    }
)


class _DecoratorTargetProbe(ShallowAstNodeProbe):
    """Unwrap one `@decorator(...)` call expression to its callable target."""

    def __init__(self) -> None:
        self._target: ast.expr | None = None

    def visit_Call(self, node: ast.Call) -> None:
        self._target = node.func

    def unwrap(self, decorator: ast.expr) -> ast.expr:
        self._target = None
        self.visit(decorator)
        return decorator if self._target is None else self._target


def _resolved_decorator_name(
    decorator: ast.expr,
    import_aliases: Mapping[str, str],
) -> str:
    target = _DecoratorTargetProbe().unwrap(decorator)
    chain = ExpressionReference.decoded(target).attribute_chain
    if not chain:
        return ""
    head = import_aliases.get(chain[0], chain[0])
    return ".".join((head, *chain[1:]))


def _is_jit_kernel_decorator(
    decorator: ast.expr,
    import_aliases: Mapping[str, str],
) -> bool:
    if _UNAMBIGUOUS_JIT_KERNEL_DECORATORS.matches(decorator):
        return True
    return (
        _resolved_decorator_name(decorator, import_aliases)
        in _QUALIFIED_JIT_KERNEL_DECORATORS
    )


def _jit_kernel_function_indices(
    module: ParsedModule,
    index: ModuleSyntaxIndex,
) -> frozenset[int]:
    decorated: list[tuple[int, tuple[ast.expr, ...]]] = [
        (fn_index, tuple(fn_node.decorator_list))
        for fn_index, fn_node in (
            *index.indexed_nodes_of_type(ast.FunctionDef),
            *index.indexed_nodes_of_type(ast.AsyncFunctionDef),
        )
        if fn_node.decorator_list
    ]
    if not decorated:
        return frozenset()
    aliases = module_import_aliases(module)
    return frozenset(
        fn_index
        for fn_index, decorators in decorated
        if any(_is_jit_kernel_decorator(decorator, aliases) for decorator in decorators)
    )


class LongConditionFactoringLeadDetector(
    PerModuleIssueDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Expose original decision terms, never classify a long test as debt by length."""

    source_change_reason = (
        "trace each boolean term to its owner and fold into a named method or "
        "rule family while preserving short-circuit order and effects"
    )

    finding_spec = finding_spec_template(
        PatternId.SOURCE_BACKED_CONDITION_LEAD,
        "Long boolean decision splits an owned predicate across inline terms",
        "A long decision usually restates an owned state check, probes another object's state, or fuses independent rules into one anonymous boolean. Trace the terms to their owner and replace with a named method or rule family while preserving Python's short-circuit order and effects.",
        "collapse into an owned method or rule family once short-circuit order and effects are traced",
        "three or more direct boolean terms in one original if/while decision test",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        index = module.syntax_index
        jit_functions = _jit_kernel_function_indices(module, index)
        findings: list[RefactorFinding] = []
        for node_index, node in sorted(
            (
                *index.indexed_nodes_of_type(ast.If),
                *index.indexed_nodes_of_type(ast.While),
            )
        ):
            if jit_functions and any(
                fn_index in jit_functions
                for fn_index in index.scopes[
                    index.scope_ids[node_index]
                ].function_node_indices
            ):
                continue
            test = node.test
            if not isinstance(test, ast.BoolOp) or len(test.values) < 3:
                continue
            symbol = index.lexical_symbol(node_index)
            original_terms = tuple(
                module.source_segment(term) or ast.unparse(term)
                for term in test.values
            )
            findings.append(
                self.build_finding(
                    f"decision in {symbol} has "
                    f"{len(original_terms)} direct {'and' if isinstance(test.op, ast.And) else 'or'} "
                    f"terms in source order {original_terms}; trace the owning class "
                    "and fold into a named method or rule family while preserving "
                    "short-circuit effects.",
                    (SourceLocation(module.file_path, node.lineno, symbol),),
                )
            )
        return findings


@dataclass(frozen=True)
class RepeatedLiteralRosterMetrics(AggregateSiteCountMetrics):
    """Distinct identity of one repeated literal roster within a module."""

    module_name: str
    container_kind: str
    literals: tuple[str, ...]

    def aggregate_identity_key(self) -> str:
        return f"roster={self.module_name}:{self.container_kind}:{self.literals!r}"

    def action_key_child_subject(self) -> str | None:
        return f"{self.container_kind}:{self.literals!r}"


class RepeatedLiteralRosterLeadDetector(
    PerModuleIssueDetector,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RepeatedLiteralRosterConcept,
):
    """Find exact repeated literal containers without inferring a domain family."""

    finding_spec = finding_spec_template(
        PatternId.SOURCE_BACKED_ROSTER_LEAD,
        "Repeated literal roster duplicates membership outside its owner",
        "Identical local literal containers restate one family, capability, or schema across sites. Derive them from the owning family or hoist them to one declared constant.",
        "derive from the owning family or hoist to one shared constant",
        "two or more literal string containers of at least three values (at least two distinct) with identical values and container kind within a module",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        index = module.syntax_index
        literal_slices = {
            sub.slice
            for _sub_index, sub in index.indexed_nodes_of_type(ast.Subscript)
            if ExpressionReference.decoded(sub.value).terminal_name == "Literal"
        }
        groups: dict[tuple[str, tuple[str, ...]], list[SourceLocation]] = defaultdict(
            list
        )
        for node_index, node in sorted(
            (
                *index.indexed_nodes_of_type(ast.Set),
                *index.indexed_nodes_of_type(ast.Tuple),
                *index.indexed_nodes_of_type(ast.List),
            )
        ):
            if node in literal_slices:
                continue
            values = node.elts
            if len(values) < 2 or not all(
                isinstance(value, ast.Constant) and isinstance(value.value, str)
                for value in values
            ):
                continue
            literals = tuple(value.value for value in values)
            distinct = set(literals)
            if len(distinct) < 2:
                continue
            # A set is a membership view; tuples and lists retain source order.
            if isinstance(node, ast.Set):
                if len(distinct) != len(literals):
                    continue
                literals = tuple(sorted(literals))
            kind = type(node).__name__
            groups[(kind, literals)].append(
                SourceLocation(
                    module.file_path, node.lineno, index.lexical_symbol(node_index)
                )
            )
        findings: list[RefactorFinding] = []
        for (kind, literals), sites in groups.items():
            if len(sites) < 2:
                continue
            findings.append(
                self.build_finding(
                    f"{module.path} repeats {kind} literals {literals} at original "
                    f"source lines {tuple(site.line for site in sites)}; classify as "
                    "family, capability, schema or unrelated and collapse into one "
                    "declared owner or constant.",
                    tuple(sites),
                    metrics=RepeatedLiteralRosterMetrics(
                        site_count=len(sites),
                        module_name=module.module_name,
                        container_kind=kind,
                        literals=literals,
                    ),
                )
            )
        return findings

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "resolving a repeated literal roster needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        site_file_path = finding.evidence[0].file_path
        snapshot = context.execution_snapshot()
        module_node = snapshot.module_nodes_by_file_path.get(site_file_path)
        if module_node is None:
            return self.rejected_evaluation(
                f"source for {site_file_path} is unavailable",
                (NeededInput.PROOF,),
            )
        resolved = _resolve_finding_roster(finding, module_node)
        if resolved is None:
            return self.rejected_evaluation(
                f"repeated literal roster at {site_file_path} could not be matched uniquely in AST",
                (NeededInput.SOURCE_CHANGE,),
            )
        container_kind, literals, occurrences = resolved

        literals_json = json.dumps(list(literals))
        if container_kind == "Set":
            key_set = frozenset(literals)
            class_index = snapshot.overlap_class_index
            df_matches = matching_declared_family_authorities(
                snapshot, class_index, key_set
            )
            dc_matches = matching_dataclass_authorities(class_index, key_set)
            candidates = (
                df_matches
                if len(df_matches) == 1
                else (dc_matches if len(dc_matches) == 1 and not df_matches else ())
            )
            if candidates:
                owner = candidates[0]
                owner_target = source_rewrite_target(owner)
                try:
                    derive_proof = DeriveRepeatedLiteralRosterProof.proved(
                        snapshot,
                        site_file_path,
                        literals,
                        owner_target,
                    )
                    derive_op = DeriveRepeatedLiteralRosterOperation(
                        target=owner_target,
                        site_file_path=site_file_path,
                        literals_json=literals_json,
                    )
                    recipe = RefactorRecipe(
                        recipe_id=f"{finding.stable_id}-{derive_op.operation_key()}",
                        reason=derive_proof.rationale(),
                    ).with_proved_operation(derive_op, snapshot)
                except ValueError as error:
                    return self.stopped_evaluation(error)
                return self.executable_evaluation(recipe)

        parents = _parent_map(module_node)
        kind = _LiteralRosterContainerKind.require(container_kind)
        existing_name = kind.existing_constant_name(
            module_node, occurrences, parents, literals
        )
        constant_name = (
            existing_name
            if existing_name is not None
            else _choose_roster_constant_name(module_node, container_kind, literals)
        )
        try:
            proof = ExtractRepeatedLiteralRosterProof.proved(
                snapshot,
                site_file_path,
                container_kind,
                literals,
                constant_name,
            )
            operation = ExtractRepeatedLiteralRosterOperation(
                site_file_path=site_file_path,
                container_kind=container_kind,
                literals_json=literals_json,
                constant_name=constant_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


_EXPRESSION_KEY_TOKEN_RE = re.compile(r"(?:attr|id)='([^']+)'")


class RepeatedModuleExpressionLeadDetector(
    RequireAnyTargetProjectionMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RepeatedModuleExpressionConcept,
    CompactModuleProjectionDetectorMixin[ShapeT],
    GroupedShapeIssueDetector[ShapeT, GroupKeyT],
):
    """Find one module-attribute expression written out across modules."""

    module_projection_family = ModuleExpressionShapeFamily
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_shapes = tuple(
            shape
            for shape in scope_context.target_items_by_family.get(
                ModuleExpressionShapeFamily, ()
            )
            if isinstance(shape, ModuleExpressionShape)
        )
        if not target_shapes:
            return {}
        target_keys = frozenset(shape.expression_key for shape in target_shapes)
        token_groups = tuple(
            tuple(dict.fromkeys(_EXPRESSION_KEY_TOKEN_RE.findall(key)))
            for key in target_keys
        )
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and any(
                tokens and all(token in source for token in tokens)
                for tokens in token_groups
            ):
                req_mods.add(mod_name)
        return {ModuleExpressionShapeFamily: frozenset(req_mods)}
    finding_spec = finding_spec_template(
        PatternId.SOURCE_BACKED_MODULE_EXPRESSION_LEAD,
        "Repeated module expression duplicates one owned value across sites",
        "An expression computed only from imported modules and constants, written out at several sites, restates one value each time. Hoist it to one named declaration owned by the domain concept.",
        "hoist repeated module expression to one shared declaration",
        "one maximal expression over imported-module attributes and constants at or above the configured site count across the scanned modules",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_shapes = [
            shape
            for module in modules
            if includes_path(module.path)
            for shape in CANDIDATE_COLLECTION_AUTHORITY.typed_family_items(
                module, ModuleExpressionShapeFamily, ModuleExpressionShape
            )
        ]
        if not target_shapes:
            return []
        target_keys = frozenset(shape.expression_key for shape in target_shapes)
        token_groups = tuple(
            tuple(dict.fromkeys(_EXPRESSION_KEY_TOKEN_RE.findall(key)))
            for key in target_keys
        )
        grouped: dict[str, list[ModuleExpressionShape]] = defaultdict(list)
        for shape in target_shapes:
            grouped[shape.expression_key].append(shape)
        for module in modules:
            if includes_path(module.path):
                continue
            source = module.source
            if not any(
                tokens and all(token in source for token in tokens)
                for tokens in token_groups
            ):
                continue
            for shape in CANDIDATE_COLLECTION_AUTHORITY.typed_family_items(
                module, ModuleExpressionShapeFamily, ModuleExpressionShape
            ):
                if shape.expression_key in target_keys:
                    grouped[shape.expression_key].append(shape)
        findings = [
            finding
            for shapes in grouped.values()
            if (finding := self._finding_from_group(tuple(shapes), config)) is not None
        ]
        return self._normalize_findings(findings, config)

    def _collect_shapes(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[ModuleExpressionShape]:
        return [
            shape
            for module in modules
            for shape in CANDIDATE_COLLECTION_AUTHORITY.typed_family_items(
                module, ModuleExpressionShapeFamily, ModuleExpressionShape
            )
        ]

    def _group_key(self, shape: ModuleExpressionShape) -> str:
        return shape.expression_key

    def _finding_from_group(
        self, shapes: tuple[ModuleExpressionShape, ...], config: DetectorConfig
    ) -> RefactorFinding | None:
        if len(shapes) < config.min_repeated_module_expression_sites:
            return None
        sites = sorted(shapes, key=lambda shape: (shape.file_path, shape.lineno))
        modules = {shape.file_path for shape in sites}
        return self.build_finding(
            f"`{sites[0].expression_text}` is written out at {len(sites)} sites in "
            f"{len(modules)} module(s); declare one shared owner for this value "
            "and import it instead of repeating the expression.",
            tuple(
                SourceLocation(shape.file_path, shape.lineno, shape.symbol)
                for shape in sites
            ),
            metrics=RepeatedModuleExpressionMetrics(
                site_count=len(sites),
                expression_key=sites[0].expression_key,
                module_count=len(modules),
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "resolving a repeated module expression needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        resolved = _resolve_expression_key_from_finding(finding, snapshot)
        if resolved is None:
            return self.rejected_evaluation(
                "repeated module expression could not be matched uniquely in source AST",
                (NeededInput.SOURCE_CHANGE,),
            )
        expression_key, expression_text = resolved
        evidence_files = tuple(
            dict.fromkeys(loc.file_path for loc in finding.evidence)
        )
        declarations: list[tuple[str, str]] = []
        for file_path in sorted(snapshot.module_nodes_by_file_path):
            module_node = snapshot.module_nodes_by_file_path[file_path]
            for decl_fp, decl_name, _stmt, _val in _top_level_constant_declarations_for_expression(
                module_node, file_path, expression_key
            ):
                if len(evidence_files) == 1 or not decl_name.startswith("_"):
                    declarations.append((decl_fp, decl_name))
        if len(declarations) > 1:
            names = ", ".join(f"`{name}` ({fp})" for fp, name in declarations[:4])
            return self.rejected_evaluation(
                f"multiple top-level constants declare `{expression_text}` ({names}); "
                "pick the owning declaration",
                (NeededInput.OWNER_PICK,),
            )
        if not declarations:
            return self.rejected_evaluation(
                f"no top-level module constant owns `{expression_text}` yet; "
                "declare one constant owner for this expression",
                (NeededInput.SOURCE_CHANGE,),
            )
        owner_file_path, constant_name = declarations[0]
        try:
            proof = ReuseModuleExpressionConstantProof.proved(
                snapshot,
                owner_file_path,
                constant_name,
                expression_key,
            )
            operation = ReuseModuleExpressionConstantOperation(
                owner_file_path=owner_file_path,
                constant_name=constant_name,
                expression_key=expression_key,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    def _findings_from_compact_projections(
        self,
        projections: tuple[ShapeT, ...],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_for_shapes(projections, config)


@dataclass(frozen=True)
class ForeignTypeCohortMetrics(ForeignTypeSwitchMetrics):
    """Existing foreign-module counts, distinguished by the observed class cohort."""

    type_names: tuple[str, ...]

    def aggregate_identity_key(self) -> str:
        return f"{super().aggregate_identity_key()};types={self.type_names!r}"


class ForeignTypeSwitchDetector(
    CompactMultiModuleProjectionDetectorMixin,
    IssueDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Find evidence-connected foreign type tests, retaining unresolved questions.

    A type test is an `isinstance`/`issubclass` call, a class pattern, or
    `type(x) is C` (`type_test_shapes`); `x is C` and `x in (A, B)` never count
    here, since a foreign name is never proved a class.

    Every site counts: a module may legitimately hold exactly one decoder for a
    family, but this detector does not try to recognise decoders.
    """

    source_change_reason = (
        "decide whether these foreign type tests form a closed domain family "
        "and assign an owner in source"
    )

    module_projection_families = (
        TypeTestModuleFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        scope = DeclaredClassScope(tuple(scope_context.sources_by_mod))
        repo_roots = {
            root
            for path in scope_context.roots
            if (root := DeclaredRoot.enclosing_repo_root(path)) is not None
        }
        if not repo_roots:
            repo_roots = {
                root
                for fp in scope_context.target_file_paths
                if (root := DeclaredRoot.enclosing_repo_root(Path(fp))) is not None
            }
        owner_is_repo_local: dict[str, bool] = {}

        def _is_external_owner(owner: str) -> bool:
            if not owner:
                return False
            cached = owner_is_repo_local.get(owner)
            if cached is None:
                cached = any(
                    DeclaredRoot.module_file(root, owner) is not None
                    for root in repo_roots
                )
                owner_is_repo_local[owner] = cached
            return not cached

        target_owners: set[str] = set()
        for item in scope_context.target_items_by_family.get(TypeTestModuleFamily, ()):
            if not isinstance(item, TypeTestModule):
                continue
            for shape in item.sites:
                if len(shape.owners) == 1 and shape.is_foreign_to(scope):
                    (owner,) = shape.owners
                    if _is_external_owner(owner):
                        target_owners.add(owner)
        if not target_owners:
            return {}
        builtins_owner = builtins.__name__
        needs_builtins = builtins_owner in target_owners
        owner_tokens = sorted(
            {
                owner.partition(".")[0]
                for owner in target_owners
                if owner != builtins_owner
            }
        )
        owner_pattern = (
            re.compile(
                r"\b(?:" + "|".join(re.escape(tok) for tok in owner_tokens) + r")\b"
            )
            if owner_tokens
            else None
        )
        type_test_tokens = (
            BuiltinCallName.ISINSTANCE.value,
            BuiltinCallName.ISSUBCLASS.value,
            f"{BuiltinCallName.TYPE.value}(",
            "match ",
        )
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name in req_mods:
                continue
            if not any(tok in source for tok in type_test_tokens):
                continue
            if not needs_builtins and (
                owner_pattern is None or owner_pattern.search(source) is None
            ):
                continue
            req_mods.add(mod_name)
        return {TypeTestModuleFamily: frozenset(req_mods)}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        scope = DeclaredClassScope(tuple(m.module_name for m in modules))
        repo_roots = {
            root
            for module in modules
            if (root := DeclaredRoot.enclosing_repo_root(module.path)) is not None
        }
        owner_is_repo_local: dict[str, bool] = {}

        def _is_external_owner(owner: str) -> bool:
            if not owner:
                return False
            cached = owner_is_repo_local.get(owner)
            if cached is None:
                cached = any(
                    DeclaredRoot.module_file(root, owner) is not None
                    for root in repo_roots
                )
                owner_is_repo_local[owner] = cached
            return not cached

        groups: dict[str, list[TypeTestShape]] = defaultdict(list)
        for module in target_modules:
            for item in collect_family_items(module, TypeTestModuleFamily):
                for shape in item.sites:
                    if len(shape.owners) == 1 and shape.is_foreign_to(scope):
                        (owner,) = shape.owners
                        if _is_external_owner(owner):
                            groups[owner].append(shape)
        if not groups:
            return []
        target_owners = frozenset(groups)
        builtins_owner = builtins.__name__
        needs_builtins = builtins_owner in target_owners
        owner_tokens = sorted(
            {
                owner.partition(".")[0]
                for owner in target_owners
                if owner != builtins_owner
            }
        )
        owner_pattern = (
            re.compile(
                r"\b(?:" + "|".join(re.escape(tok) for tok in owner_tokens) + r")\b"
            )
            if owner_tokens
            else None
        )
        type_test_tokens = (
            BuiltinCallName.ISINSTANCE.value,
            BuiltinCallName.ISSUBCLASS.value,
            f"{BuiltinCallName.TYPE.value}(",
            "match ",
        )
        for module in modules:
            if includes_path(module.path):
                continue
            source = module.source
            if not any(tok in source for tok in type_test_tokens):
                continue
            if not needs_builtins and (
                owner_pattern is None or owner_pattern.search(source) is None
            ):
                continue
            for item in collect_family_items(module, TypeTestModuleFamily):
                for shape in item.sites:
                    if len(shape.owners) == 1 and shape.is_foreign_to(scope):
                        (owner,) = shape.owners
                        if owner in target_owners:
                            groups[owner].append(shape)
        findings: list[RefactorFinding] = []
        for owner, shapes in groups.items():
            relations = ForeignClassRelations.from_type_sets(
                shape.type_names for shape in shapes
            )
            for cohort in relations.groups(tuple(shapes)):
                finding = self._finding_from_group(owner, cohort, relations, config)
                if finding is not None and any(
                    includes_path(Path(loc.file_path)) for loc in finding.evidence
                ):
                    findings.append(finding)
        return self._normalize_findings(findings, config)

    finding_spec = finding_spec_template(
        PatternId.FOREIGN_TYPE_SWITCH_LEAD,
        "Foreign type tests raise a family-ownership question",
        "Several sites test related foreign classes or have unavailable class-relation evidence. Determine the admitted domain and its boundary owner before treating the tests as one closed family.",
        "trace the admitted foreign domain and its owner; closedness and migration remain OPEN",
        "foreign type tests connected by a tested class, lexical subject or known non-object ancestor; unavailable declarations remain an OPEN namespace lead",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del context
        type_test_modules = TypeTestModuleFamily.modules_in(projections_by_family)
        class_modules = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        scope = DeclaredClassScope(
            tuple(projection.module_name for projection in class_modules)
        )
        repo_roots = {
            root
            for projection in type_test_modules
            for shape in projection.sites[:1]
            if (root := DeclaredRoot.enclosing_repo_root(Path(shape.file_path)))
            is not None
        }
        groups: dict[str, list[TypeTestShape]] = defaultdict(list)
        for projection in type_test_modules:
            for shape in projection.sites:
                if len(shape.owners) == 1 and shape.is_foreign_to(scope):
                    (owner,) = shape.owners
                    if owner and not any(
                        DeclaredRoot.module_file(root, owner) is not None
                        for root in repo_roots
                    ):
                        groups[owner].append(shape)
        findings: list[RefactorFinding] = []
        for owner, shapes in groups.items():
            relations = ForeignClassRelations.from_type_sets(shape.type_names for shape in shapes)
            for cohort in relations.groups(tuple(shapes)):
                finding = self._finding_from_group(owner, cohort, relations, config)
                if finding is not None:
                    findings.append(finding)
        return findings

    def _finding_from_group(
        self, owner: str, shapes: tuple[TypeTestShape, ...],
        relations: ForeignClassRelations, config: DetectorConfig
    ) -> RefactorFinding | None:
        if len(shapes) < config.min_foreign_type_switch_sites:
            return None
        sites = sorted(shapes, key=lambda shape: (shape.file_path, shape.lineno))
        type_sets = Counter(shape.type_names for shape in sites)
        modules = {shape.file_path for shape in sites}
        lines = [
            f"{len(sites)} type tests (isinstance/issubclass, class patterns, "
            f"type(x) is C) in {len(modules)} module(s) "
            f"test classes of `{owner}`, which this repository does not "
            "declare. Type sets seen: "
            + _counted_list(
                type_sets.most_common(),
                lambda type_set: _type_set_text(type_set),
                "type sets",
            )
            + ". Closedness, the admitted domain and its boundary owner remain OPEN."
        ]
        if relations.unresolved_names:
            lines.append(
                "Class relationships are unavailable for "
                + _type_set_text(tuple(sorted(relations.unresolved_names)))
                + "; a shared module is provenance, not proof of one family."
            )
        else:
            lines.append(
                "Sites connect through an identical tested class, one lexical "
                "tested subject, or a shared declared non-object ancestor. "
                "This connection does not prove a closed family or a required migration."
            )
        misses = relations.misses(type_sets)
        if misses:
            lines.append(
                f"{sum(type_sets[type_set] for type_set, _twins in misses)} sites "
                "test a class without its same-shape twin (possible missed case): "
                + _counted_list(
                    sorted(
                        ((miss, type_sets[miss[0]]) for miss in misses),
                        key=lambda item: -item[1],
                    ),
                    lambda miss: (
                        f"{_type_set_text(miss[0])} without {_type_set_text(miss[1])}"
                    ),
                    "type sets",
                )
            )
        return self.build_finding(
            "\n".join(lines),
            tuple(
                SourceLocation(shape.file_path, shape.lineno, shape.symbol)
                for shape in sites
            ),
            metrics=ForeignTypeCohortMetrics(
                foreign_owner=owner,
                type_names=tuple(sorted({name for site in sites for name in site.type_names})),
                site_count=len(sites),
                module_count=len(modules),
            ),
        )


def _counted_list(
    entries: Sequence[tuple[T, int]], render: Callable[[T], str], noun: str
) -> str:
    """The most frequent entries with their site counts, then how many were cut."""

    shown = entries[:DIVERGENCE_LISTING_LIMIT]
    text = "; ".join(f"{render(item)} x{count}" for item, count in shown)
    hidden = len(entries) - len(shown)
    return f"{text}; and {hidden} more {noun}" if hidden else text


def _type_set_text(type_set: tuple[str, ...]) -> str:
    return "`" + " | ".join(type_set) + "`"


@dataclass(frozen=True)
class ForeignClassRelations:
    """Observed nominal relations, read only from already-loaded foreign declarations.

    A namespace is provenance, not a family. Known declarations connect through
    non-object ancestry; source sites also connect by an identical tested class
    or one lexical tested subject. Unavailable declarations keep the namespace
    question OPEN rather than certifying that its classes are unrelated.
    """

    twins_by_name: Mapping[str, frozenset[str]]
    classes_by_name: Mapping[str, type]
    unresolved_names: frozenset[str]

    @classmethod
    def from_type_sets(cls, type_sets: Iterable[tuple[str, ...]]) -> Self:
        names = {name for type_set in type_sets for name in type_set}
        classes_by_name: dict[str, type] = {}
        names_by_shape: dict[tuple[object, ...], set[str]] = defaultdict(set)
        for name in names:
            module_name, _, attribute = name.rpartition(".")
            module = sys.modules.get(module_name)
            declared = None if module is None else vars(module).get(attribute)
            if isinstance(declared, type):
                classes_by_name[name] = declared
                shape = cls._shape(declared)
                if shape is not None:
                    names_by_shape[shape].add(name)
        return cls(
            {
                name: frozenset(names - {name})
                for names in names_by_shape.values()
                if len(names) > 1
                for name in names
            },
            classes_by_name,
            frozenset(names - classes_by_name.keys()),
        )

    @staticmethod
    def _shape(declared: type) -> tuple[object, ...] | None:
        match_fields = vars(declared).get("__match_args__", ())
        if not match_fields:
            return None
        field_types = tuple(
            (field_name, repr(field_type))
            for field_name, field_type in inspect.get_annotations(declared).items()
        )
        return (declared.__bases__, match_fields, field_types)

    def _nominal_families(self) -> Mapping[int, int]:
        """Class identity components from direct bases, not expanded MROs.

        The retained class objects keep their ids live for this whole traversal;
        ids avoid invoking foreign metaclass equality or hashing.
        """
        classes: list[type] = []
        positions: dict[int, int] = {}
        for declared in self.classes_by_name.values():
            if id(declared) not in positions:
                positions[id(declared)] = len(classes)
                classes.append(declared)
        edges: set[VertexIndexEdge] = set()
        for index, declared in enumerate(classes):
            for base in declared.__bases__:
                if base is object:
                    continue
                if id(base) not in positions:
                    positions[id(base)] = len(classes)
                    classes.append(base)
                edges.add(VertexIndexEdge.from_indices(index, positions[id(base)]))
        graph = UndirectedGraph(tuple(classes), tuple(edges))
        return {
            id(declared): index
            for index, component in enumerate(graph.connected_components)
            for declared in component
        }

    def groups(self, sites: tuple[TypeTestShape, ...]) -> tuple[tuple[TypeTestShape, ...], ...]:
        """Connected evidence cohorts; unreadable relations remain an explicit lead."""
        if self.unresolved_names:
            return (sites,)
        nominal_families = self._nominal_families()
        first_by_identity: dict[object, int] = {}
        edges: set[VertexIndexEdge] = set()
        for index, site in enumerate(sites):
            identities: list[object] = list(site.type_names)
            if site.subject:
                identities.append((site.file_path, site.symbol, site.subject))
            identities.extend(
                nominal_families[id(self.classes_by_name[name])]
                for name in site.type_names
            )
            for identity in identities:
                first = first_by_identity.setdefault(identity, index)
                if first != index:
                    edges.add(VertexIndexEdge.from_indices(first, index))
        graph = UndirectedGraph(sites, tuple(edges))
        return graph.connected_components

    def misses(
        self, type_sets: Iterable[tuple[str, ...]]
    ) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
        """Each type set paired with the same-shape twins it omits."""
        return tuple(
            (type_set, missing)
            for type_set in sorted(type_sets)
            for missing in (
                sorted_tuple(
                    {
                        twin
                        for name in type_set
                        for twin in self.twins_by_name.get(name, ())
                    }
                    - set(type_set)
                ),
            )
            if missing
        )
