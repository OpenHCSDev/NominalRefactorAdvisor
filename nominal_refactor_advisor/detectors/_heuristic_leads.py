"""High-recall source leads; no inferred owner or executable migration."""

from __future__ import annotations

import ast
import inspect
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
    ModuleSyntaxIndex,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjectionFamily,
    module_import_aliases,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.models import (
    AggregateSiteCountMetrics,
    ForeignTypeSwitchMetrics,
    RefactorFinding,
    RepeatedModuleExpressionMetrics,
    SourceLocation,
)
from nominal_refactor_advisor.observation_families import (
    TypeTestModuleFamily,
    ModuleExpressionShapeFamily,
)
from nominal_refactor_advisor.observation_shapes import (
    DeclaredClassScope,
    TypeTestShape,
    ModuleExpressionShape,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import (
    SourceDesignLeadRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.repeated_literal_roster import (
    RepeatedLiteralRosterFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.repeated_module_expression import (
    RepeatedModuleExpressionFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CANDIDATE_COLLECTION_AUTHORITY,
    CompactGroupedShapeIssueDetector,
    CompactMultiModuleProjectionDetectorMixin,
    RequireAnyTargetProjectionMixin,
    CompactProjectionGroups,
    DetectorConfig,
    IssueDetector,
    PerModuleIssueDetector,
    finding_spec_template,
)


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
                ast.get_source_segment(module.source, term) or ast.unparse(term)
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
    RepeatedLiteralRosterFindingRecipeSynthesizer,
    PerModuleIssueDetector,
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


class RepeatedModuleExpressionLeadDetector(
    RequireAnyTargetProjectionMixin,
    RepeatedModuleExpressionFindingRecipeSynthesizer,
    CompactGroupedShapeIssueDetector[ModuleExpressionShape, str],
):
    """Find one module-attribute expression written out across modules."""

    module_projection_family = ModuleExpressionShapeFamily
    finding_spec = finding_spec_template(
        PatternId.SOURCE_BACKED_MODULE_EXPRESSION_LEAD,
        "Repeated module expression duplicates one owned value across sites",
        "An expression computed only from imported modules and constants, written out at several sites, restates one value each time. Hoist it to one named declaration owned by the domain concept.",
        "hoist repeated module expression to one shared declaration",
        "one maximal expression over imported-module attributes and constants at or above the configured site count across the scanned modules",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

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


class ForeignTypeSwitchDetector(
    CompactMultiModuleProjectionDetectorMixin,
    IssueDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Find type tests on one foreign module's classes across the scan.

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

    finding_spec = finding_spec_template(
        PatternId.FOREIGN_TYPE_SWITCH_LEAD,
        "Type tests on foreign classes scatter closed-set dispatch across consumers",
        "Several sites test instances against classes owned by one module outside this repository. Each site restates which of that module's classes it handles; declare one ForeignFamily or ForeignAdapter boundary and fold every consumer through it.",
        "declare one ForeignFamily or ForeignAdapter boundary and route every consumer through it",
        "type tests (isinstance/issubclass, a class pattern, type(x) is C) on classes of one foreign module at or above the configured site count across the scanned modules",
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
        findings = (
            self._finding_from_group(owner, tuple(shapes), config)
            for owner, shapes in groups.items()
        )
        return [finding for finding in findings if finding is not None]

    def _finding_from_group(
        self, owner: str, shapes: tuple[TypeTestShape, ...], config: DetectorConfig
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
            + ". Declare one ForeignFamily or ForeignAdapter boundary for these "
            "foreign types and route consumers through it instead of repeating "
            "type checks."
        ]
        misses = ForeignClassTwins.from_type_sets(type_sets).misses(type_sets)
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
            metrics=ForeignTypeSwitchMetrics(
                foreign_owner=owner,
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
class ForeignClassTwins:
    """Foreign classes sharing a base, match fields and field types.

    Twins are one shape under two names (``ast.FunctionDef`` and
    ``ast.AsyncFunctionDef``), so a type test naming one without the other is a
    likely missed case. Classes are read only from modules already imported;
    nothing is imported for analysis, and an unreadable class has no twins.
    """

    twins_by_name: Mapping[str, frozenset[str]]

    @classmethod
    def from_type_sets(cls, type_sets: Iterable[tuple[str, ...]]) -> Self:
        names_by_shape: dict[tuple[object, ...], set[str]] = defaultdict(set)
        for name in {name for type_set in type_sets for name in type_set}:
            shape = cls._shape(name)
            if shape is not None:
                names_by_shape[shape].add(name)
        return cls(
            {
                name: frozenset(names - {name})
                for names in names_by_shape.values()
                if len(names) > 1
                for name in names
            }
        )

    @staticmethod
    def _shape(qualified_name: str) -> tuple[object, ...] | None:
        module_name, _, attribute = qualified_name.rpartition(".")
        module = sys.modules.get(module_name)
        declared = None if module is None else vars(module).get(attribute)
        if not isinstance(declared, type):
            return None
        match_fields = vars(declared).get("__match_args__", ())
        if not match_fields:
            return None
        field_types = tuple(
            (field_name, repr(field_type))
            for field_name, field_type in inspect.get_annotations(declared).items()
        )
        return (declared.__bases__, match_fields, field_types)

    def misses(
        self, type_sets: Iterable[tuple[str, ...]]
    ) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
        """Each type set paired with the twins of its members that it omits."""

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