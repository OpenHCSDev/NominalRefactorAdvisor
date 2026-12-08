"""Atomic orthogonal-mixin factorization for manually enumerated crossing products.

When a class hierarchy restates two or more crossing capability bundles across
its leaves (single-inheritance ancestry gap `d_down > 0`, Paper 1 Theorem 4.5),
factoring each orthogonal axis into its own named mixin and composing the
product via multiple inheritance deletes every restated copy in one proved
operation with zero outside pairs (Paper 1 Proposition 4.2, Corollary 4.12).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import keyword as keyword_module

from nominal_refactor_advisor.class_index import (
    ClassBodyDeclarationKind,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_authority_claims import (
    AstTargetAuthorityClaim,
    AuthorityClaim,
    SemanticAuthorityKind,
)
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    OptionalStringPayloadValueCodec,
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    NominalEditBatch,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix
from nominal_refactor_advisor.models import ProductAxisPick, RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.owner_candidates import (
    ModuleImportGraph,
    _PLACEHOLDER_MIXIN_DOCSTRING_RE,
    _concatenated_block_mixin_name,
)
from nominal_refactor_advisor.product_factorization import (
    CrossingGapCertificate,
    certify_crossing_gap,
)
from nominal_refactor_advisor.refactor_concepts import ClassBodyCompositionConcept
from nominal_refactor_advisor.refactors.class_overlap import (
    ComposeExistingClassOperation,
    MixinCreation,
    PrewarmSynthesizerMixin,
    changed_source_edits,
    in_order_states,
    relocation_to,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)


def _validate_axis_identity(
    mixin_name: str,
    docstring: str,
    member_names: tuple[str, ...],
) -> None:
    """Enforce domain-named orthogonal mixins (no numbered, concatenated, or placeholder picks)."""

    if (
        not mixin_name.isidentifier()
        or keyword_module.iskeyword(mixin_name)
        or (mixin_name.startswith("__") and mixin_name.endswith("__"))
    ):
        raise NeedsInput(
            f"`{mixin_name}` is not a valid non-dunder mixin class name",
            NeededInput.OWNER_PICK,
        )
    if has_numbered_declaration_suffix(mixin_name):
        raise NeedsInput(
            f"mixin name `{mixin_name}` uses a numbered suffix; choose a domain axis name",
            NeededInput.OWNER_PICK,
        )
    concat_name = _concatenated_block_mixin_name(member_names)
    if concat_name is not None and mixin_name == concat_name:
        raise NeedsInput(
            f"mixin name `{mixin_name}` concatenates attribute names; name the orthogonal "
            "domain capability instead",
            NeededInput.OWNER_PICK,
        )
    cleaned_doc = docstring.strip()
    if not cleaned_doc:
        raise NeedsInput(
            f"orthogonal mixin `{mixin_name}` needs a one-line domain `docstring`",
            NeededInput.OWNER_PICK,
        )
    if _PLACEHOLDER_MIXIN_DOCSTRING_RE.match(cleaned_doc):
        raise NeedsInput(
            f"docstring `{cleaned_doc}` for `{mixin_name}` restates field names; "
            "state the orthogonal capability it owns",
            NeededInput.OWNER_PICK,
        )


def _check_axis_package_boundaries(
    imports: ModuleImportGraph,
    mixin_name: str,
    target_module: str,
    composer_modules: Iterable[str],
) -> None:
    """Refuse an axis placement that introduces a new cross-package dependency edge."""

    for composer_module in dict.fromkeys(composer_modules):
        edge = imports.introduced_package_edge(composer_module, target_module)
        if edge is not None:
            src_pkg, dst_pkg = edge
            raise NeedsInput(
                f"placing orthogonal mixin `{mixin_name}` in `{target_module}` would "
                f"introduce cross-package edge `{src_pkg}` -> `{dst_pkg}` (via "
                f"`{composer_module}`); supply `home_module` in a shared lower package "
                "both already import",
                NeededInput.OWNER_PICK,
            )


def _apply_edits_to_snapshot(
    snapshot: CodemodSourceSnapshot,
    edits: tuple[NominalSourceEdit, ...],
) -> CodemodSourceSnapshot:
    if not edits:
        return snapshot
    simulation = snapshot.simulate_rewrites(
        NominalEditBatch(snapshot, edits).planned_rewrites
    )
    return snapshot.with_virtual_sources(simulation.rewritten_sources)


@dataclass(frozen=True, kw_only=True)
class ProductAxisGeometry(CodemodPayloadRecord):
    """Shared anchor, member block, and composing classes for one orthogonal capability axis."""

    anchor: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    member_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    composers: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )


@dataclass(frozen=True, kw_only=True)
class ProductMixinAxisSpec(ProductAxisGeometry):
    """One orthogonal capability axis factored out of a crossing class product."""

    mixin_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    home_module: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )

    def relocation_steps(
        self,
        snapshot: CodemodSourceSnapshot,
        after_create: CodemodSourceSnapshot,
        mixin_target: SourceRewriteTarget,
    ) -> tuple[tuple[RepositorySourceReprovedOperation, ...], SourceRewriteTarget]:
        """Relocate the newly declared mixin to `home_module` when placed away from the anchor."""

        if self.home_module is None:
            return (), mixin_target
        anchor_module = snapshot.parsed_module_for_source_path(
            self.anchor.file_path
        ).module_name
        if self.home_module == anchor_module:
            return (), mixin_target
        move = relocation_to(
            after_create,
            mixin_target,
            self.home_module,
            (mixin_target.qualname,),
        )
        moved_target = SourceRewriteTarget(
            file_path=move.destination_path,
            qualname=mixin_target.qualname,
        )
        return (move,), moved_target


def _apply_product_axis_step(
    snapshot: CodemodSourceSnapshot,
    axis: ProductMixinAxisSpec,
    composer_symbols: tuple[str, ...],
    recipe_id: str,
) -> CodemodSourceSnapshot:
    """Declare one orthogonal mixin, optionally relocate it to `home_module`, and compose it."""

    creation = MixinCreation.require_for_composers(
        snapshot,
        axis.anchor,
        axis.member_names,
        axis.mixin_name,
        axis.docstring,
        composer_symbols,
    )
    rationale = creation.documentation.rationale(
        f"Declare {', '.join(axis.member_names)} once on `{axis.mixin_name}`."
    )
    after_create = _apply_edits_to_snapshot(snapshot, creation.source_edits(rationale))
    qualname = ".".join((*creation.anchor.qualname.split(".")[:-1], axis.mixin_name))
    initial_target = SourceRewriteTarget(
        file_path=axis.anchor.file_path,
        qualname=qualname,
    )
    move_steps, mixin_target = axis.relocation_steps(snapshot, after_create, initial_target)
    compose_steps = tuple(
        ComposeExistingClassOperation(target=composer, owner=mixin_target)
        for composer in axis.composers
    )
    return in_order_states(
        after_create,
        (*move_steps, *compose_steps),
        f"{recipe_id}-{axis.mixin_name}",
    )[-1]


@dataclass(frozen=True)
class ProductMixinFactorizationProof:
    """Verified multi-axis MI product factorization proved on an atomic snapshot chain."""

    axes: tuple[ProductMixinAxisSpec, ...]
    gap: CrossingGapCertificate
    composer_count: int
    final_snapshot: CodemodSourceSnapshot

    @property
    def restated_declarations_deleted(self) -> int:
        return sum(
            len(axis.member_names) * (len(axis.composers) - 1)
            for axis in self.axes
        )

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        axes: Sequence[ProductMixinAxisSpec],
    ) -> ProductMixinFactorizationProof:
        axis_tuple = tuple(axes)
        if len(axis_tuple) < 2:
            raise NeedsInput(
                "product mixin factorization requires at least 2 crossing axes",
                NeededInput.PROOF,
            )
        seen_mixin_names: set[str] = set()
        seen_members: set[str] = set()
        axis_extents: dict[str, frozenset[str]] = {}
        imports = snapshot.class_overlap_verdicts.module_imports
        index = snapshot.compact_class_index
        all_composers: set[str] = set()

        for axis in axis_tuple:
            if not axis.member_names:
                raise NeedsInput(
                    f"orthogonal axis `{axis.mixin_name}` declares no members",
                    NeededInput.PROOF,
                )
            if len(axis.composers) < 2:
                raise NeedsInput(
                    f"orthogonal axis `{axis.mixin_name}` requires at least 2 composing classes",
                    NeededInput.PROOF,
                )
            _validate_axis_identity(axis.mixin_name, axis.docstring, axis.member_names)
            if axis.mixin_name in seen_mixin_names:
                raise NeedsInput(
                    f"duplicate orthogonal mixin name `{axis.mixin_name}` across axes",
                    NeededInput.OWNER_PICK,
                )
            seen_mixin_names.add(axis.mixin_name)
            overlap = seen_members & frozenset(axis.member_names)
            if overlap:
                names = ", ".join(f"`{name}`" for name in sorted(overlap))
                raise NeedsInput(
                    f"orthogonal axes share member(s) {names}; disjoint axis member sets "
                    "are required for conflict-free MI composition (Paper 1 Theorem 4.17)",
                    NeededInput.PROOF,
                )
            seen_members.update(axis.member_names)

            anchor_resolved = ResolvedClassTarget.from_rewrite_target(snapshot, axis.anchor)
            anchor_symbol = anchor_resolved.required_symbol(snapshot)
            anchor_indexed = index.classes_by_symbol.get(anchor_symbol)
            if anchor_indexed is None:
                raise NeedsInput(
                    f"anchor `{anchor_symbol}` is not in the scanned class index",
                    NeededInput.PROOF,
                )
            composer_symbols: list[str] = []
            composer_modules: list[str] = []
            for composer in axis.composers:
                resolved = ResolvedClassTarget.from_rewrite_target(snapshot, composer)
                symbol = resolved.required_symbol(snapshot)
                indexed = index.classes_by_symbol.get(symbol)
                if indexed is None:
                    raise NeedsInput(
                        f"composer `{symbol}` is not in the scanned class index",
                        NeededInput.PROOF,
                    )
                composer_symbols.append(symbol)
                composer_modules.append(indexed.module_name)
            target_module = axis.home_module or anchor_indexed.module_name
            _check_axis_package_boundaries(
                imports, axis.mixin_name, target_module, composer_modules
            )
            axis_extents[axis.mixin_name] = frozenset(composer_symbols)
            all_composers.update(composer_symbols)

        gap = certify_crossing_gap(axis_extents)
        if gap.crossing_pair_count == 0 or gap.single_parent_gap == 0:
            raise NeedsInput(
                "supplied axes are tree-shaped (single-inheritance gap d_down = 0); "
                "use single-axis `create_mixin` instead of multi-axis product factorization",
                NeededInput.PROOF,
            )

        recipe_id = "factor-product-" + "-".join(axis.mixin_name for axis in axis_tuple)
        current = snapshot
        for axis in axis_tuple:
            current = _apply_product_axis_step(
                current,
                axis,
                tuple(sorted(axis_extents[axis.mixin_name])),
                recipe_id,
            )
        return cls(
            axes=axis_tuple,
            gap=gap,
            composer_count=len(all_composers),
            final_snapshot=current,
        )

    def rationale(self) -> str:
        gap_qualifier = "exact" if self.gap.gap_is_exact else "at least"
        axis_summary = "; ".join(
            f"`{axis.mixin_name}` ({', '.join(axis.member_names)})"
            for axis in self.axes
        )
        return (
            f"Factor {len(self.axes)} orthogonal product mixins ({axis_summary}) across "
            f"{self.composer_count} classes, removing {self.restated_declarations_deleted} "
            f"restated declaration(s) and eliminating a single-parent ancestry gap of "
            f"{gap_qualifier} {self.gap.single_parent_gap} (Paper 1 Proposition 4.2, Theorem 4.5)."
        )


@dataclass(frozen=True, kw_only=True)
class FactorProductMixinsOperation(RepositorySourceReprovedOperation):
    """Factor two or more crossing restated capability axes into orthogonal mixins atomically."""

    axes: tuple[ProductMixinAxisSpec, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(ProductMixinAxisSpec)
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = ProductMixinFactorizationProof.proved(snapshot, self.axes)
        return changed_source_edits(
            snapshot,
            proof.final_snapshot,
            self.rationale_text(proof.rationale()),
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        if not self.axes:
            return ()
        snapshot = context.execution_snapshot()
        first = self.axes[0]
        composer_symbols = tuple(
            ResolvedClassTarget.from_rewrite_target(snapshot, composer).required_symbol(snapshot)
            for composer in first.composers
        )
        creation = MixinCreation.require_for_composers(
            snapshot,
            first.anchor,
            first.member_names,
            first.mixin_name,
            first.docstring,
            composer_symbols,
        )
        return (
            AstTargetAuthorityClaim.from_target(
                creation.anchor.target.target,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DiscoveredProductAxis(ProductAxisGeometry):
    """One crossing capability bundle ready for domain naming and product factorization."""

    composer_symbols: tuple[str, ...]
    has_method: bool
    recommended_home_module: str | None = None

    def hint_description(self) -> str:
        home_note = (
            f", home_module={self.recommended_home_module!r}"
            if self.recommended_home_module is not None
            else ""
        )
        return f"members={list(self.member_names)} ({len(self.composers)} classes{home_note})"


@dataclass(frozen=True)
class ProductFactorizationPlan:
    """Graph-optimized orthogonal mixin plan for one crossing class family."""

    family_base_symbol: str
    axes: tuple[DiscoveredProductAxis, ...]
    gap: CrossingGapCertificate
    crossing_class_count: int
    restated_declarations_deleted: int

    def with_picks(
        self,
        target: SourceRewriteTarget,
        picks: Mapping[tuple[str, ...], ProductAxisPick],
    ) -> FactorProductMixinsOperation:
        """Bind explicit `ProductAxisPick` choices keyed by each axis's sorted `member_names`."""

        specs: list[ProductMixinAxisSpec] = []
        for axis in self.axes:
            picked = picks.get(axis.member_names)
            if picked is None:
                members = ", ".join(axis.member_names)
                raise NeedsInput(
                    f"missing explicit `ProductAxisPick` for orthogonal axis ({members})",
                    NeededInput.OWNER_PICK,
                )
            specs.append(
                ProductMixinAxisSpec(
                    anchor=axis.anchor,
                    member_names=axis.member_names,
                    mixin_name=picked.name,
                    docstring=picked.judgement,
                    composers=axis.composers,
                    home_module=picked.home_module or axis.recommended_home_module,
                )
            )
        return FactorProductMixinsOperation(target=target, axes=tuple(specs))

    def owner_pick_hint(self, owner_name: str | None) -> str:
        axis_descriptions = "; ".join(axis.hint_description() for axis in self.axes)
        owner_note = f" for `{owner_name}`" if owner_name else ""
        return (
            f"orthogonal product factorization{owner_note} needs explicit domain "
            f"`product_axes` picks (mixin `name` and one-line `judgement`) for "
            f"{len(self.axes)} crossing axes: {axis_descriptions}"
        )


def _recommended_axis_home(
    imports: ModuleImportGraph,
    anchor_module: str,
    composer_modules: tuple[str, ...],
) -> str | None:
    """Choose a shared lower home when placing the axis beside `anchor_module` blocks."""

    needs_lower = any(
        imports.reaches(anchor_module, mod)
        or imports.introduced_external_roots(mod, anchor_module)
        or imports.introduced_package_edge(mod, anchor_module) is not None
        for mod in composer_modules
        if mod != anchor_module
    )
    if not needs_lower:
        return None
    lower = imports.shared_lower_module(composer_modules)
    if lower is None:
        return None
    return lower.module


def plan_from_bundles(
    snapshot: CodemodSourceSnapshot,
    family_base_symbol: str,
    bundles: Sequence[tuple[tuple[str, ...], tuple[str, ...], bool]],
) -> ProductFactorizationPlan | None:
    """Build a `ProductFactorizationPlan` from `(composer_symbols, member_names, has_method)` bundles."""

    index = snapshot.compact_class_index
    imports = snapshot.class_overlap_verdicts.module_imports
    extents = [frozenset(classes) for classes, _members, _has_method in bundles]
    crossing_indices: set[int] = set()
    for i, first in enumerate(extents):
        for j in range(i + 1, len(extents)):
            second = extents[j]
            shared = first & second
            if shared and not (first <= second) and not (second <= first):
                crossing_indices.add(i)
                crossing_indices.add(j)
    if len(crossing_indices) < 2:
        return None

    selected_axes: list[DiscoveredProductAxis] = []
    used_members: set[str] = set()
    axis_extents: dict[str, frozenset[str]] = {}
    membership_counts: dict[str, int] = defaultdict(int)
    restated_deleted = 0

    for idx in sorted(crossing_indices):
        class_symbols, member_names, has_method = bundles[idx]
        clean_members = tuple(sorted(name for name in member_names if name not in used_members))
        if not clean_members:
            continue
        indexed_composers: list[CompactIndexedClass] = []
        for sym in class_symbols:
            indexed = index.classes_by_symbol.get(sym)
            if indexed is not None:
                indexed_composers.append(indexed)
        if len(indexed_composers) < 2:
            continue
        indexed_composers.sort(key=lambda item: (item.file_path, item.line, item.symbol))
        anchor_indexed = indexed_composers[0]
        composer_modules = tuple(dict.fromkeys(item.module_name for item in indexed_composers))
        home_module = _recommended_axis_home(
            imports, anchor_indexed.module_name, composer_modules
        )
        axis_key = f"axis_{len(selected_axes)}"
        symbols_tuple = tuple(item.symbol for item in indexed_composers)
        axis_extents[axis_key] = frozenset(symbols_tuple)
        used_members.update(clean_members)
        for sym in symbols_tuple:
            membership_counts[sym] += 1
        restated_deleted += len(clean_members) * (len(symbols_tuple) - 1)
        selected_axes.append(
            DiscoveredProductAxis(
                anchor=source_rewrite_target(anchor_indexed),
                member_names=clean_members,
                composers=tuple(source_rewrite_target(item) for item in indexed_composers),
                composer_symbols=symbols_tuple,
                has_method=has_method,
                recommended_home_module=home_module,
            )
        )

    if len(selected_axes) < 2:
        return None
    gap = certify_crossing_gap(axis_extents)
    if gap.crossing_pair_count == 0 or gap.single_parent_gap == 0:
        return None
    crossing_class_count = sum(1 for count in membership_counts.values() if count >= 2)
    return ProductFactorizationPlan(
        family_base_symbol=family_base_symbol,
        axes=tuple(selected_axes),
        gap=gap,
        crossing_class_count=crossing_class_count,
        restated_declarations_deleted=restated_deleted,
    )


def discover_product_mixin_axes(
    snapshot: CodemodSourceSnapshot,
    family_base_symbol: str,
) -> ProductFactorizationPlan | None:
    """Discover crossing orthogonal capability axes inside `family_base_symbol`'s descendants."""

    index = snapshot.compact_class_index
    descendants = index.descendant_symbols(family_base_symbol)
    if len(descendants) < 3:
        return None
    decl_to_classes: dict[tuple[str, str], set[str]] = defaultdict(set)
    decl_is_method: dict[tuple[str, str], bool] = {}
    for sym in descendants:
        indexed = index.classes_by_symbol.get(sym)
        if indexed is None:
            continue
        for decl in indexed.body_declarations:
            if decl.name.startswith("__"):
                continue
            key = (decl.name, decl.digest)
            decl_to_classes[key].add(sym)
            decl_is_method[key] = decl.kind is ClassBodyDeclarationKind.METHOD

    extent_members: dict[frozenset[str], list[tuple[str, bool]]] = defaultdict(list)
    for key, classes in decl_to_classes.items():
        if len(classes) >= 2:
            extent_members[frozenset(classes)].append((key[0], decl_is_method[key]))

    bundles: list[tuple[tuple[str, ...], tuple[str, ...], bool]] = []
    for extent, items in extent_members.items():
        has_method = any(is_method for _name, is_method in items)
        names = tuple(sorted({name for name, _is_method in items}))
        if not has_method and len(names) < 2:
            continue
        bundles.append((tuple(sorted(extent)), names, has_method))
    bundles.sort(key=lambda item: (-len(item[0]) * len(item[1]), item[1], item[0]))
    return plan_from_bundles(snapshot, family_base_symbol, bundles)


class ManualProductEnumerationFindingRecipeSynthesizer(
    PrewarmSynthesizerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassBodyCompositionConcept,
):
    """Synthesize an atomic `factor_product_mixins` recipe for crossing capability products."""

    def _build_product_recipe(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> RefactorRecipe:
        bundles = finding.metrics.product_factorization_bundles()
        if not bundles:
            raise NeedsInput(
                "a manual product enumeration finding needs its bundles",
                NeededInput.PROOF,
            )
        snapshot = context.execution_snapshot()
        plan = plan_from_bundles(
            snapshot,
            finding.metrics.product_factorization_family_base(),
            bundles,
        )
        if plan is None:
            raise NeedsInput(
                "crossing capability bundles are no longer present in the current source",
                NeededInput.PROOF,
            )
        base_pick = finding.metrics.picked_base
        owner_name = finding.metrics.base_pick_owner_name(finding.authority_evidence)
        explicit_axes = () if base_pick is None else base_pick.explicit_product_axes()
        if not explicit_axes:
            raise NeedsInput(plan.owner_pick_hint(owner_name), NeededInput.OWNER_PICK)
        picks_by_members = {
            tuple(sorted(axis_pick.members)): axis_pick
            for axis_pick in explicit_axes
        }
        operation = plan.with_picks(plan.axes[0].anchor, picks_by_members)
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-product-mixins",
            reason=finding.summary,
        ).with_proved_operation(operation, context)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.stopped_evaluation(
                NeedsInput(
                    "a manual product enumeration finding needs source context",
                    NeededInput.PROOF,
                )
            )
        try:
            recipe = self._build_product_recipe(finding, context)
        except (NeedsInput, CodemodOperationPreflightError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DiscoveredProductAxis",
    "FactorProductMixinsOperation",
    "ManualProductEnumerationFindingRecipeSynthesizer",
    "ProductAxisGeometry",
    "ProductFactorizationPlan",
    "ProductMixinAxisSpec",
    "ProductMixinFactorizationProof",
    "certify_crossing_gap",
    "discover_product_mixin_axes",
    "plan_from_bundles",
)
