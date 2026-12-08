"""Derive manual concrete-subclass rosters directly from their family registry authority (MEMB-1).

When a module- or class-level collection literal (`ROSTER = (SubA, SubB, ...)`)
hand-enumerates every concrete subclass of a scanned `DeclaredFamily` or
`AutoRegisterMeta` base (all declared in the base's module so importing the base
registers every member), replace the manual tuple/list/set with the family's own
derivation (`Base.members_with(Base)` or `tuple(Base.__registry__.values())`)
and prune any now-unused imports of the listed subclasses.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry.core import AutoRegisterMeta

from nominal_refactor_advisor.ast_tools import (
    REGISTERED_TYPE_LINEAGE,
    SharedRegistryRootBase,
    statements_without_docstring,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding, RegistrationMetrics
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import LatentImplementationRosterConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.function_operations import imports_only_read_by


def is_effectively_abstract_class(
    class_index: CompactClassFamilyIndex,
    indexed_class: CompactIndexedClass,
) -> bool:
    """Whether `indexed_class` is abstract either directly (`ABC`/`@abstractmethod`/
    `declared_name=None`) or by inheriting an unimplemented `@abstractmethod` from a
    scanned ancestor."""

    if indexed_class.is_abstract:
        return True
    ancestors = class_index.ancestor_symbols(indexed_class.symbol)
    abstract_needed: set[str] = set()
    implemented: set[str] = set(indexed_class.method_names) - set(
        indexed_class.abstract_method_names
    )
    for anc_symbol in ancestors:
        anc = class_index.class_for(anc_symbol)
        if anc is None:
            continue
        abstract_needed.update(anc.abstract_method_names)
        implemented.update(set(anc.method_names) - set(anc.abstract_method_names))
    return bool(abstract_needed - implemented)


def concrete_descendants_of(
    class_index: CompactClassFamilyIndex,
    indexed_class: CompactIndexedClass,
) -> tuple[CompactIndexedClass, ...]:
    """Every scanned descendant of `indexed_class` that is not effectively abstract."""

    return tuple(
        descendant
        for symbol in class_index.descendant_symbols(indexed_class.symbol)
        if (descendant := class_index.class_for(symbol)) is not None
        if not is_effectively_abstract_class(class_index, descendant)
    )


def _single_return_roster_value(
    fn: ast.FunctionDef,
) -> ast.expr | None:
    """Return the single returned expression of a pure roster getter function/method."""

    body = statements_without_docstring(fn.body)
    match body:
        case [ast.Return(value=ast.expr() as value)]:
            return value
    return None


def _match_roster_statement(
    stmt: ast.stmt,
    expected_name: str,
    roster_line: int,
) -> tuple[ast.Assign | ast.AnnAssign | ast.FunctionDef, ast.expr] | None:
    if stmt.lineno != roster_line:
        return None
    match stmt:
        case ast.Assign(targets=[ast.Name(id=name)], value=value) if name == expected_name:
            return stmt, value
        case ast.AnnAssign(
            target=ast.Name(id=name), value=ast.expr() as value
        ) if name == expected_name:
            return stmt, value
        case ast.FunctionDef(name=name) if name == expected_name:
            returned = _single_return_roster_value(stmt)
            if returned is not None:
                return stmt, returned
    return None


def _find_roster_assignment(
    module: ast.Module,
    roster_name: str,
    roster_line: int,
) -> tuple[ast.Assign | ast.AnnAssign | ast.FunctionDef, ast.expr] | None:
    """Locate the module- or class-level assignment or single-return getter for `roster_name`."""

    if "." in roster_name:
        class_name, attr_name = roster_name.rsplit(".", 1)
        for stmt in module.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == class_name:
                for body_stmt in stmt.body:
                    matched = _match_roster_statement(body_stmt, attr_name, roster_line)
                    if matched is not None:
                        return matched
        return None

    for stmt in module.body:
        matched = _match_roster_statement(stmt, roster_name, roster_line)
        if matched is not None:
            return matched
        if isinstance(stmt, ast.ClassDef):
            for body_stmt in stmt.body:
                matched = _match_roster_statement(body_stmt, roster_name, roster_line)
                if matched is not None:
                    return matched
    return None


class _LatentRosterContainer(
    SharedRegistryRootBase, ABC, metaclass=AutoRegisterMeta
):
    """Nominal container kind for a manual concrete-subclass roster literal."""

    __registry__: ClassVar[dict[str, type[_LatentRosterContainer]]] = {}
    _registry_root = True

    @classmethod
    @abstractmethod
    def builtin_type(cls) -> type[object]:
        raise NotImplementedError

    @classmethod
    def for_call_name(cls, name: str) -> type[_LatentRosterContainer] | None:
        for member in REGISTERED_TYPE_LINEAGE.direct_registered_types(
            cls, registry_base=_LatentRosterContainer
        ):
            if member.builtin_type().__name__ == name:
                return member
        return None

    @classmethod
    def wrap(cls, tuple_expr: str, *, is_already_tuple: bool) -> str:
        del is_already_tuple
        return f"{cls.builtin_type().__name__}({tuple_expr})"

    @classmethod
    def require_order_soundness(
        cls,
        roster_name: str,
        base: ResolvedClassTarget,
        concrete: Sequence[CompactIndexedClass],
        element_symbols: Sequence[str],
    ) -> None:
        del roster_name, base, concrete, element_symbols


class _OrderedRosterContainer(_LatentRosterContainer):
    """Ordered roster container whose element order must match declaration order."""

    @classmethod
    def require_order_soundness(
        cls,
        roster_name: str,
        base: ResolvedClassTarget,
        concrete: Sequence[CompactIndexedClass],
        element_symbols: Sequence[str],
    ) -> None:
        declaration_order = [
            desc.symbol for desc in sorted(concrete, key=lambda item: item.line)
        ]
        if list(element_symbols) != declaration_order:
            raise NeedsInput(
                f"`{roster_name}` lists `{base.qualname}` subclasses in an order that differs "
                "from their declaration order in "
                f"{base.file_path}; reorder or use a set/frozenset",
                NeededInput.SOURCE_CHANGE,
            )


class _TupleRosterContainer(_OrderedRosterContainer):
    @classmethod
    def builtin_type(cls) -> type[object]:
        return tuple

    @classmethod
    def wrap(cls, tuple_expr: str, *, is_already_tuple: bool) -> str:
        return tuple_expr if is_already_tuple else f"tuple({tuple_expr})"


class _ListRosterContainer(_OrderedRosterContainer):
    @classmethod
    def builtin_type(cls) -> type[object]:
        return list


class _SetRosterContainer(_LatentRosterContainer):
    @classmethod
    def builtin_type(cls) -> type[object]:
        return set


class _FrozensetRosterContainer(_LatentRosterContainer):
    @classmethod
    def builtin_type(cls) -> type[object]:
        return frozenset


def _extract_container_elements(
    value: ast.expr,
) -> tuple[type[_LatentRosterContainer], tuple[ast.expr, ...]] | None:
    """Return `(container_type, elements)` for a tuple/list/set/frozenset literal."""

    match value:
        case ast.Tuple(elts=elts):
            return _TupleRosterContainer, tuple(elts)
        case ast.List(elts=elts):
            return _ListRosterContainer, tuple(elts)
        case ast.Set(elts=elts):
            return _SetRosterContainer, tuple(elts)
        case ast.Call(
            func=ast.Name(id=fn_name),
            args=[ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts)],
            keywords=[],
        ):
            container = _LatentRosterContainer.for_call_name(fn_name)
            if container is not None:
                return container, tuple(elts)
    return None


def _has_declared_family_authority(
    class_index: CompactClassFamilyIndex,
    base_indexed: CompactIndexedClass,
) -> bool:
    for symbol in (base_indexed.symbol, *class_index.ancestor_symbols(base_indexed.symbol)):
        cls = class_index.class_for(symbol)
        if cls is None:
            continue
        if "DeclaredFamily" in cls.declared_base_names:
            return True
    return False


def _has_own_autoregister_registry(
    class_index: CompactClassFamilyIndex,
    base: ResolvedClassTarget,
    base_indexed: CompactIndexedClass,
) -> bool:
    if "__registry__" not in base.bound_names:
        return False
    for symbol in (base_indexed.symbol, *class_index.ancestor_symbols(base_indexed.symbol)):
        cls = class_index.class_for(symbol)
        if cls is None:
            continue
        if cls.declares_autoregister_meta or "AutoRegisterMeta" in cls.metaclass_names:
            return True
    return False


@dataclass(frozen=True)
class LatentRosterDerivationProof:
    """Proof that a manual concrete-subclass roster can be derived from its family authority."""

    roster_file_path: str
    roster_name: str
    roster_line: int
    value_node: ast.expr
    base: ResolvedClassTarget
    base_symbol: str
    replacement_expr: str
    import_edits: tuple[NominalSourceEdit, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        roster_file_path: str,
        roster_name: str,
        roster_line: int,
        base_target: SourceRewriteTarget,
    ) -> LatentRosterDerivationProof:
        base = ResolvedClassTarget.from_rewrite_target(snapshot, base_target)
        base_symbol = base.required_symbol(snapshot)
        class_index = snapshot.overlap_class_index
        base_indexed = class_index.class_for(base_symbol)
        if base_indexed is None:
            raise NeedsInput(
                f"base `{base.qualname}` is not in the scanned class index",
                NeededInput.PROOF,
            )
        if "." in base.qualname:
            raise NeedsInput(
                f"base `{base.qualname}` is nested; only top-level family bases can be imported cleanly",
                NeededInput.PROOF,
            )

        roster_module = snapshot.parsed_module_for_source_path(roster_file_path)
        found = _find_roster_assignment(roster_module.module, roster_name, roster_line)
        if found is None:
            raise NeedsInput(
                f"roster assignment `{roster_name}` at {roster_file_path}:{roster_line} was not found",
                NeededInput.PROOF,
            )
        roster_stmt, value_node = found
        extracted = _extract_container_elements(value_node)
        if extracted is None:
            if isinstance(value_node, ast.Dict):
                raise NeedsInput(
                    f"`{roster_name}` is a mapping roster pairing family members with per-member values; "
                    "declare the mapped attribute on each family subclass before deriving the map",
                    NeededInput.SOURCE_CHANGE,
                )
            raise NeedsInput(
                f"`{roster_name}` is not a plain tuple/list/set/frozenset literal",
                NeededInput.OPERATION,
            )
        container, elements = extracted
        if len(elements) < 2:
            raise NeedsInput(
                f"`{roster_name}` has fewer than 2 entries",
                NeededInput.PROOF,
            )

        # Resolve each bare class reference in `elements` to its scanned class symbol.
        bindings = snapshot.module_binding_proof
        element_symbols: list[str] = []
        seen_symbols: set[str] = set()
        for element in elements:
            if not isinstance(element, (ast.Name, ast.Attribute)):
                raise NeedsInput(
                    f"`{roster_name}` contains non-class entry `{ast.unparse(element)}`; "
                    "only bare class-reference rosters can derive directly from the family",
                    NeededInput.OPERATION,
                )
            witness = bindings.reference_or_builtin_witness_at(
                roster_module, element, line=roster_line
            )
            resolved_symbol: str | None = None
            if witness is not None and witness.qualified_name in class_index.classes_by_symbol:
                resolved_symbol = witness.qualified_name
            elif isinstance(element, ast.Name):
                candidates = class_index.symbols_by_simple_name.get(element.id, ())
                if len(candidates) == 1:
                    resolved_symbol = candidates[0]
            if resolved_symbol is None:
                raise NeedsInput(
                    f"entry `{ast.unparse(element)}` in `{roster_name}` does not resolve to a unique scanned class",
                    NeededInput.PROOF,
                )
            if resolved_symbol in seen_symbols:
                raise NeedsInput(
                    f"`{roster_name}` lists `{resolved_symbol}` more than once",
                    NeededInput.SOURCE_CHANGE,
                )
            seen_symbols.add(resolved_symbol)
            element_symbols.append(resolved_symbol)

        concrete = concrete_descendants_of(class_index, base_indexed)
        concrete_by_symbol = {desc.symbol: desc for desc in concrete}
        concrete_symbols = frozenset(concrete_by_symbol)
        element_symbol_set = frozenset(element_symbols)
        if not element_symbol_set <= concrete_symbols:
            extra = sorted(element_symbol_set - concrete_symbols)
            raise NeedsInput(
                f"`{roster_name}` includes non-concrete or non-descendant member(s) of "
                f"`{base.qualname}`: {', '.join(extra)}",
                NeededInput.PROOF,
            )
        if element_symbol_set != concrete_symbols:
            missing = sorted(
                concrete_by_symbol[sym].simple_name
                for sym in (concrete_symbols - element_symbol_set)
            )
            raise NeedsInput(
                f"`{roster_name}` covers {len(element_symbols)}/{len(concrete_symbols)} concrete "
                f"`{base.qualname}` subclasses (omits {', '.join(missing[:6])}); "
                "declare a capability mixin (MEMB-2) to derive this subset",
                NeededInput.SOURCE_CHANGE,
            )

        # Closed-load soundness: all concrete subclasses must live in `base.file_path` so
        # importing `base` guarantees every member is registered when `roster_name` evaluates.
        foreign_members = sorted(
            desc.simple_name for desc in concrete if desc.file_path != base.file_path
        )
        if foreign_members:
            raise NeedsInput(
                f"concrete `{base.qualname}` subclass(es) {', '.join(foreign_members[:6])} are "
                f"declared outside {base.file_path}; cannot guarantee all members are loaded when "
                f"`{roster_name}` evaluates",
                NeededInput.SOURCE_CHANGE,
            )

        if roster_file_path == base.file_path and any(
            desc.line >= roster_line for desc in concrete
        ):
            raise NeedsInput(
                f"`{roster_name}` at line {roster_line} is evaluated before every concrete "
                f"`{base.qualname}` subclass is declared in {base.file_path}",
                NeededInput.SOURCE_CHANGE,
            )

        # Order soundness for ordered containers: verify roster order matches declaration order.
        container.require_order_soundness(roster_name, base, concrete, element_symbols)

        # Determine native derivation call from `base`'s registration authority.
        base_ref = base.qualname
        if (
            isinstance(roster_stmt, ast.FunctionDef)
            and base_ref in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(roster_stmt)
        ):
            raise NeedsInput(
                f"`{roster_name}` shadows `{base_ref}` with a parameter name",
                NeededInput.SOURCE_CHANGE,
            )
        if _has_declared_family_authority(class_index, base_indexed):
            replacement_expr = container.wrap(
                f"{base_ref}.members_with({base_ref})",
                is_already_tuple=True,
            )
        elif _has_own_autoregister_registry(class_index, base, base_indexed):
            key_attr = base_indexed.autoregister_registry_key_attr_name
            if key_attr is None or any(
                key_attr not in desc.direct_non_none_assignment_names
                for desc in concrete
            ):
                raise NeedsInput(
                    f"`{base.qualname}` uses AutoRegisterMeta without a proved registry key "
                    "on every concrete subclass",
                    NeededInput.PROOF,
                )
            replacement_expr = container.wrap(
                f"{base_ref}.__registry__.values()",
                is_already_tuple=False,
            )
        else:
            raise NeedsInput(
                f"`{base.qualname}` has no declared registration authority "
                "(`DeclaredFamily` or `AutoRegisterMeta` with its own `__registry__`)",
                NeededInput.SOURCE_CHANGE,
            )

        # Resolve import for `base_ref` in `roster_file_path` and prune now-unused subclass imports.
        import_edits: list[NominalSourceEdit] = []
        rationale = (
            f"Derive `{roster_name}` from `{base.qualname}` instead of restating "
            f"{len(element_symbols)} concrete subclass(es)."
        )
        if roster_file_path != base.file_path:
            existing = bindings.reference_or_builtin_witness_at(
                roster_module, ast.Name(id=base_ref, ctx=ast.Load()), line=roster_line
            )
            if existing is not None:
                if existing.qualified_name != base_symbol:
                    raise NeedsInput(
                        f"`{base_ref}` is bound to `{existing.qualified_name}` in "
                        f"{roster_file_path}, not `{base_symbol}`",
                        NeededInput.SOURCE_CHANGE,
                    )
            else:
                import_source = snapshot.module_import_graph.required_import_source(
                    importing_file_path=roster_file_path,
                    imported_file_path=base.file_path,
                    imported_name=base_ref,
                    bound_name=base_ref,
                )
                import_edits.append(
                    ModuleImportMutation.from_source(
                        file_path=roster_file_path,
                        import_source=import_source,
                        rationale=rationale,
                    )
                )

        for removal in imports_only_read_by(
            roster_module.module, roster_file_path, value_node
        ):
            import_edits.append(removal)

        return cls(
            roster_file_path=roster_file_path,
            roster_name=roster_name,
            roster_line=roster_line,
            value_node=value_node,
            base=base,
            base_symbol=base_symbol,
            replacement_expr=replacement_expr,
            import_edits=tuple(import_edits),
        )

    def rationale(self) -> str:
        return (
            f"Derive `{self.roster_name}` from `{self.base.qualname}` via "
            f"`{self.replacement_expr}` instead of hand-listing subclasses."
        )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.roster_file_path])
        start, end = geometry.required_node_offsets(self.value_node)
        value_edit = geometry.nominal_edit(
            file_path=self.roster_file_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=self.replacement_expr,
                ),
            ),
            rationale=rationale,
        )
        return (value_edit, *self.import_edits)


@dataclass(frozen=True, kw_only=True)
class DeriveLatentImplementationRosterOperation(RepositorySourceReprovedOperation):
    """Replace a hand-written concrete-subclass roster with its family's native derivation."""

    operation_key_value: ClassVar[str] = "derive_latent_implementation_roster"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    roster_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    roster_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    roster_line: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        try:
            parsed_line = int(self.roster_line)
        except ValueError as error:
            raise NeedsInput(
                f"invalid roster line {self.roster_line!r}",
                NeededInput.PROOF,
            ) from error
        proof = LatentRosterDerivationProof.proved(
            snapshot,
            self.roster_file_path,
            self.roster_name,
            parsed_line,
            self.target,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class LatentImplementationRosterFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    LatentImplementationRosterConcept,
):
    """Turn a 100%-coverage `latent_implementation_roster` finding into a family-derivation codemod."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if (
            context is None
            or not isinstance(finding.metrics, RegistrationMetrics)
            or len(finding.evidence) < 2
        ):
            return self.rejected_evaluation(
                "deriving a latent implementation roster needs source context, roster location, and base class location",
                (NeededInput.PROOF,),
            )
        roster_loc = finding.evidence[0]
        base_loc = finding.evidence[1]
        roster_name = finding.metrics.registry_name or roster_loc.symbol
        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        base_matches = [
            indexed
            for indexed in classes.values()
            if indexed.file_path == base_loc.file_path
            and (
                indexed.qualname == base_loc.symbol
                or indexed.simple_name == base_loc.symbol
            )
            and abs(indexed.line - base_loc.line) <= 5
        ]
        if len(base_matches) != 1:
            return self.rejected_evaluation(
                f"base class `{base_loc.symbol}` at {base_loc.file_path}:{base_loc.line} "
                "does not resolve uniquely",
                (NeededInput.PROOF,),
            )
        base_target = source_rewrite_target(base_matches[0])
        try:
            proof = LatentRosterDerivationProof.proved(
                snapshot,
                roster_loc.file_path,
                roster_name,
                roster_loc.line,
                base_target,
            )
            operation = DeriveLatentImplementationRosterOperation(
                target=base_target,
                roster_file_path=roster_loc.file_path,
                roster_name=roster_name,
                roster_line=str(roster_loc.line),
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DeriveLatentImplementationRosterOperation",
    "LatentImplementationRosterFindingRecipeSynthesizer",
    "LatentRosterDerivationProof",
    "concrete_descendants_of",
    "is_effectively_abstract_class",
)
