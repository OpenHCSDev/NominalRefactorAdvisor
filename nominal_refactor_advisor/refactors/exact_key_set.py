"""Derive exact literal key sets from their owning dataclass or `DeclaredFamily` (BOUND-3 / MEMB-1).

When an `exact_key_set` finding compares a mapping's keys against a literal set
(e.g. `set(d) == {'a', 'b', 'c'}` or `set(d) - {'a', 'b'}`), and a unique
top-level scanned authority owns that exact set of names:
- a `@dataclass` with no inherited dataclass fields whose field names equal the
  literal key set -> `{field.name for field in dataclasses.fields(Record)}` (or
  `frozenset(...)`), or
- a `DeclaredFamily` whose concrete descendants (all declared in the base's
  module for closed-load soundness) have `declared_name`s equal to the literal
  key set -> `set(Family.names())` (or `frozenset(Family.names())`).

Otherwise, report a typed `NeedsInput(..., NeededInput.SOURCE_CHANGE)` naming the
missing record or family owner so zero `exact_key_set` findings stall in
`needs_operation`.
"""

from __future__ import annotations

import ast
import re
from abc import ABC
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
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
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import ExactKeySetConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.dataclass_projection import (
    DataclassPayloadAuthorityTarget,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.latent_roster import (
    concrete_descendants_of,
)

_CAMEL_BOUNDARY_RE = re.compile(r"(?<!^)(?=[A-Z])")


def _class_def_for_indexed(
    snapshot: CodemodSourceSnapshot,
    indexed: CompactIndexedClass,
) -> ast.ClassDef | None:
    module_node = snapshot.module_nodes_by_file_path.get(indexed.file_path)
    if module_node is None:
        return None
    for node in module_node.body:
        if (
            isinstance(node, ast.ClassDef)
            and node.name == indexed.simple_name
            and abs(node.lineno - indexed.line) <= 5
        ):
            return node
    return None


def _snake_name(class_name: str, affix: str) -> str:
    stem = (
        class_name[: -len(affix)]
        if affix and class_name.endswith(affix) and len(class_name) > len(affix)
        else class_name
    )
    return _CAMEL_BOUNDARY_RE.sub("_", stem).lower()


def _declared_family_affix(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    base_indexed: CompactIndexedClass,
) -> str:
    for symbol in (base_indexed.symbol, *class_index.ancestor_symbols(base_indexed.symbol)):
        cls = class_index.class_for(symbol)
        if cls is None:
            continue
        node = _class_def_for_indexed(snapshot, cls)
        if node is None:
            continue
        for kw in node.keywords:
            if (
                kw.arg == "affix"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            ):
                return kw.value.value
    return ""


def _declared_family_member_name(
    class_node: ast.ClassDef,
    affix: str,
) -> str | None:
    for kw in class_node.keywords:
        if kw.arg == "declared_name":
            if isinstance(kw.value, ast.Constant):
                if kw.value.value is None:
                    return None
                if isinstance(kw.value.value, str):
                    return kw.value.value
            return None
    return _snake_name(class_node.name, affix)


def _has_declared_family_ancestor(
    class_index: CompactClassFamilyIndex,
    indexed: CompactIndexedClass,
) -> bool:
    for symbol in (indexed.symbol, *class_index.ancestor_symbols(indexed.symbol)):
        cls = class_index.class_for(symbol)
        if cls is not None and "DeclaredFamily" in cls.declared_base_names:
            return True
    return False


def _extract_set_literal_node(
    scope_nodes: Iterable[ast.AST],
    site_line: int,
) -> tuple[ast.expr, str, frozenset[str]] | None:
    """Return `(literal_node, container_kind, keys)` for an exact-key-set literal at `site_line`."""

    matches: list[tuple[ast.expr, str, frozenset[str]]] = []
    seen_ids: set[int] = set()

    def _inspect_candidate(expr: ast.expr) -> None:
        if id(expr) in seen_ids:
            return
        if isinstance(expr, ast.Set):
            keys = _string_constants(expr.elts)
            if keys is not None:
                seen_ids.add(id(expr))
                matches.append((expr, "set", keys))
        elif isinstance(expr, ast.Call):
            match expr:
                case ast.Call(
                    func=ast.Name(id="frozenset" | "set" as fn_name),
                    args=[ast.Set(elts=elts) | ast.Tuple(elts=elts) | ast.List(elts=elts)],
                    keywords=[],
                ):
                    keys = _string_constants(elts)
                    if keys is not None:
                        seen_ids.add(id(expr))
                        matches.append((expr, fn_name, keys))

    for node in scope_nodes:
        if not isinstance(node, (ast.Compare, ast.BinOp, ast.Call, ast.GeneratorExp)):
            continue
        if getattr(node, "lineno", None) != site_line:
            continue
        if isinstance(node, ast.Compare):
            _inspect_candidate(node.left)
            for comp in node.comparators:
                _inspect_candidate(comp)
        elif isinstance(node, ast.BinOp):
            _inspect_candidate(node.left)
            _inspect_candidate(node.right)
        elif isinstance(node, ast.Call):
            for arg in node.args:
                _inspect_candidate(arg)
        elif isinstance(node, ast.GeneratorExp):
            for gen in node.generators:
                _inspect_candidate(gen.iter)

    if len(matches) != 1:
        return None
    return matches[0]


def _string_constants(elts: Sequence[ast.expr]) -> frozenset[str] | None:
    if len(elts) < 2:
        return None
    values: list[str] = []
    for elt in elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            values.append(elt.value)
        else:
            return None
    unique = frozenset(values)
    if len(unique) < 2:
        return None
    return unique


def matching_dataclass_authorities(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    key_set: frozenset[str],
) -> tuple[CompactIndexedClass, ...]:
    matches: list[CompactIndexedClass] = []
    for indexed in class_index.classes_by_symbol.values():
        if "." in indexed.qualname:
            continue
        class_node = _class_def_for_indexed(snapshot, indexed)
        if class_node is None or not DataclassPayloadAuthorityTarget.node_is_dataclass(class_node):
            continue
        direct_fields = DataclassPayloadAuthorityTarget.field_names_for_node(class_node)
        if frozenset(direct_fields) != key_set:
            continue
        # Ensure no ancestor adds extra dataclass fields.
        has_inherited_dc_fields = False
        for anc_sym in class_index.ancestor_symbols(indexed.symbol):
            anc_cls = class_index.class_for(anc_sym)
            if anc_cls is None:
                continue
            anc_node = _class_def_for_indexed(snapshot, anc_cls)
            if (
                anc_node is not None
                and DataclassPayloadAuthorityTarget.node_is_dataclass(anc_node)
                and DataclassPayloadAuthorityTarget.field_names_for_node(anc_node)
            ):
                has_inherited_dc_fields = True
                break
        if has_inherited_dc_fields:
            continue
        matches.append(indexed)
    return tuple(sorted(matches, key=lambda c: c.symbol))


def matching_declared_family_authorities(
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    key_set: frozenset[str],
) -> tuple[CompactIndexedClass, ...]:
    matches: list[CompactIndexedClass] = []
    for indexed in class_index.classes_by_symbol.values():
        if "." in indexed.qualname:
            continue
        if not _has_declared_family_ancestor(class_index, indexed):
            continue
        descendants = concrete_descendants_of(class_index, indexed)
        if len(descendants) != len(key_set):
            continue
        # Closed-load soundness: all concrete subclasses declared in base's module.
        if any(desc.file_path != indexed.file_path for desc in descendants):
            continue
        affix = _declared_family_affix(snapshot, class_index, indexed)
        names: set[str] = set()
        valid = True
        for desc in descendants:
            desc_node = _class_def_for_indexed(snapshot, desc)
            if desc_node is None:
                valid = False
                break
            member_name = _declared_family_member_name(desc_node, affix)
            if member_name is None:
                valid = False
                break
            names.add(member_name)
        if valid and frozenset(names) == key_set:
            matches.append(indexed)
    return tuple(sorted(matches, key=lambda c: c.symbol))


def import_edit_for_symbol(
    snapshot: CodemodSourceSnapshot,
    consumer_file_path: str,
    owner: CompactIndexedClass,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    if owner.file_path == consumer_file_path:
        return ()
    if snapshot.module_import_graph.import_would_create_cycle(
        importing_file_path=consumer_file_path,
        imported_file_path=owner.file_path,
    ):
        raise NeedsInput(
            f"importing `{owner.simple_name}` from `{owner.module_name}` into "
            f"`{consumer_file_path}` would create a module cycle",
            NeededInput.SOURCE_CHANGE,
        )
    consumer_module = snapshot.module_nodes_by_file_path[consumer_file_path]
    for stmt in consumer_module.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == owner.module_name:
            for alias in stmt.names:
                if alias.name == owner.simple_name and alias.asname is None:
                    return ()
    import_source = snapshot.module_import_graph.required_import_source(
        importing_file_path=consumer_file_path,
        imported_file_path=owner.file_path,
        imported_name=owner.simple_name,
        bound_name=owner.simple_name,
    )
    return (
        ModuleImportMutation.from_source(
            file_path=consumer_file_path,
            import_source=import_source,
            rationale=rationale,
        ),
    )


def import_dataclasses_edit(
    snapshot: CodemodSourceSnapshot,
    consumer_file_path: str,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    consumer_module = snapshot.module_nodes_by_file_path[consumer_file_path]
    for stmt in consumer_module.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "dataclasses" and alias.asname is None:
                    return ()
    return (
        ModuleImportMutation.from_source(
            file_path=consumer_file_path,
            import_source="import dataclasses",
            rationale=rationale,
        ),
    )


@dataclass(frozen=True)
class ExactKeySetDerivationProof:
    """Source-reproved replacement of a literal key set by its owning authority."""

    file_path: str
    literal_node: ast.expr
    owner: CompactIndexedClass
    authority_kind: str
    replacement_expr: str
    import_edits: tuple[NominalSourceEdit, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        site_file_path: str,
        site_line: int,
        owner_target: SourceRewriteTarget,
    ) -> ExactKeySetDerivationProof:
        module_node = snapshot.module_nodes_by_file_path.get(site_file_path)
        if module_node is None or site_file_path not in snapshot.sources_by_file_path:
            raise NeedsInput(
                f"source for {site_file_path} is unavailable",
                NeededInput.PROOF,
            )
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            site_file_path,
            site_line,
            site_line,
        )
        enclosing_node = (
            snapshot.ast_target_nodes_by_id.get(enclosing.target_id)
            if enclosing is not None
            else None
        )
        scope_nodes: Iterable[ast.AST] = (
            walk_function_body_nodes(enclosing_node.body)
            if isinstance(enclosing_node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else ast.walk(module_node)
        )
        extracted = _extract_set_literal_node(scope_nodes, site_line)
        if extracted is None:
            raise NeedsInput(
                f"no unique literal set of 2+ string keys found at {site_file_path}:{site_line}",
                NeededInput.SOURCE_CHANGE,
            )
        literal_node, container_kind, key_set = extracted

        resolved_owner = ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)
        class_index = snapshot.overlap_class_index
        owner_symbol = class_index.symbol_for(
            file_path=resolved_owner.file_path,
            qualname=resolved_owner.qualname,
        )
        owner_indexed = (
            class_index.class_for(owner_symbol) if owner_symbol is not None else None
        )
        if owner_indexed is None or "." in owner_indexed.qualname:
            raise NeedsInput(
                f"authority `{resolved_owner.qualname}` is not a top-level scanned class",
                NeededInput.SOURCE_CHANGE,
            )

        # Ensure consumer doesn't shadow owner name with a different local binding.
        if isinstance(enclosing_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_names = {
                node.id
                for node in walk_function_body_nodes(enclosing_node.body)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            }
            if owner_indexed.simple_name in local_names:
                raise NeedsInput(
                    f"name `{owner_indexed.simple_name}` is shadowed locally in `{enclosing_node.name}`",
                    NeededInput.SOURCE_CHANGE,
                )

        dc_matches = matching_dataclass_authorities(snapshot, class_index, key_set)
        df_matches = matching_declared_family_authorities(snapshot, class_index, key_set)
        if owner_indexed in df_matches:
            authority_kind = "declared_family"
            replacement_expr = (
                f"frozenset({owner_indexed.simple_name}.names())"
                if container_kind == "frozenset"
                else f"set({owner_indexed.simple_name}.names())"
            )
            rationale = (
                f"Derive exact key set from `DeclaredFamily` `{owner_indexed.qualname}` "
                f"via `{replacement_expr}`."
            )
            import_edits = import_edit_for_symbol(
                snapshot, site_file_path, owner_indexed, rationale
            )
        elif owner_indexed in dc_matches:
            authority_kind = "dataclass"
            if container_kind == "frozenset":
                replacement_expr = (
                    f"frozenset(field.name for field in dataclasses.fields({owner_indexed.simple_name}))"
                )
            else:
                replacement_expr = (
                    f"{{field.name for field in dataclasses.fields({owner_indexed.simple_name})}}"
                )
            rationale = (
                f"Derive exact key set from dataclass `{owner_indexed.qualname}` "
                f"via `{replacement_expr}`."
            )
            import_edits = (
                *import_dataclasses_edit(snapshot, site_file_path, rationale),
                *import_edit_for_symbol(snapshot, site_file_path, owner_indexed, rationale),
            )
        else:
            raise NeedsInput(
                f"authority `{owner_indexed.qualname}` no longer owns exact key set {sorted(key_set)}",
                NeededInput.PROOF,
            )

        return cls(
            file_path=site_file_path,
            literal_node=literal_node,
            owner=owner_indexed,
            authority_kind=authority_kind,
            replacement_expr=replacement_expr,
            import_edits=import_edits,
        )

    def rationale(self) -> str:
        return (
            f"Derive exact key set from `{self.owner.qualname}` via `{self.replacement_expr}`."
        )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.file_path])
        start, end = geometry.required_node_offsets(self.literal_node)
        value_edit = geometry.nominal_edit(
            file_path=self.file_path,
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
class DeriveExactKeySetOperation(RepositorySourceReprovedOperation):
    """Replace an exact literal key set with its owning dataclass or `DeclaredFamily` derivation."""

    operation_key_value: ClassVar[str] = "derive_exact_key_set"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    site_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    site_line: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        try:
            parsed_line = int(self.site_line)
        except ValueError as error:
            raise NeedsInput(
                f"invalid exact-key-set line {self.site_line!r}",
                NeededInput.PROOF,
            ) from error
        proof = ExactKeySetDerivationProof.proved(
            snapshot,
            self.site_file_path,
            parsed_line,
            self.target,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class ExactKeySetFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ExactKeySetConcept,
    ABC,
):
    """Synthesize `derive_exact_key_set` recipes when a scanned dataclass or `DeclaredFamily` owns the exact key set."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "deriving an exact key set needs source context and evidence location",
                (NeededInput.PROOF,),
            )
        site_loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        module_node = snapshot.module_nodes_by_file_path.get(site_loc.file_path)
        if module_node is None:
            return self.rejected_evaluation(
                f"source for {site_loc.file_path} is unavailable",
                (NeededInput.PROOF,),
            )
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            site_loc.file_path,
            site_loc.line,
            site_loc.line,
        )
        enclosing_node = (
            snapshot.ast_target_nodes_by_id.get(enclosing.target_id)
            if enclosing is not None
            else None
        )
        scope_nodes: Iterable[ast.AST] = (
            walk_function_body_nodes(enclosing_node.body)
            if isinstance(enclosing_node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else ast.walk(module_node)
        )
        extracted = _extract_set_literal_node(scope_nodes, site_loc.line)
        if extracted is None:
            return self.rejected_evaluation(
                f"no unique literal set of 2+ string keys found at {site_loc.file_path}:{site_loc.line}; "
                "declare a record class or family for these keys",
                (NeededInput.SOURCE_CHANGE,),
            )
        _lit_node, _container_kind, key_set = extracted
        class_index = snapshot.overlap_class_index
        df_matches = matching_declared_family_authorities(snapshot, class_index, key_set)
        dc_matches = matching_dataclass_authorities(snapshot, class_index, key_set)
        candidates = df_matches if len(df_matches) == 1 else (
            dc_matches if len(dc_matches) == 1 and not df_matches else ()
        )
        if not candidates:
            all_matches = (*df_matches, *dc_matches)
            if len(all_matches) > 1:
                names = ", ".join(c.qualname for c in all_matches[:4])
                return self.rejected_evaluation(
                    f"multiple scanned authorities match key set {sorted(key_set)} ({names}); "
                    "pick the owning declaration",
                    (NeededInput.OWNER_PICK,),
                )
            return self.rejected_evaluation(
                f"no scanned dataclass or DeclaredFamily owns exact key set {sorted(key_set)}; "
                "declare a record class or family for these keys",
                (NeededInput.SOURCE_CHANGE,),
            )
        owner = candidates[0]
        owner_target = source_rewrite_target(owner)
        try:
            proof = ExactKeySetDerivationProof.proved(
                snapshot,
                site_loc.file_path,
                site_loc.line,
                owner_target,
            )
            operation = DeriveExactKeySetOperation(
                target=owner_target,
                site_file_path=site_loc.file_path,
                site_line=str(site_loc.line),
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DeriveExactKeySetOperation",
    "ExactKeySetDerivationProof",
    "ExactKeySetFindingRecipeSynthesizer",
    "import_dataclasses_edit",
    "import_edit_for_symbol",
    "matching_dataclass_authorities",
    "matching_declared_family_authorities",
)
