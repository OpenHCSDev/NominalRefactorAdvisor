"""Replace repeated collection-attribute projection properties with a single descriptor.

When a class declares two or more `@property` methods of the form
`return <container>(item.<attr> for item in self.<collection>)` over the same owned
collection, factor the shared projection mechanics into one module-level descriptor
(`_CollectionProjection`) and declare each view as one attribute binding.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_field_decoders import variadic_parameters
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.codemod_payload import (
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
    SourceTextSpan,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import MappingMetrics, RefactorFinding
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import (
    CollectionProjectionPropertyFamilyConcept,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    obsolete_import_edits,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)

_SUPPORTED_CONTAINERS: frozenset[str] = frozenset({"tuple", "list", "set", "frozenset"})
_DEFAULT_DESCRIPTOR_NAME: str = "_CollectionProjection"
_PROPERTY_ACCESSOR_ATTRS: frozenset[str] = frozenset({"fget", "fset", "fdel"})


def _descriptor_class_source(name: str) -> str:
    return (
        f"class {name}:\n"
        f'    """Derived collection view projecting one attribute from an owned collection."""\n'
        f"\n"
        f'    __slots__ = ("_collection", "_project", "_container")\n'
        f"\n"
        f"    def __init__(self, collection, project, container=tuple):\n"
        f"        self._collection = collection\n"
        f"        self._project = project\n"
        f"        self._container = container\n"
        f"\n"
        f"    def __get__(self, instance, owner=None):\n"
        f"        if instance is None:\n"
        f"            return self\n"
        f"        return self._container(self._project(item) for item in self._collection(instance))\n"
    )


def _canonical_descriptor_ast_dump(name: str) -> str:
    parsed = ast.parse(_descriptor_class_source(name)).body[0]
    return ast.dump(parsed, include_attributes=False)


def _decorated_start_offset(
    geometry: SourceTextGeometry, node: ast.FunctionDef | ast.ClassDef
) -> int:
    first_node: ast.AST = node.decorator_list[0] if node.decorator_list else node
    raw_start, _ = geometry.required_node_offsets(first_node)
    if node.decorator_list:
        at_pos = geometry.source.rfind("@", 0, raw_start)
        if at_pos >= 0:
            return at_pos
    return raw_start


def _line_start_before(source: str, offset: int) -> int:
    return source.rfind("\n", 0, offset) + 1


@dataclass(frozen=True)
class _ProjectedPropertySpec:
    """One `@property` method proved to project an attribute over `self.<collection>`."""

    node: ast.FunctionDef
    property_name: str
    collection_name: str
    projected_attr: str
    container_name: str
    start_offset: int
    end_offset: int

    def rendered_binding(self, descriptor_name: str) -> str:
        collection_fn = f"lambda owner: owner.{self.collection_name}"
        project_fn = f"lambda item: item.{self.projected_attr}"
        if self.container_name == "tuple":
            return f"{self.property_name} = {descriptor_name}({collection_fn}, {project_fn})"
        return (
            f"{self.property_name} = {descriptor_name}"
            f"({collection_fn}, {project_fn}, {self.container_name})"
        )


def _is_single_self_parameter(args: ast.arguments) -> bool:
    if args.posonlyargs or args.kwonlyargs or args.defaults:
        return False
    return len(args.args) == 1 and not variadic_parameters(args)


def _extract_projected_property(
    stmt: ast.stmt,
    geometry: SourceTextGeometry,
) -> _ProjectedPropertySpec | None:
    if not isinstance(stmt, ast.FunctionDef) or len(stmt.decorator_list) != 1:
        return None
    if ExpressionReference.decoded(stmt.decorator_list[0]).terminal_name != "property":
        return None
    if not _is_single_self_parameter(stmt.args):
        return None
    if len(stmt.body) != 1:
        return None
    self_param = stmt.args.args[0].arg
    match stmt.body[0]:
        case ast.Return(
            value=ast.Call(
                func=ast.Name(id=container_name),
                args=[
                    ast.GeneratorExp(
                        elt=ast.Attribute(value=ast.Name(id=elt_target), attr=projected_attr),
                        generators=[
                            ast.comprehension(
                                target=ast.Name(id=loop_target),
                                iter=ast.Attribute(
                                    value=ast.Name(id=iter_owner), attr=collection_name
                                ),
                                ifs=[],
                                is_async=0,
                            )
                        ],
                    )
                ],
                keywords=[],
            )
        ) if (
            container_name in _SUPPORTED_CONTAINERS
            and iter_owner == self_param
            and elt_target == loop_target
        ):
            start_offset = _decorated_start_offset(geometry, stmt)
            _, end_offset = geometry.required_node_offsets(stmt)
            return _ProjectedPropertySpec(
                node=stmt,
                property_name=stmt.name,
                collection_name=collection_name,
                projected_attr=projected_attr,
                container_name=container_name,
                start_offset=start_offset,
                end_offset=end_offset,
            )
    return None


def _has_property_accessor_override(
    class_node: ast.ClassDef, property_names: frozenset[str]
) -> bool:
    for stmt in FunctionDefinition.within(class_node.body):
        for dec in stmt.decorator_list:
            match dec:
                case ast.Attribute(value=ast.Name(id=prop_name), attr="setter" | "deleter") if (
                    prop_name in property_names
                ):
                    return True
    return False


def _choose_descriptor_name(
    module: ast.Module,
) -> tuple[str, bool]:
    """Return `(descriptor_name, needs_insertion)` for the module-level descriptor."""

    for stmt in module.body:
        if (
            isinstance(stmt, ast.ClassDef)
            and stmt.name == _DEFAULT_DESCRIPTOR_NAME
            and ast.dump(stmt, include_attributes=False)
            == _canonical_descriptor_ast_dump(_DEFAULT_DESCRIPTOR_NAME)
        ):
            return _DEFAULT_DESCRIPTOR_NAME, False

    used_names: set[str] = set()
    for node in ast.walk(module):
        match node:
            case ast.Name(id=name):
                used_names.add(name)
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                used_names.add(name)
            case ast.alias(name=name, asname=asname):
                used_names.add(asname or name.split(".", 1)[0])

    return (
        require_fresh_declaration_name(
            _DEFAULT_DESCRIPTOR_NAME,
            used_names,
            kind="descriptor class",
        ),
        True,
    )


@dataclass(frozen=True)
class CollectionProjectionDescriptorProof:
    """Proof that sibling collection-projection `@property` methods can use one descriptor."""

    target_class: ResolvedClassTarget
    collection_name: str
    properties: tuple[_ProjectedPropertySpec, ...]
    descriptor_name: str
    needs_descriptor_insertion: bool

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        collection_name: str,
    ) -> CollectionProjectionDescriptorProof:
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, target)
        if "." in target_class.qualname:
            raise NeedsInput(
                f"`{target_class.qualname}` is nested; only top-level classes support module-level projection descriptors",
                NeededInput.PROOF,
            )
        class_symbol = target_class.required_symbol(snapshot)
        source = snapshot.sources_by_file_path[target_class.file_path]
        geometry = SourceTextGeometry(source)
        parsed_module = snapshot.parsed_module_for_source_path(target_class.file_path)

        matched: list[_ProjectedPropertySpec] = []
        for stmt in target_class.node.body:
            spec = _extract_projected_property(stmt, geometry)
            if spec is not None and spec.collection_name == collection_name:
                matched.append(spec)
        if len(matched) < 2:
            raise NeedsInput(
                f"`{target_class.qualname}` has fewer than 2 pure collection-projection properties over `self.{collection_name}`",
                NeededInput.PROOF,
            )

        property_names = frozenset(spec.property_name for spec in matched)
        if len(property_names) != len(matched):
            raise NeedsInput(
                f"`{target_class.qualname}` defines duplicate collection-projection property names",
                NeededInput.SOURCE_CHANGE,
            )
        if _has_property_accessor_override(target_class.node, property_names):
            raise NeedsInput(
                f"`{target_class.qualname}` defines a setter or deleter on a collection-projection property",
                NeededInput.SOURCE_CHANGE,
            )

        # Verify container builtin names are unshadowed at module level.
        bindings = snapshot.module_binding_proof
        for spec in matched:
            witness = bindings.reference_or_builtin_witness_at(
                parsed_module,
                ast.Name(id=spec.container_name, ctx=ast.Load()),
                line=spec.node.lineno,
            )
            if witness is None or witness.qualified_name != f"builtins.{spec.container_name}":
                raise NeedsInput(
                    f"container `{spec.container_name}` is shadowed in {target_class.file_path}",
                    NeededInput.PROOF,
                )
            if SourceTextSpan(spec.start_offset, spec.end_offset).contains_comment(source):
                raise NeedsInput(
                    f"property `{target_class.qualname}.{spec.property_name}` contains inline comments",
                    NeededInput.PROOF,
                )

        # Verify no scanned subclass overrides any of the replaced properties.
        compact_index = snapshot.compact_class_index
        classes_by_symbol = compact_index.classes_by_symbol
        for desc_sym in compact_index.descendant_symbols(class_symbol):
            desc = classes_by_symbol.get(desc_sym)
            if desc is not None and not property_names.isdisjoint(desc.member_binding_names):
                raise NeedsInput(
                    f"subclass `{desc.qualname}` overrides a projected property of `{target_class.qualname}`",
                    NeededInput.PROOF,
                )

        # Verify no scanned site accesses `.fget` / `.fset` / `.fdel` on any replaced property name.
        for mod in snapshot.parsed_modules:
            if not any(accessor in mod.source for accessor in _PROPERTY_ACCESSOR_ATTRS):
                continue
            node_index = mod.fact(ModuleNodeIndex)
            for accessor in _PROPERTY_ACCESSOR_ATTRS:
                for attr_node in node_index.attributes_by_attr.get(accessor, ()):
                    match attr_node.value:
                        case ast.Attribute(attr=prop_name) if prop_name in property_names:
                            raise NeedsInput(
                                f"{mod.file_path}:{attr_node.lineno} accesses `.{prop_name}.{accessor}` directly on property descriptor",
                                NeededInput.PROOF,
                            )

        descriptor_name, needs_insertion = _choose_descriptor_name(parsed_module.module)
        return cls(
            target_class=target_class,
            collection_name=collection_name,
            properties=tuple(matched),
            descriptor_name=descriptor_name,
            needs_descriptor_insertion=needs_insertion,
        )

    def rationale(self) -> str:
        names = ", ".join(spec.property_name for spec in self.properties)
        return (
            f"Replaces repeated collection-projection properties ({names}) on "
            f"`{self.target_class.qualname}` over `self.{self.collection_name}` with "
            f"`{self.descriptor_name}` descriptors."
        )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        file_path = self.target_class.file_path
        source = snapshot.sources_by_file_path[file_path]
        geometry = SourceTextGeometry(source)

        replacements: list[SourceTextSpanReplacement] = []
        if self.needs_descriptor_insertion:
            class_start = _decorated_start_offset(geometry, self.target_class.node)
            insert_offset = _line_start_before(source, class_start)
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=insert_offset,
                    end_offset=insert_offset,
                    replacement_source=f"{_descriptor_class_source(self.descriptor_name)}\n\n",
                )
            )
        for spec in self.properties:
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=spec.start_offset,
                    end_offset=spec.end_offset,
                    replacement_source=spec.rendered_binding(self.descriptor_name),
                )
            )

        body_edit = geometry.nominal_edit(
            file_path=file_path,
            replacements=tuple(replacements),
            rationale=rationale,
        )
        import_edits = obsolete_import_edits(
            snapshot,
            file_path,
            tuple(spec.node for spec in self.properties),
            rationale,
            retained_names=frozenset(),
        )
        return (body_edit, *import_edits)


@dataclass(frozen=True, kw_only=True)
class DeriveCollectionProjectionDescriptorOperation(RepositorySourceReprovedOperation):
    """Replace sibling collection-projection `@property` methods with one reusable descriptor."""

    operation_key_value: ClassVar[str] = "derive_collection_projection_descriptor"
    collection_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = CollectionProjectionDescriptorProof.proved(
            snapshot,
            self.target,
            self.collection_name,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class CollectionProjectionPropertyFamilyFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    CollectionProjectionPropertyFamilyConcept,
):
    """Turn a `collection_projection_property_family` finding into a descriptor-derivation codemod."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "deriving a collection-projection descriptor needs source context and property evidence",
                (NeededInput.PROOF,),
            )
        if not isinstance(finding.metrics, MappingMetrics) or "." not in finding.metrics.mapping_name:
            return self.rejected_evaluation(
                "deriving a collection-projection descriptor needs class and collection mapping metrics",
                (NeededInput.PROOF,),
            )
        class_name, collection_name = finding.metrics.mapping_name.rsplit(".", 1)
        file_path = finding.evidence[0].file_path
        first_prop_line = finding.evidence[0].line
        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        matches = [
            indexed
            for indexed in classes.values()
            if indexed.file_path == file_path
            and (indexed.qualname == class_name or indexed.simple_name == class_name)
            and indexed.line <= first_prop_line
        ]
        if len(matches) != 1:
            return self.rejected_evaluation(
                f"class `{class_name}` in {file_path} does not resolve uniquely",
                (NeededInput.PROOF,),
            )
        target = source_rewrite_target(matches[0])
        try:
            proof = CollectionProjectionDescriptorProof.proved(
                snapshot,
                target,
                collection_name,
            )
            operation = DeriveCollectionProjectionDescriptorOperation(
                target=target,
                collection_name=collection_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "CollectionProjectionDescriptorProof",
    "CollectionProjectionPropertyFamilyFindingRecipeSynthesizer",
    "DeriveCollectionProjectionDescriptorOperation",
)
