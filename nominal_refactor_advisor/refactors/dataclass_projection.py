from __future__ import annotations

import ast
from abc import (
    ABC,
    abstractmethod,
)
from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import (
    ClassVar,
    Generic,
    Self,
    cast,
)

from nominal_refactor_advisor.ast_field_decoders import (
    ParameterAnnotations,
    declared_annotations,
)
from nominal_refactor_advisor.refactors.function_projection_targets import (
    DictProjectionTarget,
    ProjectionTargetT,
    ResolvedFunctionProjectionTarget,
    ReturnCollectionProjectionTarget,
    ReturnFieldValue,
    ReturnKeyValueSequenceProjectionTarget,
)
from nominal_refactor_advisor.assignment_projection import (
    SingleAssignmentAndValueNameProjection,
)
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    ROOT_NAME_PROJECTION,
    walk_function_body_nodes,
)
from nominal_refactor_advisor.class_families.parsed_index import (
    ModuleClassReferenceResolver,
)
from nominal_refactor_advisor.refactors.semantic_mirror import FindingRecipeParts, MappingSemanticMirrorRecipeStrategy, RecipePartsT, SemanticMirrorImportBoundary, SemanticMirrorRecipeSeedLocations
from nominal_refactor_advisor.refactors.class_base import ClassAuthorityReferenceProof
from nominal_refactor_advisor.refactors.authority_extraction import (
    SourceDerivedAuthorityProjectionOperation,
)
from nominal_refactor_advisor.codemod import PatchTargetOperation
from nominal_refactor_advisor.codemod_authority_claims import (
    ast_target_authority_claim_from_target,
)
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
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
    SourceTextReplacement,
    SourceTextSpan,
)
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.lexical_scopes import FunctionBindingProjection
from nominal_refactor_advisor.models import (
    MappingMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.semantic_match import Maybe
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.refactors.semantic_mirror import MappingSemanticMirrorRecipeBuilder
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


@dataclass(frozen=True)
class DataclassPayloadAuthorityTarget(ResolvedClassTarget):
    """Dataclass authority that owns projected payload field names.

    Its schema is the dataclass fields its C3 MRO declares, bases first, each with
    its latest annotation: what `dataclasses.fields` reads. A record built by
    multiple inheritance of dataclass capabilities owns the fields its bases
    declare, so long as every base is in the scan; one outside it leaves the MRO
    open and the schema unread, a named refusal.
    """

    field_annotations: tuple[tuple[str, str], ...] = field(kw_only=True)

    @classmethod
    def from_digest_in(
        cls,
        context: CodemodSelectorContext,
        resolved: ResolvedClassTarget,
    ) -> Self:
        """This class with the schema its MRO declares in `context`."""

        return cls(
            **{item.name: getattr(resolved, item.name) for item in fields(ResolvedClassTarget)},
            field_annotations=cls.mro_schema(context, resolved),
        )

    @classmethod
    def mro_schema(
        cls,
        context: CodemodSelectorContext,
        resolved: ResolvedClassTarget,
    ) -> tuple[tuple[str, str], ...]:
        """Each dataclass field and the annotation its latest declaration gives it,
        in `dataclasses` order."""

        class_index = context.required_class_family_index
        fields = class_index.standard_dataclass_fields(resolved.required_symbol(context))
        if fields is None:
            raise NeedsInput(
                f"`{resolved.qualname}` has a base outside the scanned roots that may be "
                "a dataclass, so its fields are unread; add that base's source with --root",
                NeededInput.SOURCE_CHANGE,
            )
        return tuple(
            (name, ast.unparse(cls.field_annotation(class_index.classes_by_symbol[symbol].node, field.line)))
            for name, symbol, field in fields
        )

    @staticmethod
    def field_annotation(node: ast.ClassDef, line: int) -> ast.expr:
        return next(
            statement.annotation
            for statement in node.body
            if isinstance(statement, ast.AnnAssign) and statement.lineno == line
        )

    @classmethod
    def from_rewrite_target(
        cls,
        context: CodemodSelectorContext,
        target_reference: SourceRewriteTarget,
    ) -> Self:
        resolved = ResolvedClassTarget.from_rewrite_target(context, target_reference)
        if "." in resolved.qualname:
            raise NeedsInput(
                "Dataclass projection authority must be top level",
                NeededInput.SOURCE_CHANGE,
            )
        if not cls.node_is_dataclass(resolved.node):
            raise NeedsInput(
                "Dataclass projection authority must be a dataclass",
                NeededInput.SOURCE_CHANGE,
            )
        authority = cls.from_digest_in(context, resolved)
        if not authority.field_names:
            raise NeedsInput(
                "Dataclass projection authority has no fields",
                NeededInput.SOURCE_CHANGE,
            )
        return authority

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(name for name, _annotation in self.field_annotations)

    @property
    def is_dataclass(self) -> bool:
        return self.node_is_dataclass(self.node)

    @classmethod
    def node_is_dataclass(cls, node: ast.ClassDef) -> bool:
        return any(
            cls.decorator_name(decorator) == "dataclass"
            for decorator in node.decorator_list
        )

    @classmethod
    def decorator_name(cls, node: ast.expr) -> str | None:
        if isinstance(node, ast.Call):
            return cls.decorator_name(node.func)
        return ExpressionReference.decoded(node).terminal_name

    def family_defines_method(
        self,
        context: CodemodSelectorContext,
        method_name: str,
    ) -> bool:
        """Return whether this authority or an ancestor owns a method name."""

        authority_symbol = self.symbol_in(context)
        if authority_symbol is None:
            return True
        class_index = context.required_class_family_index
        return any(
            indexed_class is not None
            and any(
                isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
                and statement.name == method_name
                for statement in indexed_class.node.body
            )
            for symbol in (
                authority_symbol,
                *class_index.ancestor_symbols(authority_symbol),
            )
            for indexed_class in (class_index.class_for(symbol),)
        )

    def require_transparent_direct_construction(self) -> None:
        """Require construction whose only behavior assigns declared fields."""

        if (
            self.node.bases
            or self.node.keywords
            or len(self.node.decorator_list) != 1
            or not self.has_generated_initializer()
        ):
            raise ValueError(
                "Dataclass constructor projection requires a generated direct "
                "initializer"
            )
        behavior_changing_methods = {
            "__getattr__",
            "__getattribute__",
            "__init__",
            "__post_init__",
            "__setattr__",
        }
        if any(
            isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
            and statement.name in behavior_changing_methods
            for statement in self.node.body
        ):
            raise ValueError(
                "Dataclass constructor projection requires behavior-free field "
                "construction"
            )
        if any(
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id in self.field_names
            and isinstance(statement.value, ast.Call)
            and ExpressionReference.decoded(statement.value.func).terminal_name
            == "field"
            and self.call_keyword_bool(statement.value, "init", default=True)
            is not True
            for statement in self.node.body
        ):
            raise ValueError(
                "Dataclass constructor projection requires every authority field "
                "in the generated initializer"
            )

    def has_generated_initializer(self) -> bool:
        dataclass_decorators = tuple(
            decorator
            for decorator in self.node.decorator_list
            if self.decorator_name(decorator) == "dataclass"
        )
        if len(dataclass_decorators) != 1:
            return False
        decorator = dataclass_decorators[0]
        return not isinstance(decorator, ast.Call) or (
            self.call_keyword_bool(decorator, "init", default=True) is True
        )

    @staticmethod
    def call_keyword_bool(
        call: ast.Call,
        keyword_name: str,
        *,
        default: bool,
    ) -> bool | None:
        matches = tuple(
            keyword for keyword in call.keywords if keyword.arg == keyword_name
        )
        if not matches:
            return default
        if len(matches) != 1 or not isinstance(matches[0].value, ast.Constant):
            return None
        value = matches[0].value.value
        return value if isinstance(value, bool) else None


@dataclass(frozen=True)
class DataclassAuthorityReferenceProof:
    """Resolved dataclass authority identity at one source boundary."""

    reference: ClassAuthorityReferenceProof
    generated_import_source: str | None
    top_level_target_binding_is_nominal: bool

    target_name = AliasProperty[str]('reference.authority.name')

    resolver = AliasProperty[ModuleClassReferenceResolver]('reference.resolver')

    @classmethod
    def from_target(
        cls,
        context: CodemodSelectorContext,
        source_path: str,
        target: DataclassPayloadAuthorityTarget,
        generated_import_source: str | None,
    ) -> DataclassAuthorityReferenceProof | None:
        try:
            reference = ClassAuthorityReferenceProof.from_context(
                context,
                target,
                source_path,
            )
        except ValueError:
            return None
        return cls(
            reference=reference,
            generated_import_source=generated_import_source,
            top_level_target_binding_is_nominal=(
                cls.binds_target_nominally(
                    reference.symbol_table,
                    reference.projection_module.file_path,
                    target,
                )
            ),
        )

    def resolves(self, reference: ast.expr) -> bool:
        if (
            isinstance(reference, ast.Name)
            and reference.id in self.reference.symbol_table.top_level_names
            and not self.top_level_target_binding_is_nominal
        ):
            return False
        if self.resolver.symbol_for_reference(reference) == self.reference.authority_symbol:
            return True
        return bool(
            self.generated_import_source is not None
            and isinstance(reference, ast.Name)
            and reference.id == self.target_name
            and reference.id not in self.reference.symbol_table.available_names
        )

    @staticmethod
    def binds_target_nominally(
        symbol_table: ModuleSymbolTable,
        source_path: str,
        target: DataclassPayloadAuthorityTarget,
    ) -> bool:
        bindings = symbol_table.binding_statements(target.name)
        return bool(
            source_path == target.file_path
            and len(bindings) == 1
            and isinstance(bindings[0], ast.ClassDef)
            and bindings[0].name == target.name
        )

    def annotation_resolves(self, annotation: ast.expr) -> bool:
        reference = self.annotation_reference(annotation)
        return reference is not None and self.resolves(reference)

    @staticmethod
    def annotation_reference(annotation: ast.expr) -> ast.expr | None:
        if not (
            isinstance(annotation, ast.Constant) and isinstance(annotation.value, str)
        ):
            return annotation
        try:
            return ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None

    @classmethod
    def annotation_is_self(cls, annotation: ast.expr) -> bool:
        reference = cls.annotation_reference(annotation)
        return bool(
            (isinstance(reference, ast.Name) and reference.id == "Self")
            or (isinstance(reference, ast.Attribute) and reference.attr == "Self")
        )


@dataclass(frozen=True)
class DataclassInstanceFieldProjection:
    """Exhaustive declaration-ordered field reads from one stable instance."""

    owner_node: ast.expr

    @classmethod
    def from_field_values(
        cls,
        authority: DataclassPayloadAuthorityTarget,
        field_values: tuple[ReturnFieldValue, ...],
    ) -> DataclassInstanceFieldProjection | None:
        if tuple(field.field_name for field in field_values) != authority.field_names:
            return None
        resolved = cls.from_field_values_with_overrides(authority, field_values)
        if resolved is None:
            return None
        projection, override_values = resolved
        if override_values:
            return None
        return projection

    @classmethod
    def from_field_values_with_overrides(
        cls,
        authority: DataclassPayloadAuthorityTarget,
        field_values: tuple[ReturnFieldValue, ...],
    ) -> tuple[DataclassInstanceFieldProjection, tuple[ReturnFieldValue, ...]] | None:
        if (
            not field_values
            or len(field_values) != len(authority.field_names)
            or frozenset(field.field_name for field in field_values)
            != frozenset(authority.field_names)
        ):
            return None
        owner_nodes: list[ast.expr] = []
        override_values: list[ReturnFieldValue] = []
        for field_value in field_values:
            value_node = field_value.value_node
            if (
                isinstance(value_node, ast.Attribute)
                and value_node.attr == field_value.field_name
                and cls.is_stable_owner_path(value_node.value)
            ):
                owner_nodes.append(value_node.value)
            else:
                override_values.append(field_value)
        if not owner_nodes:
            return None
        owner_identity = ast.dump(owner_nodes[0], include_attributes=False)
        if any(
            ast.dump(owner_node, include_attributes=False) != owner_identity
            for owner_node in owner_nodes[1:]
        ):
            return None
        return cls(owner_node=owner_nodes[0]), tuple(override_values)

    @classmethod
    def is_stable_owner_path(cls, node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return True
        return isinstance(node, ast.Attribute) and cls.is_stable_owner_path(node.value)

    def owner_has_nominal_authority_type(
        self,
        context: CodemodSelectorContext,
        authority: DataclassPayloadAuthorityTarget,
        projection: ResolvedFunctionProjectionTarget,
        authority_import_source: str | None,
    ) -> bool:
        proof = DataclassAuthorityReferenceProof.from_target(
            context,
            projection.source_path,
            authority,
            authority_import_source,
        )
        if proof is None:
            return False
        if isinstance(self.owner_node, ast.Name):
            return self.name_has_nominal_authority_type(
                self.owner_node.id,
                context,
                authority,
                projection,
                proof,
            )
        if not (
            isinstance(self.owner_node, ast.Attribute)
            and isinstance(self.owner_node.value, ast.Name)
            and self.owner_node.value.id == "self"
        ):
            return False
        enclosing_class = self.enclosing_class_node(context, projection)
        return enclosing_class is not None and any(
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == self.owner_node.attr
            and proof.annotation_resolves(statement.annotation)
            for statement in enclosing_class.body
        )

    def name_has_nominal_authority_type(
        self,
        name: str,
        context: CodemodSelectorContext,
        authority: DataclassPayloadAuthorityTarget,
        projection: ResolvedFunctionProjectionTarget,
        proof: DataclassAuthorityReferenceProof,
    ) -> bool:
        if name == "self":
            return self.enclosing_class_is_authority(
                context,
                authority,
                projection,
            )
        arguments = projection.node.args
        if any(
            argument.arg == name
            and proof.annotation_resolves(argument.annotation)
            for argument in ParameterAnnotations.of(
                (
                    *arguments.posonlyargs,
                    *arguments.args,
                    *arguments.kwonlyargs,
                )
            ).annotated
        ):
            return True
        assignments = tuple(
            statement
            for statement in ast.walk(projection.node)
            if (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
                and statement.target.id == name
            )
            or (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == name
            )
        )
        if len(assignments) != 1:
            return False
        assignment = assignments[0]
        if isinstance(assignment, ast.AnnAssign):
            return proof.annotation_resolves(assignment.annotation)
        return self.call_constructs_authority(
            assignment.value,
            context,
            authority,
            projection,
            proof,
        )

    @classmethod
    def call_constructs_authority(
        cls,
        value: ast.expr,
        context: CodemodSelectorContext,
        authority: DataclassPayloadAuthorityTarget,
        projection: ResolvedFunctionProjectionTarget,
        proof: DataclassAuthorityReferenceProof,
    ) -> bool:
        if not isinstance(value, ast.Call):
            return False
        if cls.unshadowed_reference_resolves(value.func, projection, proof):
            return True
        if not isinstance(value.func, ast.Attribute):
            return False
        return cls.unshadowed_reference_resolves(
            value.func.value,
            projection,
            proof,
        ) and value.func.attr in cls.authority_factory_method_names(context, authority)

    @staticmethod
    def unshadowed_reference_resolves(
        reference: ast.expr,
        projection: ResolvedFunctionProjectionTarget,
        proof: DataclassAuthorityReferenceProof,
    ) -> bool:
        roots = ROOT_NAME_PROJECTION.root_names(reference)
        bindings = FunctionBindingProjection.from_function(projection.node)
        return roots.isdisjoint(bindings.local_names) and proof.resolves(reference)

    @classmethod
    def authority_factory_method_names(
        cls,
        context: CodemodSelectorContext,
        authority: DataclassPayloadAuthorityTarget,
    ) -> frozenset[str]:
        proof = DataclassAuthorityReferenceProof.from_target(
            context,
            authority.file_path,
            authority,
            None,
        )
        if proof is None:
            return frozenset()
        return frozenset(
            statement.name
            for statement in authority.node.body
            if isinstance(
                statement, ast.FunctionDef | ast.AsyncFunctionDef
            )
            and any(
                (
                    ExpressionReference.decoded(
                        decorator
                    ).terminal_name
                    == "classmethod"
                    for decorator in statement.decorator_list
                )
            )
            for declared_annotation in declared_annotations(
                statement
            )
            if proof.annotation_is_self(declared_annotation)
            or proof.annotation_resolves(declared_annotation)
        )

    @classmethod
    def enclosing_class_is_authority(
        cls,
        context: CodemodSelectorContext,
        authority: DataclassPayloadAuthorityTarget,
        projection: ResolvedFunctionProjectionTarget,
    ) -> bool:
        enclosing_class = cls.enclosing_class_node(context, projection)
        if enclosing_class is None or projection.owner_qualname is None:
            return False
        class_symbol = context.required_class_family_index.symbol_for(
            file_path=projection.source_path,
            qualname=projection.owner_qualname,
        )
        authority_symbol = authority.symbol_in(context)
        return (
            class_symbol is not None
            and authority_symbol is not None
            and (
                class_symbol == authority_symbol
                or authority_symbol
                in context.required_class_family_index.ancestor_symbols(class_symbol)
            )
        )

    @staticmethod
    def enclosing_class_node(
        context: CodemodSelectorContext,
        projection: ResolvedFunctionProjectionTarget,
    ) -> ast.ClassDef | None:
        if projection.owner_qualname is None:
            return None
        target_ids = SourceIndexTargetSelector(
            node_kinds=(AstTargetNodeKind.CLASS,),
            file_paths=(projection.source_path,),
            qualnames=(projection.owner_qualname,),
        ).target_ids(context)
        if len(target_ids) != 1:
            return None
        node = context.ast_target_nodes_by_id.get(target_ids[0])
        return node if isinstance(node, ast.ClassDef) else None


@dataclass(frozen=True)
class DataclassInstanceFieldRunProjection:
    """One contiguous exhaustive dict run read from a nominal instance."""

    instance: DataclassInstanceFieldProjection
    first_key_node: ast.expr
    last_value_node: ast.expr
    dict_node: ast.Dict
    override_entries: tuple[tuple[ast.expr | None, ast.expr], ...] = ()
    leading_entries: tuple[tuple[ast.expr | None, ast.expr], ...] = ()
    comprehension_prefix: ClassVar[str] = "**"

    def replacement_span(self, geometry: SourceTextGeometry) -> SourceTextSpan | None:
        first = geometry.node_offsets(self.first_key_node)
        last = geometry.node_offsets(self.last_value_node)
        if first is None or last is None:
            return None
        return SourceTextSpan(start_offset=first[0], end_offset=last[1])

    @classmethod
    def from_targets(
        cls,
        authority: DataclassPayloadAuthorityTarget,
        projection: DictProjectionTarget,
    ) -> DataclassInstanceFieldRunProjection | None:
        resolved = DataclassInstanceFieldProjection.from_field_values_with_overrides(
            authority,
            projection.field_values,
        )
        if resolved is None:
            return None
        instance, override_values = resolved
        selected_value_ids = frozenset(
            id(field.value_node) for field in projection.field_values
        )
        override_value_ids = frozenset(
            id(field.value_node) for field in override_values
        )
        matched_indices = tuple(
            index
            for index, value_node in enumerate(projection.dict_node.values)
            if id(value_node) in selected_value_ids
        )
        if not matched_indices:
            return None
        is_contiguous = matched_indices == tuple(
            range(matched_indices[0], matched_indices[-1] + 1)
        )
        first_key_node = projection.dict_node.keys[matched_indices[0]]
        if not isinstance(first_key_node, ast.expr):
            return None
        if not is_contiguous:
            matched_index_set = frozenset(matched_indices)
            leading_entries: list[tuple[ast.expr | None, ast.expr]] = []
            trailing_entries: list[tuple[ast.expr | None, ast.expr]] = []
            for index, (key_node, value_node) in enumerate(
                zip(projection.dict_node.keys, projection.dict_node.values, strict=True)
            ):
                if key_node is None:
                    if index < matched_indices[0]:
                        leading_entries.append((None, value_node))
                        continue
                    if index > matched_indices[-1]:
                        trailing_entries.append((None, value_node))
                        continue
                    return None
                if (
                    index not in matched_index_set
                    or id(value_node) in override_value_ids
                ):
                    trailing_entries.append((key_node, value_node))
            return ReorderedDataclassPayloadProjection(
                instance=instance,
                first_key_node=first_key_node,
                last_value_node=projection.dict_node.values[matched_indices[-1]],
                dict_node=projection.dict_node,
                override_entries=tuple(trailing_entries),
                leading_entries=tuple(leading_entries),
            )
        override_entries: list[tuple[ast.expr, ast.expr]] = []
        for index in matched_indices:
            value_node = projection.dict_node.values[index]
            if id(value_node) not in override_value_ids:
                continue
            key_node = projection.dict_node.keys[index]
            if not isinstance(key_node, ast.expr):
                return None
            override_entries.append((key_node, value_node))
        projection_type = (
            WholeDataclassPayloadProjection
            if not override_entries
            and len(projection.field_values) == len(projection.dict_node.values)
            else cls
        )
        return projection_type(
            instance=instance,
            first_key_node=first_key_node,
            last_value_node=projection.dict_node.values[matched_indices[-1]],
            dict_node=projection.dict_node,
            override_entries=tuple(override_entries),
        )

    def render_replacement_source(
        self,
        geometry: SourceTextGeometry,
        authority: DataclassPayloadAuthorityTarget,
        dataclasses_reference: DataclassesModuleReference,
        owner_source: str,
    ) -> str | None:
        indentation = " " * self.first_key_node.col_offset
        return self._render_entries(
            geometry,
            authority,
            dataclasses_reference,
            owner_source,
            indentation,
        )

    def _render_entries(
        self,
        geometry: SourceTextGeometry,
        authority: DataclassPayloadAuthorityTarget,
        dataclasses_reference: DataclassesModuleReference,
        owner_source: str,
        indentation: str,
    ) -> str | None:
        continuation_indentation = f"{indentation}    "
        nested_indentation = f"{continuation_indentation}    "
        replacement_source = (
            f"{self.comprehension_prefix}{{\n"
            f"{continuation_indentation}field.name: getattr(\n"
            f"{nested_indentation}{owner_source},\n"
            f"{nested_indentation}field.name,\n"
            f"{continuation_indentation})\n"
            f"{continuation_indentation}for field in "
            f"{dataclasses_reference.expression}.fields(\n"
            f"{nested_indentation}{authority.name}\n"
            f"{continuation_indentation})\n"
            f"{indentation}}}"
        )
        parts: list[str] = []
        if self.leading_entries:
            for idx, (key_node, value_node) in enumerate(self.leading_entries):
                value_source = geometry.segment_for_node(value_node)
                if value_source is None:
                    return None
                prefix = "" if idx == 0 else indentation
                if key_node is None:
                    parts.append(f"{prefix}**{value_source}")
                else:
                    key_source = geometry.segment_for_node(key_node)
                    if key_source is None:
                        return None
                    parts.append(f"{prefix}{key_source}: {value_source}")
            parts.append(f"{indentation}{replacement_source}")
        else:
            parts.append(replacement_source)
        if self.override_entries:
            for key_node, value_node in self.override_entries:
                value_source = geometry.segment_for_node(value_node)
                if value_source is None:
                    return None
                if key_node is None:
                    parts.append(f"{indentation}**{value_source}")
                else:
                    key_source = geometry.segment_for_node(key_node)
                    if key_source is None:
                        return None
                    parts.append(f"{indentation}{key_source}: {value_source}")
        return ",\n".join(parts)


@dataclass(frozen=True)
class WholeDataclassPayloadProjection(DataclassInstanceFieldRunProjection):
    """An exhaustive payload owns the entire dict expression, without a merge."""

    comprehension_prefix: ClassVar[str] = ""

    def replacement_span(self, geometry: SourceTextGeometry) -> SourceTextSpan | None:
        offsets = geometry.node_offsets(self.dict_node)
        if offsets is None:
            return None
        return SourceTextSpan(start_offset=offsets[0], end_offset=offsets[1])


@dataclass(frozen=True)
class ReorderedDataclassPayloadProjection(WholeDataclassPayloadProjection):
    """Non-contiguous exhaustive dict projection rebuilt as one whole dict literal."""

    comprehension_prefix: ClassVar[str] = "**"

    def render_replacement_source(
        self,
        geometry: SourceTextGeometry,
        authority: DataclassPayloadAuthorityTarget,
        dataclasses_reference: DataclassesModuleReference,
        owner_source: str,
    ) -> str | None:
        offsets = geometry.node_offsets(self.dict_node)
        if offsets is None:
            return None
        line_start = geometry.source.rfind("\n", 0, offsets[0]) + 1
        line_prefix = geometry.source[line_start : offsets[0]]
        leading_spaces = len(line_prefix) - len(line_prefix.lstrip(" "))
        outer_indent = " " * leading_spaces
        entry_indent = f"{outer_indent}    "
        body = self._render_entries(
            geometry,
            authority,
            dataclasses_reference,
            owner_source,
            entry_indent,
        )
        if body is None:
            return None
        return f"{{\n{entry_indent}{body},\n{outer_indent}}}"


@dataclass(frozen=True)
class DataclassKeyValueElementRunProjection:
    """One contiguous exhaustive pair run read from a nominal instance."""

    instance: DataclassInstanceFieldProjection
    first_element_node: ast.Tuple | ast.List
    last_element_node: ast.Tuple | ast.List

    @classmethod
    def from_targets(
        cls,
        authority: DataclassPayloadAuthorityTarget,
        projection: ReturnKeyValueSequenceProjectionTarget,
    ) -> DataclassKeyValueElementRunProjection | None:
        instance = DataclassInstanceFieldProjection.from_field_values(
            authority,
            projection.field_values,
        )
        if instance is None:
            return None
        selected_element_ids = frozenset(
            id(field.element_node) for field in projection.field_values
        )
        matched_indices = tuple(
            index
            for index, element in enumerate(projection.sequence_node.elts)
            if id(element) in selected_element_ids
        )
        if not matched_indices or matched_indices != tuple(
            range(matched_indices[0], matched_indices[-1] + 1)
        ):
            return None
        first_element = projection.sequence_node.elts[matched_indices[0]]
        last_element = projection.sequence_node.elts[matched_indices[-1]]
        if not isinstance(first_element, ast.Tuple | ast.List) or not isinstance(
            last_element,
            ast.Tuple | ast.List,
        ):
            return None
        return cls(
            instance=instance,
            first_element_node=first_element,
            last_element_node=last_element,
        )


@dataclass(frozen=True)
class DataclassFieldNameCollectionProjectionTarget(ResolvedFunctionProjectionTarget):
    """One local collection that exhaustively names dataclass fields."""

    collection_node: ast.Tuple | ast.List

    @classmethod
    def candidates_from_function(
        cls,
        function: ResolvedFunctionProjectionTarget,
        authority: DataclassPayloadAuthorityTarget,
        *,
        context: CodemodSelectorContext | None = None,
        authority_import_source: str | None = None,
    ) -> tuple[DataclassFieldNameCollectionProjectionTarget, ...]:
        candidates: list[DataclassFieldNameCollectionProjectionTarget] = []
        for statement in walk_function_body_nodes(function.node.body):
            collection = cls.statement_collection(statement)
            if collection is None:
                continue
            if cls.string_elements(collection) == authority.field_names:
                candidates.append(
                    cls(
                        source_path=function.source_path,
                        function_qualname=function.function_qualname,
                        target=function.target,
                        node=function.node,
                        collection_node=collection,
                    )
                )
                continue
            if context is not None:
                pair_candidate = (
                    DataclassFieldNameValuePairsProjectionTarget.from_collection(
                        context=context,
                        function=function,
                        authority=authority,
                        collection=collection,
                        authority_import_source=authority_import_source,
                    )
                )
                if pair_candidate is not None:
                    candidates.append(pair_candidate)
        return tuple(candidates)

    @staticmethod
    def statement_collection(statement: ast.AST) -> ast.Tuple | ast.List | None:
        if isinstance(statement, ast.For) and isinstance(
            statement.iter, ast.Tuple | ast.List
        ):
            return statement.iter
        pair = SingleAssignmentAndValueNameProjection(statement).pair
        if pair is not None and isinstance(pair[1], ast.Tuple | ast.List):
            return pair[1]
        return None

    @classmethod
    def from_binding_location(
        cls,
        context: CodemodSelectorContext,
        *,
        source_path: str,
        binding_name: str,
        line: int,
        field_names: frozenset[str],
    ) -> DataclassFieldNameCollectionProjectionTarget | None:
        function = ResolvedFunctionProjectionTarget.from_source_line(
            context,
            source_path=source_path,
            line=line,
        )
        if function is None:
            return None
        targets: list[DataclassFieldNameCollectionProjectionTarget] = []
        for statement in ast.walk(function.node):
            for collection in cls.bound_collection(statement, binding_name, line):
                if (
                    len(collection.elts) == len(field_names)
                    and frozenset(cls.string_elements(collection)) == field_names
                ):
                    targets.append(
                        cls(
                            source_path=function.source_path,
                            function_qualname=function.function_qualname,
                            target=function.target,
                            node=function.node,
                            collection_node=collection,
                        )
                    )
                    continue
                pair_names = (
                    DataclassFieldNameValuePairsProjectionTarget.pair_field_names(
                        collection
                    )
                )
                if (
                    pair_names is not None
                    and len(pair_names) == len(field_names)
                    and frozenset(pair_names) == field_names
                ):
                    targets.append(
                        DataclassFieldNameValuePairsProjectionTarget(
                            source_path=function.source_path,
                            function_qualname=function.function_qualname,
                            target=function.target,
                            node=function.node,
                            collection_node=collection,
                            owner_source="",
                        )
                    )
        if len(targets) != 1:
            return None
        return targets[0]

    @staticmethod
    def bound_collection(
        statement: ast.AST,
        binding_name: str,
        line: int,
    ) -> tuple[ast.Tuple | ast.List, ...]:
        if not isinstance(statement, ast.stmt) or statement.lineno != line:
            return ()
        if isinstance(statement, ast.For) and isinstance(
            statement.iter, ast.Tuple | ast.List
        ):
            return (statement.iter,)
        pair = SingleAssignmentAndValueNameProjection(statement).pair
        if (
            pair is None
            or pair[0] != binding_name
            or not isinstance(pair[1], ast.Tuple | ast.List)
        ):
            return ()
        return (pair[1],)

    @staticmethod
    def string_elements(collection: ast.Tuple | ast.List) -> tuple[str, ...]:
        if not all(
            isinstance(element, ast.Constant) and isinstance(element.value, str)
            for element in collection.elts
        ):
            return ()
        return tuple(
            cast(str, cast(ast.Constant, element).value) for element in collection.elts
        )

    def derived_source(
        self,
        dataclasses_reference: DataclassesModuleReference,
        authority: DataclassPayloadAuthorityTarget,
    ) -> str:
        field_projection = (
            f"field.name for field in {dataclasses_reference.expression}.fields("
            f"{authority.name})"
        )
        if isinstance(self.collection_node, ast.Tuple):
            return f"tuple({field_projection})"
        return f"[{field_projection}]"

    @property
    def field_names(self) -> tuple[str, ...]:
        return self.string_elements(self.collection_node)


@dataclass(frozen=True)
class DataclassFieldNameValuePairsProjectionTarget(
    DataclassFieldNameCollectionProjectionTarget
):
    """One local sequence of `(field_name, owner.<field_name>)` pairs over every dataclass field."""

    owner_source: str

    @staticmethod
    def pair_elements(
        collection: ast.Tuple | ast.List,
    ) -> tuple[tuple[str, ast.expr], ...] | None:
        if not collection.elts:
            return None
        pairs: list[tuple[str, ast.expr]] = []
        for element in collection.elts:
            match element:
                case ast.Tuple(
                    elts=[
                        ast.Constant(value=field_name),
                        ast.Attribute(value=owner_node, attr=attr_name),
                    ]
                ) if (
                    isinstance(field_name, str)
                    and attr_name == field_name
                    and DataclassInstanceFieldProjection.is_stable_owner_path(
                        owner_node
                    )
                ):
                    pairs.append((field_name, owner_node))
                case _:
                    return None
        first_owner = ast.dump(pairs[0][1], include_attributes=False)
        if any(
            ast.dump(owner_node, include_attributes=False) != first_owner
            for _, owner_node in pairs[1:]
        ):
            return None
        return tuple(pairs)

    @classmethod
    def pair_field_names(
        cls,
        collection: ast.Tuple | ast.List,
    ) -> tuple[str, ...] | None:
        pairs = cls.pair_elements(collection)
        if pairs is None:
            return None
        return tuple(field_name for field_name, _ in pairs)

    @classmethod
    def from_collection(
        cls,
        *,
        context: CodemodSelectorContext,
        function: ResolvedFunctionProjectionTarget,
        authority: DataclassPayloadAuthorityTarget,
        collection: ast.Tuple | ast.List,
        authority_import_source: str | None,
    ) -> DataclassFieldNameValuePairsProjectionTarget | None:
        pairs = cls.pair_elements(collection)
        if pairs is None:
            return None
        names = tuple(field_name for field_name, _ in pairs)
        if names != authority.field_names:
            return None
        owner_node = pairs[0][1]
        instance = DataclassInstanceFieldProjection(owner_node=owner_node)
        if not instance.owner_has_nominal_authority_type(
            context,
            authority,
            function,
            authority_import_source,
        ):
            return None
        source = context.sources_by_file_path[function.source_path]
        owner_source = SourceTextGeometry(source).segment_for_node(owner_node)
        if owner_source is None:
            return None
        return cls(
            source_path=function.source_path,
            function_qualname=function.function_qualname,
            target=function.target,
            node=function.node,
            collection_node=collection,
            owner_source=owner_source,
        )

    def derived_source(
        self,
        dataclasses_reference: DataclassesModuleReference,
        authority: DataclassPayloadAuthorityTarget,
    ) -> str:
        pair_projection = (
            f"(field.name, getattr({self.owner_source}, field.name)) "
            f"for field in {dataclasses_reference.expression}.fields({authority.name})"
        )
        if isinstance(self.collection_node, ast.Tuple):
            return f"tuple({pair_projection})"
        return f"[{pair_projection}]"

    @property
    def field_names(self) -> tuple[str, ...]:
        return self.pair_field_names(self.collection_node) or ()


@dataclass(frozen=True)
class DataclassesModuleReference:
    """Collision-checked module reference for public dataclass reflection."""

    expression: str
    import_source: str | None

    @classmethod
    def from_projection(
        cls,
        context: CodemodSelectorContext,
        projection: (
            ReturnCollectionProjectionTarget
            | DataclassFieldNameCollectionProjectionTarget
        ),
    ) -> DataclassesModuleReference | None:
        module = context.module_nodes_by_file_path.get(projection.source_path)
        source = context.sources_by_file_path.get(projection.source_path)
        if module is None or source is None:
            return None
        imported_aliases = tuple(
            ImportBoundNameProjection(statement).alias_bound_name(alias)
            for statement in module.body
            if isinstance(statement, ast.Import)
            for alias in statement.names
            if alias.name == "dataclasses"
        )
        if len(imported_aliases) > 1:
            return None
        expression = imported_aliases[0] if imported_aliases else "dataclasses"
        bindings = FunctionBindingProjection.from_function(projection.node)
        if expression in bindings.local_names:
            return None
        symbol_table = ModuleSymbolTable(
            file_path=projection.source_path,
            source=source,
            module=module,
        )
        if imported_aliases:
            return cls(expression=expression, import_source=None)
        if expression in symbol_table.available_names:
            return None
        return cls(expression=expression, import_source="import dataclasses")


class DataclassAuthorityMappingRecipeBuilder(
    MappingSemanticMirrorRecipeBuilder,
    ABC,
    Generic[ProjectionTargetT, RecipePartsT],
):
    """Shared seed-to-authority workflow for dataclass projection recipes."""

    @classmethod
    def for_finding(
        cls,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> Self | None:
        if not isinstance(finding.metrics, MappingMetrics):
            return None
        seed = SemanticMirrorRecipeSeedLocations.from_finding(finding)
        if seed is None:
            return None
        builder = super().for_finding(finding, context)
        if builder is None:
            return None
        resolved_target = builder.resolved_authority_target(seed)
        if resolved_target is None or not builder.is_dataclass_authority(resolved_target.node):
            return None
        import_boundary = SemanticMirrorImportBoundary.from_seed(seed, builder)
        if import_boundary is None:
            return None
        if not builder.projection_shape_is_applicable(seed, import_boundary.projection_path):
            return None
        return builder

    @cached_property
    def parts(self) -> RecipePartsT | None:
        return (
            Maybe.of(SemanticMirrorRecipeSeedLocations.from_finding(self.finding))
            .project(self.parts_from_seed)
            .unwrap_or_none()
        )

    def parts_from_seed(
        self,
        seed: SemanticMirrorRecipeSeedLocations,
    ) -> RecipePartsT | None:
        if not isinstance(self.finding.metrics, MappingMetrics):
            return None
        import_boundary = SemanticMirrorImportBoundary.from_seed(seed, self)
        if import_boundary is None:
            return None
        if import_boundary.import_would_create_cycle(self):
            return None
        authority = self.authority_target(seed)
        projection = self.projection_target(seed, import_boundary.projection_path)
        return (
            Maybe.of((authority, projection))
            .filter(lambda row: row[0] is not None and row[1] is not None)
            .project(lambda row: self.recipe_parts(row[0], row[1]))
            .unwrap_or_none()
        )

    def authority_target(
        self,
        seed: SemanticMirrorRecipeSeedLocations,
    ) -> DataclassPayloadAuthorityTarget | None:
        resolved = self.resolved_authority_target(seed)
        if resolved is None or not DataclassPayloadAuthorityTarget.node_is_dataclass(
            resolved.node
        ):
            return None
        try:
            authority = DataclassPayloadAuthorityTarget.from_digest_in(self, resolved)
        except NeedsInput:
            return None
        return (
            authority
            if authority.field_names
            and frozenset(authority.field_names)
            == frozenset(self.finding.metrics.plan_field_names)
            else None
        )

    def resolved_authority_target(
        self,
        seed: SemanticMirrorRecipeSeedLocations,
    ) -> ResolvedClassTarget | None:
        authority_name = self.finding.metrics.plan_source_name
        if authority_name is None:
            return None
        return MappingSemanticMirrorRecipeStrategy.authority_class_target(
            self,
            seed.authority,
            authority_name,
        )

    @abstractmethod
    def projection_shape_is_applicable(
        self,
        seed: SemanticMirrorRecipeSeedLocations,
        source_path: str,
    ) -> bool:
        """Return whether this leaf owns the projection syntax in the finding."""

        raise NotImplementedError

    @abstractmethod
    def projection_target(
        self,
        seed: SemanticMirrorRecipeSeedLocations,
        source_path: str,
    ) -> ProjectionTargetT | None:
        raise NotImplementedError

    projection_label: ClassVar[str] = "dataclass projection"
    executable_recipe_label: ClassVar[str] = "executable recipe"
    rejection_requirement: ClassVar[str] = ""
    operation_cls: ClassVar[type[SourceDerivedDataclassProjectionOperation]]

    def rejection_reason(self) -> str:
        if not isinstance(self.finding.metrics, MappingMetrics):
            return f"{self.projection_label} requires mapping metrics"
        if self.parts is not None:
            return f"{self.projection_label} has an {self.executable_recipe_label}"
        return f"{self.projection_label} requires {self.rejection_requirement}"

    def recipe_parts(
        self,
        authority: DataclassPayloadAuthorityTarget,
        projection: ProjectionTargetT,
    ) -> RecipePartsT | None:
        operation = self.operation_cls(
            target=SourceRewriteTarget(target_id=authority.target_id),
            projection_target=SourceRewriteTarget(
                target_id=projection.target.target_id
            ),
        )
        return SourceDerivedDataclassProjectionRecipeParts.from_proven_operation(
            self,
            authority=authority,
            operation=operation,
        )  # type: ignore[return-value]

    @staticmethod
    def is_dataclass_authority(node: ast.ClassDef) -> bool:
        return DataclassPayloadAuthorityTarget.node_is_dataclass(node)

    def recipe(self) -> RefactorRecipe | None:
        if self.parts is None:
            return None
        return self.parts.recipe_for(self.finding)


@dataclass(frozen=True)
class DataclassProjectionBoundary:
    """Exact dataclass authority and projection-function source boundary."""

    authority: DataclassPayloadAuthorityTarget
    function: ResolvedFunctionProjectionTarget
    authority_import_source: str | None

    @classmethod
    def from_context(
        cls,
        context: CodemodSelectorContext,
        authority_reference: SourceRewriteTarget,
        projection_reference: SourceRewriteTarget,
    ) -> DataclassProjectionBoundary:
        authority = DataclassPayloadAuthorityTarget.from_rewrite_target(
            context,
            authority_reference,
        )
        function = ResolvedFunctionProjectionTarget.from_rewrite_target(
            context,
            projection_reference,
        )
        reference = ClassAuthorityReferenceProof.from_context(
            context,
            authority,
            function.source_path,
        )
        return cls(
            authority=authority,
            function=function,
            authority_import_source=reference.required_import_source(context),
        )

    def require_existing_runtime_authority(self, context, cls):
        """Raise when this boundary would need a new authority import."""
        if self.authority_import_source is not None:
            raise ValueError('Dataclass field-name projection requires an existing runtime authority reference')
        candidates = DataclassFieldNameCollectionProjectionTarget.candidates_from_function(
            self.function,
            self.authority,
            context=context,
            authority_import_source=self.authority_import_source,
        )
        if len(candidates) != 1:
            raise ValueError(f'Dataclass authority and projection function must expose exactly one exhaustive field-name collection; found {len(candidates)}')
        projection = candidates[0]
        dataclasses_reference = DataclassesModuleReference.from_projection(context, projection)
        if dataclasses_reference is None:
            raise ValueError('Dataclass field-name projection has no collision-free dataclasses reference')
        source_replacement = cls.projection_replacement(context, self.authority, projection, dataclasses_reference)
        if source_replacement is None:
            raise ValueError('Dataclass field-name projection cannot preserve its source span')
        return cls(authority=self.authority, projection=projection, source_replacement=source_replacement, import_sources=(dataclasses_reference.import_source,) if dataclasses_reference.import_source is not None else (), dataclasses_reference=dataclasses_reference)


@dataclass(frozen=True)
class SourceDerivedDataclassProjection(Generic[ProjectionTargetT], ABC):
    """Current-source proof and edits derived for one dataclass projection."""

    authority: DataclassPayloadAuthorityTarget
    projection: ProjectionTargetT
    source_replacement: SourceTextReplacement
    import_sources: tuple[str, ...]

    @classmethod
    @abstractmethod
    def from_context(
        cls,
        context: CodemodSelectorContext,
        authority_reference: SourceRewriteTarget,
        projection_reference: SourceRewriteTarget,
    ) -> Self:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class SourceDerivedDataclassProjectionOperation(
    SourceDerivedAuthorityProjectionOperation,
    Generic[ProjectionTargetT],
    ABC,
):
    """Replay one exact dataclass projection from its current declarations."""

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        derivation = self.required_derivation(snapshot)
        edits = tuple(
            edit
            for import_source in derivation.import_sources
            for edit in self.required_import_mutations(
                derivation.projection.source_path,
                import_source=import_source,
                default_rationale=(
                    "Import a declaration required by the dataclass-derived projection."
                ),
            )
        )
        replacement = derivation.source_replacement
        replacement_edits = PatchTargetOperation(
            target=SourceRewriteTarget(
                target_id=derivation.projection.target.target_id,
            ),
            replacements=(replacement,),
            rationale=("Replace mirrored fields with an authority-owned projection."),
        ).source_edits(snapshot)
        return (*edits, *replacement_edits)

    derivation_cls: ClassVar[type[SourceDerivedDataclassProjection]]

    def required_derivation(
        self,
        context: CodemodSelectorContext,
    ) -> SourceDerivedDataclassProjection[ProjectionTargetT]:
        return self.derivation_cls.from_context(
            context,
            self.target,
            self.projection_target,
        )


@dataclass(frozen=True)
class SourceDerivedDataclassProjectionRecipeParts(
    FindingRecipeParts,
    Generic[ProjectionTargetT],
):
    """Exact authority and proof-bearing operation for a dataclass projection."""

    authority: DataclassPayloadAuthorityTarget
    operation: SourceDerivedDataclassProjectionOperation[ProjectionTargetT]

    @classmethod
    def from_proven_operation(
        cls,
        context: CodemodSelectorContext,
        authority: DataclassPayloadAuthorityTarget,
        operation: SourceDerivedDataclassProjectionOperation[ProjectionTargetT],
    ) -> SourceDerivedDataclassProjectionRecipeParts[ProjectionTargetT] | None:
        try:
            operation.required_derivation(context)
        except ValueError:
            return None
        return cls(authority=authority, operation=operation)

    def recipe_for(self, finding: RefactorFinding) -> RefactorRecipe:
        return (
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-derive-dataclass-projection",
                reason="Derive a mirrored projection from its dataclass authority.",
            )
            .with_authority_claim(
                ast_target_authority_claim_from_target(
                    self.authority,
                    authority_kind=SemanticAuthorityKind.DATACLASS_SCHEMA,
                )
            )
            .with_operation(self.operation)
        )
