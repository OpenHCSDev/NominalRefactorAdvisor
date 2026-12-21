from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, replace
from functools import cached_property

from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.codemod_declaration_source import (
    FunctionBindingProjectionSourceAuthority,
)
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    RequiredIntegerPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    NominalEditBatch,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    PhysicalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
    SourceTargetEditor,
)
from nominal_refactor_advisor.declaration_dependencies import (
    ClassScopeDependency,
    FunctionParameterBindings,
    ModuleLexicalDependencyProjection,
)
from nominal_refactor_advisor.refactors.function_operations import (
    FunctionBindingProjectionOperationABC,
)
from nominal_refactor_advisor.refactors.function_projection_targets import (
    FunctionReturnProjectionTarget,
    ResolvedFunctionProjectionTarget,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


@dataclass(frozen=True)
class ReturnedTupleSourceAuthority:
    """One source frame shared by every element, not re-read per destination."""

    source: FunctionReturnProjectionTarget
    source_text: str

    @cached_property
    def geometry(self) -> SourceTextGeometry:
        return SourceTextGeometry(self.source_text)

    binding_frame = AliasProperty[ast.FunctionDef | ast.AsyncFunctionDef]('source.node')

    @cached_property
    def source_globals(self) -> frozenset[ast.Name]:
        return frozenset(
            ModuleLexicalDependencyProjection.from_module(
                ast.Module(body=[self.binding_frame], type_ignores=[])
            ).external_name_references
        )

    @cached_property
    def source_parameter_roots(self) -> frozenset[ast.Name]:
        names = frozenset(
            node.id
            for expression in self.source.required_tuple_elements()
            for node in ast.walk(expression)
            if isinstance(node, ast.Name)
        )
        frame = self.binding_frame
        return frozenset(
            FunctionParameterBindings(
                frame, names & LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(frame)
            ).required_references()
        )

    def expression_source(
        self,
        expression: ast.expr,
        destination: FunctionReturnProjectionTarget,
    ) -> str:
        if self.source.source_path != destination.source_path:
            raise ValueError("Tuple element copy requires the same source module")
        if self.source.target.target_id == destination.target.target_id:
            raise ValueError("Tuple source and destination must be distinct functions")
        if type(self.source.node) is not type(destination.node):
            raise ValueError("Tuple copy requires the same coroutine function kind")
        dependencies = ClassScopeDependency.from_node(expression)
        if dependencies:
            raise ValueError(
                "Tuple element depends on its original class scope: "
                + ", ".join(dependencies)
            )
        placeholder = destination.required_placeholder()
        projected_expression = copy.deepcopy(expression)
        projected_destination = copy.deepcopy(
            destination.node, {id(placeholder): projected_expression}
        )
        destination_globals = frozenset(
            ModuleLexicalDependencyProjection.from_module(
                ast.Module(body=[projected_destination], type_ignores=[])
            ).external_name_references
        )
        original_roots = ModuleLexicalDependencyProjection.from_module(
            ast.Module(body=[ast.Expr(value=expression)], type_ignores=[])
        ).external_name_references
        source_parameters = (
            *self.source.node.args.posonlyargs,
            *self.source.node.args.args,
        )
        destination_parameters = (
            *destination.node.args.posonlyargs,
            *destination.node.args.args,
        )
        if (
            self.source.owner_qualname != destination.owner_qualname
            and source_parameters
            and destination_parameters
            and source_parameters[0].arg == destination_parameters[0].arg
            and any(root.id == source_parameters[0].arg for root in original_roots)
        ):
            raise ValueError(
                "Cross-owner tuple copy needs an explicit leading-parameter projection; "
                "equal receiver spellings do not prove equal receivers"
            )
        projected_roots = ModuleLexicalDependencyProjection.from_module(
            ast.Module(body=[ast.Expr(value=projected_expression)], type_ignores=[])
        ).external_name_references
        parameter_names = frozenset(
            root.id for root in original_roots if root in self.source_parameter_roots
        )
        destination_parameter_roots = frozenset(
            FunctionParameterBindings(
                projected_destination, parameter_names
            ).required_references()
        )
        for original, projected in zip(original_roots, projected_roots, strict=True):
            if (
                original in self.source_parameter_roots
                and projected not in destination_parameter_roots
            ):
                raise ValueError(
                    f"Tuple parameter {original.id!r} is captured by the destination body"
                )
            if (original in self.source_globals) != (projected in destination_globals):
                raise ValueError(
                    f"Tuple element name {original.id!r} changes its lexical bound/free role; "
                    "supply its binding projection or destination binding first"
                )
        start, end = self.geometry.required_node_offsets(expression)
        return self.source_text[start:end]


@dataclass(frozen=True)
class ProjectedReturnedTupleSourceAuthority(ReturnedTupleSourceAuthority):
    """Prove projected roots under the actual receiving declaration's arguments."""

    receiving_function: ast.FunctionDef | ast.AsyncFunctionDef

    @property
    def binding_frame(self) -> ast.FunctionDef | ast.AsyncFunctionDef:
        frame = copy.copy(self.source.node)
        frame.args = self.receiving_function.args
        return frame


@dataclass(frozen=True, kw_only=True)
class CopyReturnedTupleElementsOperation(SourceReprovedOperation):
    """Copy literal elements into same-module, same-function-kind placeholders.

    Destination declarations precede this stage; aggregate reconstruction follows
    it. Authored substitution is the projected-copy member. This operation preserves source text and
    lexical bound/free roles, not arbitrary receiver values, effects or invocation
    order. It neither invents phase membership nor infers artifact dependencies.
    """

    destinations: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    return_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[PhysicalSourceEdit, ...]:
        source = FunctionReturnProjectionTarget.from_return_location(
            snapshot,
            source_path=self.target.file_path,
            function_qualname=self.target.qualname,
            line=self.return_line,
        )
        if source is None:
            raise ValueError("Tuple source must select one exact function return")
        expressions = source.required_tuple_elements()
        if not expressions or len(expressions) != len(self.destinations):
            raise ValueError(
                "Each nonempty tuple element needs one ordered destination"
            )
        destinations = tuple(
            self.destination_return(snapshot, target) for target in self.destinations
        )
        if len({destination.target.target_id for destination in destinations}) != len(
            destinations
        ):
            raise ValueError("Tuple destinations must be distinct declarations")
        authority = self.source_authority(snapshot, source, destinations)
        expressions = authority.source.required_tuple_elements()
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[source.source_path])
        return geometry.physical_edits(
            file_path=source.source_path,
            replacements=tuple(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=authority.expression_source(
                        expression, destination
                    ),
                )
                for expression, destination in zip(
                    expressions, destinations, strict=True
                )
                for start, end in (
                    geometry.required_node_offsets(destination.required_placeholder()),
                )
            ),
            rationale=self.rationale
            or f"Copy returned tuple elements from {source.function_qualname}.",
        )

    @staticmethod
    def destination_return(
        snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget
    ) -> FunctionReturnProjectionTarget:
        function = ResolvedFunctionProjectionTarget.from_rewrite_target(
            snapshot, target
        )
        returned = FunctionReturnProjectionTarget.from_return_location(
            snapshot,
            source_path=function.source_path,
            function_qualname=function.function_qualname,
            line=function.node.body[-1].lineno,
        )
        if returned is None:
            raise ValueError(
                "Tuple destination must end in an explicit `return ...` placeholder"
            )
        returned.required_placeholder()
        return returned

    def source_authority(
        self,
        snapshot: CodemodSourceSnapshot,
        source: FunctionReturnProjectionTarget,
        destinations: tuple[ResolvedFunctionProjectionTarget, ...],
    ) -> ReturnedTupleSourceAuthority:
        return ReturnedTupleSourceAuthority(
            source, snapshot.sources_by_file_path[source.source_path]
        )


@dataclass(frozen=True, kw_only=True)
class CopyProjectedReturnedTupleElementsOperation(CopyReturnedTupleElementsOperation):
    """Authored substitutions proved against existing receiving signatures.

    Original unprojected globals/parameters retain their roles. Substituted
    expressions may change evaluation count/order; no effects equivalence follows.
    """

    projections: tuple[FunctionBindingProjectionOperationABC, ...] = (
        codemod_payload_field(
            PayloadRecordArrayValueCodec(FunctionBindingProjectionOperationABC)
        )
    )

    def source_authority(
        self,
        snapshot: CodemodSourceSnapshot,
        source: FunctionReturnProjectionTarget,
        destinations: tuple[ResolvedFunctionProjectionTarget, ...],
    ) -> ReturnedTupleSourceAuthority:
        if not self.projections:
            raise ValueError(
                "Projected tuple copy requires explicit binding projections"
            )
        source_text = snapshot.sources_by_file_path[source.source_path]
        receiving = destinations[0].node
        signature = ast.dump(receiving.args, include_attributes=False)
        if any(
            ast.dump(destination.node.args, include_attributes=False) != signature
            for destination in destinations
        ):
            raise ValueError(
                "Projected tuple destinations need the same declared argument frame"
            )
        if any(
            projection.target.required_target_id(snapshot.source_index)
            != source.target.target_id
            for projection in self.projections
        ):
            raise ValueError(
                "Tuple binding projections must select the original source function"
            )
        context_node = copy.copy(source.node)
        context_node.args = receiving.args
        authority = FunctionBindingProjectionSourceAuthority(
            node=context_node, source=source_text
        )
        replacements = authority.replacements_for_projections(
            tuple(
                projection.read_projection(source.node)
                for projection in self.projections
            )
        )
        edits = authority.geometry.physical_edits(
            file_path=source.source_path,
            replacements=replacements,
            rationale=self.rationale
            or "Project tuple reads into the declared receiving frame.",
        )
        rendered = SourceTargetEditor(
            snapshot.sources_by_file_path, source.target
        ).replacement_source(NominalEditBatch(snapshot, edits).windows)
        frame_source = f"if True:\n{rendered}" if source.node.col_offset else rendered
        parsed = ast.parse(frame_source)
        outer = parsed.body[0]
        frame = outer.body[0] if isinstance(outer, ast.If) else outer
        if not isinstance(frame, ast.FunctionDef | ast.AsyncFunctionDef):
            raise ValueError(
                "Rendered binding projection must remain a function declaration"
            )
        original_returns = tuple(
            node
            for node in walk_function_body_nodes(source.node.body)
            if isinstance(node, ast.Return)
        )
        projected_returns = tuple(
            node
            for node in walk_function_body_nodes(frame.body)
            if isinstance(node, ast.Return)
        )
        if len(original_returns) != len(projected_returns):
            raise ValueError(
                "Binding projection changed the function's return structure"
            )
        projected_source = replace(
            source,
            node=frame,
            return_node=projected_returns[original_returns.index(source.return_node)],
        )
        return ProjectedReturnedTupleSourceAuthority(
            projected_source, frame_source, receiving
        )
