from __future__ import annotations

import ast

from nominal_refactor_advisor.foreign_family import StatementBlock
import builtins
import copy
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ShallowAstNodeProbe,
    ast_line_span,
)
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod,
    AnsweredProperty,
    AnsweredUse,
)
from nominal_refactor_advisor.refactors.declaration_operations import (
    DeclarationDecoratorsPayload,
    DeclarationMutationOperationABC,
)
from nominal_refactor_advisor.codemod_call_source import (
    DeclaredCallArgumentsRewrite,
    DeclaredCallExpressionRewrite,
    DeclaredCallRewriteABC,
    DeclaredCallTargetRewrite,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    AuthoredExpressionReadProjection,
    FunctionReadProjectionABC,
    ParameterAccessReadProjection,
    FunctionAliasSourceAuthority,
    FunctionBindingProjectionSourceAuthority,
    FunctionBodyPrefixSourceAuthority,
    FunctionBodySourceAuthority,
    FunctionDecoratorsSourceAuthority,
    FunctionRegionSourceAuthority,
    FunctionSignatureSourceAuthority,
)
from nominal_refactor_advisor.codemod_foreign_adapter_source import (
    AdapterBindChainAuthority,
)
from nominal_refactor_advisor.codemod_foreign_family_source import (
    ForeignFamilyFilterAuthority,
    ForeignFamilyReference,
)
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    EmptyDefaultStringPayloadValueCodec,
    OptionalStringArrayPayloadValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodOperationPreflightReport,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
    SourceReproofDiagnostic,
    SourceReprovedOperation,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.refactors.parameter_object import (
    _ImportedTargetNameVisitor,
    _SymbolReferenceVisitor,
)
from nominal_refactor_advisor.refactors.parameter_rename import DirectCallProbe
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import (
    DeclaredCallSelection,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.codemod_static_projection_source import (
    StaticProjection,
    StaticProjectionAuthority,
)
from nominal_refactor_advisor.declaration_dependencies import (
    FunctionBindingABC,
    FunctionLocalBinding,
    FunctionParameterBinding,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.product_flow import BareCallTargetReference
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.ast_field_decoders import statement_start_line


@dataclass(frozen=True, kw_only=True)
class FunctionMutationOperationABC(DeclarationMutationOperationABC):
    """Mutation family whose source authorities require a function declaration."""

    source_authority: ClassVar[type[FunctionRegionSourceAuthority]]


@dataclass(frozen=True, kw_only=True)
class AliasFunctionOperation(RepositorySourceReprovedOperation):
    """Replace a function with an alias to a source-proved same-scope implementation."""

    implementation: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[PhysicalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        implementation_id = self.implementation.required_target_id(
            snapshot.source_index
        )
        implementation = snapshot.source_index.target_by_id[implementation_id]
        implementation_node = snapshot.ast_target_nodes_by_id[implementation_id]
        authority = FunctionAliasSourceAuthority(
            node=node,
            source=snapshot.sources_by_file_path[target.file_path],
        )
        if not isinstance(implementation_node, ast.FunctionDef | ast.AsyncFunctionDef):
            raise ValueError("Alias implementation must be a function declaration")
        if (target.file_path, target.qualname.rpartition(".")[0]) != (
            implementation.file_path,
            implementation.qualname.rpartition(".")[0],
        ):
            raise ValueError("Function alias declarations must share a lexical scope")
        target_symbol = snapshot.source_index.symbol_for_target(target)
        scope_symbol = target_symbol.rpartition(".")[0]
        repository = snapshot.product_flow_repository
        context = repository.flow_contexts_by_owner_symbol.get(scope_symbol)
        if context is None:
            raise ValueError("Function alias has no unique enclosing flow authority")
        target_mutations = tuple(
            mutation
            for mutation in context.flow.mutations_by_root_name.get(node.name, ())
            if mutation.line == node.lineno and mutation.kind.is_definition_binding
        )
        if len(target_mutations) != 1:
            raise ValueError("Function alias target has no unique definition binding")
        if not repository.resolve_function_target(
            context,
            BareCallTargetReference(implementation_node.name),
            target_mutations[0].position,
        ).declares_symbol(snapshot.source_index.symbol_for_target(implementation)):
            raise ValueError(
                "Alias implementation is not the selected preceding definition"
            )
        return authority.geometry.physical_edits(
            file_path=target.file_path,
            replacements=(authority.replacement(implementation_node.name),),
            rationale=self.rationale
            or f"Alias {target.qualname!r} to {implementation.qualname!r}.",
        )


@dataclass(frozen=True, kw_only=True)
class ReplaceFunctionDecoratorsOperation(
    DeclarationDecoratorsPayload, FunctionMutationOperationABC
):
    """Function-only decorator mutation using the shared source and payload authority."""

    source_authority = FunctionDecoratorsSourceAuthority


@dataclass(frozen=True, kw_only=True)
class ReplaceFunctionSignatureOperation(FunctionMutationOperationABC):
    """Replace function parameters and return annotation, preserving its body."""

    signature_suffix: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    source_authority = FunctionSignatureSourceAuthority
    replacement_source = AliasProperty[str]("signature_suffix")




@dataclass(frozen=True, kw_only=True)
class FunctionBodyMutationOperationABC(FunctionMutationOperationABC):
    """Function-suite mutation family carrying authored body statements."""

    body_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    replacement_source = AliasProperty[str]("body_source")


@dataclass(frozen=True, kw_only=True)
class ReplaceFunctionBodyOperation(FunctionBodyMutationOperationABC):
    """Replace a function or method body while preserving its signature."""

    source_authority = FunctionBodySourceAuthority


@dataclass(frozen=True, kw_only=True)
class PrependFunctionBodyOperation(FunctionBodyMutationOperationABC):
    """Insert statements after a function's docstring, retaining its existing body."""

    source_authority = FunctionBodyPrefixSourceAuthority


@dataclass(frozen=True, kw_only=True)
class DeclaredCallMutationOperationABC(
    DeclaredCallSelection,
    RepositorySourceReprovedOperation,
):
    """Re-prove declaration-selected calls before deriving one authored mutation."""

    source_authority: ClassVar[type[DeclaredCallRewriteABC]]

    @property
    @abstractmethod
    def replacement_source(self) -> str:
        """Project the selected operation's authored payload."""
        raise NotImplementedError

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _identifier, caller = self.target_digest(snapshot)
        callee_id = self.callee.required_target_id(snapshot.source_index)
        authority = type(self).source_authority(
            snapshot,
            caller,
            snapshot.source_index.target_by_id[callee_id],
            self.replacement_source,
            self.selection_count,
        )
        return authority.geometry.physical_edits(
            file_path=caller.file_path,
            replacements=authority.replacements(),
            rationale=self.rationale
            or f"{self.operation_key()} in {caller.qualname!r}.",
        )


@dataclass(frozen=True, kw_only=True)
class ReplaceDeclaredCallArgumentsOperation(DeclaredCallMutationOperationABC):
    """Replace arguments of declaration-resolved calls in one selected scope."""

    arguments_source: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(), default=""
    )
    source_authority = DeclaredCallArgumentsRewrite
    replacement_source = AliasProperty[str]("arguments_source")




@dataclass(frozen=True, kw_only=True)
class DeclaredCallExpressionMutationOperationABC(DeclaredCallMutationOperationABC):
    """Declared-call mutation family carrying an authored replacement expression."""

    expression_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    replacement_source = AliasProperty[str]("expression_source")


@dataclass(frozen=True, kw_only=True)
class ReplaceDeclaredCallOperation(DeclaredCallExpressionMutationOperationABC):
    """Replace resolved calls with an authored expression; equivalence is author-owned."""

    source_authority = DeclaredCallExpressionRewrite


@dataclass(frozen=True, kw_only=True)
class ReplaceDeclaredCallTargetOperation(DeclaredCallExpressionMutationOperationABC):
    """Replace a resolved call's callable; new behaviour and binding are author-owned."""

    source_authority = DeclaredCallTargetRewrite


@dataclass(frozen=True, kw_only=True)
class FunctionBindingProjectionOperationABC(SourceReprovedOperation):
    """Rewrite owned reads through the selected lexical binding authority."""

    projection_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    binding_type: ClassVar[type[FunctionBindingABC]]
    read_projection_type: ClassVar[type[FunctionReadProjectionABC]] = (
        ParameterAccessReadProjection
    )

    attribute_path: tuple[str, ...] = codemod_payload_field(
        OptionalStringArrayPayloadValueCodec(), default=()
    )

    @property
    @abstractmethod
    def binding_name(self) -> str:
        """Name the binding selected by this operation's payload."""
        raise NotImplementedError

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _identifier, target, node = self.target_node_from_context(snapshot)
        authority = FunctionBindingProjectionSourceAuthority(
            node=node,
            source=snapshot.sources_by_file_path[target.file_path],
        )
        return authority.geometry.physical_edits(
            file_path=target.file_path,
            replacements=authority.replacements_for_projections(
                (self.read_projection(node),)
            ),
            rationale=self.rationale
            or f"Project binding {self.binding_name!r} in {target.qualname!r}.",
        )

    def read_projection(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> FunctionReadProjectionABC:
        return type(self).read_projection_type(
            type(self).binding_type(node, self.binding_name),
            ast.parse(self.projection_source, mode="eval").body,
            self.attribute_path,
        )


@dataclass(frozen=True, kw_only=True)
class ProjectFunctionParameterOperation(FunctionBindingProjectionOperationABC):
    """Rewrite parameter reads; signature and caller migrations remain explicit."""

    parameter_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    binding_type = FunctionParameterBinding
    binding_name = AliasProperty[str]("parameter_name")


@dataclass(frozen=True, kw_only=True)
class ProjectFunctionLocalOperation(FunctionBindingProjectionOperationABC):
    """Rewrite a single-assignment local's reads onto a parameter access path."""

    local_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    binding_type = FunctionLocalBinding
    binding_name = AliasProperty[str]("local_name")


@dataclass(frozen=True, kw_only=True)
class ProjectFunctionLocalExpressionOperation(ProjectFunctionLocalOperation):
    """Substitute an authored expression; evaluation/effect equivalence is author-owned."""

    read_projection_type = AuthoredExpressionReadProjection


@dataclass(frozen=True, kw_only=True)
class RouteForeignFamilyFilterOperation(SourceReprovedOperation):
    """Route foreign-class filters in one function through a declared family.

    Rewrites `for V in ITER if isinstance(V, T)` comprehension clauses and
    `if not isinstance(V, T): continue` loop guards to `Family.within(ITER)`.
    A filter testing only part of the family would widen; that needs
    `accept_widening`.
    """

    family: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    accept_widening: bool = codemod_payload_field(
        BooleanPayloadValueCodec(), default=False
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        parsed_module = snapshot.parsed_module_for_source_path(target.file_path)
        reference = ForeignFamilyReference(self.family)
        reference.require_declared_in_modules(
            snapshot.module_import_graph.known_module_names
        )
        authority = ForeignFamilyFilterAuthority(
            parsed_module=parsed_module,
            geometry=SourceTextGeometry(
                snapshot.sources_by_file_path[target.file_path]
            ),
            line_length=DeclaredRoot.line_length_for(Path(target.file_path)),
            declaration=node,
            reference=reference,
            accept_widening=self.accept_widening,
        )
        return (
            *authority.geometry.physical_edits(
                file_path=target.file_path,
                replacements=authority.replacements(),
                rationale=self.rationale
                or f"Route foreign-class filters in {target.qualname!r} through "
                f"{reference.class_name}.",
            ),
            *self.required_import_mutations(
                target.file_path,
                import_source=reference.import_source,
                default_rationale=f"Import {reference.class_name}.",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class FoldAdapterBindChainOperation(SourceReprovedOperation):
    """Fold bind chains in one function into reads of a declared adapter family.

    A chain of `isinstance` arms that each bind the same locals becomes
    `fresh = Family.decoded(subject)` followed by one property read per local,
    when the arms test exactly the family's adapted classes and every arm
    expression is that property's body for the arm's class.
    """

    family: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        parsed_module = snapshot.parsed_module_for_source_path(target.file_path)
        reference = ForeignFamilyReference(self.family)
        reference.require_declared_in_modules(
            snapshot.module_import_graph.known_module_names
        )
        authority = AdapterBindChainAuthority(
            parsed_module=parsed_module,
            geometry=SourceTextGeometry(
                snapshot.sources_by_file_path[target.file_path]
            ),
            line_length=DeclaredRoot.line_length_for(Path(target.file_path)),
            declaration=node,
            reference=reference,
        )
        return (
            *authority.geometry.physical_edits(
                file_path=target.file_path,
                replacements=authority.replacements(),
                rationale=self.rationale
                or f"Fold bind chains in {target.qualname!r} into "
                f"{reference.class_name} property reads.",
            ),
            *self.required_import_mutations(
                target.file_path,
                import_source=reference.import_source,
                default_rationale=f"Import {reference.class_name}.",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class ProjectStaticCallsToAdapterOperation(SourceReprovedOperation):
    """Rewrite a module's static projection calls into reads of an adapter family.

    `Projector.question(argument)` becomes `Family.decoded(argument).question`
    for every question the projector's public callables share by name with the
    family's properties. The family must be the unique one whose properties
    cover all of the projector's public callables. Bindings of the projector
    that no read keeps alive are removed from the module's imports.
    """

    projector: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    family: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        _, target = self.target_digest(snapshot)
        target.require_kind(
            AstTargetNodeKind.MODULE,
            "Static projection rewriting requires a module target",
        )
        projection = StaticProjection.declared_for(self.projector)
        reference = ForeignFamilyReference(self.family)
        reference.require_declared_in_modules(
            snapshot.module_import_graph.known_module_names
        )
        if projection is None or projection.family is not reference.family:
            raise ValueError(
                f"{self.projector} is not a loaded static projection of {self.family}"
            )
        parsed_module = snapshot.parsed_module_for_source_path(target.file_path)
        authority = StaticProjectionAuthority(
            parsed_module=parsed_module,
            geometry=SourceTextGeometry(
                snapshot.sources_by_file_path[target.file_path]
            ),
            line_length=DeclaredRoot.line_length_for(Path(target.file_path)),
            projection=projection,
            family=reference,
            other_modules=tuple(
                snapshot.parsed_module_for_source_path(file_path)
                for file_path in sorted(snapshot.sources_by_file_path)
                if file_path != target.file_path
            ),
        )
        replacements = authority.replacements()
        if not replacements and not authority.retired_names:
            raise ValueError(
                f"No use of {self.projector} in {target.file_path!r} can move to "
                f"{self.family}"
            )
        imports = (
            ()
            if not replacements or parsed_module.module_name == reference.module_name
            else self.required_import_mutations(
                target.file_path,
                import_source=reference.import_source,
                default_rationale=f"Import {reference.class_name}.",
            )
        )
        retired = (
            ModuleImportMutation.remove_bound_names(
                file_path=target.file_path,
                names=authority.retired_names,
                rationale=self.rationale_text(
                    f"Drop the unused {self.projector} import."
                ),
            ),
        )
        return (
            *authority.geometry.physical_edits(
                file_path=target.file_path,
                replacements=replacements,
                rationale=self.rationale
                or f"Read {reference.class_name} properties in place of "
                f"{self.projector} calls.",
            ),
            *imports,
            *(retired if authority.retired_names else ()),
        )


class _Forwarder(ABC):
    """A member whose body only forwards: what it reads besides self, whether its
    value is read, and its body rewritten for one use."""

    answered_type: ClassVar[type[AnsweredMethod]] = AnsweredMethod
    method: ast.FunctionDef | ast.AsyncFunctionDef
    imports: tuple[ast.Import | ast.ImportFrom, ...]
    returns: bool

    @property
    @abstractmethod
    def free_names(self) -> frozenset[str]: ...

    @abstractmethod
    def value_used(self, use: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> bool: ...

    @abstractmethod
    def inlined(self, use: ast.expr, receiver: ast.expr, file_path: str) -> str: ...


def _is_single_classmethod_decorator(
    decorators: Sequence[ast.expr],
) -> bool:
    return (
        len(decorators) == 1
        and isinstance(decorators[0], ast.Name)
        and decorators[0].id == "classmethod"
    )


def _forwards_to_classmethod(
    snapshot: CodemodSourceSnapshot,
    source_class: ResolvedClassTarget,
    call: ast.Call,
    cls_param: str,
) -> bool:
    """Return True when `call` is `cls.<target>(...)` and `<target>` is a `@classmethod`
    on `source_class` or any scanned ancestor in its MRO."""

    if not (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == cls_param
    ):
        return False
    target_attr = call.func.attr
    compact_index = snapshot.compact_class_index
    module_name = snapshot.module_import_graph.module_name_for_file_path(
        source_class.file_path
    )
    if not module_name:
        return False
    class_symbol = f"{module_name}.{source_class.qualname}"
    lineage = (class_symbol, *compact_index.ancestor_symbols(class_symbol))
    for sym in lineage:
        indexed = compact_index.class_for(sym)
        if indexed is None:
            continue
        parsed = snapshot.parsed_module_for_source_path(indexed.file_path)
        class_node = next(
            (
                node
                for node in ast.walk(parsed.module)
                if isinstance(node, ast.ClassDef)
                and node.name == indexed.simple_name
                and node.lineno == indexed.line
            ),
            None,
        )
        if class_node is None:
            continue
        for stmt in class_node.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == target_attr
            ):
                return any(
                    isinstance(dec, ast.Name) and dec.id == "classmethod"
                    for dec in stmt.decorator_list
                )
    return False


class _ForwarderAstHelper(ast.NodeTransformer):
    """Single AST helper for forwarder body extraction, loaded-name scan, lookup, and substitution."""

    def __init__(self, *, target_name: str = "", bound: Sequence[tuple[str, ast.expr]] = ()) -> None:
        self._target_name = target_name
        self._bound = dict(bound)
        self._pending_name: str | None = None
        self._names: set[str] = set()
        self._imports: list[ast.Import | ast.ImportFrom] = []
        self._value: ast.expr | None = None
        self._returns: bool = False
        self._is_async: bool = False
        self._call: ast.Call | None = None
        self._function: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if self._bound:
            replacement = self._bound.get(node.id)
            return copy.deepcopy(replacement) if replacement is not None else node
        self._pending_name = node.id
        self.visit(node.ctx)
        self._pending_name = None
        return node

    def visit_Load(self, node: ast.Load) -> ast.Load:
        if self._pending_name is not None:
            self._names.add(self._pending_name)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        if node.name == self._target_name:
            self._function = node
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        self._is_async = True
        if node.name == self._target_name:
            self._function = node
        return node

    def visit_Import(self, node: ast.Import) -> ast.Import:
        self._imports.append(node)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        self._imports.append(node)
        return node

    def visit_Return(self, node: ast.Return) -> ast.Return:
        self._value = node.value
        self._returns = True
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.Expr:
        self._value = node.value
        self._returns = False
        return node

    def visit_Await(self, node: ast.Await) -> ast.Await:
        self._value = node.value
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if self._bound:
            return self.generic_visit(node)
        self._call = node
        return node

    @classmethod
    def substitute(cls, call: ast.Call, bound: Mapping[str, ast.expr]) -> str:
        return ast.unparse(cls(bound=tuple(bound.items())).visit(copy.deepcopy(call)))

    @classmethod
    def free_names(cls, call: ast.Call, parameter_names: Sequence[str]) -> frozenset[str]:
        helper = cls()
        for node in ast.walk(call):
            if node is not call:
                helper.visit(node)
        return frozenset(helper._names) - frozenset(parameter_names)

    @classmethod
    def find_function(cls, module: ast.Module, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        helper = cls(target_name=name)
        for stmt in module.body:
            helper.visit(stmt)
            if helper._function is not None:
                return helper._function
        return None

    @classmethod
    def extract_body(
        cls,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        qualname: str,
    ) -> tuple[ast.Call, bool, tuple[ast.Import | ast.ImportFrom, ...]]:
        body = tuple(fn.body[1:]) if fn.body and ast.get_docstring(fn, clean=False) is not None else tuple(fn.body)
        helper = cls()
        for stmt in body[:-1]:
            helper.visit(stmt)
        imports = tuple(helper._imports)
        if not body or len(body) != len(imports) + 1:
            raise NeedsInput(f"{qualname!r} is not a plain one-call forwarder", NeededInput.OPERATION)
        helper.visit(fn)
        helper.visit(body[-1])
        if helper._is_async and helper._value is not None:
            awaited = helper._value
            helper._value = None
            helper.visit(awaited)
        if helper._value is not None:
            helper.visit(helper._value)
        if helper._call is None:
            raise NeedsInput(f"{qualname!r} is not a plain one-call forwarder", NeededInput.OPERATION)
        return helper._call, helper._returns, imports


@dataclass(frozen=True)
class _ForwarderBody(_Forwarder):
    """A method whose whole body is one call built from its own parameters, after
    any imports that bind what it calls. An async forwarder awaits that call, so
    its callers' `await` reaches the forwarded call itself. Plain `@classmethod`
    forwarders are supported when forwarding to another `@classmethod` on the
    family or called on a class receiver."""

    method: ast.FunctionDef | ast.AsyncFunctionDef
    call: ast.Call
    returns: bool
    imports: tuple[ast.Import | ast.ImportFrom, ...] = ()
    is_classmethod: bool = False
    forwards_to_classmethod: bool = False

    @classmethod
    def of(
        cls,
        method: ast.FunctionDef | ast.AsyncFunctionDef,
        qualname: str,
        *,
        snapshot: CodemodSourceSnapshot | None = None,
        source_class: ResolvedClassTarget | None = None,
    ) -> _ForwarderBody:
        arguments = method.args
        is_classmethod = _is_single_classmethod_decorator(method.decorator_list)
        if (
            (method.decorator_list and not is_classmethod)
            or arguments.vararg
            or arguments.kwarg
            or arguments.posonlyargs
            or not arguments.args
        ):
            raise NeedsInput(
                f"{qualname!r} is not a plain one-call forwarder",
                NeededInput.OPERATION,
            )
        value, returns_value, imports = _ForwarderAstHelper.extract_body(method, qualname)
        to_classmethod = (
            is_classmethod
            and snapshot is not None
            and source_class is not None
            and _forwards_to_classmethod(
                snapshot, source_class, value, arguments.args[0].arg
            )
        )
        return cls(
            method,
            value,
            returns_value,
            imports,
            is_classmethod=is_classmethod,
            forwards_to_classmethod=to_classmethod,
        )

    @property
    def free_names(self) -> frozenset[str]:
        """The names the forwarded call reads besides the forwarder's parameters."""

        return _ForwarderAstHelper.free_names(self.call, self.parameter_names)

    def value_used(self, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool:
        """Whether the call site reads the value of the call (or of its await)."""

        outer = parents.get(call)
        if isinstance(self.method, ast.AsyncFunctionDef) and isinstance(outer, ast.Await):
            outer = parents.get(outer)
        return not isinstance(outer, ast.Expr)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(argument.arg for argument in (*self.method.args.args, *self.method.args.kwonlyargs))

    def inlined(self, call_site: ast.Call, receiver: ast.expr, file_path: str) -> str:
        """The forwarded call with self and each parameter replaced by the call
        site's receiver and arguments."""

        if any(isinstance(argument, ast.Starred) for argument in call_site.args) or CallKeywords.of(call_site.keywords).splats:
            raise NeedsInput(
                f"{file_path!r}:{call_site.lineno} passes unpacked arguments",
                NeededInput.OPERATION,
            )
        positional = self.method.args.args[1:]
        if len(call_site.args) > len(positional):
            raise NeedsInput(
                f"{file_path!r}:{call_site.lineno} passes too many arguments",
                NeededInput.PROOF,
            )
        bound: dict[str, ast.expr] = {self.method.args.args[0].arg: receiver}
        bound.update(
            (parameter.arg, argument) for parameter, argument in zip(positional, call_site.args)
        )
        bound.update((keyword.arg, keyword.value) for keyword in call_site.keywords)
        missing = tuple(name for name in self.parameter_names if name not in bound)
        if missing:
            raise NeedsInput(
                f"{file_path!r}:{call_site.lineno} relies on defaults for {missing!r}",
                NeededInput.OPERATION,
            )
        uses = [
            node.id
            for node in ast.walk(self.call)
            if isinstance(node, ast.Name) and node.id in bound
        ]
        unbalanced = tuple(name for name in self.parameter_names if uses.count(name) != 1)
        if unbalanced:
            raise NeedsInput(
                f"Inlining would not evaluate {unbalanced!r} exactly once at "
                f"{file_path!r}:{call_site.lineno}",
                NeededInput.PROOF,
            )
        site_order = [self.method.args.args[0].arg, *(
            parameter.arg for parameter in positional[: len(call_site.args)]
        ), *(keyword.arg for keyword in call_site.keywords)]
        inlined_order = sorted(uses, key=lambda name: _source_position(self.call, name))
        if inlined_order != site_order and not all(
            _plain_read(bound[name]) for name in bound
        ):
            raise NeedsInput(
                f"Inlining reorders the evaluation of arguments with effects at "
                f"{file_path!r}:{call_site.lineno}",
                NeededInput.PROOF,
            )

        return _ForwarderAstHelper.substitute(self.call, bound)


class _StandaloneForwarderBody:
    """Single-call top-level forwarder supporting positional, keyword, default, *args, and **kwargs."""

    def __init__(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        call: ast.Call,
        returns: bool,
        imports: tuple[ast.Import | ast.ImportFrom, ...],
    ) -> None:
        self.fn = fn
        self.call = call
        self.returns = returns
        self.imports = imports
        self._pos_params = tuple(fn.args.posonlyargs) + tuple(fn.args.args)
        self._kwonly_params = tuple(fn.args.kwonlyargs)
        self._vararg_names: tuple[str, ...] = (fn.args.vararg.arg,) if fn.args.vararg else ()
        self._kwarg_names: tuple[str, ...] = (fn.args.kwarg.arg,) if fn.args.kwarg else ()

    @classmethod
    def of(cls, fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> _StandaloneForwarderBody:
        if fn.decorator_list:
            raise NeedsInput(
                f"{qualname!r} carries decorators and cannot be inlined as a plain forwarder",
                NeededInput.OPERATION,
            )
        value, returns_value, imports = _ForwarderAstHelper.extract_body(fn, qualname)
        return cls(fn, value, returns_value, imports)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return (
            *(a.arg for a in self._pos_params),
            *(a.arg for a in self._kwonly_params),
            *self._vararg_names,
            *self._kwarg_names,
        )

    @property
    def free_names(self) -> frozenset[str]:
        return _ForwarderAstHelper.free_names(self.call, self.parameter_names)

    def value_used(self, call: ast.Call, parents: Mapping[ast.AST, ast.AST]) -> bool:
        outer = parents.get(call)
        if isinstance(outer, ast.Await):
            outer = parents.get(outer)
        return not isinstance(outer, ast.Expr)

    def _matches_vararg_splat(self, arg: ast.expr) -> bool:
        if not self._vararg_names or not isinstance(arg, ast.Starred):
            return False
        return isinstance(arg.value, ast.Name) and arg.value.id in self._vararg_names

    def _matches_kwarg_splat(self, splat: ast.expr) -> bool:
        return isinstance(splat, ast.Name) and splat.id in self._kwarg_names

    def inline_call(self, call_site: ast.Call, file_path: str) -> str:
        bound: dict[str, ast.expr] = {}
        extra_args: list[ast.expr] = []
        extra_keywords: list[ast.keyword] = []
        pos_names = tuple(a.arg for a in self._pos_params)
        kwonly_names = frozenset(a.arg for a in self._kwonly_params)
        posonly_names = frozenset(a.arg for a in self.fn.args.posonlyargs)

        seen_starred = False
        for idx, arg in enumerate(call_site.args):
            if isinstance(arg, ast.Starred) or seen_starred:
                if not self._vararg_names:
                    raise NeedsInput(
                        f"{file_path!r}:{call_site.lineno} passes `*args` to non-variadic forwarder",
                        NeededInput.PROOF,
                    )
                seen_starred = True
                extra_args.append(arg)
            elif idx < len(pos_names):
                bound[pos_names[idx]] = arg
            elif self._vararg_names:
                extra_args.append(arg)
            else:
                raise NeedsInput(
                    f"{file_path!r}:{call_site.lineno} passes too many positional arguments",
                    NeededInput.PROOF,
                )

        call_keywords = CallKeywords.of(call_site.keywords)
        if call_keywords.splats and not self._kwarg_names:
            raise NeedsInput(
                f"{file_path!r}:{call_site.lineno} passes `**kwargs` to non-variadic forwarder",
                NeededInput.PROOF,
            )
        for named_kw in call_keywords.named:
            if named_kw.name in pos_names and named_kw.name not in posonly_names:
                bound[named_kw.name] = named_kw.value
            elif named_kw.name in kwonly_names:
                bound[named_kw.name] = named_kw.value
            elif self._kwarg_names:
                extra_keywords.append(ast.keyword(arg=named_kw.name, value=named_kw.value))
            else:
                raise NeedsInput(
                    f"{file_path!r}:{call_site.lineno} passes unexpected keyword {named_kw.name!r}",
                    NeededInput.PROOF,
                )
        for splat in call_keywords.splats:
            extra_keywords.append(ast.keyword(arg=None, value=splat.value))

        pos_defaults = self.fn.args.defaults
        default_offset = len(pos_names) - len(pos_defaults)
        for idx, name in enumerate(pos_names):
            if name not in bound and idx >= default_offset:
                bound[name] = pos_defaults[idx - default_offset]
        for arg_node, default_node in zip(self._kwonly_params, self.fn.args.kw_defaults, strict=False):
            if arg_node.arg not in bound and default_node is not None:
                bound[arg_node.arg] = default_node

        missing = [name for name in (*pos_names, *(a.arg for a in self._kwonly_params)) if name not in bound]
        has_dynamic_splat = seen_starred or bool(call_keywords.splats)
        if missing and not has_dynamic_splat:
            raise NeedsInput(
                f"{file_path!r}:{call_site.lineno} omits required parameter(s) {missing}",
                NeededInput.PROOF,
            )

        rewritten = copy.deepcopy(self.call)
        new_args: list[ast.expr] = []
        for arg in rewritten.args:
            if self._matches_vararg_splat(arg):
                new_args.extend(copy.deepcopy(extra_args))
            else:
                new_args.append(arg)
        rewritten.args = new_args

        new_keywords: list[ast.keyword] = []
        for kw, entry in zip(rewritten.keywords, CallKeywords.of(rewritten.keywords).entries, strict=True):
            if not entry.names and self._matches_kwarg_splat(entry.value):
                new_keywords.extend(copy.deepcopy(extra_keywords))
            else:
                new_keywords.append(kw)
        rewritten.keywords = new_keywords

        return _ForwarderAstHelper.substitute(rewritten, bound)


class _SyncFunctionDefProbe(ShallowAstNodeProbe):
    """Extract an `ast.FunctionDef` (non-async) without a foreign type test."""

    function: ast.FunctionDef | None = None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.function = node


class _SingleReturnValueProbe(ShallowAstNodeProbe):
    """Extract the returned expression of an `ast.Return` statement."""

    value: ast.expr | None = None

    def visit_Return(self, node: ast.Return) -> None:
        self.value = node.value


class _CallArgumentPresenceProbe(ShallowAstNodeProbe):
    """Check whether a call node passes any positional or keyword arguments."""

    has_arguments: bool = False

    def visit_Call(self, node: ast.Call) -> None:
        self.has_arguments = bool(node.args or node.keywords)


class _SelfAttributeChainProbe(ShallowAstNodeProbe):
    """Match `self.<attr_chain>` or (optionally) `str(self.<attr_chain>)`."""

    def __init__(self, self_name: str, *, allow_str_coercion: bool) -> None:
        self._self_name = self_name
        self._allow_str_coercion = allow_str_coercion
        self._matched_expr: ast.expr | None = None
        self._matched_attr: ast.Attribute | None = None
        self._free_names: frozenset[str] = frozenset()

    @classmethod
    def match_expression(
        cls,
        node: ast.expr,
        self_name: str,
        *,
        allow_str_coercion: bool,
    ) -> tuple[ast.expr, frozenset[str]] | None:
        probe = cls(self_name, allow_str_coercion=allow_str_coercion)
        probe.visit(node)
        if probe._matched_expr is None:
            return None
        return probe._matched_expr, probe._free_names

    @classmethod
    def match_attribute(
        cls, node: ast.expr, self_name: str
    ) -> ast.Attribute | None:
        probe = cls(self_name, allow_str_coercion=False)
        probe.visit(node)
        return probe._matched_attr

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _SelfExpressionForwarder.chain_root(node) == self._self_name:
            self._matched_expr = node
            self._matched_attr = node
            self._free_names = frozenset()

    def visit_Call(self, node: ast.Call) -> None:
        if not self._allow_str_coercion or node.keywords or len(node.args) != 1:
            return
        name_probe = _NameIdProbe()
        name_probe.visit(node.func)
        if name_probe.identifier != str.__name__:
            return
        matched_attr = self.match_attribute(node.args[0], self._self_name)
        if matched_attr is not None:
            self._matched_expr = node
            self._matched_attr = matched_attr
            self._free_names = frozenset((str.__name__,))


class _NameIdProbe(ShallowAstNodeProbe):
    """Extract `node.id` from an `ast.Name` expression."""

    identifier: str | None = None

    def visit_Name(self, node: ast.Name) -> None:
        self.identifier = node.id


class _SelfExpressionForwarder(_Forwarder):
    """A forwarder whose body returns an expression built solely from an attribute
    chain on self (bare or wrapped in `str(...)`)."""

    method: ast.FunctionDef
    value: ast.expr
    imports: tuple[ast.Import | ast.ImportFrom, ...] = ()
    returns: bool = True

    @staticmethod
    def _body_without_docstring(
        method: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> list[ast.stmt]:
        start_idx = 1 if ast.get_docstring(method) is not None else 0
        return list(method.body[start_idx:])

    @staticmethod
    def chain_root(value: ast.expr) -> str | None:
        while isinstance(value, ast.Attribute):
            value = value.value
        name_probe = _NameIdProbe()
        name_probe.visit(value)
        return name_probe.identifier

    @staticmethod
    def _single_returned_expr(
        method: ast.FunctionDef,
    ) -> ast.expr | None:
        body = _SelfExpressionForwarder._body_without_docstring(method)
        if len(body) != 1:
            return None
        probe = _SingleReturnValueProbe()
        probe.visit(body[0])
        return probe.value

    def value_used(self, use: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> bool:
        del use, parents
        return True

    def _substitute_self(self, receiver: ast.expr) -> str:
        """Rewrite the returned expression with self replaced by the read's receiver."""

        self_name = self.method.args.args[0].arg

        class Substitute(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.expr:
                return receiver if node.id == self_name else node

        return ast.unparse(Substitute().visit(copy.deepcopy(self.value)))


@dataclass(frozen=True)
class _PropertyForwarderBody(_SelfExpressionForwarder):
    """A property whose whole body returns an attribute chain on self (bare or
    through `str(...)`): every read of it becomes that expression on the receiver."""

    answered_type: ClassVar[type[AnsweredMethod]] = AnsweredProperty
    method: ast.FunctionDef
    value: ast.expr
    _free_names: frozenset[str] = frozenset()

    @property
    def free_names(self) -> frozenset[str]:
        return self._free_names

    @classmethod
    def of(
        cls, method: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str
    ) -> _PropertyForwarderBody | None:
        """The property's expression, or None when the method is no property."""

        if len(method.decorator_list) != 1:
            return None
        dec_probe = _NameIdProbe()
        dec_probe.visit(method.decorator_list[0])
        if dec_probe.identifier != "property":
            return None
        fn_probe = _SyncFunctionDefProbe()
        fn_probe.visit(method)
        sync_method = fn_probe.function
        self_name = method.args.args[0].arg if method.args.args else None
        if sync_method is not None and self_name is not None:
            returned = cls._single_returned_expr(sync_method)
            if returned is not None:
                matched = _SelfAttributeChainProbe.match_expression(
                    returned, self_name, allow_str_coercion=True
                )
                if matched is not None:
                    expr, free_names = matched
                    return cls(sync_method, expr, free_names)
        raise NeedsInput(
            f"{qualname!r} is not a property returning an attribute of self",
            NeededInput.OPERATION,
        )

    def inlined(self, use: ast.expr, receiver: ast.expr, file_path: str) -> str:
        del use, file_path
        return self._substitute_self(receiver)


@dataclass(frozen=True)
class _MethodAttributeAliasBody(_SelfExpressionForwarder):
    """A zero-argument method whose whole body returns an attribute chain on self:
    every call `x.alias()` becomes `x.<attr>`."""

    method: ast.FunctionDef
    value: ast.Attribute

    @property
    def free_names(self) -> frozenset[str]:
        return frozenset()

    @staticmethod
    def _has_only_self_parameter(arguments: ast.arguments) -> bool:
        return len(arguments.args) == 1 and not any(
            (
                arguments.posonlyargs,
                arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            )
        )

    @classmethod
    def of(
        cls, method: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> _MethodAttributeAliasBody | None:
        """The attribute chain, or None when the method is not a bare attribute alias."""

        fn_probe = _SyncFunctionDefProbe()
        fn_probe.visit(method)
        sync_method = fn_probe.function
        if (
            sync_method is None
            or sync_method.decorator_list
            or not cls._has_only_self_parameter(sync_method.args)
        ):
            return None
        returned = cls._single_returned_expr(sync_method)
        if returned is None:
            return None
        matched_attr = _SelfAttributeChainProbe.match_attribute(
            returned, sync_method.args.args[0].arg
        )
        if matched_attr is None:
            return None
        return cls(sync_method, matched_attr)

    def inlined(self, use: ast.expr, receiver: ast.expr, file_path: str) -> str:
        args_probe = _CallArgumentPresenceProbe()
        args_probe.visit(use)
        if args_probe.has_arguments:
            raise NeedsInput(
                f"{file_path!r}:{use.lineno} passes arguments to attribute alias {self.method.name!r}",
                NeededInput.PROOF,
            )
        return self._substitute_self(receiver)


@dataclass(frozen=True, kw_only=True)
class InlineForwarderOperation(RepositorySourceReprovedOperation):
    """Inline a method whose body only forwards one call, at every call site, and
    delete it (paper1 Thm 4.6: a forwarder supplies a pair outside the lattice).

    Without receiver types the call sites are found by name, so the proof is
    closed-world: no other indexed class declares or assigns the name, every use
    of the name is a direct call, and no string names it. Each call site becomes
    the forwarded call with self and the parameters replaced by the receiver and
    arguments; imports only the method used leave its module."""

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.source_edits(context)
        except CodemodOperationPreflightError as error:
            return (error.report,)
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=CodemodPreflightStatus.PASSED,
                message="Every use of the forwarder is a call that inlines",
                detail=SourceReproofDiagnostic(self.target, ()),
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        qualname = self.target.qualname
        if qualname is None or not qualname:
            raise NeedsInput(
                "inline_forwarder requires a Class.method or top-level function target_qualname",
                NeededInput.OPERATION,
            )
        if "." not in qualname:
            return self._inline_standalone_function(snapshot, source_path, qualname)
        class_name, method_name = qualname.rsplit(".", 1)
        source_class = ResolvedClassTarget.from_rewrite_target(
            snapshot, SourceRewriteTarget.for_symbol(source_path, class_name),
        )
        method = next(
            (
                node for node in source_class.node.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name
            ),
            None,
        )
        if method is None:
            raise NeedsInput(
                f"{qualname!r} is not declared in {source_path!r}",
                NeededInput.PROOF,
            )
        forwarder: _Forwarder = (
            _PropertyForwarderBody.of(method, qualname)
            or _MethodAttributeAliasBody.of(method)
            or _ForwarderBody.of(
                method,
                qualname,
                snapshot=snapshot,
                source_class=source_class,
            )
        )
        if (
            isinstance(forwarder, _ForwarderBody)
            and forwarder.is_classmethod
            and not forwarder.forwards_to_classmethod
        ):
            raise NeedsInput(
                f"{qualname!r} is a @classmethod forwarder whose target is not a proved @classmethod on the family",
                NeededInput.OPERATION,
            )
        answered = forwarder.answered_type(snapshot, source_class, method)
        answered.require_sole_dispatch("inlining it")

        def _inlined_use_source(call: AnsweredUse) -> str:
            parents = snapshot.parsed_module_for_source_path(call.file_path).fact(
                ModuleNodeIndex
            ).parents
            if not forwarder.returns and forwarder.value_used(call.node, parents):
                raise NeedsInput(
                    f"{call.where} uses the value of {method_name!r}, which returns None",
                    NeededInput.PROOF,
                )
            return forwarder.inlined(call.node, call.attribute.value, call.file_path)

        calls = tuple(answered.answering_calls(prevalidate_use=_inlined_use_source))
        replacements: dict[str, list[tuple[ast.AST, str]]] = {source_path: [(method, "")]}
        for call in calls:
            replacements.setdefault(call.file_path, []).append(
                (call.node, _inlined_use_source(call))
            )
        require_none(answered)
        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in replacements.items():
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            edits.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=tuple(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=start,
                            end_offset=end,
                            replacement_source=replacement,
                        )
                        for node, replacement in file_replacements
                        for start, end in (
                            method_deletion_offsets(geometry, node)
                            if node is method
                            else geometry.required_node_offsets(node),
                        )
                    ),
                    rationale=self.rationale or f"Inline the forwarder {qualname!r}.",
                )
            )
            if any(node is not method for node, _replacement in file_replacements):
                edits.extend(_forwarded_names_imports_into(snapshot, source_path, forwarder, file_path))
        edits.extend(imports_only_read_by(snapshot.module_nodes_by_file_path[source_path], source_path, method))
        return tuple(edits)

    def _inline_standalone_function(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        fn_name: str,
    ) -> tuple[NominalSourceEdit, ...]:
        decl_module = snapshot.parsed_module_for_source_path(source_path)
        fn = _ForwarderAstHelper.find_function(decl_module.module, fn_name)
        if fn is None:
            raise NeedsInput(
                f"{fn_name!r} is not declared at top level in {source_path!r}",
                NeededInput.PROOF,
            )
        forwarder = _StandaloneForwarderBody.of(fn, fn_name)
        decl_geometry = SourceTextGeometry(snapshot.sources_by_file_path[source_path])
        fn_start_offset, fn_end_offset = decl_geometry.required_node_offsets(fn)
        target_symbol = f"{decl_module.module_name}.{fn_name}"

        replacements: dict[str, list[tuple[ast.AST, str]]] = {source_path: [(fn, "")]}
        imported_func_files: set[str] = set()
        for parsed in snapshot.parsed_modules:
            if parsed.file_path != source_path:
                imp_visitor = _ImportedTargetNameVisitor(decl_module.module_name, fn_name)
                imp_visitor.visit(parsed.module)
                if imp_visitor.found:
                    imported_func_files.add(parsed.file_path)
            authority = ModuleNominalBindingAuthority(parsed)
            ref_visitor = _SymbolReferenceVisitor(authority, target_symbol)
            ref_visitor.visit(parsed.module)
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[parsed.file_path])
            parents = parsed.fact(ModuleNodeIndex).parents
            for ref_node in (*ref_visitor.name_refs, *ref_visitor.attr_refs):
                ref_start, _ = geometry.required_node_offsets(ref_node)
                if parsed.file_path == source_path and fn_start_offset <= ref_start < fn_end_offset:
                    raise NeedsInput(
                        f"{parsed.file_path}:{ref_node.lineno} recursively references `{fn_name}` inside its own body",
                        NeededInput.SOURCE_CHANGE,
                    )
                parent = parents.get(ref_node)
                matched_calls = (
                    DirectCallProbe.matched_calls(parent, ref_node)
                    if parent is not None
                    else []
                )
                if not matched_calls:
                    raise NeedsInput(
                        f"{parsed.file_path}:{ref_node.lineno} references `{fn_name}` outside a direct call",
                        NeededInput.PROOF,
                    )
                call_node = matched_calls[0]
                if not forwarder.returns and forwarder.value_used(call_node, parents):
                    raise NeedsInput(
                        f"{parsed.file_path}:{call_node.lineno} uses the value of {fn_name!r}, which returns None",
                        NeededInput.PROOF,
                    )
                replacements.setdefault(parsed.file_path, []).append(
                    (call_node, forwarder.inline_call(call_node, parsed.file_path))
                )

        edits: list[NominalSourceEdit] = []
        rationale = self.rationale or f"Inline the forwarder {fn_name!r}."
        for file_path, file_replacements in replacements.items():
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            edits.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=tuple(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=start,
                            end_offset=end,
                            replacement_source=replacement,
                        )
                        for node, replacement in file_replacements
                        for start, end in (
                            method_deletion_offsets(geometry, node)
                            if node is fn
                            else geometry.required_node_offsets(node),
                        )
                    ),
                    rationale=rationale,
                )
            )
            if any(node is not fn for node, _replacement in file_replacements):
                edits.extend(_forwarded_names_imports_into(snapshot, source_path, forwarder, file_path))
        for ext_path in sorted(imported_func_files):
            edits.append(
                ModuleImportMutation.remove_names(
                    file_path=ext_path,
                    module_name=decl_module.module_name,
                    names=(fn_name,),
                    rationale=rationale,
                )
            )
        source_has_inlined_callers = any(
            node is not fn for node, _replacement in replacements.get(source_path, ())
        )
        edits.extend(
            imports_only_read_by(
                snapshot.module_nodes_by_file_path[source_path],
                source_path,
                fn,
                keep_names=forwarder.free_names if source_has_inlined_callers else frozenset(),
            )
        )
        return tuple(edits)


def require_none(
    answered: AnsweredMethod,
) -> None:
    name = answered.name
    double_quoted = f'"{name}"'
    single_quoted = f"'{name}'"
    lookups: tuple[str, ...] | None = None
    refused: list[ValueError] = []
    for parsed in answered.snapshot.parsed_modules:
        source = parsed.source
        if double_quoted not in source and single_quoted not in source:
            continue
        index = parsed.fact(ModuleNodeIndex)
        for node in index.string_constants:
            if node.value != name or docstring(node, index.parents):
                continue
            if lookups is None:
                lookups = answered.lookups_reaching_family()
                if not lookups:
                    return
            refused.append(
                NeedsInput(
                    f"{parsed.file_path!r}:{node.lineno} names {name!r} in a string, and "
                    f"{'; '.join(lookups)} look attributes up on the family by a name",
                    NeededInput.PROOF,
                )
            )
    NeedsInput.refuse_all(refused)

def docstring(node: ast.Constant, parents: Mapping[ast.AST, ast.AST]) -> bool:
    statement = parents.get(node)
    owner = parents.get(statement) if isinstance(statement, ast.Expr) else None
    return any(first is statement for block in StatementBlock.within((owner,)) for first in block.body[:1])


def _forwarded_names_tables(snapshot: CodemodSourceSnapshot, source_path: str, forwarder: _Forwarder | _StandaloneForwarderBody) -> tuple[ModuleSymbolTable, ...]:
    source = snapshot.sources_by_file_path[source_path]
    module = snapshot.module_nodes_by_file_path[source_path]
    local = ast.Module(body=list(forwarder.imports), type_ignores=[])
    return (
        ModuleSymbolTable(file_path=source_path, source=source, module=local),
        ModuleSymbolTable(file_path=source_path, source=source, module=module),
    )


def _forwarded_names_imports_into(snapshot: CodemodSourceSnapshot, source_path: str, forwarder: _Forwarder | _StandaloneForwarderBody, file_path: str) -> tuple[ModuleImportMutation, ...]:
    graph = snapshot.module_import_graph
    source_module = snapshot.module_nodes_by_file_path[source_path]
    unshadowed = frozenset(dir(builtins)) - LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(source_module.body)
    consumer = ModuleSymbolTable.indexed(snapshot, file_path)
    return tuple(
        ModuleImportMutation.from_source(
            file_path=file_path,
            import_source=import_source,
            rationale=f"The inlined call reads {name!r}.",
        )
        for name in sorted(forwarder.free_names - unshadowed)
        for import_source in _forwarded_names_imports_for(snapshot, source_path, forwarder, graph, consumer, name)
    )


def _forwarded_names_imports_for(snapshot: CodemodSourceSnapshot, source_path: str, forwarder: _Forwarder | _StandaloneForwarderBody, graph: SourceModuleImportGraph, consumer: ModuleSymbolTable, name: str) -> Iterator[str]:
    """The import `consumer` needs for `name`: one, or none when it already binds it."""

    for table in _forwarded_names_tables(snapshot, source_path, forwarder):
        resolved = table.import_binding_for_dependency(
            name, import_graph=graph, permits_guarded_import=False,
        )
        if resolved is None:
            continue
        binding, identity = resolved
        if identity.is_destination_declaration(
            graph, destination_path=consumer.file_path, bound_name=name,
        ) or consumer.satisfies_import_binding(name, identity, binding.request.scope, import_graph=graph):
            return
        if consumer.conflicts_with_import_binding(name, identity, import_graph=graph):
            raise NeedsInput(
                f"{consumer.file_path!r} binds {name!r}, which the inlined call reads, to another object",
                NeededInput.SOURCE_CHANGE,
            )
        yield identity.source_for(
            graph, importing_file_path=consumer.file_path, scope=binding.request.scope, bound_name=name,
        )
        return
    if name not in _forwarded_names_tables(snapshot, source_path, forwarder)[1].declared_names:
        raise NeedsInput(
            f"The forwarded call reads {name!r}, which {source_path!r} does not bind",
            NeededInput.PROOF,
        )
    if consumer.file_path == source_path:
        return
    if name in consumer.top_level_names:
        raise NeedsInput(
            f"{consumer.file_path!r} binds {name!r}, which the inlined call reads, to another object",
            NeededInput.SOURCE_CHANGE,
        )
    yield graph.required_import_source(
        importing_file_path=consumer.file_path, imported_file_path=source_path, imported_name=name,
    )


def method_deletion_offsets(
    geometry: SourceTextGeometry, method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[int, int]:
    """A method's whole lines, decorators included, plus one blank line after it if there is one."""

    lines = geometry.source.splitlines(keepends=True)
    first_line = statement_start_line(method)
    start = sum(len(line) for line in lines[: first_line - 1])
    end_line = method.end_lineno or method.lineno
    if end_line < len(lines) and not lines[end_line].strip():
        end_line += 1
    end = sum(len(line) for line in lines[:end_line])
    return start, end


def imports_only_read_by(
    module: ast.Module,
    source_path: str,
    node: ast.AST,
    *,
    keep_names: frozenset[str] = frozenset(),
) -> Iterator[ModuleImportMutation]:
    """Removals of the module's import bindings that only this node reads: they leave with it."""

    used_by_node = {name.id for name in ast.walk(node) if isinstance(name, ast.Name)}
    used_elsewhere = {
        name.id
        for name in ast.walk(module)
        if isinstance(name, ast.Name) and not _within(name, node)
    }
    for scope, names in ModuleImportScope.bound_in(module, used_by_node - used_elsewhere - keep_names):
        yield ModuleImportMutation.remove_bound_names(
            file_path=source_path,
            names=names,
            scope=scope,
        )


def _source_position(call: ast.Call, name: str) -> tuple[int, int]:
    return next(
        (node.lineno, node.col_offset)
        for node in ast.walk(call)
        if isinstance(node, ast.Name) and node.id == name
    )


def _plain_read(expression: ast.expr) -> bool:
    """A name, a constant, or attribute and constant-index reads over a name."""

    if isinstance(expression, (ast.Name, ast.Constant)):
        return True
    if isinstance(expression, ast.Attribute):
        return _plain_read(expression.value)
    if isinstance(expression, ast.Subscript):
        return isinstance(expression.slice, ast.Constant) and _plain_read(expression.value)
    return False


def _within(node: ast.AST, container: ast.AST) -> bool:
    node_span = ast_line_span(node)
    container_span = ast_line_span(container)
    return (
        node_span is not None
        and container_span is not None
        and container_span[0] <= node_span[0] <= container_span[1]
    )
