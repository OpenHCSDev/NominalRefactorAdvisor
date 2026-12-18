"""Rename a function or method parameter across its declaration, body, family overrides,
and every proved keyword call site in the repository, optionally updating its type annotation.
"""

from __future__ import annotations

import ast
from nominal_refactor_advisor.codemod_call_binding import _module_calls_by_line
import keyword as keyword_module
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import (
    CallNodeCollector,
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.call_binding import CompactFunctionSignature
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.local_dataflow import FunctionNode
from nominal_refactor_advisor.native_call import CallAuthority
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.product_flow import (
    CompactFlowContext,
    CompactFunctionCall,
    CompactFunctionDeclaration,
)
from nominal_refactor_advisor.product_flow_authority import CompactFunctionCallResolution
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod,
    AnsweredUse,
    MethodCall,
    TypedReceiver,
)
from nominal_refactor_advisor.refactors.member_rename import AnnotatedRenamePayloadMixin
from nominal_refactor_advisor.source_execution import SourceInitializerSignatureCall
from nominal_refactor_advisor.source_geometry import SourceByteSpan


class ParameterMethodCalls(AnsweredMethod):
    """Keep super-shaped reads until the original native invocation names its ABI.

    Lexical membership is neither a destination nor an exclusion proof. In
    particular, an explicit super call outside the family still needs binding.
    Other member operations retain AnsweredMethod's existing super policy.
    """

    def collect_super_references(
        self, receiver: TypedReceiver, parents: Mapping[ast.AST, ast.AST],
        receivers: list[TypedReceiver],
    ) -> None:
        receivers.append(receiver)

    @cached_property
    def _modules_by_file(self) -> dict[str, tuple[ParsedModule, ...]]:
        """Index owner metadata once without projecting or resolving any module."""
        modules: dict[str, list[ParsedModule]] = {}
        for module in self.snapshot.product_flow_repository.modules:
            modules.setdefault(module.file_path, []).append(module)
        return {file_path: tuple(owners) for file_path, owners in modules.items()}

    @cached_property
    def _call_sites_by_file(
        self,
    ) -> dict[str, dict[SourceByteSpan, tuple[tuple[CompactFlowContext, CompactFunctionCall], ...]]]:
        return {}

    def call_sites_for_file(
        self, file_path: str,
    ) -> dict[SourceByteSpan, tuple[tuple[CompactFlowContext, CompactFunctionCall], ...]]:
        """Index raw occurrences once for a requested file; resolve none here.

        Preserve all matching owners, contexts and calls in repository order.
        In particular, repeated contexts at one span must remain ambiguous.
        """
        if file_path not in self._call_sites_by_file:
            repository = self.snapshot.product_flow_repository
            sites: dict[SourceByteSpan, list[tuple[CompactFlowContext, CompactFunctionCall]]] = {}
            for module in self._modules_by_file.get(file_path, ()):
                for context in repository.source_projection(module).compact.flow_contexts:
                    if context.file_path != file_path:
                        continue
                    for call in context.flow.calls:
                        sites.setdefault(call.target_use.source_span, []).append((context, call))
            self._call_sites_by_file[file_path] = {
                span: tuple(occurrences) for span, occurrences in sites.items()
            }
        return self._call_sites_by_file[file_path]

    def call_resolutions_for_target(
        self, file_path: str, span: SourceByteSpan,
    ) -> tuple[CompactFunctionCallResolution, ...]:
        """Resolve only the selected site's original, multiplicity-preserved calls."""
        repository = self.snapshot.product_flow_repository
        return tuple(
            repository.resolve_function_call(context, call)
            for context, call in self.call_sites_for_file(file_path).get(span, ())
        )

    def declarations_for_targets(
        self, targets: frozenset[tuple[str, SourceByteSpan]],
    ) -> dict[tuple[str, SourceByteSpan], CompactFunctionDeclaration]:
        """Project exact native target owners before filtering their declarations.

        Unrelated files cannot own these compilation/file/span handles. Selecting
        by file identity retains ambiguous module names and all matching owners;
        the existing declaration multiplicity authority still decides uniqueness.
        """
        repository = self.snapshot.product_flow_repository
        target_files = frozenset(file_path for file_path, _ in targets)
        return UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(
            (
                declaration
                for module in repository.modules
                if module.native_compilation.identity.file_path in target_files
                for declaration in repository.source_projection(module).compact.function_declarations
                if (declaration.execution.compilation.file_path, declaration.source_span) in targets
            ),
            lambda declaration: (declaration.execution.compilation.file_path, declaration.source_span),
        )

    def answering_parameter_calls(
        self, keyword: str, targets: frozenset[tuple[str, SourceByteSpan]],
    ) -> tuple[AnsweredUse, ...]:
        repository = self.snapshot.product_flow_repository
        declarations = self.declarations_for_targets(targets)
        for target in targets:
            if target not in declarations:
                raise NeedsInput("Parameter target needs one exact native declaration", NeededInput.PROOF)
        executions = tuple(
            (declaration.execution.compilation, declaration.source_span)
            for declaration in declarations.values()
        )
        ordinary: list[TypedReceiver] = []
        native: list[AnsweredUse] = []
        for receiver in self.references():
            if not receiver.may_pass_keyword(keyword):
                continue
            if ExpressionReference.decoded(receiver.expression).callee.attribute_chain != ("super",):
                ordinary.append(receiver)
                continue
            site = receiver.site
            if site is None:
                raise NeedsInput(f"{receiver.where} needs original super invocation binding", NeededInput.PROOF)
            call = site.require_parameter_invocation(receiver.where)
            resolutions = self.call_resolutions_for_target(
                site.file_path, SourceByteSpan.require_node(site.attribute),
            )
            if len(resolutions) != 1:
                raise NeedsInput(f"{receiver.where} needs one exact super call flow", NeededInput.PROOF)
            resolution = resolutions[0]
            try:
                bound = resolution.target_resolution.require_signature_binding(
                    repository.native_reference_environment(receiver.parsed),
                    resolution.context, resolution.call,
                )
            except (TypeError, ValueError) as error:
                raise NeedsInput(
                    f"{receiver.where} super destination needs native binding: {error}",
                    NeededInput.PROOF,
                ) from error
            selected = tuple(
                declaration for declaration in bound
                if (declaration.execution.compilation, declaration.source_span) in executions
            )
            if selected and len(selected) != len(bound):
                raise NeedsInput(f"{receiver.where} super destination has mixed declarations", NeededInput.PROOF)
            if selected:
                native.append(MethodCall(site.file_path, site.attribute, call))
        return self.answered_uses(self.reaching(ordinary), additional=native)


def all_parameter_names(args: ast.arguments) -> frozenset[str]:
    return frozenset(
        arg.arg
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *variadic_parameters(args),
        )
    )


def _locate_parameter(
    fn: FunctionNode,
    parameter_name: str,
) -> ast.arg | None:
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        if arg.arg == parameter_name:
            return arg
    return None


def _comprehension_bound_names(generators: list[ast.comprehension]) -> frozenset[str]:
    names: set[str] = set()
    for generator in generators:
        for sub in ast.walk(generator.target):
            ident = ExpressionReference.decoded(sub).identifier
            if ident is not None:
                names.add(ident)
    return frozenset(names)


class _ParameterBodyNameVisitor(ast.NodeVisitor):
    """Collects every lexical `ast.Name` in a function body referring to `parameter_name`."""

    def __init__(self, parameter_name: str) -> None:
        self.parameter_name = parameter_name
        self.matches: list[ast.Name] = []

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.parameter_name:
            self.matches.append(node)

    def _visit_nested_function(self, node: FunctionNode) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        for ann in declared_annotations(node):
            self.visit(ann)
        nested_params = all_parameter_names(node.args)
        nested_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
        if self.parameter_name not in nested_params and self.parameter_name not in nested_bound:
            for stmt in node.body:
                self.visit(stmt)

    visit_FunctionDef = _visit_nested_function
    visit_AsyncFunctionDef = _visit_nested_function

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        if self.parameter_name not in all_parameter_names(node.args):
            self.visit(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)

    def _visit_sequence_comp(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp,
    ) -> None:
        gens = node.generators
        if gens:
            self.visit(gens[0].iter)
        if self.parameter_name not in _comprehension_bound_names(gens):
            self.visit(node.elt)
            for idx, gen in enumerate(gens):
                if idx > 0:
                    self.visit(gen.iter)
                for cond in gen.ifs:
                    self.visit(cond)

    visit_ListComp = _visit_sequence_comp
    visit_SetComp = _visit_sequence_comp
    visit_GeneratorExp = _visit_sequence_comp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        gens = node.generators
        if gens:
            self.visit(gens[0].iter)
        if self.parameter_name not in _comprehension_bound_names(gens):
            self.visit(node.key)
            self.visit(node.value)
            for idx, gen in enumerate(gens):
                if idx > 0:
                    self.visit(gen.iter)
                for cond in gen.ifs:
                    self.visit(cond)


def parameter_body_names(fn: FunctionNode, parameter_name: str) -> list[ast.Name]:
    visitor = _ParameterBodyNameVisitor(parameter_name)
    for stmt in fn.body:
        visitor.visit(stmt)
    return visitor.matches


def require_free_parameter_name(
    fn: FunctionNode,
    file_path: str,
    new_name: str,
    change: str,
) -> None:
    """Refuse when `fn` already declares, binds or reads `new_name`: `change` (which
    makes `new_name` a parameter) would collide with it or shadow what it reads."""

    if new_name in all_parameter_names(fn.args):
        raise NeedsInput(
            f"{file_path}:{fn.lineno} `{fn.name}` already declares parameter {new_name!r}",
            NeededInput.SOURCE_CHANGE,
        )
    if new_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(fn.body):
        raise NeedsInput(
            f"{file_path}:{fn.lineno} `{fn.name}` already binds local {new_name!r}",
            NeededInput.SOURCE_CHANGE,
        )
    for node in parameter_body_names(fn, new_name):
        raise NeedsInput(
            f"{file_path}:{node.lineno} `{fn.name}` already reads {new_name!r}; "
            f"{change} would shadow it",
            NeededInput.SOURCE_CHANGE,
        )


class _FunctionDefProbe(ShallowAstNodeProbe):
    """Narrows a single AST node to `FunctionDef | AsyncFunctionDef`."""

    def __init__(self) -> None:
        self.found: FunctionNode | None = None

    def _record(self, node: FunctionNode) -> None:
        self.found = node

    visit_FunctionDef = _record
    visit_AsyncFunctionDef = _record


def as_function_node(node: ast.AST) -> FunctionNode | None:
    probe = _FunctionDefProbe()
    probe.visit(node)
    return probe.found


def _method_in_class_body(
    class_node: ast.ClassDef,
    method_name: str,
) -> FunctionNode | None:
    for stmt in class_node.body:
        fn = as_function_node(stmt)
        if fn is not None and fn.name == method_name:
            return fn
    return None


def declaring_class(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    method_qualname: str,
) -> tuple[ResolvedClassTarget, str]:
    """The class a `Class.method` qualname declared in `file_path` names, and the method's name."""

    class_qualname, method_name = method_qualname.rsplit(".", 1)
    return (
        ResolvedClassTarget.from_rewrite_target(
            snapshot, SourceRewriteTarget.for_symbol(file_path, class_qualname),
        ),
        method_name,
    )


def overriding_declarations(
    answered: AnsweredMethod,
    method_name: str,
) -> tuple[tuple[str, FunctionNode], ...]:
    """Each family class below the method's class that declares `method_name` again in
    its own body, with the file declaring it."""

    class_index = answered.snapshot.required_class_family_index
    found: list[tuple[str, FunctionNode]] = []
    for desc_sym in sorted(answered.descendants):
        desc_cls = class_index.class_for(desc_sym)
        if desc_cls is None:
            continue
        override_fn = _method_in_class_body(desc_cls.node, method_name)
        if override_fn is not None:
            found.append((desc_cls.file_path, override_fn))
    return tuple(found)


class DirectCallProbe(ShallowAstNodeProbe):
    """Checks whether a parent node is an `ast.Call` whose `func` is `expected_func`."""

    def __init__(self, expected_func: ast.AST) -> None:
        self.expected_func = expected_func
        self.calls: list[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        if node.func is self.expected_func:
            self.calls.append(node)

    @classmethod
    def matched_calls(cls, parent: ast.AST, expected_func: ast.AST) -> list[ast.Call]:
        probe = cls(expected_func)
        probe.visit(parent)
        return probe.calls


def _collect_call_keyword_replacements(
    file_path: str,
    geometry: SourceTextGeometry,
    call: ast.Call,
    qualname: str,
    parameter_name: str,
    new_name: str,
    out: dict[str, list[SourceTextSpanReplacement]],
) -> None:
    keywords = CallKeywords.of(call.keywords)
    if keywords.splats:
        raise NeedsInput(
            f"{file_path}:{call.lineno} passes `**` keyword splat to `{qualname}`; "
            f"prove keys do not include {parameter_name!r} before renaming",
            NeededInput.PROOF,
        )
    for named in keywords.named:
        if named.name == parameter_name:
            kw_start, _ = geometry.required_node_offsets(named.node)
            out.setdefault(file_path, []).append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=kw_start,
                    end_offset=kw_start + len(parameter_name),
                    replacement_source=new_name,
                )
            )


def geometry_for(
    snapshot: CodemodSourceSnapshot,
    geometries: dict[str, SourceTextGeometry],
    file_path: str,
) -> SourceTextGeometry:
    geometry = geometries.get(file_path)
    if geometry is None:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
        geometries[file_path] = geometry
    return geometry


def _top_level_function_call_replacements(
    snapshot: CodemodSourceSnapshot,
    target_symbol: str,
    qualname: str,
    parameter_name: str,
    new_name: str,
    geometries: dict[str, SourceTextGeometry],
    out: dict[str, list[SourceTextSpanReplacement]],
) -> None:
    for parsed in snapshot.parsed_modules:
        authority = ModuleNominalBindingAuthority(parsed)
        collector = CallNodeCollector()
        collector.visit(parsed.module)
        for node in collector.calls:
            resolved = authority.qualified_name_at(node.func, line=node.lineno)
            if resolved != target_symbol:
                continue
            geometry = geometry_for(snapshot, geometries, parsed.file_path)
            _collect_call_keyword_replacements(
                parsed.file_path,
                geometry,
                node,
                qualname,
                parameter_name,
                new_name,
                out,
            )



def _proved_member_call_targets(
    snapshot: CodemodSourceSnapshot,
    uses: tuple[AnsweredUse, ...],
) -> dict[tuple[str, SourceByteSpan], ast.Call]:
    calls_by_file: dict[str, dict[int, tuple[ast.Call, ...]]] = {}
    targets: dict[tuple[str, SourceByteSpan], ast.Call] = {}
    for use in uses:
        by_line = calls_by_file.get(use.file_path)
        if by_line is None:
            by_line = _module_calls_by_line(
                snapshot.parsed_module_for_source_path(use.file_path).module
            )
            calls_by_file[use.file_path] = by_line
        for call_node in by_line.get(use.attribute.lineno, ()):
            if call_node.func is use.attribute:
                targets[(use.file_path, SourceByteSpan.require_node(use.attribute))] = call_node
                break
    return targets


def _method_call_keyword_replacements(
    answered: AnsweredMethod,
    initializer_declarations: frozenset[FunctionNode],
    member_receivers: frozenset[tuple[str, SourceByteSpan]],
    member_targets: Mapping[tuple[str, SourceByteSpan], ast.Call],
    target_qualname: str,
    parameter_name: str,
    new_name: str,
    geometries: dict[str, SourceTextGeometry],
    out: dict[str, list[SourceTextSpanReplacement]],
) -> None:
    snapshot = answered.snapshot
    repository = snapshot.product_flow_repository
    if initializer_declarations:
        class_symbols = frozenset((answered.symbol, *answered.descendants))
        try:
            repository.require_tracked_class_uses(
                class_symbols, member_receivers=member_receivers
            )
        except ValueError as error:
            raise NeedsInput(
                f"Initializer caller coverage needs {error}", NeededInput.PROOF
            ) from error
    for resolution in repository.function_call_resolutions:
        if not any(
            argument.is_unpacked or argument.name == parameter_name
            for argument in resolution.call.arguments.keywords
        ):
            continue
        parsed = snapshot.parsed_module_for_source_path(resolution.context.file_path)
        try:
            authority: CallAuthority
            environment = repository.native_reference_environment(parsed)
            proved_member_call = member_targets.get(
                (
                    resolution.context.file_path,
                    resolution.call.target_use.source_span,
                )
            )
            call_node: ast.Call
            if proved_member_call is not None:
                try:
                    authority = environment.call_authority(
                        resolution.context, resolution.call
                    )
                    bound_declarations = authority.require_signature_binding()
                except ValueError:
                    call_node = proved_member_call
                    call_target_qualname = target_qualname
                else:
                    if not any(
                        name == parameter_name
                        for declaration in bound_declarations
                        for _, name, _ in declaration.call_signature.binding_interface
                    ):
                        continue
                    call_node = authority.node
                    call_target_qualname = bound_declarations[0].identity.qualname
            elif initializer_declarations:
                initializer = resolution.target_resolution.initializer_signature_call(
                    environment, resolution.context, resolution.call
                )
                if initializer is None or initializer.initializer.node not in initializer_declarations:
                    continue
                bound_declarations = initializer.require_signature_binding()
                if not any(
                    name == parameter_name
                    for declaration in bound_declarations
                    for _, name, _ in declaration.call_signature.binding_interface
                ):
                    continue
                call_node = initializer.node
                call_target_qualname = bound_declarations[0].identity.qualname
            else:
                continue
        except ValueError as error:
            raise NeedsInput(
                f"{parsed.file_path}:{resolution.call.line} call keyword "
                f"{parameter_name!r} needs {error}",
                NeededInput.PROOF,
            ) from error
        _collect_call_keyword_replacements(
            parsed.file_path,
            geometry_for(snapshot, geometries, parsed.file_path),
            call_node,
            call_target_qualname,
            parameter_name,
            new_name,
            out,
        )


def _declaration_and_body_replacements(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    fn: FunctionNode,
    arg: ast.arg,
    parameter_name: str,
    new_name: str,
    geometries: dict[str, SourceTextGeometry],
    out: dict[str, list[SourceTextSpanReplacement]],
) -> None:
    geometry = geometry_for(snapshot, geometries, file_path)
    arg_start, _ = geometry.required_node_offsets(arg)
    name_end = arg_start + len(parameter_name)
    file_reps = out.setdefault(file_path, [])
    file_reps.append(
        SourceTextSpanReplacement.from_offsets(
            start_offset=arg_start,
            end_offset=name_end,
            replacement_source=new_name,
        )
    )
    for name_node in parameter_body_names(fn, parameter_name):
        start, end = geometry.required_node_offsets(name_node)
        file_reps.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=new_name,
            )
        )


def _annotated_declaration_replacements(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    fn: FunctionNode,
    arg: ast.arg,
    parameter_name: str,
    new_name: str,
    annotation_source: str,
    geometries: dict[str, SourceTextGeometry],
    out: dict[str, list[SourceTextSpanReplacement]],
) -> None:
    geometry = geometry_for(snapshot, geometries, file_path)
    arg_start, _ = geometry.required_node_offsets(arg)
    name_end = arg_start + len(parameter_name)
    file_reps = out.setdefault(file_path, [])
    existing_annotations = declared_annotations(arg)
    if existing_annotations:
        if new_name != parameter_name:
            file_reps.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=arg_start,
                    end_offset=name_end,
                    replacement_source=new_name,
                )
            )
        ann_start, ann_end = geometry.required_node_offsets(existing_annotations[0])
        file_reps.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=ann_start,
                end_offset=ann_end,
                replacement_source=annotation_source,
            )
        )
    else:
        file_reps.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=arg_start,
                end_offset=name_end,
                replacement_source=f"{new_name}: {annotation_source}",
            )
        )
    if new_name != parameter_name:
        for name_node in parameter_body_names(fn, parameter_name):
            start, end = geometry.required_node_offsets(name_node)
            file_reps.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=new_name,
                )
            )


@dataclass(frozen=True, kw_only=True)
class RenameFunctionParameterOperation(
    AnnotatedRenamePayloadMixin, RepositorySourceReprovedOperation
):
    """Rename `parameter_name` of a function or class method to `new_name` across its
    declaration, lexical body reads, overriding family methods, and every proved keyword
    call site in the repository. Optionally updates the parameter's annotation and adds
    its companion import."""

    parameter_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    new_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        annotation_source = self.validated_annotation()
        if not self.new_name.isidentifier() or keyword_module.iskeyword(self.new_name):
            raise NeedsInput(
                f"renaming parameter needs a valid Python identifier, not {self.new_name!r}",
                NeededInput.SOURCE_CHANGE,
            )
        if self.new_name == self.parameter_name and annotation_source is None:
            raise NeedsInput(
                f"renaming parameter {self.parameter_name!r} needs a different new_name or a new_annotation",
                NeededInput.SOURCE_CHANGE,
            )

        _target_id, target, target_node = self.target_node_from_context(snapshot)
        fn_node = as_function_node(target_node)
        if fn_node is None:
            raise NeedsInput(
                f"{self.operation_key()} requires a function or method target, got {type(target_node).__name__}",
                NeededInput.SOURCE_CHANGE,
            )

        primary_arg = _locate_parameter(fn_node, self.parameter_name)
        if primary_arg is None:
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{target.qualname}` declares no parameter {self.parameter_name!r}",
                NeededInput.SOURCE_CHANGE,
            )

        geometries: dict[str, SourceTextGeometry] = {}
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        annotated_files: set[str] = set()
        method_targets: list[tuple[str, FunctionNode, ast.arg]] = [
            (target.file_path, fn_node, primary_arg)
        ]

        answered: ParameterMethodCalls | None = None
        if "." in target.qualname:
            try:
                source_class, method_name = declaring_class(snapshot, target.file_path, target.qualname)
            except ValueError:
                source_class = None
                method_name = ""
            if source_class is not None:
                answered = ParameterMethodCalls(snapshot, source_class, fn_node)
                for override_path, override_fn in overriding_declarations(answered, method_name):
                    override_arg = _locate_parameter(override_fn, self.parameter_name)
                    if override_arg is not None:
                        method_targets.append((override_path, override_fn, override_arg))

        if self.new_name != self.parameter_name:
            for decl_path, decl_fn, _ in method_targets:
                require_free_parameter_name(
                    decl_fn,
                    decl_path,
                    self.new_name,
                    f"renaming {self.parameter_name!r} to {self.new_name!r}",
                )

        for decl_path, decl_fn, decl_arg in method_targets:
            if annotation_source is not None:
                annotated_files.add(decl_path)
                _annotated_declaration_replacements(
                    snapshot,
                    decl_path,
                    decl_fn,
                    decl_arg,
                    self.parameter_name,
                    self.new_name,
                    annotation_source,
                    geometries,
                    replacements_by_file,
                )
            elif self.new_name != self.parameter_name:
                _declaration_and_body_replacements(
                    snapshot,
                    decl_path,
                    decl_fn,
                    decl_arg,
                    self.parameter_name,
                    self.new_name,
                    geometries,
                    replacements_by_file,
                )

        keyword_declarations = frozenset(
            decl_fn
            for _, decl_fn, _ in method_targets
            if any(
                name == self.parameter_name
                for _, name, _ in CompactFunctionSignature.from_arguments(
                    decl_fn.args
                ).binding_interface
            )
        )
        if self.new_name != self.parameter_name and keyword_declarations:
            if answered is not None:
                try:
                    uses = answered.answering_parameter_calls(
                        self.parameter_name,
                        frozenset(
                            (path, SourceByteSpan.require_node(fn))
                            for path, fn, _ in method_targets
                        ),
                    )
                except NeedsInput:
                    raise
                except ValueError as error:
                    raise NeedsInput(
                        f"renaming parameter `{target.qualname}({self.parameter_name})` needs {error}",
                        NeededInput.SOURCE_CHANGE,
                    ) from error
                _method_call_keyword_replacements(
                    answered,
                    frozenset(decl_fn for _, decl_fn, _ in method_targets)
                    if fn_node.name == SourceInitializerSignatureCall.initializer_name
                    else frozenset(),
                    frozenset(
                        (use.file_path, SourceByteSpan.require_node(use.attribute.value))
                        for use in uses
                    ),
                    _proved_member_call_targets(snapshot, uses),
                    target.qualname,
                    self.parameter_name,
                    self.new_name,
                    geometries,
                    replacements_by_file,
                )
            else:
                decl_module = snapshot.parsed_module_for_source_path(target.file_path)
                target_symbol = f"{decl_module.module_name}.{fn_node.name}"
                _top_level_function_call_replacements(
                    snapshot,
                    target_symbol,
                    target.qualname,
                    self.parameter_name,
                    self.new_name,
                    geometries,
                    replacements_by_file,
                )

        rationale = self.rationale or (
            f"Rename parameter {self.parameter_name!r} to {self.new_name!r} on `{target.qualname}`."
        )
        edits: list[NominalSourceEdit] = []
        for file_path, file_reps in sorted(replacements_by_file.items()):
            ordered = sorted(file_reps, key=lambda item: (item.start_offset, item.end_offset))
            edits.extend(
                geometry_for(snapshot, geometries, file_path).physical_edits(
                    file_path=file_path,
                    replacements=ordered,
                    rationale=rationale,
                )
            )
        edits.extend(self.import_mutations(annotated_files, rationale=rationale))
        return tuple(edits)
