"""Detector for class/static capability helper calls omitting an already-bound `= None` kwarg."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    IssueDetector,
    NonNestedScopeVisitor,
    ShallowMethodVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.omitted_optional_arg import (
    OptionalKwargMethodCatalog,
    _block_always_exits,
    _calls_in_statement_without_nested_defs,
    _collect_class_self_attrs,
    _explicit_keyword_names,
    _extract_target_names,
    _function_parameter_names,
    _header_calls,
    _is_class_or_static_method,
    _is_test_path,
    _none_narrowed_binding,
    _optional_none_kwonly_names,
    _OptionalKwargMethod,
    _reference_parts,
    _statement_assigned_targets,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_runtime import FindingRecipeActionKey
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactor_concepts import OmittedOptionalCapabilityArgConcept
from nominal_refactor_advisor.refactors.omitted_optional_arg import PassAvailableOptionalArgOperation
from nominal_refactor_advisor.refactors.omitted_optional_arg import PassAvailableOptionalArgProof
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget


@dataclass(frozen=True)
class CompactOptionalArgCall(RestatingSite):
    """Compact per-call record for omitted optional capability kwarg analysis."""

    enclosing_class_symbol: str
    has_self: bool
    has_cls: bool
    in_init: bool
    receiver_parts: tuple[str, ...]
    method_name: str
    passed_keywords: frozenset[str]
    bound_locals: frozenset[str]
    bound_init_self_attrs: frozenset[str]
    excluded_self_attrs: frozenset[str]
    assigned_locals: frozenset[str]
    assigned_self_attrs: frozenset[str]

    def targets_enclosing_class(self) -> bool:
        if not self.enclosing_class_symbol or len(self.receiver_parts) != 1:
            return False
        head = self.receiver_parts[0]
        return (head == "self" and self.has_self) or (head == "cls" and self.has_cls)


@dataclass(frozen=True)
class OmittedOptionalArgProjectionSite(RestatingSite):
    """Per-module compact payload carrying optional-kwarg methods, self attrs, and calls."""

    module_name: str
    methods: tuple[_OptionalKwargMethod, ...]
    direct_self_attrs: tuple[tuple[str, frozenset[str]], ...]
    calls: tuple[CompactOptionalArgCall, ...]


@dataclass(frozen=True)
class OmittedOptionalArgProjectionModule(RestatingSiteModule):
    """Compact module projection for omitted optional capability arguments."""

    sites: tuple[OmittedOptionalArgProjectionSite, ...]


@dataclass(frozen=True)
class OptionalKwargMethodCatalogSite(RestatingSite):
    """Per-module compact payload carrying only optional-kwarg method declarations."""

    methods: tuple[_OptionalKwargMethod, ...]


@dataclass(frozen=True)
class OptionalKwargMethodCatalogModule(RestatingSiteModule):
    """Compact module projection for optional-kwarg method declarations."""

    sites: tuple[OptionalKwargMethodCatalogSite, ...]


class _SelfAttrTargetProbe(ast.NodeVisitor):
    """Detect `del self.attr` targets without AST type switches."""

    def __init__(self) -> None:
        self.self_attr = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        parts = _reference_parts(node.value)
        if parts == ("self",):
            self.self_attr = node.attr


class _AttrCallExtractor(ast.NodeVisitor):
    """Extract `(receiver_parts, method_name)` from an attribute call target."""

    def __init__(self) -> None:
        self.receiver_parts: tuple[str, ...] = ()
        self.method_name = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receiver_parts = _reference_parts(node.value)
        self.method_name = node.attr


class _OmittedArgBlockWalker(NonNestedScopeVisitor):
    """Walk one statement block tracking bound locals/self attrs without AST type switches."""

    def __init__(
        self,
        *,
        file_path: str,
        function_name: str,
        caller_symbol: str,
        enclosing_class_symbol: str,
        has_self: bool,
        has_cls: bool,
        in_init: bool,
        bound_locals: frozenset[str],
        bound_init_self_attrs: frozenset[str],
        excluded_self_attrs: frozenset[str],
        out: list[CompactOptionalArgCall],
    ) -> None:
        self._file_path = file_path
        self._function_name = function_name
        self._caller_symbol = caller_symbol
        self._enclosing_class_symbol = enclosing_class_symbol
        self._has_self = has_self
        self._has_cls = has_cls
        self._in_init = in_init
        self._current_locals = set(bound_locals)
        self._current_init_self = set(bound_init_self_attrs)
        self._current_excluded_self = set(excluded_self_attrs)
        self._out = out
        self._current_stmt: ast.stmt | None = None

    def walk(self, statements: Sequence[ast.stmt]) -> None:
        for stmt in statements:
            self._current_stmt = stmt
            self.visit(stmt)

    def _spawn(
        self,
        statements: Sequence[ast.stmt],
        *,
        bound_locals: frozenset[str],
        bound_init_self_attrs: frozenset[str],
        excluded_self_attrs: frozenset[str],
    ) -> None:
        if not statements:
            return
        _OmittedArgBlockWalker(
            file_path=self._file_path,
            function_name=self._function_name,
            caller_symbol=self._caller_symbol,
            enclosing_class_symbol=self._enclosing_class_symbol,
            has_self=self._has_self,
            has_cls=self._has_cls,
            in_init=self._in_init,
            bound_locals=bound_locals,
            bound_init_self_attrs=bound_init_self_attrs,
            excluded_self_attrs=excluded_self_attrs,
            out=self._out,
        ).walk(statements)

    def _record_calls(
        self,
        calls: Sequence[ast.Call],
        assigned_locals: frozenset[str],
        assigned_self_attrs: frozenset[str],
    ) -> None:
        for call in calls:
            probe = _AttrCallExtractor()
            probe.visit(call.func)
            method_name = probe.method_name
            parts = probe.receiver_parts
            if not method_name or not parts:
                continue
            if method_name.startswith("_") or method_name == self._function_name:
                continue
            passed_keywords = _explicit_keyword_names(call)
            if passed_keywords is None:
                continue
            self._out.append(
                CompactOptionalArgCall(
                    file_path=self._file_path,
                    lineno=call.lineno,
                    symbol=self._caller_symbol,
                    group=self._caller_symbol,
                    detail=(*parts, method_name),
                    enclosing_class_symbol=self._enclosing_class_symbol,
                    has_self=self._has_self,
                    has_cls=self._has_cls,
                    in_init=self._in_init,
                    receiver_parts=parts,
                    method_name=method_name,
                    passed_keywords=passed_keywords,
                    bound_locals=frozenset(self._current_locals),
                    bound_init_self_attrs=frozenset(self._current_init_self),
                    excluded_self_attrs=frozenset(self._current_excluded_self),
                    assigned_locals=assigned_locals,
                    assigned_self_attrs=assigned_self_attrs,
                )
            )

    def _visit_compound(
        self,
        stmt: ast.stmt,
        blocks: Sequence[Sequence[ast.stmt]],
    ) -> None:
        assigned_locals, assigned_self_attrs = _statement_assigned_targets(stmt)
        self._record_calls(_header_calls(stmt), assigned_locals, assigned_self_attrs)
        sub_locals = frozenset(self._current_locals | assigned_locals)
        sub_init_self = frozenset(self._current_init_self)
        sub_excluded_self = frozenset(self._current_excluded_self)
        for block in blocks:
            self._spawn(
                block,
                bound_locals=sub_locals,
                bound_init_self_attrs=sub_init_self,
                excluded_self_attrs=sub_excluded_self,
            )

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            probe = _SelfAttrTargetProbe()
            probe.visit(target)
            if probe.self_attr:
                self._current_init_self.discard(probe.self_attr)
                self._current_excluded_self.add(probe.self_attr)
            else:
                for deleted_name in _extract_target_names(target):
                    self._current_locals.discard(deleted_name)

    def visit_If(self, node: ast.If) -> None:
        assigned_locals, assigned_self_attrs = _statement_assigned_targets(node)
        self._record_calls(_header_calls(node), assigned_locals, assigned_self_attrs)
        sub_locals = frozenset(self._current_locals | assigned_locals)
        sub_init_self = frozenset(self._current_init_self)
        sub_excluded_self = frozenset(self._current_excluded_self)
        true_local, true_attr = _none_narrowed_binding(node.test, on_true=True)
        false_local, false_attr = _none_narrowed_binding(node.test, on_true=False)
        self._spawn(
            node.body,
            bound_locals=sub_locals - ({true_local} if true_local else set()),
            bound_init_self_attrs=sub_init_self
            - ({true_attr} if true_attr else set()),
            excluded_self_attrs=sub_excluded_self
            | ({true_attr} if true_attr else set()),
        )
        self._spawn(
            node.orelse,
            bound_locals=sub_locals - ({false_local} if false_local else set()),
            bound_init_self_attrs=sub_init_self
            - ({false_attr} if false_attr else set()),
            excluded_self_attrs=sub_excluded_self
            | ({false_attr} if false_attr else set()),
        )
        if _block_always_exits(node.body):
            if false_local:
                self._current_locals.discard(false_local)
            if false_attr:
                self._current_init_self.discard(false_attr)
                self._current_excluded_self.add(false_attr)

    def visit_For(self, node: ast.For) -> None:
        self._visit_compound(node, (node.body, node.orelse))

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_compound(node, (node.body, node.orelse))

    def visit_While(self, node: ast.While) -> None:
        self._visit_compound(node, (node.body, node.orelse))

    def visit_With(self, node: ast.With) -> None:
        self._visit_compound(node, (node.body,))

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_compound(node, (node.body,))

    def visit_Try(self, node: ast.Try) -> None:
        blocks: list[Sequence[ast.stmt]] = [node.body]
        for handler in node.handlers:
            blocks.append(handler.body)
        blocks.extend((node.orelse, node.finalbody))
        self._visit_compound(node, blocks)

    def generic_visit(self, node: ast.AST) -> None:
        stmt = self._current_stmt
        if stmt is None or stmt is not node:
            return
        assigned_locals, assigned_self_attrs = _statement_assigned_targets(stmt)
        self._record_calls(
            _calls_in_statement_without_nested_defs(stmt),
            assigned_locals,
            assigned_self_attrs,
        )
        self._current_locals.update(assigned_locals)
        if self._in_init:
            self._current_init_self.update(assigned_self_attrs)
            self._current_excluded_self.difference_update(assigned_self_attrs)


def _has_first_param(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_class_symbol: str,
    param_name: str,
) -> bool:
    if not enclosing_class_symbol:
        return False
    all_pos = (*func.args.posonlyargs, *func.args.args)
    return bool(all_pos) and all_pos[0].arg == param_name


class _OmittedArgCatalogCollector(ShallowMethodVisitor):
    """Collect optional-kwarg class/static methods and `self` attrs per class."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_stack: list[str] = []
        self.methods: list[_OptionalKwargMethod] = []
        self.direct_self_attrs: list[tuple[str, frozenset[str]]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        class_symbol = f"{self._module.module_name}.{'.'.join(self._class_stack)}"
        self.direct_self_attrs.append((class_symbol, _collect_class_self_attrs(node)))
        for stmt in node.body:
            self.visit(stmt)
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._class_stack:
            return
        if not node.decorator_list or not node.args.kwonlyargs:
            return
        if node.name.startswith("_") or not _is_class_or_static_method(node):
            return
        kw_names = _optional_none_kwonly_names(node)
        if kw_names:
            class_symbol = f"{self._module.module_name}.{'.'.join(self._class_stack)}"
            self.methods.append(
                _OptionalKwargMethod(
                    owner_symbol=class_symbol,
                    owner_file_path=self._module.file_path,
                    owner_line=node.lineno,
                    method_name=node.name,
                    optional_kwonly_names=kw_names,
                )
            )


_COMPOUND_STMT_TYPES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
)


def _iter_shallow_class_defs(
    node: ast.AST, prefix: tuple[str, ...]
) -> Iterator[tuple[tuple[str, ...], ast.ClassDef]]:
    """Yield `(qualname_parts, ClassDef)` matching `ShallowMethodVisitor` traversal."""

    for child in ast.iter_child_nodes(node):
        child_type = type(child)
        if child_type is ast.ClassDef:
            assert isinstance(child, ast.ClassDef)
            next_prefix = (*prefix, child.name)
            yield (next_prefix, child)
            yield from _iter_shallow_class_defs(child, next_prefix)
        elif child_type in _COMPOUND_STMT_TYPES:
            yield from _iter_shallow_class_defs(child, prefix)


def _collect_module_optional_kwarg_methods(
    parsed_module: ParsedModule,
) -> list[_OptionalKwargMethod]:
    """Fast catalog-only pass collecting `@classmethod`/`@staticmethod` optional-None methods."""

    if _is_test_path(parsed_module.file_path):
        return []
    source = parsed_module.source
    if "classmethod" not in source and "staticmethod" not in source:
        return []
    if "None" not in source:
        return []
    methods: list[_OptionalKwargMethod] = []
    for qualname_parts, class_node in _iter_shallow_class_defs(parsed_module.module, ()):
        class_symbol = f"{parsed_module.module_name}.{'.'.join(qualname_parts)}"
        for item in class_node.body:
            item_type = type(item)
            if item_type is ast.FunctionDef or item_type is ast.AsyncFunctionDef:
                assert isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                if not item.decorator_list or not item.args.kwonlyargs:
                    continue
                if item.name.startswith("_") or not _is_class_or_static_method(item):
                    continue
                kw_names = _optional_none_kwonly_names(item)
                if kw_names:
                    methods.append(
                        _OptionalKwargMethod(
                            owner_symbol=class_symbol,
                            owner_file_path=parsed_module.file_path,
                            owner_line=item.lineno,
                            method_name=item.name,
                            optional_kwonly_names=kw_names,
                        )
                    )
    return methods


def _collect_module_direct_self_attrs(
    parsed_module: ParsedModule,
) -> list[tuple[str, frozenset[str]]]:
    """Collect direct `self.<attr>` declarations for every class in `parsed_module`."""

    return [
        (
            f"{parsed_module.module_name}.{'.'.join(qualname_parts)}",
            _collect_class_self_attrs(class_node),
        )
        for qualname_parts, class_node in _iter_shallow_class_defs(
            parsed_module.module, ()
        )
    ]


class _OmittedArgFunctionCollector(ShallowMethodVisitor):
    """Collect calls inside every function/method in one module."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_stack: list[str] = []
        self._prefix_stack: list[str] = []
        self.calls: list[CompactOptionalArgCall] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self._prefix_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._prefix_stack.pop()
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        enclosing_class_symbol = (
            f"{self._module.module_name}.{'.'.join(self._class_stack)}"
            if self._class_stack
            else ""
        )
        prefix = "".join(f"{part}." for part in self._prefix_stack)
        if not node.name.startswith("test_"):
            _OmittedArgBlockWalker(
                file_path=self._module.file_path,
                function_name=node.name,
                caller_symbol=f"{prefix}{node.name}",
                enclosing_class_symbol=enclosing_class_symbol,
                has_self=_has_first_param(node, enclosing_class_symbol, "self"),
                has_cls=_has_first_param(node, enclosing_class_symbol, "cls"),
                in_init=node.name == "__init__",
                bound_locals=_function_parameter_names(node),
                bound_init_self_attrs=frozenset(),
                excluded_self_attrs=frozenset(),
                out=self.calls,
            ).walk(node.body)
        self._prefix_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._prefix_stack.pop()


class OmittedOptionalArgProjectionFamily(
    RestatingSiteFamily[OmittedOptionalArgProjectionModule]
):
    """Per-module compact projection for omitted optional capability arguments."""

    item_type = OmittedOptionalArgProjectionModule
    focused_report_local_only = False
    cache_payload_max_bytes = 500_000

    @classmethod
    def sites(
        cls, parsed_module: ParsedModule
    ) -> Iterator[OmittedOptionalArgProjectionSite]:
        if _is_test_path(parsed_module.file_path):
            return
        catalog_collector = _OmittedArgCatalogCollector(parsed_module)
        catalog_collector.visit(parsed_module.module)
        call_collector = _OmittedArgFunctionCollector(parsed_module)
        call_collector.visit(parsed_module.module)
        if (
            catalog_collector.methods
            or catalog_collector.direct_self_attrs
            or call_collector.calls
        ):
            yield OmittedOptionalArgProjectionSite(
                file_path=parsed_module.file_path,
                lineno=1,
                symbol=parsed_module.module_name,
                group=parsed_module.module_name,
                detail=(),
                module_name=parsed_module.module_name,
                methods=tuple(catalog_collector.methods),
                direct_self_attrs=tuple(catalog_collector.direct_self_attrs),
                calls=tuple(call_collector.calls),
            )


class OptionalKwargMethodCatalogFamily(
    RestatingSiteFamily[OptionalKwargMethodCatalogModule]
):
    """Disk-cached catalog of `@classmethod`/`@staticmethod` optional-None methods."""

    item_type = OptionalKwargMethodCatalogModule
    focused_report_local_only = False

    @classmethod
    def sites(
        cls, parsed_module: ParsedModule
    ) -> Iterator[OptionalKwargMethodCatalogSite]:
        methods = _collect_module_optional_kwarg_methods(parsed_module)
        if methods:
            yield OptionalKwargMethodCatalogSite(
                file_path=parsed_module.file_path,
                lineno=1,
                symbol=parsed_module.module_name,
                group=parsed_module.module_name,
                detail=(),
                methods=tuple(methods),
            )


class OmittedOptionalCapabilityArgDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
    FindingRecipeSynthesizer,
    OmittedOptionalCapabilityArgConcept,
):
    """Detect calls to class/static helpers that omit an already-bound `*, param=None` kwarg."""

    supports_focused_report_scope = True
    module_projection_families = (
        OmittedOptionalArgProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.OMITTED_OPTIONAL_CAPABILITY_ARG,
        "Class capability call omits optional kwarg already bound in caller scope (IMPL-12)",
        "Calling a class/static capability helper without forwarding an optional `= None` keyword argument that is already bound locally or on `self` silently degrades behavior to the fallback path.",
        "either pass the already-bound argument explicitly or derive the capability on the receiver base class",
        "class-resolved `@classmethod`/`@staticmethod` call omitting a keyword-only `= None` parameter already definitely bound in the caller",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.METHOD_ROLE,),
    )

    def _findings_from_calls(
        self,
        *,
        caller_modules: Sequence[OmittedOptionalArgProjectionModule],
        methods_map: dict[tuple[str, str], _OptionalKwargMethod],
        direct_self_map: dict[str, frozenset[str]],
        class_projections: Sequence[CompactModuleClassHeader],
        class_index: CompactClassFamilyIndex,
        includes_path: Callable[[Path], bool] | None = None,
    ) -> list[RefactorFinding]:
        if not methods_map:
            return []
        method_names = frozenset(name for _owner, name in methods_map)
        class_resolver = CompactClassReferenceResolver.from_index(
            class_projections, class_index
        )
        catalog = OptionalKwargMethodCatalog(
            methods=methods_map,
            direct_self_attrs=direct_self_map,
        )
        owned_self_cache: dict[str, frozenset[str]] = {}
        findings: list[RefactorFinding] = []
        for mod in caller_modules:
            for proj in mod.sites:
                for call in proj.calls:
                    if call.method_name not in method_names:
                        continue
                    if call.targets_enclosing_class():
                        receiver_symbol = call.enclosing_class_symbol
                    else:
                        resolved = class_resolver.symbol_for(
                            module_name=proj.module_name,
                            reference_parts=call.receiver_parts,
                        )
                        if not resolved or resolved not in class_index.classes_by_symbol:
                            continue
                        receiver_symbol = resolved
                    method_info = catalog.resolve_method(
                        class_index, receiver_symbol, call.method_name
                    )
                    if not method_info:
                        continue
                    if includes_path is not None and not (
                        includes_path(Path(call.file_path))
                        or includes_path(Path(method_info.owner_file_path))
                    ):
                        continue
                    if call.in_init:
                        available_self_attrs = call.bound_init_self_attrs
                    elif call.enclosing_class_symbol:
                        if call.enclosing_class_symbol not in owned_self_cache:
                            owned_self_cache[call.enclosing_class_symbol] = (
                                catalog.owned_self_attrs(
                                    class_index, call.enclosing_class_symbol
                                )
                            )
                        available_self_attrs = (
                            owned_self_cache[call.enclosing_class_symbol]
                            - call.excluded_self_attrs
                        )
                    else:
                        available_self_attrs = frozenset()
                    for param_name in method_info.optional_kwonly_names:
                        if param_name in call.passed_keywords:
                            continue
                        if (
                            param_name in call.assigned_locals
                            or param_name in call.assigned_self_attrs
                        ):
                            continue
                        if param_name in call.bound_locals:
                            binding_source = param_name
                        elif call.has_self and param_name in available_self_attrs:
                            binding_source = f"self.{param_name}"
                        else:
                            continue
                        findings.append(
                            self.build_finding(
                                f"`{call.symbol}` calls `{method_info.method_name}` on "
                                f"`{method_info.owner_symbol}` without `{param_name}={binding_source}` "
                                f"even though `{binding_source}` is already bound in scope (IMPL-12); "
                                f"forward `{param_name}={binding_source}` or derive it on the receiver.",
                                (
                                    SourceLocation(
                                        call.file_path,
                                        call.lineno,
                                        f"{call.symbol}.{param_name}",
                                    ),
                                    SourceLocation(
                                        method_info.owner_file_path,
                                        method_info.owner_line,
                                        f"{method_info.owner_symbol}.{method_info.method_name}",
                                    ),
                                ),
                            )
                        )
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        class_index = CompactClassFamilyIndex.require(context)
        arg_modules = OmittedOptionalArgProjectionFamily.modules_in(
            projections_by_family
        )
        methods_map: dict[tuple[str, str], _OptionalKwargMethod] = {}
        direct_self_map: dict[str, frozenset[str]] = {}
        for mod in arg_modules:
            for proj in mod.sites:
                for method in proj.methods:
                    methods_map[(method.owner_symbol, method.method_name)] = method
                for cls_sym, attrs in proj.direct_self_attrs:
                    direct_self_map[cls_sym] = attrs
        return self._findings_from_calls(
            caller_modules=arg_modules,
            methods_map=methods_map,
            direct_self_map=direct_self_map,
            class_projections=class_projections,
            class_index=class_index,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = [module for module in modules.modules if includes_path(module.path)]
        if not target_modules:
            return []
        target_paths = frozenset(module.file_path for module in target_modules)
        catalog_candidates = tuple(
            module
            for module in modules.modules
            if not _is_test_path(module.file_path)
            and ("classmethod" in module.source or "staticmethod" in module.source)
            and "None" in module.source
        )
        methods_map: dict[tuple[str, str], _OptionalKwargMethod] = {}
        if catalog_candidates:
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(
                    catalog_candidates, OptionalKwargMethodCatalogFamily
                )
                for module in catalog_candidates:
                    for mod_proj in collect_family_items(
                        module, OptionalKwargMethodCatalogFamily
                    ):
                        for site in mod_proj.sites:
                            for method in site.methods:
                                methods_map[(method.owner_symbol, method.method_name)] = (
                                    method
                                )
        if not methods_map:
            return []

        target_method_names = {
            method.method_name
            for method in methods_map.values()
            if method.owner_file_path in target_paths
        }
        all_method_names = frozenset(name for _owner, name in methods_map)

        caller_candidates: list[ParsedModule] = []
        seen_paths: set[str] = set()
        for module in target_modules:
            if not _is_test_path(module.file_path) and any(
                name in module.source for name in all_method_names
            ):
                caller_candidates.append(module)
                seen_paths.add(module.file_path)
        if target_method_names:
            for module in modules:
                if module.file_path in seen_paths or _is_test_path(module.file_path):
                    continue
                if any(name in module.source for name in target_method_names):
                    caller_candidates.append(module)
                    seen_paths.add(module.file_path)
        if not caller_candidates:
            return []

        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(
                caller_candidates, OmittedOptionalArgProjectionFamily
            )
            caller_modules = tuple(
                projection
                for module in caller_candidates
                for projection in collect_family_items(
                    module, OmittedOptionalArgProjectionFamily
                )
            )
            has_matching_call = False
            enclosing_classes: set[str] = set()
            need_resolver_paths: set[str] = set()
            for mod in caller_modules:
                for proj in mod.sites:
                    for call in proj.calls:
                        if call.method_name not in all_method_names:
                            continue
                        has_matching_call = True
                        if call.enclosing_class_symbol:
                            enclosing_classes.add(call.enclosing_class_symbol)
                        if not call.targets_enclosing_class():
                            need_resolver_paths.add(proj.file_path)
            if not has_matching_call:
                return []
            class_projections = (
                CompactModuleClassHeader.from_modules(modules.modules)
                if need_resolver_paths
                else ()
            )
            class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        direct_self_map: dict[str, frozenset[str]] = {}
        for mod in caller_modules:
            for proj in mod.sites:
                for cls_sym, attrs in proj.direct_self_attrs:
                    direct_self_map[cls_sym] = attrs
        if enclosing_classes:
            needed_self_files: set[str] = set()
            for cls_sym in enclosing_classes:
                if cls_sym in class_index.classes_by_symbol:
                    for anc_sym in class_index.ancestor_symbols(cls_sym):
                        anc_cls = class_index.classes_by_symbol.get(anc_sym)
                        if anc_cls is not None and anc_cls.symbol not in direct_self_map:
                            needed_self_files.add(anc_cls.file_path)
            if needed_self_files:
                module_by_file = {module.file_path: module for module in modules}
                for fp in needed_self_files:
                    anc_mod = module_by_file.get(fp)
                    if anc_mod is not None:
                        for cls_sym, attrs in _collect_module_direct_self_attrs(anc_mod):
                            direct_self_map[cls_sym] = attrs

        findings = self._findings_from_calls(
            caller_modules=caller_modules,
            methods_map=methods_map,
            direct_self_map=direct_self_map,
            class_projections=class_projections,
            class_index=class_index,
            includes_path=includes_path,
        )
        return self._normalize_findings(findings, config)

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        if not finding.evidence:
            return ()
        caller = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((caller.file_path, f"{caller.symbol}@{caller.line}"),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "omitted optional arg synthesis needs source context and call/callee locations",
                (NeededInput.PROOF,),
            )
        call_loc = finding.evidence[0]
        file_path = call_loc.file_path
        param_name = call_loc.symbol.rsplit(".", 1)[-1]
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            call_loc.line,
            call_loc.line,
        )
        if enclosing is not None:
            target = SourceRewriteTarget(target_id=enclosing.target_id)
        else:
            target = SourceRewriteTarget(file_path=file_path)
        try:
            proof = PassAvailableOptionalArgProof.proved(
                snapshot,
                target,
                call_loc.line,
                param_name,
            )
            operation = PassAvailableOptionalArgOperation(
                target=target,
                call_line=call_loc.line,
                param_name=param_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
            return self.executable_evaluation(recipe)
        except ValueError as error:
            return self.stopped_evaluation(error)


__all__ = (
    "CompactOptionalArgCall",
    "OmittedOptionalArgProjectionModule",
    "OmittedOptionalArgProjectionSite",
    "OmittedOptionalArgProjectionFamily",
    "OmittedOptionalCapabilityArgDetector",
)
