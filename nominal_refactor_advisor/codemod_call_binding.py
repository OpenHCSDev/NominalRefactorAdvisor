"""Reprove changed callable interfaces against the final native invocation family."""

from __future__ import annotations

import ast
import builtins
from .native_call import NativeCallAuthority, NativeDeclaration

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.native_compilation import NativeFunctionExecution
from nominal_refactor_advisor.product_flow import CompactFunctionDeclaration
from nominal_refactor_advisor.product_flow_authority import (
    PLAIN_CALLABLE_SIGNATURE_AUTHORITY,
    CallableSignatureAuthority,
    CompactFunctionCallIdentity,
    ProductFlowRepository,
    SourceProductFlowRepository,
)


@dataclass(frozen=True)
class ChangedSourceSignature:
    symbol: str
    before: tuple[CompactFunctionDeclaration, ...]
    after: tuple[CompactFunctionDeclaration, ...]

    @property
    def unchanged(self) -> bool:
        return len(self.before) == len(self.after) and all(
            before.binding_kind is after.binding_kind
            and before.signature_decorator_hazard == after.signature_decorator_hazard
            and before.signature.binding_interface == after.signature.binding_interface
            for before, after in zip(self.before, self.after)
        )

    def require_unique_declarations(self) -> None:
        if len(self.before) != 1 or len(self.after) != 1:
            raise ValueError(
                f"Changed signature {self.symbol} needs unique declaration ownership"
            )


@dataclass(frozen=True)
class PreservedAnnotationSignatures(CallableSignatureAuthority):
    """Required annotation names licensed by paired original native headers."""

    changes: tuple[ChangedSourceSignature, ...]
    before_modules: tuple[ParsedModule, ...]
    after_modules: tuple[ParsedModule, ...]

    @cached_property
    def names(self) -> Mapping[NativeFunctionExecution, frozenset[str]]:
        names: dict[NativeFunctionExecution, frozenset[str]] = {}
        before_modules = {module.file_path: module for module in self.before_modules}
        after_modules = {module.file_path: module for module in self.after_modules}
        for change in self.changes:
            change.require_unique_declarations()
            (before,) = change.before
            (after,) = change.after
            pairs = tuple(zip(before.signature.parameters, after.signature.parameters))
            equivalent = (
                before.binding_kind is after.binding_kind
                and len(before.signature.parameters) == len(after.signature.parameters)
                and (
                    before.return_annotation_expression
                    == after.return_annotation_expression
                )
                and all(
                    old.kind is new.kind
                    and bool(old.undefaulted_names) == bool(new.undefaulted_names)
                    and tuple(old.annotations_by_name.values())
                    == tuple(new.annotations_by_name.values())
                    for old, new in pairs
                )
            )
            for declaration, source_modules in (
                (before, before_modules), (after, after_modules)
            ):
                preserved = frozenset(
                    parameter.name
                    for parameter in declaration.call_signature.parameters
                    if equivalent
                    and parameter.annotations_by_name
                    and parameter.undefaulted_names
                    and parameter.name in declaration.call_signature.fixed_names
                )
                if preserved:
                    compilation = source_modules[
                        declaration.execution.compilation.file_path
                    ].native_compilation
                    _ = compilation.deferred_function_annotator(declaration.execution)
                names[declaration.execution] = preserved
        return MappingProxyType(names)

    def parameter_names(
        self, declaration: CompactFunctionDeclaration
    ) -> frozenset[str]:
        return (
            PLAIN_CALLABLE_SIGNATURE_AUTHORITY.parameter_names(declaration)
            | self.names[declaration.execution]
        )


@dataclass(frozen=True)
class ComposedCallBindings(DataclassJsonReport):
    changed_symbols: tuple[str, ...]
    obligation: str

    @property
    def sentence(self) -> str:
        return (
            f"Changed call interfaces {', '.join(self.changed_symbols)} need "
            f"native binding proof: {self.obligation}"
        )


_PURE_BUILTIN_CALLS: frozenset[str] = frozenset(
    {
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
        "chr", "complex", "dict", "divmod", "enumerate", "float", "format",
        "frozenset", "hash", "hex", "id", "int", "isinstance", "issubclass",
        "iter", "len", "list", "max", "memoryview", "min", "next", "object",
        "oct", "ord", "pow", "print", "range", "repr", "reversed", "round",
        "set", "slice", "str", "sum", "tuple", "type", "zip",
    }
)


class _WriteCtxVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_write = False

    def visit_Store(self, node: ast.Store) -> None:
        self.is_write = True

    def visit_Del(self, node: ast.Del) -> None:
        self.is_write = True


class _ImportTargetsVisitor(ast.NodeVisitor):
    def __init__(self, current_module: str) -> None:
        self._current_module = current_module
        self.targets: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.targets.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = _resolve_relative_import(self._current_module, node.module, node.level)
        if base:
            self.targets.add(base)
        for alias in node.names:
            if base and alias.name != "*":
                self.targets.add(f"{base}.{alias.name}")


class _MentionedNamesVisitor(ast.NodeVisitor):
    def __init__(self, target_names: frozenset[str]) -> None:
        self._target_names = target_names
        self.found = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._target_names:
            self.found = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._target_names:
            self.found = True
        if not self.found:
            self.generic_visit(node)


class _ModuleBoundNamesAndCallsVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.bound: set[str] = set()
        self.calls_by_line: dict[int, list[ast.Call]] = {}

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.bound.add(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.bound.add(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.bound.add(node.name)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.bound.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.bound.add(alias.asname or alias.name)

    def visit_Call(self, node: ast.Call) -> None:
        self.calls_by_line.setdefault(node.lineno, []).append(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        ctx_check = _WriteCtxVisitor()
        ctx_check.visit(node.ctx)
        if ctx_check.is_write:
            self.bound.add(node.id)


class _PureBuiltinCallProbe(ast.NodeVisitor):
    def __init__(self, changed_leaf_names: frozenset[str]) -> None:
        self._changed_leaf_names = changed_leaf_names
        self.callee_name: str | None = None
        self.has_hazard = False
        self._checking_args = False

    def probe_callee(self, expr: ast.expr) -> str | None:
        self._checking_args = False
        self.callee_name = None
        self.visit(expr)
        return self.callee_name

    def probe_args(self, node: ast.Call) -> bool:
        self._checking_args = True
        self.has_hazard = False
        for arg in (*node.args, *(kw.value for kw in node.keywords)):
            self.visit(arg)
            if self.has_hazard:
                return True
        return False

    def visit_Call(self, node: ast.Call) -> None:
        if self._checking_args:
            self.has_hazard = True

    def visit_Name(self, node: ast.Name) -> None:
        if not self._checking_args:
            self.callee_name = node.id
            return
        if node.id in self._changed_leaf_names:
            self.has_hazard = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not self._checking_args:
            return
        if node.attr in self._changed_leaf_names:
            self.has_hazard = True
        self.generic_visit(node)


def _resolve_relative_import(
    module_name: str, imported_module: str | None, level: int
) -> str:
    if level <= 0:
        return imported_module or ""
    parts = module_name.split(".")
    prefix = parts[:-level] if level < len(parts) else []
    if imported_module:
        return ".".join((*prefix, imported_module))
    return ".".join(prefix)


def _imported_module_targets(tree: ast.AST, current_module: str) -> frozenset[str]:
    visitor = _ImportTargetsVisitor(current_module)
    visitor.visit(tree)
    return frozenset(visitor.targets)


def _module_mentions_any_name(tree: ast.AST, names: frozenset[str]) -> bool:
    if not names:
        return False
    visitor = _MentionedNamesVisitor(names)
    visitor.visit(tree)
    return visitor.found


def _module_bound_names(tree: ast.AST) -> frozenset[str]:
    visitor = _ModuleBoundNamesAndCallsVisitor()
    visitor.visit(tree)
    return frozenset(visitor.bound)


def _module_calls_by_line(tree: ast.AST) -> dict[int, tuple[ast.Call, ...]]:
    visitor = _ModuleBoundNamesAndCallsVisitor()
    visitor.visit(tree)
    return {line: tuple(calls) for line, calls in visitor.calls_by_line.items()}


def _is_admitted_pure_builtin_name(
    name: str,
    bound_names: frozenset[str],
    changed_leaf_names: frozenset[str],
) -> bool:
    if name not in _PURE_BUILTIN_CALLS:
        return False
    if not hasattr(builtins, name):
        return False
    return name not in bound_names and name not in changed_leaf_names


def _is_unshadowed_pure_builtin_call(
    node: ast.Call,
    bound_names: frozenset[str],
    changed_leaf_names: frozenset[str],
) -> bool:
    probe = _PureBuiltinCallProbe(changed_leaf_names)
    name = probe.probe_callee(node.func)
    if name is None:
        return False
    if not _is_admitted_pure_builtin_name(name, bound_names, changed_leaf_names):
        return False
    return not probe.probe_args(node)


@dataclass(frozen=True)
class ChangedCallBindingProof:
    before: SourceProductFlowRepository
    after: SourceProductFlowRepository
    modules: tuple[ParsedModule, ...]
    before_modules: tuple[ParsedModule, ...]

    def declarations(
        self, repository: SourceProductFlowRepository,
    ) -> dict[str, tuple[CompactFunctionDeclaration, ...]]:
        if not self.candidate_symbols:
            return {}
        grouped: dict[str, list[CompactFunctionDeclaration]] = {}
        for projection in repository.projections_for_symbol(*sorted(self.candidate_symbols)):
            for declaration in projection.function_declarations:
                if declaration.identity.symbol in self.candidate_symbols:
                    grouped.setdefault(declaration.identity.symbol, []).append(declaration)
        return {symbol: tuple(rows) for symbol, rows in grouped.items()}

    @staticmethod
    def module_sources(
        modules: tuple[ParsedModule, ...],
    ) -> dict[tuple[str, str], tuple[str, ...]]:
        """Group original source text without collapsing repeated module owners."""
        grouped: dict[tuple[str, str], list[str]] = {}
        for module in modules:
            grouped.setdefault((module.file_path, module.module_name), []).append(
                module.source
            )
        return {identity: tuple(sources) for identity, sources in grouped.items()}

    @cached_property
    def unchanged_source_modules(self) -> frozenset[tuple[str, str]]:
        before = self.module_sources(self.before_modules)
        after = self.module_sources(self.modules)
        return frozenset(
            identity for identity in before.keys() & after.keys()
            if before[identity] == after[identity]
        )

    @cached_property
    def candidate_symbols(self) -> frozenset[str]:
        """Demand headers only from changed source owners before selecting full groups."""
        return frozenset(
            declaration.identity.symbol
            for repository in (self.before, self.after)
            for module in repository.modules
            if (module.file_path, module.module_name) not in self.unchanged_source_modules
            for declaration in repository.source_projection(module).compact.function_declarations
        )

    @cached_property
    def parameter_changes(self) -> tuple[ChangedSourceSignature, ...]:
        """Parameter declarations requiring namespace proof, including positional names."""
        before = self.declarations(self.before)
        after = self.declarations(self.after)
        return tuple(
            change
            for symbol in sorted(before.keys() & after.keys())
            if not (
                change := ChangedSourceSignature(symbol, before[symbol], after[symbol])
            ).unchanged
            or any(
                old.signature != new.signature
                for old, new in zip(change.before, change.after)
            )
        )

    @cached_property
    def changes(self) -> tuple[ChangedSourceSignature, ...]:
        """Externally changed binding interfaces requiring actual invocation coverage."""
        return tuple(change for change in self.parameter_changes if not change.unchanged)

    @cached_property
    def changed_symbols(self) -> tuple[str, ...]:
        return tuple(change.symbol for change in self.changes)

    @cached_property
    def preserved_annotations(self) -> PreservedAnnotationSignatures:
        return PreservedAnnotationSignatures(
            self.parameter_changes, self.before_modules, self.modules
        )

    def _candidate_consumer_files(
        self, modules: Mapping[str, ParsedModule]
    ) -> frozenset[str]:
        """Files that define, transitively import, or syntactically name a changed symbol."""
        changed_modules = {
            declaration.identity.module_name
            for change in self.changes
            for declaration in (*change.before, *change.after)
        }
        changed_files = {
            file_path
            for file_path, module in modules.items()
            if module.module_name in changed_modules
        }
        changed_leaf_names = frozenset(
            symbol.rsplit(".", 1)[-1] for symbol in self.changed_symbols
        )
        imports_by_module = {
            module.module_name: _imported_module_targets(module.module, module.module_name)
            for module in modules.values()
        }
        reachable_modules = set(changed_modules)
        changed = True
        while changed:
            changed = False
            for module_name, targets in imports_by_module.items():
                if module_name in reachable_modules:
                    continue
                if any(
                    target in reachable_modules
                    or any(
                        target.startswith(f"{rm}.") or rm.startswith(f"{target}.")
                        for rm in reachable_modules
                    )
                    for target in targets
                ):
                    reachable_modules.add(module_name)
                    changed = True
        return frozenset(
            file_path
            for file_path, module in modules.items()
            if file_path in changed_files
            or module.module_name in reachable_modules
            or _module_mentions_any_name(module.module, changed_leaf_names)
        )

    def _same_module_earliest_changed_line(self) -> dict[str, int]:
        """When all changed declarations live in one module, return its earliest def line."""
        changed_modules = {
            declaration.identity.module_name
            for change in self.changes
            for declaration in change.after
        }
        if len(changed_modules) != 1:
            return {}
        only_module = next(iter(changed_modules))
        lines = [
            declaration.line
            for change in self.changes
            for declaration in change.after
            if declaration.identity.module_name == only_module
        ]
        return {only_module: min(lines)} if lines else {}

    @staticmethod
    def _is_pre_declaration_module_call(
        module_name: str,
        owner_symbol: str,
        call_line: int,
        same_module_earliest_line: Mapping[str, int],
    ) -> bool:
        earliest_line = same_module_earliest_line.get(module_name)
        if earliest_line is None:
            return False
        return owner_symbol == module_name and call_line < earliest_line

    @staticmethod
    def _is_provably_unrelated_builtin_call(
        module: ParsedModule,
        line: int,
        changed_leaf_names: frozenset[str],
        bound_names_cache: dict[str, frozenset[str]],
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
    ) -> bool:
        tree = module.module
        call_map = call_nodes_cache.get(module.file_path)
        if call_map is None:
            call_map = _module_calls_by_line(tree)
            call_nodes_cache[module.file_path] = call_map
        calls_on_line = call_map.get(line)
        if not calls_on_line:
            return False
        bound_names = bound_names_cache.get(module.file_path)
        if bound_names is None:
            bound_names = _module_bound_names(tree)
            bound_names_cache[module.file_path] = bound_names
        return all(
            _is_unshadowed_pure_builtin_call(call_node, bound_names, changed_leaf_names)
            for call_node in calls_on_line
        )

    def require_closed(self) -> None:
        for change in self.parameter_changes:
            change.require_unique_declarations()
        modules = {module.file_path: module for module in self.modules}
        reachable_files = self._candidate_consumer_files(modules)
        changed_leaf_names = frozenset(
            symbol.rsplit(".", 1)[-1] for symbol in self.changed_symbols
        )
        same_module_earliest_line = self._same_module_earliest_changed_line()
        bound_names_cache: dict[str, frozenset[str]] = {}
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]] = {}
        bound_source_symbols: set[str] = set()
        # A missing nominal candidate is not an exclusion proof. Every invocation
        # that can reach a changed symbol must bind or name its unsupported premise.
        for resolution in self.after.function_call_resolutions:
            context, call = resolution.context, resolution.call
            if context.file_path not in reachable_files:
                continue
            module = modules[context.file_path]
            if self._is_pre_declaration_module_call(
                module.module_name,
                context.owner_symbol,
                call.line,
                same_module_earliest_line,
            ):
                continue
            if self._is_provably_unrelated_builtin_call(
                module,
                call.line,
                changed_leaf_names,
                bound_names_cache,
                call_nodes_cache,
            ):
                continue
            environment = self.after.native_reference_environment(module)
            try:
                declarations = resolution.target_resolution.require_signature_binding(
                    environment, context, call
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{context.file_path}:{call.line}: {error}"
                ) from error
            bound_source_symbols.update(
                declaration.identity.symbol for declaration in declarations
            )
        missing = frozenset(self.changed_symbols) - bound_source_symbols
        if missing:
            raise ValueError(
                "Native invocation coverage remains open for " + ", ".join(sorted(missing))
            )
        self.require_call_family(
            self.before,
            {change.symbol: change.before for change in self.parameter_changes},
        )
        self.require_call_family(
            self.after,
            {change.symbol: change.after for change in self.parameter_changes},
        )

    def require_call_family(
        self,
        repository: ProductFlowRepository,
        declarations: Mapping[str, tuple[CompactFunctionDeclaration, ...]],
    ) -> None:
        parameters = {
            symbol: frozenset(
                parameter.name
                for declaration in members
                for parameter in declaration.call_signature.parameters
            )
            for symbol, members in declarations.items()
        }
        calls = frozenset(
            CompactFunctionCallIdentity.from_resolution(resolved)
            for resolution in repository.function_call_resolutions
            if (resolved := resolution.resolved_call) is not None
        )
        proof = repository.callable_component_authority_proof(
            parameters, calls, signature_authority=self.preserved_annotations
        )
        if not proof.is_closed:
            raise ValueError(
                "Complete callable namespace, reader and call-family coverage remains open"
            )

    def report(self) -> CodemodOperationPreflightReport | None:
        if not self.changes:
            return None
        try:
            self.require_closed()
        except (TypeError, ValueError) as error:
            detail = ComposedCallBindings(self.changed_symbols, str(error))
            return CodemodOperationPreflightReport(
                operation=type(detail).__name__,
                status=CodemodPreflightStatus.FAILED,
                message=detail.sentence,
                detail=detail,
                needs=(NeededInput.PROOF,),
            )
        return None


class _PureLiteralContainerVisitor(ast.NodeVisitor):
    """Verify an AST expression is built solely from constants and literal containers."""

    def __init__(self) -> None:
        self.pure = True

    def visit_Constant(self, node: ast.Constant) -> None:
        return

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_List(self, node: ast.List) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Set(self, node: ast.Set) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key in node.keys:
            if key is None:
                self.pure = False
                return
            self.visit(key)
        for value in node.values:
            self.visit(value)

    def generic_visit(self, node: ast.AST) -> None:
        self.pure = False


def _is_pure_literal_container_arg(expr: ast.expr) -> bool:
    visitor = _PureLiteralContainerVisitor()
    visitor.visit(expr)
    return visitor.pure


class NativePureContainerCall(NativeCallAuthority):
    """Pure builtin container construction (`frozenset`, `set`, `tuple`, `list`) over empty or literal arguments."""

    native_declarations = (
        NativeDeclaration(builtins.frozenset),
        NativeDeclaration(builtins.set),
        NativeDeclaration(builtins.tuple),
        NativeDeclaration(builtins.list),
    )

    def require_closed(self) -> None:
        self.require_original_operation()
        if self.call.arguments.keywords or len(self.call.arguments.positional) > 1:
            raise ValueError("Container construction takes at most one positional argument")
        if not self.call.arguments.positional:
            return
        if self.call.arguments.positional[0].is_unpacked:
            raise ValueError("Unpacked container argument remains unproved")
        node = self.node
        if not node.args or not _is_pure_literal_container_arg(node.args[0]):
            raise ValueError("Container construction argument has unproved effects")
