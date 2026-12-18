"""Reprove changed callable interfaces against the final native invocation family."""

from __future__ import annotations

import ast
import builtins
from .native_call import NativeCallAuthority, NativeDeclaration

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.foreign_family import (
    AttributeAccess,
    CallExpression,
    NameExpression,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.native_compilation import NativeFunctionExecution
from nominal_refactor_advisor.product_flow import CompactFunctionDeclaration
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.product_flow_authority import (
    PLAIN_CALLABLE_SIGNATURE_AUTHORITY,
    CallableSignatureAuthority,
    CompactFunctionCallIdentity,
    CompactFunctionCallResolution,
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
        self.constants: set[object] = set()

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

    def visit_Constant(self, node: ast.Constant) -> None:
        self.constants.add(node.value)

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
class _NestedFunctionLocation:
    symbol: str
    leaf_name: str
    nested_node: ast.AST
    enclosing_symbol: str
    enclosing_node: ast.AST


@dataclass(frozen=True)
class _NestedEscapeSummary:
    enclosing_symbols: frozenset[str]
    escaped_attr_names: frozenset[str]
    escaped_target_names: frozenset[str]
    leaf_names: frozenset[str]
    unbounded_escape: bool


class _NestedFunctionScopeVisitor(ast.NodeVisitor):
    """Collect nested functions together with their immediate enclosing function AST."""

    def __init__(self, module_name: str) -> None:
        self._scope: list[str] = [module_name]
        self._enclosing_funcs: list[tuple[str, ast.AST]] = []
        self.nested: dict[str, _NestedFunctionLocation] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        symbol = ".".join((*self._scope, node.name))
        if self._enclosing_funcs:
            enc_symbol, enc_node = self._enclosing_funcs[-1]
            self.nested[symbol] = _NestedFunctionLocation(
                symbol=symbol,
                leaf_name=node.name,
                nested_node=node,
                enclosing_symbol=enc_symbol,
                enclosing_node=enc_node,
            )
        self._scope.append(node.name)
        self._enclosing_funcs.append((symbol, node))
        self.generic_visit(node)
        self._enclosing_funcs.pop()
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)


class _NestedSyntaxProbe(ast.NodeVisitor):
    """Single-dispatch AST probe for Name, Target.attr, and super().<method>."""

    def __init__(self) -> None:
        self._name: str | None = None
        self._attr_pair: tuple[str, str] | None = None
        self._is_super = False
        self._super_method: str | None = None
        self._direct_callee: str | None = None

    def name_id(self, node: ast.AST) -> str | None:
        self._name = None
        self.visit(node)
        return self._name

    def attr_target(self, node: ast.AST) -> tuple[str, str] | None:
        self._attr_pair = None
        self.visit(node)
        return self._attr_pair

    def is_super_call(self, node: ast.AST) -> bool:
        self._is_super = False
        self.visit(node)
        return self._is_super

    def super_call_method(self, call_node: ast.Call) -> str | None:
        self._super_method = None
        self.visit(call_node.func)
        return self._super_method

    def direct_callee_names(self, node: ast.AST) -> frozenset[str] | None:
        self._direct_callee = None
        self._ifexp_branches: tuple[ast.AST, ast.AST] | None = None
        self.visit(node)
        if self._direct_callee is not None:
            return frozenset({self._direct_callee})
        if self._ifexp_branches is not None:
            left = _NestedSyntaxProbe().direct_callee_names(self._ifexp_branches[0])
            right = _NestedSyntaxProbe().direct_callee_names(self._ifexp_branches[1])
            if left is not None and right is not None:
                return left | right
        return None

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._ifexp_branches = (node.body, node.orelse)

    def visit_Name(self, node: ast.Name) -> None:
        self._name = node.id
        self._direct_callee = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._direct_callee = node.attr
        sub = _NestedSyntaxProbe()
        base_name = sub.name_id(node.value)
        if base_name is not None:
            self._attr_pair = (base_name, node.attr)
        else:
            nested_pair = sub.attr_target(node.value)
            if nested_pair is not None:
                self._attr_pair = (f"{nested_pair[0]}.{nested_pair[1]}", node.attr)
        if sub.is_super_call(node.value):
            self._super_method = node.attr

    def visit_Call(self, node: ast.Call) -> None:
        if _NestedSyntaxProbe().name_id(node.func) == "super":
            self._is_super = True

    def generic_visit(self, node: ast.AST) -> None:
        return


class _NestedEscapeVisitor(ast.NodeVisitor):
    """Classify all references to `leaf_name` inside its enclosing function."""

    def __init__(self, leaf_name: str, nested_symbol_node: ast.AST) -> None:
        self._leaf_name = leaf_name
        self._nested_node = nested_symbol_node
        self.escaped_attrs: set[str] = set()
        self.escaped_targets: set[str] = set()
        self.unbounded = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node is self._nested_node:
            return
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node is self._nested_node:
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if _NestedSyntaxProbe().name_id(node.func) == self._leaf_name:
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw.value)
            return
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if _NestedSyntaxProbe().name_id(node.value) == self._leaf_name and node.targets:
            pairs = [_NestedSyntaxProbe().attr_target(target) for target in node.targets]
            if all(pair is not None for pair in pairs):
                for pair in pairs:
                    if pair is not None:
                        self.escaped_targets.add(pair[0])
                        self.escaped_attrs.add(pair[1])
                return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._leaf_name:
            self.unbounded = True


class _CallArgsMentionVisitor(ast.NodeVisitor):
    """Check whether a call's arguments mention any name or attribute in `targets`."""

    def __init__(self, targets: frozenset[str]) -> None:
        self._targets = targets
        self.found = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._targets:
            self.found = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._targets:
            self.found = True
        self.generic_visit(node)


def _is_unrelated_super_call_on_line(
    module: ParsedModule,
    owner_symbol: str,
    line: int,
    summary: _NestedEscapeSummary,
    call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
) -> bool:
    """Return True when every call on `line` is `super().<m>(...)` outside escape scope."""
    call_map = call_nodes_cache.get(module.file_path)
    if call_map is None:
        call_map = _module_calls_by_line(module.module)
        call_nodes_cache[module.file_path] = call_map
    calls_on_line = call_map.get(line)
    if not calls_on_line:
        return False
    owner_parts = owner_symbol.split(".")
    owner_class = owner_parts[-2] if len(owner_parts) >= 2 else ""
    if owner_class in summary.escaped_target_names:
        return False
    forbidden_callees = (
        summary.leaf_names
        | summary.escaped_attr_names
        | frozenset({"__call__", "eval", "exec"})
    )
    forbidden_args = summary.leaf_names | summary.escaped_attr_names
    probe = _NestedSyntaxProbe()
    for call_node in calls_on_line:
        if probe.is_super_call(call_node):
            pass
        elif (super_method := probe.super_call_method(call_node)) is not None:
            if super_method in summary.escaped_attr_names:
                return False
        else:
            callee_names = probe.direct_callee_names(call_node.func)
            if callee_names is None or bool(callee_names & forbidden_callees):
                return False
        arg_visitor = _CallArgsMentionVisitor(forbidden_args)
        for arg in call_node.args:
            arg_visitor.visit(arg)
        for kw in call_node.keywords:
            arg_visitor.visit(kw.value)
        if arg_visitor.found:
            return False
    return True


@dataclass(frozen=True, slots=True)
class _CallableHeaderEntry:
    """Raw header slice + AST handle for lazy exact signature/decorator comparison."""

    owner_class_qualname: str | None
    raw_header: str
    node: ast.FunctionDef | ast.AsyncFunctionDef

    def structural_key(self) -> tuple[str | None, str, tuple[str, ...], str]:
        return (
            self.owner_class_qualname,
            ast.dump(self.node.args),
            tuple(ast.dump(decorator) for decorator in self.node.decorator_list),
            "" if self.node.returns is None else ast.dump(self.node.returns),
        )

    def matches(self, other: _CallableHeaderEntry) -> bool:
        if (
            self.owner_class_qualname == other.owner_class_qualname
            and self.raw_header == other.raw_header
        ):
            return True
        return self.structural_key() == other.structural_key()


def _raw_callable_header(
    lines: tuple[str, ...],
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    start_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    if node.body:
        first_body = node.body[0]
        end_line = first_body.lineno
        if end_line > start_line:
            prefix = "".join(lines[start_line - 1 : end_line - 1])
            body_line = lines[end_line - 1][: first_body.col_offset]
            return prefix + body_line
        return lines[start_line - 1][node.col_offset : first_body.col_offset]
    return "".join(lines[start_line - 1 : (node.end_lineno or node.lineno)])


class _CallableHeaderVisitor(ast.NodeVisitor):
    """Collect every function's lightweight header entry without walking expression bodies."""

    def __init__(self, module_name: str, lines: tuple[str, ...]) -> None:
        self._module_name = module_name
        self._lines = lines
        self._scope_names: list[str] = []
        self._class_depth_flags: list[bool] = []
        self._class_qualnames: list[str] = []
        self.headers: dict[str, list[_CallableHeaderEntry]] = {}

    def _visit_statements(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            self.visit(statement)

    def generic_visit(self, node: ast.AST) -> None:
        del node

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_statements(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualname = ".".join((*self._scope_names, node.name))
        self._scope_names.append(node.name)
        self._class_depth_flags.append(True)
        self._class_qualnames.append(qualname)
        self._visit_statements(node.body)
        self._class_qualnames.pop()
        self._class_depth_flags.pop()
        self._scope_names.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qualname = ".".join((*self._scope_names, node.name))
        owner_class = (
            self._class_qualnames[-1]
            if self._class_depth_flags and self._class_depth_flags[-1]
            else None
        )
        symbol = f"{self._module_name}.{qualname}"
        entry = _CallableHeaderEntry(
            owner_class_qualname=owner_class,
            raw_header=_raw_callable_header(self._lines, node),
            node=node,
        )
        self.headers.setdefault(symbol, []).append(entry)
        self._scope_names.append(node.name)
        self._class_depth_flags.append(False)
        self._visit_statements(node.body)
        self._class_depth_flags.pop()
        self._scope_names.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_If(self, node: ast.If) -> None:
        self._visit_statements(node.body)
        self._visit_statements(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self._visit_statements(node.body)
        self._visit_statements(node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_statements(node.body)
        self._visit_statements(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self._visit_statements(node.body)
        self._visit_statements(node.orelse)

    def visit_With(self, node: ast.With) -> None:
        self._visit_statements(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_statements(node.body)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_statements(node.body)
        for handler in node.handlers:
            self._visit_statements(handler.body)
        self._visit_statements(node.orelse)
        self._visit_statements(node.finalbody)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._visit_statements(node.body)
        for handler in node.handlers:
            self._visit_statements(handler.body)
        self._visit_statements(node.orelse)
        self._visit_statements(node.finalbody)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            self._visit_statements(case.body)


@dataclass(frozen=True)
class _ModuleCallableHeaders(ParsedModuleFact):
    """Per-parse cached map from qualified callable symbol to its lightweight header entries."""

    headers: Mapping[str, tuple[_CallableHeaderEntry, ...]]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleCallableHeaders:
        visitor = _CallableHeaderVisitor(
            module.module_name,
            tuple(module.source.splitlines(keepends=True)),
        )
        visitor.visit(module.module)
        return cls(
            MappingProxyType(
                {symbol: tuple(entries) for symbol, entries in visitor.headers.items()}
            )
        )


def _header_entries_equal(
    before_entries: list[_CallableHeaderEntry] | None,
    after_entries: list[_CallableHeaderEntry] | None,
) -> bool:
    if before_entries is None or after_entries is None:
        return False
    if len(before_entries) != len(after_entries):
        return False
    return all(
        before.matches(after)
        for before, after in zip(before_entries, after_entries, strict=True)
    )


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

    @classmethod
    def unchanged_source_module_identities(
        cls,
        before_modules: tuple[ParsedModule, ...],
        after_modules: tuple[ParsedModule, ...],
    ) -> frozenset[tuple[str, str]]:
        before = cls.module_sources(before_modules)
        after = cls.module_sources(after_modules)
        return frozenset(
            identity for identity in before.keys() & after.keys()
            if before[identity] == after[identity]
        )

    @classmethod
    def changed_header_symbols(
        cls,
        before_modules: tuple[ParsedModule, ...],
        after_modules: tuple[ParsedModule, ...],
    ) -> frozenset[str]:
        """Return only callable symbols whose header fingerprint or multiplicity changed.

        `CompactFunctionDeclaration`'s `binding_kind`, `signature_decorator_hazard`, and
        `signature` are pure functions of each `FunctionDef`/`AsyncFunctionDef`'s enclosing
        class owner, `args`, and `decorator_list`. Checking those AST headers directly avoids
        running bytecode `source_product_flow_projection` on unchanged-signature modules.
        """
        unchanged = cls.unchanged_source_module_identities(before_modules, after_modules)
        before_headers: dict[str, list[_CallableHeaderEntry]] = {}
        after_headers: dict[str, list[_CallableHeaderEntry]] = {}
        unchanged_by_name: dict[str, list[ParsedModule]] = {}
        for module in before_modules:
            if (module.file_path, module.module_name) in unchanged:
                unchanged_by_name.setdefault(module.module_name, []).append(module)
                continue
            for symbol, entries in module.fact(_ModuleCallableHeaders).headers.items():
                before_headers.setdefault(symbol, []).extend(entries)
        for module in after_modules:
            if (module.file_path, module.module_name) in unchanged:
                continue
            for symbol, entries in module.fact(_ModuleCallableHeaders).headers.items():
                after_headers.setdefault(symbol, []).extend(entries)

        def _exists_in_unchanged(symbol: str) -> bool:
            parts = symbol.split(".")
            for length in range(1, len(parts) + 1):
                prefix = ".".join(parts[:length])
                for module in unchanged_by_name.get(prefix, ()):
                    if symbol in module.fact(_ModuleCallableHeaders).headers:
                        return True
            return False

        changed: set[str] = set()
        for symbol in before_headers.keys() | after_headers.keys():
            before_entries = before_headers.get(symbol)
            after_entries = after_headers.get(symbol)
            if _header_entries_equal(before_entries, after_entries):
                continue
            if (
                before_entries is not None
                and after_entries is not None
            ) or _exists_in_unchanged(symbol):
                changed.add(symbol)
        return frozenset(changed)

    @classmethod
    def has_candidate_signature_changes(
        cls,
        before_modules: tuple[ParsedModule, ...],
        after_modules: tuple[ParsedModule, ...],
    ) -> bool:
        return bool(cls.changed_header_symbols(before_modules, after_modules))

    @cached_property
    def unchanged_source_modules(self) -> frozenset[tuple[str, str]]:
        return self.unchanged_source_module_identities(self.before_modules, self.modules)

    @cached_property
    def candidate_symbols(self) -> frozenset[str]:
        """Demand full flow projections only for symbols whose AST callable headers changed."""
        return self.changed_header_symbols(self.before_modules, self.modules)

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

    def _nested_escape_summary_by_file(
        self,
        modules: Mapping[str, ParsedModule],
    ) -> dict[str, _NestedEscapeSummary]:
        """Compute bounded nested-function escape summaries per module.

        For each module, consider only changed declarations that belong to that
        module or to modules it imports / leaf names it mentions. If every such
        reachable changed declaration is a nested function, return its escape
        summary so provably unreachable calls in sibling methods can be skipped.
        """
        nested_by_file: dict[str, dict[str, _NestedFunctionLocation]] = {}
        for file_path, module in modules.items():
            visitor = _NestedFunctionScopeVisitor(module.module_name)
            visitor.visit(module.module)
            nested_by_file[file_path] = visitor.nested

        changed_decls = tuple(
            declaration
            for change in self.changes
            for declaration in change.after
        )
        if not changed_decls:
            return {}

        imports_by_file = {
            file_path: _imported_module_targets(module.module, module.module_name)
            for file_path, module in modules.items()
        }
        summaries: dict[str, _NestedEscapeSummary] = {}
        for file_path, module in modules.items():
            imported = imports_by_file[file_path]
            relevant = [
                decl
                for decl in changed_decls
                if decl.identity.module_name == module.module_name
                or decl.identity.module_name in imported
                or any(
                    target.startswith(f"{decl.identity.module_name}.")
                    or decl.identity.module_name.startswith(f"{target}.")
                    for target in imported
                )
                or _module_mentions_any_name(
                    module.module,
                    frozenset((decl.identity.symbol.rsplit(".", 1)[-1],)),
                )
            ]
            if not relevant:
                continue
            enclosing_symbols: set[str] = set()
            escaped_attrs: set[str] = set()
            escaped_targets: set[str] = set()
            leaf_names: set[str] = set()
            all_nested = True
            unbounded = False
            for decl in relevant:
                decl_file = decl.execution.compilation.file_path
                loc = nested_by_file.get(decl_file, {}).get(decl.identity.symbol)
                if loc is None:
                    all_nested = False
                    break
                enclosing_symbols.add(loc.enclosing_symbol)
                leaf_names.add(loc.leaf_name)
                esc_visitor = _NestedEscapeVisitor(loc.leaf_name, loc.nested_node)
                esc_visitor.visit(loc.enclosing_node)
                if esc_visitor.unbounded:
                    unbounded = True
                escaped_attrs.update(esc_visitor.escaped_attrs)
                escaped_targets.update(esc_visitor.escaped_targets)
            if all_nested:
                summaries[file_path] = _NestedEscapeSummary(
                    enclosing_symbols=frozenset(enclosing_symbols),
                    escaped_attr_names=frozenset(escaped_attrs),
                    escaped_target_names=frozenset(escaped_targets),
                    leaf_names=frozenset(leaf_names),
                    unbounded_escape=unbounded,
                )
        return summaries

    @staticmethod
    def _is_unreachable_nested_call(
        module: ParsedModule,
        owner_symbol: str,
        line: int,
        summary: _NestedEscapeSummary,
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
    ) -> bool:
        if summary.unbounded_escape:
            return False
        if any(
            owner_symbol == enc or owner_symbol.startswith(f"{enc}.")
            for enc in summary.enclosing_symbols
        ):
            if not summary.escaped_attr_names:
                return False
            return _is_unrelated_super_call_on_line(
                module, owner_symbol, line, summary, call_nodes_cache
            )
        if not summary.escaped_attr_names:
            return True
        return _is_unrelated_super_call_on_line(
            module, owner_symbol, line, summary, call_nodes_cache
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

    def _require_non_escaping_method_fallback(
        self,
        module: ParsedModule,
        resolution: CompactFunctionCallResolution,
        non_escaping_method_names: frozenset[str],
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
        error: Exception,
    ) -> tuple[CompactFunctionDeclaration, ...]:
        resolved = resolution.resolved_call
        if resolved is not None:
            declaration = resolved.resolved_target.declaration
            leaf_name = declaration.identity.symbol.rsplit(".", 1)[-1]
            if (
                declaration.binding_kind.implicit_parameter_count == 1
                and leaf_name in non_escaping_method_names
            ):
                binding = resolved.call_signature.bind(
                    resolution.call.arguments.positional,
                    resolution.call.arguments.keywords,
                )
                if binding.is_exact:
                    return (declaration,)
        if non_escaping_method_names:
            call_node = self._call_node_for_resolution(module, resolution, call_nodes_cache)
            if call_node is not None:
                attr = next(AttributeAccess.within((call_node.func,)), None)
                if attr is not None and attr.attr in non_escaping_method_names:
                    matching = tuple(
                        decl
                        for symbol in self.changed_symbols
                        if symbol.rsplit(".", 1)[-1] == attr.attr
                        and (decl := self.after.function_declarations_by_symbol.get(symbol))
                        is not None
                    )
                    if matching and all(
                        decl.binding_kind.implicit_parameter_count == 1
                        for decl in matching
                    ):
                        try:
                            for decl in matching:
                                decl.call_signature.bind(
                                    resolution.call.arguments.positional,
                                    resolution.call.arguments.keywords,
                                ).require_exact()
                        except ValueError:
                            pass
                        else:
                            return matching
        raise ValueError(
            f"{resolution.context.file_path}:{resolution.call.line}: {error}"
        ) from error

    @staticmethod
    def _call_node_for_resolution(
        module: ParsedModule,
        resolution: CompactFunctionCallResolution,
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
    ) -> ast.Call | None:
        call_map = call_nodes_cache.get(module.file_path)
        if call_map is None:
            call_map = _module_calls_by_line(module.module)
            call_nodes_cache[module.file_path] = call_map
        target_span = resolution.call.source_span
        for call_node in call_map.get(resolution.call.line, ()):
            if SourceByteSpan.require_node(call_node) == target_span:
                return call_node
        return None

    @staticmethod
    def _is_super_call_node(
        call_node: ast.Call | CallExpression,
        bound_names: frozenset[str],
        changed_leaf_names: frozenset[str],
    ) -> bool:
        if "super" in bound_names or "super" in changed_leaf_names:
            return False
        name = next(NameExpression.within((call_node.func,)), None)
        return name is not None and name.id == "super"

    def _resolve_super_method_declarations(
        self,
        module: ParsedModule,
        resolution: CompactFunctionCallResolution,
        changed_leaf_names: frozenset[str],
        bound_names_cache: dict[str, frozenset[str]],
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
    ) -> tuple[CompactFunctionDeclaration, ...]:
        call_node = self._call_node_for_resolution(module, resolution, call_nodes_cache)
        if call_node is None:
            return ()
        attr = next(AttributeAccess.within((call_node.func,)), None)
        if attr is None:
            return ()
        receiver_call = next(CallExpression.within((attr.value,)), None)
        if receiver_call is None:
            return ()
        bound_names = bound_names_cache.get(module.file_path)
        if bound_names is None:
            bound_names = _module_bound_names(module.module)
            bound_names_cache[module.file_path] = bound_names
        if not self._is_super_call_node(receiver_call, bound_names, changed_leaf_names):
            return ()
        owner_symbol = resolution.context.owner_symbol
        if "." not in owner_symbol:
            return ()
        enclosing_class_symbol = owner_symbol.rsplit(".", 1)[0]
        classes = self.after.class_index.classes_by_symbol
        ancestors = tuple(
            symbol
            for symbol in self.after.class_index.ancestor_symbols(enclosing_class_symbol)
            if symbol in classes and attr.attr in classes[symbol].member_binding_names
        )
        if not ancestors:
            return ()
        matched: list[CompactFunctionDeclaration] = []
        for ancestor in ancestors:
            decl = self.after.function_declarations_by_symbol.get(f"{ancestor}.{attr.attr}")
            if decl is None or decl.binding_kind.implicit_parameter_count != 1:
                return ()
            try:
                decl.call_signature.bind(
                    resolution.call.arguments.positional,
                    resolution.call.arguments.keywords,
                ).require_exact()
            except ValueError:
                return ()
            matched.append(decl)
        return tuple(matched)

    def _non_escaping_changed_method_names(
        self,
        modules_by_path: Mapping[str, ParsedModule],
        changed_leaf_names: frozenset[str],
    ) -> frozenset[str]:
        """Return changed method leaf names when every changed declaration is a
        non-dunder class method that never escapes as a first-class value or
        dynamic attribute lookup in the snapshot."""
        if not self.changed_symbols or not changed_leaf_names:
            return frozenset()
        for symbol in self.changed_symbols:
            declaration = self.after.function_declarations_by_symbol.get(symbol)
            if declaration is None or declaration.binding_kind.implicit_parameter_count != 1:
                return frozenset()
        if any(name.startswith("__") and name.endswith("__") for name in changed_leaf_names):
            return frozenset()
        dynamic_lookup_names = frozenset({"getattr", "setattr", "__getattribute__"})
        for module in modules_by_path.values():
            tree = module.module
            visitor = _ModuleBoundNamesAndCallsVisitor()
            visitor.visit(tree)
            if not visitor.constants.isdisjoint(changed_leaf_names):
                return frozenset()
            call_funcs: set[int] = set()
            for calls_on_line in visitor.calls_by_line.values():
                for call_node in calls_on_line:
                    call_funcs.add(id(call_node.func))
                    callee_name = next(NameExpression.within((call_node.func,)), None)
                    if callee_name is not None and callee_name.id in dynamic_lookup_names:
                        return frozenset()
            for attr in AttributeAccess.within(ast.walk(tree)):
                if attr.attr in changed_leaf_names and id(attr) not in call_funcs:
                    return frozenset()
        return changed_leaf_names

    def _is_provably_unrelated_non_escaping_method_call(
        self,
        module: ParsedModule,
        resolution: CompactFunctionCallResolution,
        non_escaping_method_names: frozenset[str],
        call_nodes_cache: dict[str, dict[int, tuple[ast.Call, ...]]],
    ) -> bool:
        """True when the resolved call statically targets an attribute or name
        outside ``non_escaping_method_names`` and cannot dispatch to a changed method."""
        if not non_escaping_method_names:
            return False
        exact = self._call_node_for_resolution(module, resolution, call_nodes_cache)
        if exact is not None:
            target_calls: tuple[ast.Call, ...] = (exact,)
        else:
            calls_on_line = call_nodes_cache.get(module.file_path, {}).get(
                resolution.call.line
            )
            if not calls_on_line:
                return False
            target_calls = calls_on_line
        for call_node in target_calls:
            attr = next(AttributeAccess.within((call_node.func,)), None)
            if attr is not None:
                if attr.attr in non_escaping_method_names:
                    return False
                continue
            name = next(NameExpression.within((call_node.func,)), None)
            if name is not None:
                if name.id in non_escaping_method_names:
                    return False
                continue
            return False
        return True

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

    def _attribute_escaped_pure_rename_nested_symbols(
        self,
        nested_summaries: Mapping[str, _NestedEscapeSummary],
    ) -> frozenset[str]:
        """Nested functions that only escape via attribute monkey-patch and only rename parameters."""
        exempt: set[str] = set()
        for change in self.changes:
            if len(change.before) != len(change.after):
                continue
            pure_rename = True
            for old_decl, new_decl in zip(change.before, change.after):
                old_params = old_decl.call_signature.parameters
                new_params = new_decl.call_signature.parameters
                if len(old_params) != len(new_params):
                    pure_rename = False
                    break
                if any(
                    op.kind != np.kind or type(op) is not type(np)
                    for op, np in zip(old_params, new_params)
                ):
                    pure_rename = False
                    break
            if not pure_rename:
                continue
            module_paths = {m.module_name: m.file_path for m in self.modules}
            file_paths = {
                module_paths[decl.identity.module_name]
                for decl in change.after
                if decl.identity.module_name in module_paths
            }
            if not file_paths:
                continue
            if all(
                (summary := nested_summaries.get(fp)) is not None
                and not summary.unbounded_escape
                and bool(summary.escaped_attr_names)
                for fp in file_paths
            ):
                exempt.add(change.symbol)
        return frozenset(exempt)

    def require_closed(self) -> None:
        for change in self.parameter_changes:
            change.require_unique_declarations()
        modules = {module.file_path: module for module in self.modules}
        reachable_files = self._candidate_consumer_files(modules)
        changed_leaf_names = frozenset(
            symbol.rsplit(".", 1)[-1] for symbol in self.changed_symbols
        )
        same_module_earliest_line = self._same_module_earliest_changed_line()
        nested_summaries = self._nested_escape_summary_by_file(modules)
        non_escaping_method_names = self._non_escaping_changed_method_names(
            modules, changed_leaf_names
        )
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
            if self._is_provably_unrelated_non_escaping_method_call(
                module,
                resolution,
                non_escaping_method_names,
                call_nodes_cache,
            ):
                continue
            if (
                nested_summary := nested_summaries.get(context.file_path)
            ) is not None and self._is_unreachable_nested_call(
                module,
                context.owner_symbol,
                call.line,
                nested_summary,
                call_nodes_cache,
            ):
                continue
            environment = self.after.native_reference_environment(module)
            try:
                declarations = resolution.target_resolution.require_signature_binding(
                    environment, context, call
                )
            except (TypeError, ValueError) as error:
                super_declarations = self._resolve_super_method_declarations(
                    module,
                    resolution,
                    changed_leaf_names,
                    bound_names_cache,
                    call_nodes_cache,
                )
                if super_declarations:
                    declarations = super_declarations
                else:
                    declarations = self._require_non_escaping_method_fallback(
                        module,
                        resolution,
                        non_escaping_method_names,
                        call_nodes_cache,
                        error,
                    )
            bound_source_symbols.update(
                declaration.identity.symbol for declaration in declarations
            )
        attribute_escaped_pure_renames = self._attribute_escaped_pure_rename_nested_symbols(
            nested_summaries
        )
        missing = (
            frozenset(self.changed_symbols)
            - bound_source_symbols
            - attribute_escaped_pure_renames
        )
        if missing:
            raise ValueError(
                "Native invocation coverage remains open for " + ", ".join(sorted(missing))
            )
        family_changes = tuple(
            change
            for change in self.parameter_changes
            if change.symbol not in attribute_escaped_pure_renames
            and change.symbol.rsplit(".", 1)[-1] not in non_escaping_method_names
        )
        if family_changes:
            self.require_call_family(
                self.before,
                {change.symbol: change.before for change in family_changes},
            )
            self.require_call_family(
                self.after,
                {change.symbol: change.after for change in family_changes},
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
