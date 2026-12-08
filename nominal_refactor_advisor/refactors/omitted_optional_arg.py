"""Detect and repair omitted optional capability kwargs on class/static helpers."""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, TypeAlias

from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
)
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeActionKey,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import (
    OmittedOptionalCapabilityArgConcept,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.sibling_override_block import (
    NON_INSTANCE_METHOD_DECORATORS,
)

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class _OptionalKwargMethod:
    """One `@classmethod`/`@staticmethod` declaring keyword-only `= None` capability params."""

    owner_symbol: str
    owner_file_path: str
    owner_line: int
    method_name: str
    optional_kwonly_names: tuple[str, ...]


@dataclass(frozen=True)
class OmittedOptionalArgSite:
    """One call site omitting an optional capability kwarg already bound at the caller."""

    caller_file_path: str
    caller_symbol: str
    caller_function: FunctionNode
    call: ast.Call
    call_line: int
    callee: _OptionalKwargMethod
    omitted_param: str
    binding_source: str


def _is_test_path(file_path: str) -> bool:
    path = Path(file_path)
    parts = set(path.parts)
    if "tests" in parts or "test" in parts:
        return True
    name = path.name
    return name.startswith("test_") or name.endswith("_test.py")


def _decorator_terminal_name(decorator: ast.expr) -> str:
    match decorator:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=name):
            return name
        case ast.Call(func=func):
            return _decorator_terminal_name(func)
        case _:
            return ""


def _is_class_or_static_method(function: FunctionNode) -> bool:
    return any(
        _decorator_terminal_name(dec) in NON_INSTANCE_METHOD_DECORATORS
        for dec in function.decorator_list
    )


_SCALAR_ANNOTATION_TOKENS: frozenset[str] = frozenset(
    {"int", "float", "bool", "str", "bytes", "None", "Optional", "Literal", "typing"}
)
_GENERIC_SCALAR_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "limit",
        "offset",
        "count",
        "size",
        "index",
        "timeout",
        "depth",
        "width",
        "height",
        "start",
        "stop",
        "step",
        "value",
        "name",
        "text",
        "label",
        "title",
        "where",
        "order_by",
        "parameters",
        "default",
        "reason",
        "message",
        "prefix",
        "suffix",
        "indent",
        "encoding",
    }
)
_STRING_LITERAL_RE = re.compile(r"""(?:'[^'\\]*(?:\\.[^'\\]*)*'|"[^"\\]*(?:\\.[^"\\]*)*")""")
_IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _annotation_is_builtin_scalar(annotation: ast.expr) -> bool:
    stripped = _STRING_LITERAL_RE.sub("", ast.unparse(annotation))
    tokens = _IDENT_TOKEN_RE.findall(stripped)
    return bool(tokens) and all(token in _SCALAR_ANNOTATION_TOKENS for token in tokens)


def _is_eligible_kwarg(kwarg: ast.arg) -> bool:
    name = kwarg.arg
    if name.startswith("_") or len(name) < 4:
        return False
    annotations = declared_annotations(kwarg)
    if annotations:
        return not _annotation_is_builtin_scalar(annotations[0])
    return name not in _GENERIC_SCALAR_PARAM_NAMES


def _optional_none_kwonly_names(function: FunctionNode) -> tuple[str, ...]:
    names: list[str] = []
    for kwarg, default in zip(
        function.args.kwonlyargs, function.args.kw_defaults, strict=True
    ):
        match default:
            case ast.Constant(value=None) if _is_eligible_kwarg(kwarg):
                names.append(kwarg.arg)
    return tuple(names)


def _collect_class_self_attrs(class_node: ast.ClassDef) -> frozenset[str]:
    attrs: set[str] = set()
    for stmt in class_node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(id=name)) if not name.startswith("_"):
                attrs.add(name)
            case ast.FunctionDef(name="__init__", body=init_body):
                for node in ast.walk(ast.Module(body=list(init_body), type_ignores=[])):
                    match node:
                        case ast.Assign(targets=targets):
                            for target in targets:
                                match target:
                                    case ast.Attribute(
                                        value=ast.Name(id="self"), attr=attr
                                    ) if not attr.startswith("_"):
                                        attrs.add(attr)
                        case ast.AnnAssign(
                            target=ast.Attribute(value=ast.Name(id="self"), attr=attr)
                        ) if not attr.startswith("_"):
                            attrs.add(attr)
    return frozenset(attrs)


@dataclass(frozen=True)
class OptionalKwargMethodCatalog:
    """Index of class/static methods with `*, param=None` and class `self.<attr>` ownership."""

    methods: dict[tuple[str, str], _OptionalKwargMethod]
    direct_self_attrs: dict[str, frozenset[str]]

    @classmethod
    def from_modules(
        cls, parsed_modules: Sequence[ParsedModule]
    ) -> OptionalKwargMethodCatalog:
        methods: dict[tuple[str, str], _OptionalKwargMethod] = {}
        direct_self_attrs: dict[str, frozenset[str]] = {}

        def visit_class_body(
            module: ParsedModule,
            class_node: ast.ClassDef,
            class_stack: tuple[str, ...],
        ) -> None:
            class_symbol = f"{module.module_name}.{'.'.join(class_stack)}"
            direct_self_attrs[class_symbol] = _collect_class_self_attrs(class_node)
            for stmt in class_node.body:
                match stmt:
                    case ast.ClassDef():
                        visit_class_body(module, stmt, (*class_stack, stmt.name))
                    case ast.FunctionDef() | ast.AsyncFunctionDef() if (
                        not stmt.name.startswith("_")
                        and _is_class_or_static_method(stmt)
                    ):
                        kw_names = _optional_none_kwonly_names(stmt)
                        if kw_names:
                            methods[(class_symbol, stmt.name)] = _OptionalKwargMethod(
                                owner_symbol=class_symbol,
                                owner_file_path=module.file_path,
                                owner_line=stmt.lineno,
                                method_name=stmt.name,
                                optional_kwonly_names=kw_names,
                            )

        for module in parsed_modules:
            if _is_test_path(module.file_path):
                continue
            for stmt in module.module.body:
                if isinstance(stmt, ast.ClassDef):
                    visit_class_body(module, stmt, (stmt.name,))
        return cls(methods=methods, direct_self_attrs=direct_self_attrs)

    def resolve_method(
        self,
        class_index: CompactClassFamilyIndex,
        receiver_symbol: str,
        method_name: str,
    ) -> _OptionalKwargMethod | None:
        direct = self.methods.get((receiver_symbol, method_name))
        if direct is not None:
            return direct
        for ancestor_symbol in class_index.ancestor_symbols(receiver_symbol):
            found = self.methods.get((ancestor_symbol, method_name))
            if found is not None:
                return found
        return None

    def owned_self_attrs(
        self,
        class_index: CompactClassFamilyIndex,
        class_symbol: str,
    ) -> frozenset[str]:
        owned = set(self.direct_self_attrs.get(class_symbol, ()))
        for ancestor_symbol in class_index.ancestor_symbols(class_symbol):
            owned.update(self.direct_self_attrs.get(ancestor_symbol, ()))
        return frozenset(owned)


class _EnclosingClass(ABC):
    """Nominal representation of whether a scanned function sits inside a class."""

    @abstractmethod
    def has_first_param(self, function: FunctionNode, param_name: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def owned_self_attrs(
        self,
        catalog: OptionalKwargMethodCatalog,
        class_index: CompactClassFamilyIndex,
    ) -> frozenset[str]:
        raise NotImplementedError

    @abstractmethod
    def resolve_self_or_cls_symbol(
        self,
        receiver: ast.expr,
        *,
        has_self: bool,
        has_cls: bool,
    ) -> str | None:
        raise NotImplementedError


@dataclass(frozen=True)
class _NoEnclosingClass(_EnclosingClass):
    """Module-level function with no enclosing class."""

    def has_first_param(self, function: FunctionNode, param_name: str) -> bool:
        del function, param_name
        return False

    def owned_self_attrs(
        self,
        catalog: OptionalKwargMethodCatalog,
        class_index: CompactClassFamilyIndex,
    ) -> frozenset[str]:
        del catalog, class_index
        return frozenset()

    def resolve_self_or_cls_symbol(
        self,
        receiver: ast.expr,
        *,
        has_self: bool,
        has_cls: bool,
    ) -> str | None:
        del receiver, has_self, has_cls
        return None


@dataclass(frozen=True)
class _NamedEnclosingClass(_EnclosingClass):
    """Method enclosed by one scanned class declaration."""

    symbol: str

    def has_first_param(self, function: FunctionNode, param_name: str) -> bool:
        all_pos = (*function.args.posonlyargs, *function.args.args)
        return bool(all_pos) and all_pos[0].arg == param_name

    def owned_self_attrs(
        self,
        catalog: OptionalKwargMethodCatalog,
        class_index: CompactClassFamilyIndex,
    ) -> frozenset[str]:
        return catalog.owned_self_attrs(class_index, self.symbol)

    def resolve_self_or_cls_symbol(
        self,
        receiver: ast.expr,
        *,
        has_self: bool,
        has_cls: bool,
    ) -> str | None:
        match receiver:
            case ast.Name(id="self") if has_self:
                return self.symbol
            case ast.Name(id="cls") if has_cls:
                return self.symbol
        return None


_NO_ENCLOSING_CLASS = _NoEnclosingClass()


def _extract_target_names(target: ast.expr) -> tuple[str, ...]:
    match target:
        case ast.Name(id=name):
            return (name,)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            names: list[str] = []
            for elt in elts:
                names.extend(_extract_target_names(elt))
            return tuple(names)
        case ast.Starred(value=inner):
            return _extract_target_names(inner)
        case _:
            return ()


def _statement_assigned_targets(stmt: ast.stmt) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(local_names, self_attr_names)` written by a top-level statement."""

    local_names: set[str] = set()
    self_attrs: set[str] = set()
    match stmt:
        case ast.Assign(targets=targets):
            for target in targets:
                match target:
                    case ast.Attribute(value=ast.Name(id="self"), attr=attr):
                        self_attrs.add(attr)
                    case _:
                        local_names.update(_extract_target_names(target))
        case ast.AnnAssign(target=target, value=ast.expr()):
            match target:
                case ast.Attribute(value=ast.Name(id="self"), attr=attr):
                    self_attrs.add(attr)
                case _:
                    local_names.update(_extract_target_names(target))
        case ast.With(items=items) | ast.AsyncWith(items=items):
            for item in items:
                match item:
                    case ast.withitem(optional_vars=ast.expr() as optional_target):
                        local_names.update(_extract_target_names(optional_target))
        case ast.For(target=target) | ast.AsyncFor(target=target):
            local_names.update(_extract_target_names(target))
    return frozenset(local_names), frozenset(self_attrs)


def _reference_parts(node: ast.expr) -> tuple[str, ...] | None:
    match node:
        case ast.Name(id=name):
            return (name,)
        case ast.Attribute(value=inner, attr=attr):
            prefix = _reference_parts(inner)
            return None if prefix is None else (*prefix, attr)
        case _:
            return None


def _calls_in_statement_without_nested_defs(stmt: ast.stmt) -> list[ast.Call]:
    calls: list[ast.Call] = []

    def walk(node: ast.AST) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
                return
            case ast.Call():
                calls.append(node)
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(stmt)
    return calls


def _function_parameter_names(function: FunctionNode) -> frozenset[str]:
    return frozenset(
        arg.arg
        for arg in (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
        )
    )


def _resolve_receiver_class(
    receiver: ast.expr,
    module_name: str,
    enclosing_class: _EnclosingClass,
    has_self: bool,
    has_cls: bool,
    class_index: CompactClassFamilyIndex,
    class_resolver: CompactClassReferenceResolver,
) -> str | None:
    self_or_cls = enclosing_class.resolve_self_or_cls_symbol(
        receiver,
        has_self=has_self,
        has_cls=has_cls,
    )
    if self_or_cls is not None:
        return self_or_cls
    parts = _reference_parts(receiver)
    if parts is None:
        return None
    resolved = class_resolver.symbol_for(
        module_name=module_name,
        reference_parts=parts,
    )
    if resolved is None or resolved not in class_index.classes_by_symbol:
        return None
    return resolved


def _none_narrowed_binding(test: ast.expr, *, on_true: bool) -> tuple[str | None, str | None]:
    """Return `(local_name, self_attr)` proved `None` when `test` evaluates to `on_true`."""

    match test:
        case ast.Compare(
            left=subject,
            ops=[op],
            comparators=[ast.Constant(value=None)],
        ):
            match op:
                case ast.Is():
                    is_none_on_true = True
                case ast.IsNot():
                    is_none_on_true = False
                case _:
                    return None, None
            if is_none_on_true != on_true:
                return None, None
            match subject:
                case ast.Name(id=name):
                    return name, None
                case ast.Attribute(value=ast.Name(id="self"), attr=attr):
                    return None, attr
    return None, None


def _block_always_exits(body: Sequence[ast.stmt]) -> bool:
    if not body:
        return False
    match body[-1]:
        case ast.Return() | ast.Raise() | ast.Continue() | ast.Break():
            return True
    return False


def _header_calls(stmt: ast.stmt) -> list[ast.Call]:
    match stmt:
        case ast.If(test=expr) | ast.While(test=expr):
            return _calls_in_statement_without_nested_defs(ast.Expr(value=expr))
        case ast.For(iter=expr) | ast.AsyncFor(iter=expr):
            return _calls_in_statement_without_nested_defs(ast.Expr(value=expr))
        case ast.With(items=items) | ast.AsyncWith(items=items):
            calls: list[ast.Call] = []
            for item in items:
                calls.extend(
                    _calls_in_statement_without_nested_defs(
                        ast.Expr(value=item.context_expr)
                    )
                )
            return calls
        case _:
            return []


def _walk_statements_for_omitted_args(
    statements: Sequence[ast.stmt],
    *,
    module: ParsedModule,
    function: FunctionNode,
    caller_symbol: str,
    enclosing_class: _EnclosingClass,
    has_self: bool,
    has_cls: bool,
    bound_locals: frozenset[str],
    bound_self_attrs: frozenset[str],
    in_init: bool,
    catalog: OptionalKwargMethodCatalog,
    class_index: CompactClassFamilyIndex,
    class_resolver: CompactClassReferenceResolver,
    out: list[OmittedOptionalArgSite],
) -> frozenset[str]:
    """Walk statements sequentially so only definitely-bound-before locals qualify."""

    current_locals = set(bound_locals)
    current_self_attrs = set(bound_self_attrs)
    for stmt in statements:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                continue
            case ast.Delete(targets=targets):
                for target in targets:
                    match target:
                        case ast.Attribute(value=ast.Name(id="self"), attr=attr):
                            current_self_attrs.discard(attr)
                        case _:
                            for deleted_name in _extract_target_names(target):
                                current_locals.discard(deleted_name)
                continue
            case (
                ast.If()
                | ast.For()
                | ast.AsyncFor()
                | ast.With()
                | ast.AsyncWith()
                | ast.Try()
                | ast.While()
            ):
                assigned_locals, assigned_self_attrs = _statement_assigned_targets(stmt)
                _inspect_calls(
                    _header_calls(stmt),
                    module=module,
                    function=function,
                    caller_symbol=caller_symbol,
                    enclosing_class=enclosing_class,
                    has_self=has_self,
                    has_cls=has_cls,
                    bound_locals=frozenset(current_locals),
                    bound_self_attrs=frozenset(current_self_attrs),
                    assigned_locals=assigned_locals,
                    assigned_self_attrs=assigned_self_attrs,
                    catalog=catalog,
                    class_index=class_index,
                    class_resolver=class_resolver,
                    out=out,
                )
                sub_locals = frozenset(current_locals | assigned_locals)
                sub_self = frozenset(current_self_attrs)
                if isinstance(stmt, ast.If):
                    true_local, true_attr = _none_narrowed_binding(stmt.test, on_true=True)
                    false_local, false_attr = _none_narrowed_binding(stmt.test, on_true=False)
                    if stmt.body:
                        _walk_statements_for_omitted_args(
                            stmt.body,
                            module=module,
                            function=function,
                            caller_symbol=caller_symbol,
                            enclosing_class=enclosing_class,
                            has_self=has_self,
                            has_cls=has_cls,
                            bound_locals=sub_locals - ({true_local} if true_local else set()),
                            bound_self_attrs=sub_self - ({true_attr} if true_attr else set()),
                            in_init=in_init,
                            catalog=catalog,
                            class_index=class_index,
                            class_resolver=class_resolver,
                            out=out,
                        )
                    if stmt.orelse:
                        _walk_statements_for_omitted_args(
                            stmt.orelse,
                            module=module,
                            function=function,
                            caller_symbol=caller_symbol,
                            enclosing_class=enclosing_class,
                            has_self=has_self,
                            has_cls=has_cls,
                            bound_locals=sub_locals - ({false_local} if false_local else set()),
                            bound_self_attrs=sub_self - ({false_attr} if false_attr else set()),
                            in_init=in_init,
                            catalog=catalog,
                            class_index=class_index,
                            class_resolver=class_resolver,
                            out=out,
                        )
                    if _block_always_exits(stmt.body):
                        if false_local is not None:
                            current_locals.discard(false_local)
                        if false_attr is not None:
                            current_self_attrs.discard(false_attr)
                    continue
                sub_blocks: list[Sequence[ast.stmt]] = []
                match stmt:
                    case ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o):
                        sub_blocks.extend((b, o))
                    case ast.With(body=b) | ast.AsyncWith(body=b):
                        sub_blocks.append(b)
                    case ast.Try(body=b, handlers=hs, orelse=o, finalbody=f):
                        sub_blocks.append(b)
                        for h in hs:
                            sub_blocks.append(h.body)
                        sub_blocks.extend((o, f))
                for block in sub_blocks:
                    if block:
                        _walk_statements_for_omitted_args(
                            block,
                            module=module,
                            function=function,
                            caller_symbol=caller_symbol,
                            enclosing_class=enclosing_class,
                            has_self=has_self,
                            has_cls=has_cls,
                            bound_locals=sub_locals,
                            bound_self_attrs=sub_self,
                            in_init=in_init,
                            catalog=catalog,
                            class_index=class_index,
                            class_resolver=class_resolver,
                            out=out,
                        )
                continue
            case _:
                assigned_locals, assigned_self_attrs = _statement_assigned_targets(stmt)
                _inspect_calls(
                    _calls_in_statement_without_nested_defs(stmt),
                    module=module,
                    function=function,
                    caller_symbol=caller_symbol,
                    enclosing_class=enclosing_class,
                    has_self=has_self,
                    has_cls=has_cls,
                    bound_locals=frozenset(current_locals),
                    bound_self_attrs=frozenset(current_self_attrs),
                    assigned_locals=assigned_locals,
                    assigned_self_attrs=assigned_self_attrs,
                    catalog=catalog,
                    class_index=class_index,
                    class_resolver=class_resolver,
                    out=out,
                )
                current_locals.update(assigned_locals)
                if in_init:
                    current_self_attrs.update(assigned_self_attrs)
    return frozenset(current_locals)


def _explicit_keyword_names(call: ast.Call) -> frozenset[str] | None:
    """Return explicit keyword argument names, or `None` if `**kwargs` unpacking is present."""

    names: set[str] = set()
    for kw in call.keywords:
        match kw:
            case ast.keyword(arg=str() as name):
                names.add(name)
            case _:
                return None
    return frozenset(names)


def _inspect_calls(
    calls: Sequence[ast.Call],
    *,
    module: ParsedModule,
    function: FunctionNode,
    caller_symbol: str,
    enclosing_class: _EnclosingClass,
    has_self: bool,
    has_cls: bool,
    bound_locals: frozenset[str],
    bound_self_attrs: frozenset[str],
    assigned_locals: frozenset[str],
    assigned_self_attrs: frozenset[str],
    catalog: OptionalKwargMethodCatalog,
    class_index: CompactClassFamilyIndex,
    class_resolver: CompactClassReferenceResolver,
    out: list[OmittedOptionalArgSite],
) -> None:
    for call in calls:
        if not isinstance(call.func, ast.Attribute):
            continue
        method_name = call.func.attr
        if method_name.startswith("_") or method_name == function.name:
            continue
        passed_keywords = _explicit_keyword_names(call)
        if passed_keywords is None:
            continue
        receiver_symbol = _resolve_receiver_class(
            call.func.value,
            module.module_name,
            enclosing_class,
            has_self,
            has_cls,
            class_index,
            class_resolver,
        )
        if receiver_symbol is None:
            continue
        method_info = catalog.resolve_method(class_index, receiver_symbol, method_name)
        if method_info is None:
            continue
        for param_name in method_info.optional_kwonly_names:
            if param_name in passed_keywords:
                continue
            if param_name in assigned_locals or param_name in assigned_self_attrs:
                continue
            if param_name in bound_locals:
                binding_source = param_name
            elif has_self and param_name in bound_self_attrs:
                binding_source = f"self.{param_name}"
            else:
                continue
            out.append(
                OmittedOptionalArgSite(
                    caller_file_path=module.file_path,
                    caller_symbol=caller_symbol,
                    caller_function=function,
                    call=call,
                    call_line=call.lineno,
                    callee=method_info,
                    omitted_param=param_name,
                    binding_source=binding_source,
                )
            )


def find_omitted_optional_args_in_module(
    module: ParsedModule,
    catalog: OptionalKwargMethodCatalog,
    class_index: CompactClassFamilyIndex,
    class_resolver: CompactClassReferenceResolver,
) -> list[OmittedOptionalArgSite]:
    """Find calls in `module` omitting an optional capability kwarg already bound at caller."""

    if _is_test_path(module.file_path):
        return []
    sites: list[OmittedOptionalArgSite] = []

    def visit_block(
        statements: Sequence[ast.stmt],
        class_stack: tuple[str, ...],
        prefix: str,
    ) -> None:
        enclosing_class: _EnclosingClass = (
            _NamedEnclosingClass(f"{module.module_name}.{'.'.join(class_stack)}")
            if class_stack
            else _NO_ENCLOSING_CLASS
        )
        class_self_attrs = enclosing_class.owned_self_attrs(catalog, class_index)
        for stmt in statements:
            match stmt:
                case ast.ClassDef():
                    visit_block(stmt.body, (*class_stack, stmt.name), f"{prefix}{stmt.name}.")
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if not stmt.name.startswith("test_"):
                        has_self = enclosing_class.has_first_param(stmt, "self")
                        has_cls = enclosing_class.has_first_param(stmt, "cls")
                        in_init = stmt.name == "__init__"
                        _walk_statements_for_omitted_args(
                            stmt.body,
                            module=module,
                            function=stmt,
                            caller_symbol=f"{prefix}{stmt.name}",
                            enclosing_class=enclosing_class,
                            has_self=has_self,
                            has_cls=has_cls,
                            bound_locals=_function_parameter_names(stmt),
                            bound_self_attrs=(
                                frozenset() if in_init else class_self_attrs
                            ),
                            in_init=in_init,
                            catalog=catalog,
                            class_index=class_index,
                            class_resolver=class_resolver,
                            out=sites,
                        )
                    visit_block(stmt.body, class_stack, f"{prefix}{stmt.name}.")

    visit_block(module.module.body, (), "")
    return sites


def _insert_kwarg_replacement(
    geometry: SourceTextGeometry,
    call: ast.Call,
    param_name: str,
    binding_source: str,
) -> SourceTextSpanReplacement:
    call_start, call_end = geometry.required_node_offsets(call)
    source = geometry.source
    if call_end <= call_start or source[call_end - 1] != ")":
        raise NeedsInput(
            f"call at line {call.lineno} does not terminate at closing paren",
            NeededInput.PROOF,
        )
    close_offset = call_end - 1
    has_existing_args = bool(call.args or call.keywords)
    kw_text = f"{param_name}={binding_source}"
    if not has_existing_args:
        return SourceTextSpanReplacement.from_offsets(
            start_offset=close_offset,
            end_offset=close_offset,
            replacement_source=kw_text,
        )
    before_close = source[call_start:close_offset]
    if "\n" not in before_close:
        stripped = before_close.rstrip()
        if stripped.endswith(","):
            return SourceTextSpanReplacement.from_offsets(
                start_offset=close_offset,
                end_offset=close_offset,
                replacement_source=f" {kw_text}",
            )
        return SourceTextSpanReplacement.from_offsets(
            start_offset=close_offset,
            end_offset=close_offset,
            replacement_source=f", {kw_text}",
        )
    last_nl = source.rfind("\n", call_start, close_offset)
    close_indent = source[last_nl + 1 : close_offset]
    arg_indent = f"{close_indent}    "
    preceding = source[:close_offset].rstrip()
    if preceding.endswith(","):
        return SourceTextSpanReplacement.from_offsets(
            start_offset=last_nl + 1,
            end_offset=last_nl + 1,
            replacement_source=f"{arg_indent}{kw_text},\n",
        )
    insert_at = len(preceding)
    return SourceTextSpanReplacement.from_offsets(
        start_offset=insert_at,
        end_offset=insert_at,
        replacement_source=f",\n{arg_indent}{kw_text}",
    )


@dataclass(frozen=True)
class PassAvailableOptionalArgProof:
    """Source-reproved insertion of an omitted capability kwarg already bound at caller."""

    site: OmittedOptionalArgSite
    replacement: SourceTextSpanReplacement

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        call_line: int,
        param_name: str,
    ) -> PassAvailableOptionalArgProof:
        _target_id, digest, target_node = snapshot.target_node_for_rewrite_target(target)
        file_path = digest.file_path
        parsed = snapshot.parsed_module_for_source_path(file_path)
        class_index = snapshot.compact_class_index
        class_resolver = CompactClassReferenceResolver.from_index(
            snapshot.compact_class_projections,
            class_index,
        )
        catalog = OptionalKwargMethodCatalog.from_modules(snapshot.parsed_modules)
        matches = [
            site
            for site in find_omitted_optional_args_in_module(
                parsed, catalog, class_index, class_resolver
            )
            if site.call_line == call_line
            and site.omitted_param == param_name
            and (
                not isinstance(target_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                or site.caller_function.lineno == target_node.lineno
            )
        ]
        if len(matches) != 1:
            raise NeedsInput(
                f"expected one omitted optional arg `{param_name}` at "
                f"{file_path}:{call_line}, found {len(matches)}",
                NeededInput.PROOF,
            )
        site = matches[0]
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
        replacement = _insert_kwarg_replacement(
            geometry, site.call, site.omitted_param, site.binding_source
        )
        return cls(site=site, replacement=replacement)

    def render_edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(
            snapshot.sources_by_file_path[self.site.caller_file_path]
        )
        return (
            geometry.nominal_edit(
                file_path=self.site.caller_file_path,
                replacements=(self.replacement,),
                rationale=rationale,
            ),
        )

    def rationale(self) -> str:
        return (
            f"Pass `{self.site.omitted_param}={self.site.binding_source}` to "
            f"`{self.site.callee.method_name}` at `{self.site.caller_symbol}`."
        )


@dataclass(frozen=True, kw_only=True)
class PassAvailableOptionalArgOperation(RepositorySourceReprovedOperation):
    """Forward an already-bound capability kwarg omitted at a class/static helper call."""

    operation_key_value: ClassVar[str] = "pass_available_optional_arg"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    call_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    param_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = PassAvailableOptionalArgProof.proved(
            snapshot,
            self.target,
            self.call_line,
            self.param_name,
        )
        return proof.render_edits(snapshot, self.rationale_text(proof.rationale()))


class OmittedOptionalArgFindingRecipeSynthesizer(
    FindingRecipeSynthesizer,
    OmittedOptionalCapabilityArgConcept,
):
    """Synthesize kwarg-forwarding codemods for `omitted_optional_capability_arg` findings."""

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
    "OmittedOptionalArgFindingRecipeSynthesizer",
    "OmittedOptionalArgSite",
    "OptionalKwargMethodCatalog",
    "PassAvailableOptionalArgOperation",
    "PassAvailableOptionalArgProof",
    "find_omitted_optional_args_in_module",
)
