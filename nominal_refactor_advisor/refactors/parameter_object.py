"""Introduce a frozen dataclass parameter object from a free function, move its body onto
the new class as a method, delete the old free function with zero shims, and rewrite every
proved caller and import across the repository.
"""

from __future__ import annotations

import ast
import io
import tokenize
import re
import keyword as keyword_module
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import (
    statement_start_line,
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    OptionalStringArrayPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.foreign_family import CallExpression
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.local_dataflow import FunctionNode
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import FamilySuperReads
from nominal_refactor_advisor.refactors.parameter_rename import (
    DirectCallProbe,
    all_parameter_names,
    as_function_node,
    declaring_class,
    geometry_for,
    overriding_declarations,
    parameter_body_names,
)


class _AsyncFunctionProbe(ShallowAstNodeProbe):
    """Whether a function definition is `async def`."""

    def __init__(self) -> None:
        self.found = False

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.found = True

    @classmethod
    def is_async(cls, fn: FunctionNode) -> bool:
        probe = cls()
        probe.visit(fn)
        return probe.found


class _StarredExprProbe(ShallowAstNodeProbe):
    """Whether an argument expression is a `*args` splat."""

    def __init__(self) -> None:
        self.found = False

    def visit_Starred(self, node: ast.Starred) -> None:
        del node
        self.found = True

    @classmethod
    def is_starred(cls, expr: ast.expr) -> bool:
        probe = cls()
        probe.visit(expr)
        return probe.found


class _ScopeDirectiveVisitor(ast.NodeVisitor):
    """Collects `global` / `nonlocal` names declared inside a function body."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Global(self, node: ast.Global) -> None:
        self.names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.names.update(node.names)


class _ImportedTargetNameVisitor(ast.NodeVisitor):
    """Checks whether a module imports `symbol_name` from `module_name` via `from ... import`."""

    def __init__(self, module_name: str, symbol_name: str) -> None:
        self.module_name = module_name
        self.symbol_name = symbol_name
        self.found = False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module == self.module_name:
            for alias in node.names:
                if alias.name == self.symbol_name:
                    self.found = True


class _SymbolReferenceVisitor(ast.NodeVisitor):
    """Collects every `Name` or `Attribute` reference resolving to `target_symbol`."""

    def __init__(
        self,
        authority: ModuleNominalBindingAuthority,
        target_symbol: str,
    ) -> None:
        self.authority = authority
        self.target_symbol = target_symbol
        self.name_refs: list[ast.Name] = []
        self.attr_refs: list[ast.Attribute] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.authority.qualified_name_at(node, line=node.lineno) == self.target_symbol:
            self.attr_refs.append(node)
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if not LoadContextProbe.is_load_context(node.ctx):
            return
        if self.authority.qualified_name_at(node, line=node.lineno) == self.target_symbol:
            self.name_refs.append(node)


@dataclass(frozen=True)
class _ExtractedParameter(ABC):
    name: str
    annotation_source: str | None
    posonly: bool
    kwonly: bool

    @abstractmethod
    def default_suffix(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def advance_default_order(self, seen_default: bool) -> tuple[bool, bool]:
        """Return `(updated_seen_default, requires_kw_only)` for dataclass field ordering."""
        raise NotImplementedError

    @abstractmethod
    def require_bound(
        self,
        bound: Mapping[str, str],
        file_path: str,
        line: int,
        qualname: str,
    ) -> None:
        """Refuse loudly if a required parameter was omitted at a call site."""
        raise NotImplementedError

    def field_declaration(self) -> str:
        ann = self.annotation_source or "object"
        return f"{self.name}: {ann}{self.default_suffix()}"

    def method_parameter(self) -> str:
        base = (
            f"{self.name}: {self.annotation_source}"
            if self.annotation_source is not None
            else self.name
        )
        return f"{base}{self.default_suffix()}"


@dataclass(frozen=True)
class _RequiredParameter(_ExtractedParameter):
    def default_suffix(self) -> str:
        return ""

    def advance_default_order(self, seen_default: bool) -> tuple[bool, bool]:
        return seen_default, seen_default

    def require_bound(
        self,
        bound: Mapping[str, str],
        file_path: str,
        line: int,
        qualname: str,
    ) -> None:
        if self.name not in bound:
            raise NeedsInput(
                f"{file_path}:{line} omits required parameter {self.name!r} in call to `{qualname}`",
                NeededInput.PROOF,
            )


@dataclass(frozen=True)
class _DefaultedParameter(_ExtractedParameter):
    default_source: str

    def default_suffix(self) -> str:
        return f" = {self.default_source}"

    def advance_default_order(self, seen_default: bool) -> tuple[bool, bool]:
        del seen_default
        return True, False

    def require_bound(
        self,
        bound: Mapping[str, str],
        file_path: str,
        line: int,
        qualname: str,
    ) -> None:
        del bound, file_path, line, qualname


class _CallWrapStrategy(ABC):
    """Wraps a constructed parameter-object expression into its caller invocation."""

    @abstractmethod
    def wrap(
        self,
        ctor_source: str,
        remaining: Sequence[_ExtractedParameter],
        bound: dict[str, str],
    ) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class _MethodCallWrap(_CallWrapStrategy):
    method_name: str

    def wrap(
        self,
        ctor_source: str,
        remaining: Sequence[_ExtractedParameter],
        bound: dict[str, str],
    ) -> str:
        rem_items: list[str] = []
        for param in remaining:
            if param.name not in bound:
                continue
            if param.posonly:
                rem_items.append(bound[param.name])
            else:
                rem_items.append(f"{param.name}={bound[param.name]}")
        return f"{ctor_source}.{self.method_name}({', '.join(rem_items)})"


@dataclass(frozen=True)
class _DotConsumerWrap(_CallWrapStrategy):
    dotted_method: str

    def wrap(
        self,
        ctor_source: str,
        remaining: Sequence[_ExtractedParameter],
        bound: dict[str, str],
    ) -> str:
        del remaining, bound
        return f"{ctor_source}{self.dotted_method}()"


@dataclass(frozen=True)
class _FunctionConsumerWrap(_CallWrapStrategy):
    consumer: str

    def wrap(
        self,
        ctor_source: str,
        remaining: Sequence[_ExtractedParameter],
        bound: dict[str, str],
    ) -> str:
        del remaining, bound
        return f"{self.consumer}({ctor_source})"


def _validate_identifier(value: str, label: str) -> str:
    stripped = value.strip()
    if not stripped.isidentifier() or keyword_module.iskeyword(stripped):
        raise NeedsInput(
            f"{label} must be a valid Python identifier, not {value!r}",
            NeededInput.SOURCE_CHANGE,
        )
    return stripped


def _validate_expression(value: str, label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise NeedsInput(
            f"{label} must be a non-empty Python expression",
            NeededInput.SOURCE_CHANGE,
        )
    parse_target = f"__x__{stripped}" if stripped.startswith(".") else stripped
    try:
        ast.parse(parse_target, mode="eval")
    except SyntaxError as error:
        raise NeedsInput(
            f"{label} {stripped!r} is not valid Python: {error}",
            NeededInput.SOURCE_CHANGE,
        ) from error
    return stripped


def _annotation_source_of(arg: ast.arg, geometry: SourceTextGeometry) -> str | None:
    anns = declared_annotations(arg)
    if not anns:
        return None
    ann_start, ann_end = geometry.required_node_offsets(anns[0])
    return geometry.source[ann_start:ann_end]


def _extract_parameters(
    fn: FunctionNode,
    geometry: SourceTextGeometry,
) -> tuple[_ExtractedParameter, ...]:
    pos_args = (*fn.args.posonlyargs, *fn.args.args)
    posonly_count = len(fn.args.posonlyargs)
    pos_defaults = fn.args.defaults
    default_offset = len(pos_args) - len(pos_defaults)
    extracted: list[_ExtractedParameter] = []
    for index, arg in enumerate(pos_args):
        ann_source = _annotation_source_of(arg, geometry)
        if index >= default_offset:
            default_node = pos_defaults[index - default_offset]
            d_start, d_end = geometry.required_node_offsets(default_node)
            extracted.append(
                _DefaultedParameter(
                    name=arg.arg,
                    annotation_source=ann_source,
                    default_source=geometry.source[d_start:d_end],
                    posonly=index < posonly_count,
                    kwonly=False,
                )
            )
        else:
            extracted.append(
                _RequiredParameter(
                    name=arg.arg,
                    annotation_source=ann_source,
                    posonly=index < posonly_count,
                    kwonly=False,
                )
            )
    for arg, kw_default in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        ann_source = _annotation_source_of(arg, geometry)
        if kw_default is not None:
            d_start, d_end = geometry.required_node_offsets(kw_default)
            extracted.append(
                _DefaultedParameter(
                    name=arg.arg,
                    annotation_source=ann_source,
                    default_source=geometry.source[d_start:d_end],
                    posonly=False,
                    kwonly=True,
                )
            )
        else:
            extracted.append(
                _RequiredParameter(
                    name=arg.arg,
                    annotation_source=ann_source,
                    posonly=False,
                    kwonly=True,
                )
            )
    return tuple(extracted)


def _format_method_signature(
    method_name: str,
    remaining_params: Sequence[_ExtractedParameter],
    return_suffix: str,
    is_async: bool,
) -> str:
    parts: list[str] = ["self"]
    saw_posonly = False
    emitted_kwonly_star = False
    for param in remaining_params:
        if param.posonly:
            saw_posonly = True
            parts.append(param.method_parameter())
            continue
        if saw_posonly:
            parts.append("/")
            saw_posonly = False
        if param.kwonly and not emitted_kwonly_star:
            parts.append("*")
            emitted_kwonly_star = True
        parts.append(param.method_parameter())
    if saw_posonly:
        parts.append("/")
    prefix = "async def" if is_async else "def"
    return f"    {prefix} {method_name}({', '.join(parts)}){return_suffix}:"


def _needs_kw_only_sentinel(promoted: Sequence[_ExtractedParameter]) -> bool:
    has_kwonly = any(param.kwonly for param in promoted)
    has_positional = any(not param.kwonly for param in promoted)
    return has_kwonly and has_positional and all(param.name != "_" for param in promoted)


def _needs_kw_only_dataclass(promoted: Sequence[_ExtractedParameter]) -> bool:
    if not promoted:
        return False
    if any(param.kwonly for param in promoted) and not _needs_kw_only_sentinel(promoted):
        return True
    positional = tuple(param for param in promoted if not param.kwonly)
    seen_default = False
    for param in positional:
        seen_default, requires_kw_only = param.advance_default_order(seen_default)
        if requires_kw_only:
            return True
    return False


def _span_replacement(
    start_offset: int,
    end_offset: int,
    replacement_source: str,
) -> SourceTextSpanReplacement:
    return SourceTextSpanReplacement.from_offsets(
        start_offset=start_offset,
        end_offset=end_offset,
        replacement_source=replacement_source,
    )


def _add_import_mutation(
    file_path: str,
    import_source: str,
    rationale: str,
) -> ModuleImportMutation:
    return ModuleImportMutation.from_source(
        file_path=file_path,
        import_source=import_source,
        rationale=rationale,
    )


def _render_dataclass_source(
    fn: FunctionNode,
    geometry: SourceTextGeometry,
    class_header: str,
    method_name: str,
    frozen: bool,
    promoted: Sequence[_ExtractedParameter],
    remaining: Sequence[_ExtractedParameter],
) -> str:
    decorator_args: list[str] = []
    if frozen:
        decorator_args.append("frozen=True")
    if _needs_kw_only_dataclass(promoted):
        decorator_args.append("kw_only=True")
    decorator = f"@dataclass({', '.join(decorator_args)})" if decorator_args else "@dataclass"
    header = class_header

    body_replacements: list[SourceTextSpanReplacement] = []
    for param in promoted:
        for name_node in parameter_body_names(fn, param.name):
            start, end = geometry.required_node_offsets(name_node)
            body_replacements.append(
                _span_replacement(start, end, f"self.{param.name}")
            )
    body_replacements.sort(key=lambda item: (item.start_offset, item.end_offset))

    ret_anns = declared_annotations(fn)
    return_suffix = ""
    if ret_anns:
        r_start, r_end = geometry.required_node_offsets(ret_anns[0])
        return_suffix = f" -> {geometry.source[r_start:r_end]}"

    method_header = _format_method_signature(
        method_name,
        remaining,
        return_suffix,
        _AsyncFunctionProbe.is_async(fn),
    )

    fn_start_line = fn.lineno
    fn_end_line = fn.end_lineno or fn.lineno
    body_first = fn.body[0]
    body_start_line = statement_start_line(body_first)
    while body_start_line - 1 > fn_start_line:
        prev_line = geometry.lines[body_start_line - 2]
        if not prev_line.lstrip().startswith("#"):
            break
        body_start_line -= 1
    if body_start_line == fn_start_line:
        first_start, _ = geometry.required_node_offsets(body_first)
        _, fn_end_offset = geometry.required_node_offsets(fn)
        single_body = geometry.source_with_replacements_in_span(
            first_start, fn_end_offset, body_replacements
        ).strip()
        indented_body_lines = [f"        {single_body}"]
    else:
        body_span_start, body_span_end = geometry.line_span_offsets(
            body_start_line, fn_end_line
        )
        rewritten_raw = geometry.source_with_replacements_in_span(
            body_span_start, body_span_end, body_replacements
        )
        raw_lines = rewritten_raw.splitlines()
        indented_body_lines = [
            f"    {line}" if line.strip() else "" for line in raw_lines
        ]

    field_lines = [
        f"    {param.field_declaration()}" for param in promoted if not param.kwonly
    ]
    if _needs_kw_only_sentinel(promoted):
        field_lines.append("    _: KW_ONLY")
    field_lines.extend(
        f"    {param.field_declaration()}" for param in promoted if param.kwonly
    )

    lines = [
        decorator,
        header,
        *field_lines,
        "",
        method_header,
        *indented_body_lines,
    ]
    return "\n".join(lines)


def _bind_call_arguments(
    call: ast.Call | CallExpression,
    geometry: SourceTextGeometry,
    file_path: str,
    qualname: str,
    all_params: Sequence[_ExtractedParameter],
) -> dict[str, str]:
    pos_params = tuple(param for param in all_params if not param.kwonly)
    by_name = {param.name: param for param in all_params}
    bound: dict[str, str] = {}

    if len(call.args) > len(pos_params):
        raise NeedsInput(
            f"{file_path}:{call.lineno} passes {len(call.args)} positional arguments to "
            f"`{qualname}` which accepts at most {len(pos_params)}",
            NeededInput.PROOF,
        )
    for index, arg_expr in enumerate(call.args):
        if _StarredExprProbe.is_starred(arg_expr):
            raise NeedsInput(
                f"{file_path}:{call.lineno} passes `*args` splat to `{qualname}`; "
                "expand positional arguments before introducing a parameter object",
                NeededInput.PROOF,
            )
        start, end = geometry.required_node_offsets(arg_expr)
        bound[pos_params[index].name] = geometry.source[start:end]

    keywords = CallKeywords.of(call.keywords)
    if keywords.splats:
        raise NeedsInput(
            f"{file_path}:{call.lineno} passes `**kwargs` splat to `{qualname}`; "
            "expand keyword arguments before introducing a parameter object",
            NeededInput.PROOF,
        )
    for named in keywords.named:
        param = by_name.get(named.name)
        if param is None:
            raise NeedsInput(
                f"{file_path}:{call.lineno} passes unknown keyword {named.name!r} to `{qualname}`",
                NeededInput.PROOF,
            )
        if param.posonly:
            raise NeedsInput(
                f"{file_path}:{call.lineno} passes positional-only {named.name!r} as keyword to `{qualname}`",
                NeededInput.PROOF,
            )
        if named.name in bound:
            raise NeedsInput(
                f"{file_path}:{call.lineno} binds {named.name!r} twice in call to `{qualname}`",
                NeededInput.PROOF,
            )
        start, end = geometry.required_node_offsets(named.value)
        bound[named.name] = geometry.source[start:end]

    for param in all_params:
        param.require_bound(bound, file_path, call.lineno, qualname)
    return bound


def _render_rewritten_call(
    ctor_target: str,
    call_wrap: _CallWrapStrategy,
    promoted: Sequence[_ExtractedParameter],
    remaining: Sequence[_ExtractedParameter],
    bound: dict[str, str],
    call_indent: str,
) -> str:
    ctor_items = [
        f"{param.name}={bound[param.name]}"
        for param in promoted
        if param.name in bound
    ]
    single_ctor = f"{ctor_target}({', '.join(ctor_items)})"
    if len(single_ctor) <= 72 and "\n" not in single_ctor:
        ctor_source = single_ctor
    else:
        inner_indent = f"{call_indent}    "
        item_lines = [f"{inner_indent}{item}," for item in ctor_items]
        ctor_source = f"{ctor_target}(\n" + "\n".join(item_lines) + f"\n{call_indent})"

    return call_wrap.wrap(ctor_source, remaining, bound)


@dataclass(frozen=True, kw_only=True)
class IntroduceParameterObjectOperation(RepositorySourceReprovedOperation):
    """Replace a free function `f(a, b, ...)` with a `@dataclass(frozen=True)` parameter
    object `ClassName(Base)` whose method holds the function body (`a` -> `self.a`), delete
    the old free function with zero shims, and rewrite every proved call site and import
    across the repository."""

    class_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_name: str = codemod_payload_field(
        RequiredStringPayloadValueCodec(), default="build"
    )
    base_class: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    consumer_expression: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    add_import: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    consumer_import: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    frozen: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=True)
    parameters: tuple[str, ...] = codemod_payload_field(
        OptionalStringArrayPayloadValueCodec(), default=()
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        class_name = _validate_identifier(self.class_name, "class_name")
        method_name = _validate_identifier(self.method_name, "method_name")
        base_class = (
            _validate_expression(self.base_class, "base_class")
            if self.base_class is not None
            else None
        )
        consumer_expression = (
            _validate_expression(self.consumer_expression, "consumer_expression")
            if self.consumer_expression is not None
            else None
        )

        _target_id, target, target_node = self.target_node_from_context(snapshot)
        fn_node = as_function_node(target_node)
        if fn_node is None:
            raise NeedsInput(
                f"{self.operation_key()} requires a function target, got {type(target_node).__name__}",
                NeededInput.SOURCE_CHANGE,
            )
        if "." in target.qualname:
            if variadic_parameters(fn_node.args):
                raise NeedsInput(
                    f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` accepts `*args`/`**kwargs`; "
                    "explicit parameters are required to declare dataclass fields",
                    NeededInput.SOURCE_CHANGE,
                )
            class_header = (
                f"class {class_name}({base_class}):"
                if base_class is not None
                else f"class {class_name}:"
            )
            return self._method_family_edits(
                snapshot,
                target.file_path,
                target.qualname,
                fn_node,
                class_name,
                method_name,
                class_header,
            )
        if fn_node.decorator_list:
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` carries decorators; "
                "remove or migrate decorators before converting to a parameter object",
                NeededInput.SOURCE_CHANGE,
            )
        if variadic_parameters(fn_node.args):
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` accepts `*args`/`**kwargs`; "
                "explicit parameters are required to declare dataclass fields",
                NeededInput.SOURCE_CHANGE,
            )

        decl_module = snapshot.parsed_module_for_source_path(target.file_path)
        if fn_node not in decl_module.module.body:
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` is not a direct module-body function",
                NeededInput.OPERATION,
            )
        module_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(decl_module.module.body)
        if class_name in module_bound and class_name != fn_node.name:
            raise NeedsInput(
                f"{target.file_path} already binds {class_name!r} at module scope",
                NeededInput.SOURCE_CHANGE,
            )

        geometries: dict[str, SourceTextGeometry] = {}
        decl_geometry = geometry_for(snapshot, geometries, target.file_path)
        all_params = _extract_parameters(fn_node, decl_geometry)
        if not all_params:
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` has no parameters to promote",
                NeededInput.SOURCE_CHANGE,
            )

        if self.parameters:
            requested = tuple(dict.fromkeys(self.parameters))
            known_names = {param.name for param in all_params}
            unknown = [name for name in requested if name not in known_names]
            if unknown:
                raise NeedsInput(
                    f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` declares no parameter(s) {unknown!r}",
                    NeededInput.SOURCE_CHANGE,
                )
            requested_set = frozenset(requested)
            promoted = tuple(param for param in all_params if param.name in requested_set)
            remaining = tuple(param for param in all_params if param.name not in requested_set)
        else:
            promoted = all_params
            remaining = ()

        if consumer_expression is not None and remaining:
            raise NeedsInput(
                f"{self.operation_key()} with consumer_expression {consumer_expression!r} "
                "requires promoting all parameters so no extra method arguments remain",
                NeededInput.SOURCE_CHANGE,
            )

        promoted_names = frozenset(param.name for param in promoted)
        if method_name in promoted_names:
            raise NeedsInput(
                f"method_name {method_name!r} collides with promoted parameter {method_name!r}",
                NeededInput.SOURCE_CHANGE,
            )
        if "self" in all_parameter_names(fn_node.args):
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` already declares a `self` parameter",
                NeededInput.SOURCE_CHANGE,
            )
        if "self" in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(fn_node.body):
            raise NeedsInput(
                f"{target.file_path}:{fn_node.lineno} `{fn_node.name}` binds local `self`",
                NeededInput.SOURCE_CHANGE,
            )
        for self_read in parameter_body_names(fn_node, "self"):
            raise NeedsInput(
                f"{target.file_path}:{self_read.lineno} `{fn_node.name}` reads free name `self`",
                NeededInput.SOURCE_CHANGE,
            )

        scope_visitor = _ScopeDirectiveVisitor()
        for stmt in fn_node.body:
            scope_visitor.visit(stmt)
        for param in promoted:
            if param.name in scope_visitor.names:
                raise NeedsInput(
                    f"{target.file_path}:{fn_node.lineno} declares `global`/`nonlocal` for promoted parameter {param.name!r}",
                    NeededInput.SOURCE_CHANGE,
                )
            for name_node in parameter_body_names(fn_node, param.name):
                if not LoadContextProbe.is_load_context(name_node.ctx):
                    raise NeedsInput(
                        f"{target.file_path}:{name_node.lineno} mutates or deletes promoted parameter "
                        f"{param.name!r}; bind a local variable first",
                        NeededInput.SOURCE_CHANGE,
                    )

        class_header = (
            f"class {class_name}({base_class}):"
            if base_class is not None
            else f"class {class_name}:"
        )
        call_wrap: _CallWrapStrategy
        if consumer_expression is None:
            call_wrap = _MethodCallWrap(method_name)
        elif consumer_expression.startswith("."):
            call_wrap = _DotConsumerWrap(consumer_expression)
        else:
            call_wrap = _FunctionConsumerWrap(consumer_expression)

        class_source = _render_dataclass_source(
            fn_node,
            decl_geometry,
            class_header,
            method_name,
            self.frozen,
            promoted,
            remaining,
        )
        fn_start_offset, fn_end_offset = decl_geometry.required_node_offsets(fn_node)
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {
            target.file_path: [
                _span_replacement(fn_start_offset, fn_end_offset, class_source)
            ]
        }

        target_symbol = f"{decl_module.module_name}.{fn_node.name}"
        bare_caller_files: set[str] = set()
        any_caller_files: set[str] = set()
        imported_func_files: set[str] = set()

        for parsed in snapshot.parsed_modules:
            if parsed.file_path != target.file_path:
                imp_visitor = _ImportedTargetNameVisitor(
                    decl_module.module_name, fn_node.name
                )
                imp_visitor.visit(parsed.module)
                if imp_visitor.found:
                    imported_func_files.add(parsed.file_path)

            authority = ModuleNominalBindingAuthority(parsed)
            ref_visitor = _SymbolReferenceVisitor(authority, target_symbol)
            ref_visitor.visit(parsed.module)
            geometry = geometry_for(snapshot, geometries, parsed.file_path)
            all_refs: list[tuple[ast.expr, bool]] = [
                *((node, False) for node in ref_visitor.name_refs),
                *((node, True) for node in ref_visitor.attr_refs),
            ]
            for ref_node, is_attr in all_refs:
                ref_start, _ = geometry.required_node_offsets(ref_node)
                if parsed.file_path == target.file_path and (
                    fn_start_offset <= ref_start < fn_end_offset
                ):
                    raise NeedsInput(
                        f"{parsed.file_path}:{ref_node.lineno} recursively references `{fn_node.name}` "
                        "inside its own body",
                        NeededInput.SOURCE_CHANGE,
                    )
                parent = parsed.syntax_index.parent_by_node.get(ref_node)
                matched_calls = (
                    DirectCallProbe.matched_calls(parent, ref_node)
                    if parent is not None
                    else []
                )
                if not matched_calls:
                    raise NeedsInput(
                        f"{parsed.file_path}:{ref_node.lineno} references `{fn_node.name}` outside a direct call; "
                        f"migrate this reference before replacing `{fn_node.name}` with `{class_name}`",
                        NeededInput.SOURCE_CHANGE,
                    )
                call = matched_calls[0]
                bound = _bind_call_arguments(
                    call,
                    geometry,
                    parsed.file_path,
                    target.qualname,
                    all_params,
                )
                if is_attr:
                    owner_proj = ExpressionReference.decoded(ref_node).attribute_projection
                    if owner_proj is None:
                        raise NeedsInput(
                            f"{parsed.file_path}:{ref_node.lineno} could not project attribute owner for `{fn_node.name}`",
                            NeededInput.PROOF,
                        )
                    ctor_target = f"{owner_proj[0]}.{class_name}"
                else:
                    ctor_target = class_name
                    if parsed.file_path != target.file_path:
                        existing_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                            parsed.module.body
                        )
                        already_from_owner = _ImportedTargetNameVisitor(
                            decl_module.module_name, class_name
                        )
                        already_from_owner.visit(parsed.module)
                        if class_name in existing_bound and not already_from_owner.found:
                            raise NeedsInput(
                                f"{parsed.file_path} already binds {class_name!r}; "
                                "rename or import via module attribute before migrating",
                                NeededInput.SOURCE_CHANGE,
                            )
                        bare_caller_files.add(parsed.file_path)

                any_caller_files.add(parsed.file_path)
                call_start, call_end = geometry.required_node_offsets(call)
                call_indent = geometry.line_indent(call_start)
                rewritten = _render_rewritten_call(
                    ctor_target,
                    call_wrap,
                    promoted,
                    remaining,
                    bound,
                    call_indent,
                )
                replacements_by_file.setdefault(parsed.file_path, []).append(
                    _span_replacement(call_start, call_end, rewritten)
                )

        rationale = self.rationale or (
            f"Introduce parameter object `{class_name}` from `{target.qualname}` and migrate all callers."
        )
        edits: list[NominalSourceEdit] = []
        for file_path, file_reps in sorted(replacements_by_file.items()):
            ordered = sorted(file_reps, key=lambda item: (item.start_offset, item.end_offset))
            for prev, curr in zip(ordered, ordered[1:], strict=False):
                if curr.start_offset < prev.end_offset:
                    raise NeedsInput(
                        f"{file_path} contains nested calls to `{target.qualname}`; "
                        "bind the inner call to a local variable before introducing a parameter object",
                        NeededInput.SOURCE_CHANGE,
                    )
            edits.extend(
                geometry_for(snapshot, geometries, file_path).physical_edits(
                    file_path=file_path,
                    replacements=ordered,
                    rationale=rationale,
                )
            )

        runtime_bindings = ModuleImportScope.RUNTIME.bindings(decl_module.module)
        needed_dc_imports = [
            name
            for name, required in (
                ("KW_ONLY", _needs_kw_only_sentinel(promoted)),
                ("dataclass", True),
            )
            if required and name not in runtime_bindings
        ]
        if needed_dc_imports:
            edits.append(
                _add_import_mutation(
                    target.file_path,
                    f"from dataclasses import {', '.join(needed_dc_imports)}",
                    rationale,
                )
            )
        if self.add_import is not None:
            edits.append(
                _add_import_mutation(target.file_path, self.add_import, rationale)
            )

        for ext_path in sorted(imported_func_files):
            edits.append(
                ModuleImportMutation.remove_names(
                    file_path=ext_path,
                    module_name=decl_module.module_name,
                    names=(fn_node.name,),
                    rationale=rationale,
                )
            )
        for caller_path in sorted(bare_caller_files):
            edits.append(
                _add_import_mutation(
                    caller_path,
                    f"from {decl_module.module_name} import {class_name}",
                    rationale,
                )
            )
        if self.consumer_import is not None:
            for caller_path in sorted(any_caller_files):
                edits.append(
                    _add_import_mutation(caller_path, self.consumer_import, rationale)
                )

        return tuple(edits)

    @staticmethod
    def _camel_to_snake(name: str) -> str:
        step1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", step1).lower()

    @staticmethod
    def _render_record_dataclass(
        class_header: str,
        frozen: bool,
        promoted: Sequence[_ExtractedParameter],
    ) -> str:
        decorator_args: list[str] = []
        if frozen:
            decorator_args.append("frozen=True")
        if _needs_kw_only_dataclass(promoted):
            decorator_args.append("kw_only=True")
        decorator = f"@dataclass({', '.join(decorator_args)})" if decorator_args else "@dataclass"
        field_lines = [
            f"    {param.field_declaration()}" for param in promoted if not param.kwonly
        ]
        if _needs_kw_only_sentinel(promoted):
            field_lines.append("    _: KW_ONLY")
        field_lines.extend(
            f"    {param.field_declaration()}" for param in promoted if param.kwonly
        )
        return "\n".join([decorator, class_header, *field_lines])

    @staticmethod
    def _render_method_params_clause(
        receiver_param: _ExtractedParameter,
        non_receiver_params: Sequence[_ExtractedParameter],
        promoted_names: frozenset[str],
        param_name: str,
        class_name: str,
    ) -> str:
        parts: list[str] = [receiver_param.method_parameter()]
        saw_posonly = False
        emitted_kwonly_star = False
        inserted_record = False
        for param in non_receiver_params:
            if param.name in promoted_names:
                if not inserted_record:
                    if saw_posonly:
                        parts.append("/")
                        saw_posonly = False
                    if param.kwonly and not emitted_kwonly_star:
                        parts.append("*")
                        emitted_kwonly_star = True
                    parts.append(f"{param_name}: {class_name}")
                    inserted_record = True
                continue
            if param.posonly:
                saw_posonly = True
                parts.append(param.method_parameter())
                continue
            if saw_posonly:
                parts.append("/")
                saw_posonly = False
            if param.kwonly and not emitted_kwonly_star:
                parts.append("*")
                emitted_kwonly_star = True
            parts.append(param.method_parameter())
        if saw_posonly:
            parts.append("/")
        return ", ".join(parts)

    @staticmethod
    def _render_method_call_replacement(
        callee_source: str,
        non_receiver_params: Sequence[_ExtractedParameter],
        promoted_names: frozenset[str],
        bound: dict[str, str],
        record_arg_source: str,
        param_name: str,
        record_is_kwonly: bool,
    ) -> str:
        args: list[str] = []
        inserted_record = False
        for param in non_receiver_params:
            if param.name in promoted_names:
                if not inserted_record:
                    args.append(
                        f"{param_name}={record_arg_source}"
                        if record_is_kwonly
                        else record_arg_source
                    )
                    inserted_record = True
                continue
            if param.name in bound:
                if param.kwonly:
                    args.append(f"{param.name}={bound[param.name]}")
                else:
                    args.append(bound[param.name])
        return f"{callee_source}({', '.join(args)})"

    @staticmethod
    def _signature_parens_offsets(
        fn: FunctionNode, geometry: SourceTextGeometry
    ) -> tuple[int, int]:
        fn_start, fn_end = geometry.required_node_offsets(fn)
        body_start, _ = geometry.required_node_offsets(fn.body[0])
        header_slice = geometry.source[fn_start:min(body_start, fn_end)]
        line_starts = [0]
        for line in header_slice.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        open_rel = -1
        close_rel = -1
        depth = 0
        for tok in tokenize.generate_tokens(io.StringIO(header_slice).readline):
            if tok.exact_type == tokenize.LPAR:
                if depth == 0:
                    open_rel = line_starts[tok.start[0] - 1] + tok.start[1]
                depth += 1
            elif tok.exact_type == tokenize.RPAR and depth > 0:
                depth -= 1
                if depth == 0:
                    close_rel = line_starts[tok.start[0] - 1] + tok.start[1]
                    break
        if open_rel < 0 or close_rel < 0:
            raise NeedsInput(
                f"Could not locate parameter list for `{fn.name}`", NeededInput.PROOF
            )
        return fn_start + open_rel + 1, fn_start + close_rel

    @staticmethod
    def _require_top_level_stmt_containing(
        module: ast.Module,
        class_start_offset: int,
        geometry: SourceTextGeometry,
        qualname: str,
    ) -> ast.stmt:
        for stmt in module.body:
            stmt_start, stmt_end = geometry.required_node_offsets(stmt)
            if stmt_start <= class_start_offset <= stmt_end:
                return stmt
        raise NeedsInput(
            f"Could not locate top-level declaration enclosing `{qualname}`",
            NeededInput.PROOF,
        )

    def _method_family_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        target_file_path: str,
        target_qualname: str,
        fn_node: FunctionNode,
        class_name: str,
        method_name: str,
        class_header: str,
    ) -> tuple[NominalSourceEdit, ...]:
        source_class, target_method_name = declaring_class(
            snapshot, target_file_path, target_qualname
        )
        answered = FamilySuperReads(snapshot, source_class, fn_node)
        ancestors = snapshot.compact_class_index.declaring_ancestors(
            answered.symbol, target_method_name
        )
        if ancestors:
            raise NeedsInput(
                f"{target_qualname!r} overrides {ancestors!r}; target the base declaring method "
                "so the parameter object threads across the entire method family",
                NeededInput.OPERATION,
            )
        decl_module = snapshot.parsed_module_for_source_path(target_file_path)
        geometries: dict[str, SourceTextGeometry] = {}
        decl_geometry = geometry_for(snapshot, geometries, target_file_path)
        full_params = _extract_parameters(fn_node, decl_geometry)
        if len(full_params) < 2:
            raise NeedsInput(
                f"{target_file_path}:{fn_node.lineno} `{target_qualname}` has no non-receiver parameters to promote",
                NeededInput.SOURCE_CHANGE,
            )
        receiver_param = full_params[0]
        all_params = full_params[1:]
        if self.parameters:
            requested = tuple(dict.fromkeys(self.parameters))
            known_names = {param.name for param in all_params}
            unknown = [name for name in requested if name not in known_names]
            if unknown:
                raise NeedsInput(
                    f"{target_file_path}:{fn_node.lineno} `{target_qualname}` declares no parameter(s) {unknown!r}",
                    NeededInput.OPERATION,
                )
            requested_set = frozenset(requested)
            promoted = tuple(param for param in all_params if param.name in requested_set)
            remaining = tuple(param for param in all_params if param.name not in requested_set)
        else:
            promoted = all_params
            remaining = ()
        promoted_names = frozenset(param.name for param in promoted)
        record_is_kwonly = promoted[0].kwonly
        param_name = (
            method_name if method_name != "build" else self._camel_to_snake(class_name)
        )
        if param_name == receiver_param.name or param_name in {p.name for p in remaining}:
            raise NeedsInput(
                f"Parameter object name {param_name!r} collides with an existing parameter on `{target_qualname}`",
                NeededInput.OPERATION,
            )

        family_decls: list[tuple[str, FunctionNode]] = [
            (target_file_path, fn_node),
            *overriding_declarations(answered, target_method_name),
        ]
        family_param_maps: list[
            tuple[str, FunctionNode, _ExtractedParameter, tuple[_ExtractedParameter, ...]]
        ] = []
        for decl_path, decl_fn in family_decls:
            if variadic_parameters(decl_fn.args):
                raise NeedsInput(
                    f"{decl_path}:{decl_fn.lineno} `{decl_fn.name}` accepts `*args`/`**kwargs`",
                    NeededInput.SOURCE_CHANGE,
                )
            geom = geometry_for(snapshot, geometries, decl_path)
            decl_full = _extract_parameters(decl_fn, geom)
            if len(decl_full) < 2:
                raise NeedsInput(
                    f"{decl_path}:{decl_fn.lineno} `{decl_fn.name}` has too few parameters",
                    NeededInput.SOURCE_CHANGE,
                )
            decl_non_recv = decl_full[1:]
            decl_names = {p.name for p in decl_non_recv}
            missing = [p.name for p in promoted if p.name not in decl_names]
            if missing:
                raise NeedsInput(
                    f"{decl_path}:{decl_fn.lineno} override `{decl_fn.name}` is missing promoted parameter(s) {missing!r}",
                    NeededInput.SOURCE_CHANGE,
                )
            if param_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(decl_fn.body):
                raise NeedsInput(
                    f"{decl_path}:{decl_fn.lineno} `{decl_fn.name}` already binds local `{param_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            scope_visitor = _ScopeDirectiveVisitor()
            for stmt in decl_fn.body:
                scope_visitor.visit(stmt)
            for param in promoted:
                if param.name in scope_visitor.names:
                    raise NeedsInput(
                        f"{decl_path}:{decl_fn.lineno} declares `global`/`nonlocal` for promoted parameter {param.name!r}",
                        NeededInput.SOURCE_CHANGE,
                    )
                for name_node in parameter_body_names(decl_fn, param.name):
                    if not LoadContextProbe.is_load_context(name_node.ctx):
                        raise NeedsInput(
                            f"{decl_path}:{name_node.lineno} reassigns promoted parameter {param.name!r}",
                            NeededInput.SOURCE_CHANGE,
                        )
            family_param_maps.append((decl_path, decl_fn, decl_full[0], decl_non_recv))

        answered_calls = answered.answering_calls()
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        handled_call_nodes: set[tuple[str, int, int]] = set()
        needs_class_import_files: set[str] = set()

        module_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(decl_module.module.body)
        emit_dataclass = class_name not in module_bound
        if emit_dataclass:
            dc_source = self._render_record_dataclass(class_header, self.frozen, promoted)
            class_start_offset, _ = decl_geometry.required_node_offsets(source_class.node)
            enclosing_stmt = self._require_top_level_stmt_containing(
                decl_module.module, class_start_offset, decl_geometry, source_class.qualname
            )
            insert_offset, _ = decl_geometry.required_node_offsets(enclosing_stmt)
            replacements_by_file.setdefault(target_file_path, []).append(
                _span_replacement(insert_offset, insert_offset, f"{dc_source}\n\n\n")
            )

        for decl_path, decl_fn, decl_recv, decl_non_recv in family_param_maps:
            geom = geometry_for(snapshot, geometries, decl_path)
            if decl_path != target_file_path:
                needs_class_import_files.add(decl_path)
            p_start, p_end = self._signature_parens_offsets(decl_fn, geom)
            new_params_clause = self._render_method_params_clause(
                decl_recv, decl_non_recv, promoted_names, param_name, class_name
            )
            replacements_by_file.setdefault(decl_path, []).append(
                _span_replacement(p_start, p_end, new_params_clause)
            )
            fn_start, fn_end = geom.required_node_offsets(decl_fn)
            internal_call_spans: list[tuple[int, int]] = []
            for call in answered_calls:
                if call.file_path != decl_path:
                    continue
                c_start, c_end = geom.required_node_offsets(call.node)
                if not (fn_start <= c_start and c_end <= fn_end):
                    continue
                call_node = next(CallExpression.within((call.node,)), None)
                if call_node is None:
                    continue
                internal_call_spans.append((c_start, c_end))
                handled_call_nodes.add((call.file_path, c_start, c_end))
                bound = _bind_call_arguments(
                    call_node, geom, decl_path, target_qualname, all_params
                )
                callee_start, callee_end = geom.required_node_offsets(call_node.func)
                callee_src = geom.source[callee_start:callee_end]
                passthrough = all(
                    bound.get(p.name, "").strip() == p.name for p in promoted
                )
                if passthrough:
                    record_arg_src = param_name
                else:
                    ctor_items: list[str] = []
                    for p in promoted:
                        if p.name in bound:
                            arg_val = bound[p.name]
                            for q in promoted:
                                arg_val = re.sub(
                                    rf"\b{re.escape(q.name)}\b",
                                    f"{param_name}.{q.name}",
                                    arg_val,
                                )
                            ctor_items.append(f"{p.name}={arg_val}")
                    record_arg_src = f"{class_name}({', '.join(ctor_items)})"
                rewritten_call = self._render_method_call_replacement(
                    callee_src,
                    all_params,
                    promoted_names,
                    bound,
                    record_arg_src,
                    param_name,
                    record_is_kwonly,
                )
                replacements_by_file.setdefault(decl_path, []).append(
                    _span_replacement(c_start, c_end, rewritten_call)
                )

            for param in promoted:
                for name_node in parameter_body_names(decl_fn, param.name):
                    n_start, n_end = geom.required_node_offsets(name_node)
                    if any(cs <= n_start and n_end <= ce for cs, ce in internal_call_spans):
                        continue
                    replacements_by_file.setdefault(decl_path, []).append(
                        _span_replacement(n_start, n_end, f"{param_name}.{param.name}")
                    )

        for call in answered_calls:
            geom = geometry_for(snapshot, geometries, call.file_path)
            c_start, c_end = geom.required_node_offsets(call.node)
            if (call.file_path, c_start, c_end) in handled_call_nodes:
                continue
            call_node = next(CallExpression.within((call.node,)), None)
            if call_node is None:
                continue
            if call.file_path != target_file_path:
                needs_class_import_files.add(call.file_path)
            bound = _bind_call_arguments(
                call_node, geom, call.file_path, target_qualname, all_params
            )
            callee_start, callee_end = geom.required_node_offsets(call_node.func)
            callee_src = geom.source[callee_start:callee_end]
            ctor_items = [
                f"{p.name}={bound[p.name]}" for p in promoted if p.name in bound
            ]
            record_arg_src = f"{class_name}({', '.join(ctor_items)})"
            rewritten_call = self._render_method_call_replacement(
                callee_src,
                all_params,
                promoted_names,
                bound,
                record_arg_src,
                param_name,
                record_is_kwonly,
            )
            replacements_by_file.setdefault(call.file_path, []).append(
                _span_replacement(c_start, c_end, rewritten_call)
            )

        rationale = f"Introduce parameter object `{class_name}` for method family `{target_qualname}`"
        edits: list[NominalSourceEdit] = []
        for file_path, raw_replacements in replacements_by_file.items():
            ordered = tuple(sorted(raw_replacements, key=lambda r: (r.start_offset, r.end_offset)))
            for prev, curr in zip(ordered, ordered[1:], strict=False):
                if curr.start_offset < prev.end_offset:
                    raise NeedsInput(
                        f"{file_path} contains overlapping edits for `{target_qualname}`",
                        NeededInput.SOURCE_CHANGE,
                    )
            edits.extend(
                geometry_for(snapshot, geometries, file_path).physical_edits(
                    file_path=file_path,
                    replacements=ordered,
                    rationale=rationale,
                )
            )

        if emit_dataclass:
            runtime_bindings = ModuleImportScope.RUNTIME.bindings(decl_module.module)
            needed_dc_imports = [
                name
                for name, required in (
                    ("KW_ONLY", _needs_kw_only_sentinel(promoted)),
                    ("dataclass", True),
                )
                if required and name not in runtime_bindings
            ]
            if needed_dc_imports:
                edits.append(
                    _add_import_mutation(
                        target_file_path,
                        f"from dataclasses import {', '.join(needed_dc_imports)}",
                        rationale,
                    )
                )
            if self.add_import is not None:
                edits.append(
                    _add_import_mutation(target_file_path, self.add_import, rationale)
                )

        for ext_path in sorted(needs_class_import_files):
            ext_module = snapshot.parsed_module_for_source_path(ext_path)
            already_imported = _ImportedTargetNameVisitor(decl_module.module_name, class_name)
            already_imported.visit(ext_module.module)
            if not already_imported.found:
                edits.append(
                    _add_import_mutation(
                        ext_path,
                        f"from {decl_module.module_name} import {class_name}",
                        rationale,
                    )
                )
        return tuple(edits)
