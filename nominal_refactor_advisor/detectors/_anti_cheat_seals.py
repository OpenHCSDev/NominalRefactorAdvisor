"""Generic anti-cheat detectors sealing common NRA evasion patterns (P148-P152)."""

from __future__ import annotations

import ast
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from typing import Protocol

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    fast_ast_nodes,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._non_nominal_and_codec_guards import (
    FreeFunctionReceiverClusterDetector,
)
from nominal_refactor_advisor.detectors._slop_factories import (
    SlopFactoryModuleFamily,
    SlopFactoryModuleProjection,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.anti_cheat_codemods import (
    evaluate_inline_delegating_wrapper_finding,
    evaluate_move_free_functions_finding,
)
from nominal_refactor_advisor.detectors._slop_factories import CeremonyBoundWrapperDetector
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.anti_cheat_codemods import (
    evaluate_inline_delegating_wrapper_finding,
    evaluate_move_free_functions_finding,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_wrapper import CollapseSingleCallerWrapperOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_MAX_FACADE_FIELDS = 3
_MAX_FACADE_CALL_SITES = 2
_MIN_FACADE_DELEGATION_RATIO = 0.70
_HIGH_FORWARDER_HOST_MIN_METHODS = 4
_HIGH_FORWARDER_HOST_MIN_RATIO = 0.80
_MIN_FREE_FUNC_PRIVATE_CLUSTER = 3

_EXCLUDED_BASE_MARKERS = frozenset(
    {
        DeclaredFamily.__name__,
        "NullMember",
        Protocol.__name__,
        Enum.__name__,
        IntEnum.__name__,
        StrEnum.__name__,
        "ABC",
        "Exception",
        "BaseException",
    }
)
_REFLECTION_BUILTINS = frozenset({"getattr", "hasattr", "setattr"})
_REFLECTION_HOOK_METHODS = frozenset(
    {
        "__init_subclass__",
        "__new__",
        "__getattr__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__set_name__",
        "__getstate__",
        "__setstate__",
        "__reduce__",
        "__reduce_ex__",
        "__copy__",
        "__deepcopy__",
    }
)
_TEARDOWN_METHOD_NAMES = frozenset({"__del__", "__exit__", "__aexit__"})
_CLEANUP_CALL_TOKENS = frozenset(
    {
        "close",
        "unlink",
        "remove",
        "rmtree",
        "shutdown",
        "kill",
        "terminate",
        "cancel",
        "stop",
        "release",
        "disconnect",
        "flush",
        "join",
        "put_nowait",
        "get_nowait",
        "set_result",
        "set_exception",
        "cleanup",
        "dispose",
        "destroy",
    }
)
_LOGGING_CALL_TOKENS = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "exception",
        "critical",
        "log",
        "print",
        "write",
        "emit",
        "record",
        "report",
    }
)
_BROAD_EXCEPT_NAMES = frozenset({"Exception", "BaseException"})
_LOOKUP_EXCEPT_NAMES = frozenset(
    {"KeyError", "ValueError", "LookupError", "AttributeError", "TypeError"}
)
_IO_DESER_EXCEPT_NAMES = frozenset(
    {
        "OSError",
        "IOError",
        "FileNotFoundError",
        "PermissionError",
        "TimeoutError",
        "PickleError",
        "EOFError",
        "JSONDecodeError",
        "UnicodeDecodeError",
        "UnicodeError",
        "ImportError",
        "ModuleNotFoundError",
    }
)
_DECODER_CALL_PREFIXES = ("member_named", "from_", "parse_", "decode_", "resolve_", "for_")
_METADATA_CLASSVAR_NAMES = frozenset(
    {
        "declared_name",
        "affix",
        "pattern_id",
        "display_name",
        "manifest_filename",
        "item_type",
        "spec",
        "__slots__",
        "__match_args__",
    }
)
_NOOP_LIFECYCLE_METHODS = frozenset(
    {
        "close",
        "flush",
        "reset",
        "clear",
        "noop",
        "no_op",
        "teardown",
        "cleanup",
        "shutdown",
        "dispose",
    }
)


@dataclass(frozen=True, slots=True)
class FacadeCandidateRecord(FastSlottedState):
    """Structural summary of a candidate single-owner pass-through facade class."""

    class_symbol: str
    simple_name: str
    location: SourceLocation
    owner_field_name: str
    owner_type_name: str
    field_count: int
    is_frozen_slotted_two_field: bool
    non_dunder_method_count: int
    delegating_method_count: int
    has_independent_mutable_state: bool
    is_excluded_hierarchy: bool
    other_state_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PrivateAttrFreeFuncRecord(FastSlottedState):
    """Top-level function taking a typed repo class as arg 1 and reading/writing its private attrs."""

    func_name: str
    location: SourceLocation
    first_param_type: str
    private_attrs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReflectionEscapeSiteRecord(FastSlottedState):
    """Literal-attribute getattr/hasattr/setattr call on a statically typed target."""

    builtin_name: str
    target_type_name: str
    attr_literal: str
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class SilentExceptSiteRecord(FastSlottedState):
    """Silent except handler swallowing broad or nominal-decoder errors into a trivial fallback."""

    caught_names: tuple[str, ...]
    fallback_kind: str
    wraps_nominal_decoder: bool
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class ClassVarTagRecord(FastSlottedState):
    """Non-boolean ClassVar literal/enum tag declared on a class."""

    class_symbol: str
    attr_name: str
    value_repr: str
    is_explicit_classvar: bool
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class ClassMethodBodyRecord(FastSlottedState):
    """Summary of a concrete method body on a class for detecting silent no-op overrides."""

    class_symbol: str
    method_name: str
    is_noop: bool
    is_abstract_or_protocol: bool
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class AttrBranchSiteRecord(FastSlottedState):
    """Consumer branch comparing a named attribute against a literal or enum value."""

    attr_name: str
    compared_values: tuple[str, ...]
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class AntiCheatSealsModuleProjection(FastSlottedState):
    """Single-pass module projection backing P148-P152."""

    file_path: str
    module_name: str
    facade_candidates: tuple[FacadeCandidateRecord, ...]
    private_attr_free_funcs: tuple[PrivateAttrFreeFuncRecord, ...]
    reflection_sites: tuple[ReflectionEscapeSiteRecord, ...]
    silent_except_sites: tuple[SilentExceptSiteRecord, ...]
    classvar_tags: tuple[ClassVarTagRecord, ...]
    class_methods: tuple[ClassMethodBodyRecord, ...]
    attr_branch_sites: tuple[AttrBranchSiteRecord, ...]


def _annotation_simple_name(node: ast.expr | None) -> str | None:
    """Extract the primary simple type name from an annotation (unwrapping Optional/Union with None)."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        raw = node.value.strip()
        if "|" in raw:
            parts = [p.strip() for p in raw.split("|") if p.strip() != "None"]
            if len(parts) == 1:
                return parts[0].rsplit(".", 1)[-1].split("[", 1)[0]
            return None
        return raw.rsplit(".", 1)[-1].split("[", 1)[0]
    if isinstance(node, ast.Subscript):
        base = _annotation_simple_name(node.value)
        if base in {"Optional", "Annotated", "Final", "ClassVar"}:
            if isinstance(node.slice, ast.Tuple) and node.slice.elts:
                return _annotation_simple_name(node.slice.elts[0])
            return _annotation_simple_name(node.slice)
        return base
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = _annotation_simple_name(node.left)
        right = _annotation_simple_name(node.right)
        if left == "None":
            return right
        if right == "None":
            return left
        return None
    return None


def _is_classvar_annotation(node: ast.expr | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Subscript):
        return _annotation_simple_name(node.value) == "ClassVar"
    if isinstance(node, ast.Name):
        return node.id == "ClassVar"
    if isinstance(node, ast.Attribute):
        return node.attr == "ClassVar"
    return False


def _is_bool_annotation(node: ast.expr | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Subscript) and _annotation_simple_name(node.value) == "ClassVar":
        return _is_bool_annotation(node.slice)
    return _annotation_simple_name(node) == "bool"


def _non_bool_constant_repr(node: ast.expr | None) -> str | None:
    """Return a canonical string for a non-boolean constant literal or Enum member."""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or node.value is None:
            return None
        if isinstance(node.value, (str, int)):
            return repr(node.value)
        return None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id and node.value.id[0].isupper() and not node.attr.startswith("_"):
            return f"{node.value.id}.{node.attr}"
    return None


def _is_frozen_slotted_dataclass(stmt: ast.ClassDef) -> bool:
    for dec in stmt.decorator_list:
        if isinstance(dec, ast.Call):
            name = _annotation_simple_name(dec.func)
            if name == "dataclass":
                kw = {
                    k.arg: isinstance(k.value, ast.Constant) and k.value.value is True
                    for k in dec.keywords
                    if k.arg is not None
                }
                if kw.get("frozen") and kw.get("slots"):
                    return True
    return False


def _class_has_excluded_base(stmt: ast.ClassDef) -> bool:
    for base in stmt.bases:
        bname = _annotation_simple_name(base)
        if bname in _EXCLUDED_BASE_MARKERS:
            return True
    return False


def _is_owner_member(expr: ast.AST | None, owner_field: str) -> bool:
    return isinstance(expr, ast.Attribute) and ast.unparse(expr.value) == f"self.{owner_field}"


def _unwrap_call_or_await_target(expr: ast.AST | None) -> ast.AST | None:
    if isinstance(expr, ast.Await):
        expr = expr.value
    if isinstance(expr, ast.Call):
        expr = expr.func
    return expr


def _method_delegates_to_owner(
    method: ast.FunctionDef | ast.AsyncFunctionDef, owner_field: str
) -> bool:
    stmts = _strip_leading_docstring(method.body)
    if len(stmts) != 1:
        return False
    stmt = stmts[0]
    if isinstance(stmt, (ast.Expr, ast.Return)):
        return _is_owner_member(_unwrap_call_or_await_target(stmt.value), owner_field)
    if isinstance(stmt, ast.Assign):
        return len(stmt.targets) == 1 and _is_owner_member(stmt.targets[0], owner_field)
    if isinstance(stmt, ast.AugAssign):
        return _is_owner_member(stmt.target, owner_field)
    return False


def _method_mutates_other_self_attr(
    method: ast.FunctionDef | ast.AsyncFunctionDef, owner_field: str
) -> bool:
    for node in ast.walk(method):
        target: ast.expr | None = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                    and t.attr != owner_field
                ):
                    return True
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr != owner_field
            ):
                return True
    return False


def _extract_facade_candidate(
    stmt: ast.ClassDef,
    *,
    class_symbol: str,
    file_path: str,
) -> FacadeCandidateRecord | None:
    if _class_has_excluded_base(stmt):
        return None

    fields: dict[str, str | None] = {}
    init_fn: ast.FunctionDef | None = None
    non_dunder_methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    for item in stmt.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            if _is_classvar_annotation(item.annotation):
                continue
            fields[item.target.id] = _annotation_simple_name(item.annotation)
        elif isinstance(item, ast.FunctionDef) and item.name == "__init__":
            init_fn = item
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not (item.name.startswith("__") and item.name.endswith("__")):
                non_dunder_methods.append(item)

    if init_fn is not None:
        param_types: dict[str, str | None] = {}
        for arg in init_fn.args.args[1:] + init_fn.args.kwonlyargs:
            param_types[arg.arg] = _annotation_simple_name(arg.annotation)
        for node in ast.walk(init_fn):
            if isinstance(node, ast.Assign):
                val_type = (
                    param_types.get(node.value.id)
                    if isinstance(node.value, ast.Name)
                    else None
                )
                for t in node.targets:
                    if (
                        isinstance(t, ast.Attribute)
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "self"
                    ):
                        fields.setdefault(t.attr, val_type)
            elif isinstance(node, ast.AnnAssign):
                t = node.target
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                ):
                    ann_type = _annotation_simple_name(node.annotation)
                    if ann_type is None and isinstance(node.value, ast.Name):
                        ann_type = param_types.get(node.value.id)
                    fields.setdefault(t.attr, ann_type)

    if not (1 <= len(fields) <= _MAX_FACADE_FIELDS):
        return None
    if not non_dunder_methods:
        return None

    typed_fields = [
        (fname, ftype)
        for fname, ftype in fields.items()
        if ftype is not None and ftype[0].isupper()
    ]
    if not typed_fields:
        return None

    best_owner: tuple[str, str, int] | None = None
    for fname, ftype in typed_fields:
        count = sum(1 for m in non_dunder_methods if _method_delegates_to_owner(m, fname))
        if best_owner is None or count > best_owner[2]:
            best_owner = (fname, ftype, count)

    if best_owner is None or best_owner[2] == 0:
        return None

    owner_field, owner_type, delegating_count = best_owner
    has_independent_state = any(
        _method_mutates_other_self_attr(m, owner_field) for m in non_dunder_methods
    )
    is_frozen_slotted_two = len(fields) == 2 and _is_frozen_slotted_dataclass(stmt)

    return FacadeCandidateRecord(
        class_symbol=class_symbol,
        simple_name=stmt.name,
        location=SourceLocation(file_path, stmt.lineno, stmt.name),
        owner_field_name=owner_field,
        owner_type_name=owner_type,
        field_count=len(fields),
        is_frozen_slotted_two_field=is_frozen_slotted_two,
        non_dunder_method_count=len(non_dunder_methods),
        delegating_method_count=delegating_count,
        has_independent_mutable_state=has_independent_state,
        is_excluded_hierarchy=False,
        other_state_fields=tuple(name for name in fields if name != owner_field),
    )


def _strip_leading_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return tuple(body[1:])
    return tuple(body)


def _is_trivial_literal(node: ast.expr | None) -> str | None:
    if node is None:
        return "None"
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "None"
        if node.value is False:
            return "False"
        if node.value == 0 and not isinstance(node.value, bool):
            return "0"
        if node.value == "":
            return '""'
        return None
    if isinstance(node, ast.Tuple) and not node.elts:
        return "()"
    if isinstance(node, ast.List) and not node.elts:
        return "[]"
    if isinstance(node, ast.Dict) and not node.keys:
        return "{}"
    return None


def _is_noop_method_body(body: Sequence[ast.stmt]) -> bool:
    stmts = _strip_leading_docstring(body)
    if not stmts:
        return True
    if len(stmts) != 1:
        return False
    only = stmts[0]
    if isinstance(only, ast.Pass):
        return True
    if (
        isinstance(only, ast.Expr)
        and isinstance(only.value, ast.Constant)
        and only.value.value is Ellipsis
    ):
        return True
    if isinstance(only, ast.Return):
        return only.value is None
    return False


def _has_abstract_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if _annotation_simple_name(dec) in {"abstractmethod", "overload"}:
            return True
    return False


def _body_has_cleanup_call(body: Sequence[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                name = _annotation_simple_name(node.func)
                if name and name.lower() in _CLEANUP_CALL_TOKENS:
                    return True
    return False


def _body_has_nominal_decoder_call(body: Sequence[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                name = _annotation_simple_name(node.func)
                if name and any(name.startswith(pref) for pref in _DECODER_CALL_PREFIXES):
                    return True
    return False


def _handler_has_logging_or_raise(body: Sequence[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Raise):
                return True
            if isinstance(node, ast.Call):
                name = _annotation_simple_name(node.func)
                if name and name.lower() in _LOGGING_CALL_TOKENS:
                    return True
    return False


def _silent_handler_fallback_kind(body: Sequence[ast.stmt]) -> str | None:
    if _handler_has_logging_or_raise(body):
        return None
    stmts = _strip_leading_docstring(body)
    if not stmts or len(stmts) > 2:
        return None
    last = stmts[-1]
    if isinstance(last, ast.Pass):
        return "pass"
    if isinstance(last, ast.Continue):
        return "continue"
    if isinstance(last, ast.Break):
        return "break"
    if isinstance(last, ast.Return):
        lit = _is_trivial_literal(last.value)
        return f"return {lit}" if lit is not None else None
    if len(stmts) == 1 and isinstance(last, ast.Assign):
        lit = _is_trivial_literal(last.value)
        return f"assign {lit}" if lit is not None else None
    return None


def _caught_exception_names(handler: ast.ExceptHandler) -> tuple[str, ...]:
    if handler.type is None:
        return ("BaseException",)
    if isinstance(handler.type, ast.Tuple):
        names = [_annotation_simple_name(elt) or "" for elt in handler.type.elts]
        return tuple(n for n in names if n)
    name = _annotation_simple_name(handler.type)
    return (name,) if name else ()


def _collect_reflection_sites_in_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_nodes: Sequence[ast.AST],
    *,
    enclosing_class_name: str | None,
    file_path: str,
    out: list[ReflectionEscapeSiteRecord],
) -> None:
    if fn.name in _REFLECTION_HOOK_METHODS:
        return
    var_types: dict[str, str] = {}
    if enclosing_class_name is not None:
        var_types["self"] = enclosing_class_name
    for arg in (
        list(fn.args.posonlyargs)
        + list(fn.args.args)
        + list(fn.args.kwonlyargs)
    ):
        tname = _annotation_simple_name(arg.annotation)
        if tname and tname[0].isupper():
            var_types[arg.arg] = tname

    raw_calls: list[tuple[str, str, str, int]] = []
    for node in fn_nodes:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            tname = _annotation_simple_name(node.annotation)
            if tname and tname[0].isupper():
                var_types[node.target.id] = tname
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cname = _annotation_simple_name(node.value.func)
            if cname and cname[0].isupper():
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        var_types[target.id] = cname
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _REFLECTION_BUILTINS:
                continue
            if len(node.args) < 2:
                continue
            target_arg, attr_arg = node.args[0], node.args[1]
            if not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
                continue
            attr_literal = attr_arg.value
            if attr_literal.startswith("__") and attr_literal.endswith("__"):
                continue
            if isinstance(target_arg, ast.Name):
                raw_calls.append((node.func.id, target_arg.id, attr_literal, node.lineno))

    for builtin_name, target_id, attr_literal, lineno in raw_calls:
        target_type = var_types.get(target_id)
        if target_type is None:
            continue
        out.append(
            ReflectionEscapeSiteRecord(
                builtin_name=builtin_name,
                target_type_name=target_type,
                attr_literal=attr_literal,
                location=SourceLocation(file_path, lineno, fn.name),
            )
        )


def _collect_silent_excepts_in_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_nodes: Sequence[ast.AST],
    *,
    file_path: str,
    out: list[SilentExceptSiteRecord],
) -> None:
    if fn.name in _TEARDOWN_METHOD_NAMES:
        return
    for node in fn_nodes:
        if not isinstance(node, ast.Try):
            continue
        if _body_has_cleanup_call(node.body):
            continue
        wraps_decoder = _body_has_nominal_decoder_call(node.body)
        for handler in node.handlers:
            caught = _caught_exception_names(handler)
            if not caught:
                continue
            caught_set = set(caught)
            is_broad = bool(caught_set & _BROAD_EXCEPT_NAMES)
            is_decoder_swallow = (
                wraps_decoder
                and bool(caught_set & _LOOKUP_EXCEPT_NAMES)
                and not bool(caught_set & _IO_DESER_EXCEPT_NAMES)
            )
            if not is_broad and not is_decoder_swallow:
                continue
            fallback_kind = _silent_handler_fallback_kind(handler.body)
            if fallback_kind is None:
                continue
            out.append(
                SilentExceptSiteRecord(
                    caught_names=caught,
                    fallback_kind=fallback_kind,
                    wraps_nominal_decoder=wraps_decoder,
                    location=SourceLocation(file_path, handler.lineno, fn.name),
                )
            )


class AntiCheatSealsModuleFamily(CollectedFamily[AntiCheatSealsModuleProjection]):
    """Single-pass per-module projection for P148-P152."""

    item_type = AntiCheatSealsModuleProjection
    focused_report_local_only = False

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[AntiCheatSealsModuleProjection]:
        if is_test_module_path(parsed_module.file_path):
            return []

        file_path = parsed_module.file_path
        module_name = parsed_module.module_name
        source = parsed_module.source
        has_reflection = any(token in source for token in _REFLECTION_BUILTINS)
        has_except = "except" in source
        needs_fn_nodes = has_reflection or has_except
        facades: list[FacadeCandidateRecord] = []
        free_funcs: list[PrivateAttrFreeFuncRecord] = []
        reflections: list[ReflectionEscapeSiteRecord] = []
        silent_excepts: list[SilentExceptSiteRecord] = []
        classvar_tags: list[ClassVarTagRecord] = []
        class_methods: list[ClassMethodBodyRecord] = []
        attr_branches: list[AttrBranchSiteRecord] = []

        # Collect consumer attribute comparison branches (x.attr == ... / != ... / in ...)
        for node in fast_ast_nodes(parsed_module.module):
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Attribute):
                attr_name = node.left.attr
                if (
                    attr_name not in _METADATA_CLASSVAR_NAMES
                    and not (attr_name.startswith("__") and attr_name.endswith("__"))
                    and any(
                        isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn))
                        for op in node.ops
                    )
                ):
                    cmp_vals: list[str] = []
                    for comp in node.comparators:
                        vr = _non_bool_constant_repr(comp)
                        if vr is not None:
                            cmp_vals.append(vr)
                        elif isinstance(comp, (ast.Tuple, ast.List, ast.Set)):
                            for elt in comp.elts:
                                evr = _non_bool_constant_repr(elt)
                                if evr is not None:
                                    cmp_vals.append(evr)
                    if cmp_vals:
                        attr_branches.append(
                            AttrBranchSiteRecord(
                                attr_name=attr_name,
                                compared_values=tuple(cmp_vals),
                                location=SourceLocation(file_path, node.lineno, attr_name),
                            )
                        )

        def visit_body(statements: Sequence[ast.stmt], class_stack: tuple[str, ...]) -> None:
            for stmt in statements:
                if isinstance(stmt, ast.ClassDef):
                    next_stack = (*class_stack, stmt.name)
                    class_symbol = f"{module_name}.{'.'.join(next_stack)}"
                    is_proto_or_abc = _class_has_excluded_base(stmt)
                    facade = _extract_facade_candidate(
                        stmt, class_symbol=class_symbol, file_path=file_path
                    )
                    if facade is not None:
                        facades.append(facade)

                    nested_classes: list[ast.stmt] = []
                    for item in stmt.body:
                        if isinstance(item, ast.ClassDef):
                            nested_classes.append(item)
                        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                            attr_name = item.target.id
                            if (
                                _is_classvar_annotation(item.annotation)
                                and not _is_bool_annotation(item.annotation)
                                and attr_name not in _METADATA_CLASSVAR_NAMES
                                and not attr_name.startswith("__")
                            ):
                                val_repr = _non_bool_constant_repr(item.value)
                                if val_repr is not None:
                                    classvar_tags.append(
                                        ClassVarTagRecord(
                                            class_symbol=class_symbol,
                                            attr_name=attr_name,
                                            value_repr=val_repr,
                                            is_explicit_classvar=True,
                                            location=SourceLocation(
                                                file_path, item.lineno, f"{stmt.name}.{attr_name}"
                                            ),
                                        )
                                    )
                        elif isinstance(item, ast.Assign) and len(item.targets) == 1:
                            target = item.targets[0]
                            if (
                                isinstance(target, ast.Name)
                                and target.id not in _METADATA_CLASSVAR_NAMES
                                and not target.id.startswith("__")
                            ):
                                val_repr = _non_bool_constant_repr(item.value)
                                if val_repr is not None:
                                    classvar_tags.append(
                                        ClassVarTagRecord(
                                            class_symbol=class_symbol,
                                            attr_name=target.id,
                                            value_repr=val_repr,
                                            is_explicit_classvar=False,
                                            location=SourceLocation(
                                                file_path, item.lineno, f"{stmt.name}.{target.id}"
                                            ),
                                        )
                                    )
                        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if needs_fn_nodes:
                                item_nodes = fast_ast_nodes(item)
                                if has_reflection:
                                    _collect_reflection_sites_in_function(
                                        item,
                                        item_nodes,
                                        enclosing_class_name=stmt.name,
                                        file_path=file_path,
                                        out=reflections,
                                    )
                                if has_except:
                                    _collect_silent_excepts_in_function(
                                        item,
                                        item_nodes,
                                        file_path=file_path,
                                        out=silent_excepts,
                                    )
                            if not (item.name.startswith("__") and item.name.endswith("__")):
                                class_methods.append(
                                    ClassMethodBodyRecord(
                                        class_symbol=class_symbol,
                                        method_name=item.name,
                                        is_noop=_is_noop_method_body(item.body),
                                        is_abstract_or_protocol=(
                                            is_proto_or_abc or _has_abstract_decorator(item)
                                        ),
                                        location=SourceLocation(
                                            file_path, item.lineno, f"{stmt.name}.{item.name}"
                                        ),
                                    )
                                )
                    if nested_classes:
                        visit_body(nested_classes, next_stack)

                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    p0_arg = ""
                    tname: str | None = None
                    if not class_stack and not (
                        stmt.name.startswith("__") and stmt.name.endswith("__")
                    ):
                        all_pos = list(stmt.args.posonlyargs) + list(stmt.args.args)
                        if all_pos:
                            p0 = all_pos[0]
                            cand = _annotation_simple_name(p0.annotation)
                            if cand and cand[0].isupper():
                                p0_arg = p0.arg
                                tname = cand
                    if needs_fn_nodes or p0_arg:
                        stmt_nodes = fast_ast_nodes(stmt)
                        if has_reflection:
                            _collect_reflection_sites_in_function(
                                stmt,
                                stmt_nodes,
                                enclosing_class_name=None,
                                file_path=file_path,
                                out=reflections,
                            )
                        if has_except:
                            _collect_silent_excepts_in_function(
                                stmt,
                                stmt_nodes,
                                file_path=file_path,
                                out=silent_excepts,
                            )
                        if p0_arg and tname:
                            priv_attrs = sorted(
                                {
                                    node.attr
                                    for node in stmt_nodes
                                    if isinstance(node, ast.Attribute)
                                    and isinstance(node.value, ast.Name)
                                    and node.value.id == p0_arg
                                    and node.attr.startswith("_")
                                    and not (
                                        node.attr.startswith("__")
                                        and node.attr.endswith("__")
                                    )
                                }
                            )
                            if priv_attrs:
                                free_funcs.append(
                                    PrivateAttrFreeFuncRecord(
                                        func_name=stmt.name,
                                        location=SourceLocation(
                                            file_path, stmt.lineno, stmt.name
                                        ),
                                        first_param_type=tname,
                                        private_attrs=tuple(priv_attrs),
                                    )
                                )

        visit_body(parsed_module.module.body, ())
        seen_exc: set[tuple[str, int]] = set()
        dedup_excepts: list[SilentExceptSiteRecord] = []
        for exc in silent_excepts:
            key = (exc.location.file_path, exc.location.line)
            if key not in seen_exc:
                seen_exc.add(key)
                dedup_excepts.append(exc)
        seen_ref: set[tuple[str, int, str]] = set()
        dedup_refs: list[ReflectionEscapeSiteRecord] = []
        for ref in reflections:
            rkey = (ref.location.file_path, ref.location.line, ref.attr_literal)
            if rkey not in seen_ref:
                seen_ref.add(rkey)
                dedup_refs.append(ref)
        return [
            AntiCheatSealsModuleProjection(
                file_path=file_path,
                module_name=module_name,
                facade_candidates=tuple(facades),
                private_attr_free_funcs=tuple(free_funcs),
                reflection_sites=tuple(dedup_refs),
                silent_except_sites=tuple(dedup_excepts),
                classvar_tags=tuple(classvar_tags),
                class_methods=tuple(class_methods),
                attr_branch_sites=tuple(attr_branches),
            )
        ]


def _is_repo_nominal_class(
    simple_name: str, class_index: CompactClassFamilyIndex
) -> CompactIndexedClass | None:
    symbols = class_index.symbols_by_simple_name.get(simple_name, ())
    if not symbols:
        return None
    for sym in symbols:
        cls = class_index.classes_by_symbol.get(sym)
        if cls is None:
            continue
        bases = {b.rsplit(".", 1)[-1] for b in cls.declared_base_names}
        if Protocol.__name__ in bases:
            continue
        return cls
    return None


def _is_excluded_hierarchy_class(
    cls: CompactIndexedClass, class_index: CompactClassFamilyIndex
) -> bool:
    own_bases = {b.rsplit(".", 1)[-1] for b in cls.declared_base_names}
    if own_bases & _EXCLUDED_BASE_MARKERS:
        return True
    for anc_sym in class_index.ancestor_symbols(cls.symbol):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            continue
        if {b.rsplit(".", 1)[-1] for b in anc.declared_base_names} & _EXCLUDED_BASE_MARKERS:
            return True
    return False


_AST_VISITOR_BASE_MARKERS = frozenset({"NodeVisitor", "NodeTransformer"})


def _is_ast_visitor_class(
    cls: CompactIndexedClass, class_index: CompactClassFamilyIndex
) -> bool:
    own_bases = {b.rsplit(".", 1)[-1] for b in cls.declared_base_names}
    if own_bases & _AST_VISITOR_BASE_MARKERS:
        return True
    for anc_sym in class_index.ancestor_symbols(cls.symbol):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            continue
        if {b.rsplit(".", 1)[-1] for b in anc.declared_base_names} & _AST_VISITOR_BASE_MARKERS:
            return True
    return False


def _path_outside_scope(
    paths: Sequence[str], in_scope_paths: frozenset[str]
) -> bool:
    if not in_scope_paths:
        return False
    return not any(p in in_scope_paths for p in paths)


class _AntiCheatSealDetector(CompactClassIndexMultiProjectionDetector):
    """Shared base for compact anti-cheat seal detectors."""

    module_projection_families = (
        AntiCheatSealsModuleFamily,
        SlopFactoryModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(
                class_index, seal_mods, slop_mods, in_scope_paths
            )
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        seal_mods = AntiCheatSealsModuleFamily.modules_in(projections_by_family)
        slop_mods = SlopFactoryModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, seal_mods, slop_mods, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            AntiCheatSealsModuleFamily,
        )
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            SlopFactoryModuleFamily,
        )
        seal_mods = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(module, AntiCheatSealsModuleFamily)
        )
        slop_mods = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(module, SlopFactoryModuleFamily)
        )
        return self._build_all(class_index, seal_mods, slop_mods, in_scope_paths)


class SingleOwnerPassthroughFacadeDetector(
    _AntiCheatSealDetector,
    ClassTargetFindingRecipeSynthesizer,
):
    """P148: Single-owner pass-through facade substituting for a mixin or owner method."""

    detector_id = "single_owner_passthrough_facade"
    recipe_reason = (
        "Fold single-owner pass-through facade onto its sole owner."
    )

    collapse_operation_type = CollapseSingleCallerWrapperOperation

    finding_spec = finding_spec_template(
        PatternId.SINGLE_OWNER_PASSTHROUGH_FACADE,
        "Single-owner pass-through facade substitutes for a mixin or owner method",
        "A delegating facade class wrapping a repo owner with no independent state and "
        "<= 2 call sites replaces horizontal mixin slicing with pass-through ceremony; "
        "fold the methods onto the owner or extract a stateful collaborator.",
        "methods owned by the domain class or a cohesive collaborator with independent state",
        "a single-owner pass-through facade class delegating to an owner reference",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY, ObservationTag.INTERFACE_IDENTITY),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        inst_by_name: dict[str, list[SourceLocation]] = defaultdict(list)
        for sm in slop_mods:
            for inst in sm.instantiations:
                inst_by_name[inst.called_name].append(inst.location)

        eligible: list[
            tuple[FacadeCandidateRecord, CompactIndexedClass, float, tuple[str, ...]]
        ] = []
        facade_owner_by_symbol: dict[str, tuple[str, str]] = {}
        for mod in seal_mods:
            for cand in mod.facade_candidates:
                if cand.is_frozen_slotted_two_field:
                    continue
                if cand.has_independent_mutable_state:
                    continue
                if cand.non_dunder_method_count < 2 or cand.delegating_method_count < 2:
                    continue
                ratio = cand.delegating_method_count / cand.non_dunder_method_count
                if ratio < _MIN_FACADE_DELEGATION_RATIO:
                    continue
                cls_info = class_index.classes_by_symbol.get(cand.class_symbol)
                if cls_info is None or _is_excluded_hierarchy_class(cls_info, class_index):
                    continue
                if class_index.descendant_symbols(cand.class_symbol):
                    continue
                owner_cls = _is_repo_nominal_class(cand.owner_type_name, class_index)
                if owner_cls is None:
                    continue
                extra_fields = list(cand.other_state_fields)
                dc_fields = class_index.standard_dataclass_fields(cand.class_symbol)
                if dc_fields is not None:
                    for fname, _owner_sym, _decl in dc_fields:
                        if fname != cand.owner_field_name and fname not in extra_fields:
                            extra_fields.append(fname)
                if 1 + len(extra_fields) > _MAX_FACADE_FIELDS:
                    continue
                facade_owner_by_symbol[cand.class_symbol] = (cand.simple_name, owner_cls.symbol)
                eligible.append((cand, owner_cls, ratio, tuple(extra_fields)))

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cand, owner_cls, ratio, extra_state_fields in eligible:
            hop_chain: list[str] = [cand.simple_name, owner_cls.simple_name]
            seen_syms: set[str] = {cand.class_symbol, owner_cls.symbol}
            cur_sym = owner_cls.symbol
            while cur_sym in facade_owner_by_symbol:
                _cur_name, next_sym = facade_owner_by_symbol[cur_sym]
                if next_sym in seen_syms:
                    break
                seen_syms.add(next_sym)
                next_cls = class_index.classes_by_symbol.get(next_sym)
                if next_cls is None:
                    break
                hop_chain.append(next_cls.simple_name)
                cur_sym = next_sym

            is_multi_hop = len(hop_chain) >= 3
            is_high_forwarder_host = (
                cand.delegating_method_count >= _HIGH_FORWARDER_HOST_MIN_METHODS
                and ratio >= _HIGH_FORWARDER_HOST_MIN_RATIO
            )
            call_sites = inst_by_name.get(cand.simple_name, [])
            exempt_from_call_limit = is_multi_hop or is_high_forwarder_host
            if not exempt_from_call_limit and len(call_sites) > _MAX_FACADE_CALL_SITES:
                continue
            involved = (
                cand.location.file_path,
                *(loc.file_path for loc in call_sites),
            )
            if _path_outside_scope(involved, in_scope_paths):
                continue
            if extra_state_fields:
                extra_list = ", ".join(f"`{name}`" for name in extra_state_fields)
                state_clause = f"alongside independent state field(s) ({extra_list})"
            else:
                state_clause = "with no independent state"
            if is_multi_hop:
                chain_str = " -> ".join(hop_chain)
                summary = (
                    f"Multi-hop pass-through chain `{chain_str}`: `{cand.simple_name}` holds "
                    f"`{cand.owner_field_name}: {cand.owner_type_name}` {state_clause} "
                    f"({cand.delegating_method_count}/{cand.non_dunder_method_count} methods delegate, "
                    f"{len(call_sites)} call site(s)): collapse intermediate pass-through hop(s) "
                    "directly onto the underlying authority."
                )
            elif is_high_forwarder_host and len(call_sites) > _MAX_FACADE_CALL_SITES:
                summary = (
                    f"High-forwarder-ratio pass-through host `{cand.simple_name}` holds "
                    f"`{cand.owner_field_name}: {cand.owner_type_name}` {state_clause} "
                    f"({cand.delegating_method_count}/{cand.non_dunder_method_count} methods delegate, "
                    f"{len(call_sites)} call site(s)): fold forwarding methods onto the owner or "
                    "expose the owner directly."
                )
            else:
                summary = (
                    f"Pass-through facade `{cand.simple_name}` holds `{cand.owner_field_name}: "
                    f"{cand.owner_type_name}` {state_clause} ({cand.delegating_method_count}/"
                    f"{cand.non_dunder_method_count} methods delegate, {len(call_sites)} call site(s)): "
                    "fold these methods onto the owner or extract a real stateful collaborator."
                )
            evidence = (cand.location, *call_sites[:2])
            matches.append((summary, evidence))
        return matches



class PrivateAttrFreeFunctionDumpDetector(_AntiCheatSealDetector):
    """P149: Top-level free-function cluster reaching into a repo class's private `_` state."""

    detector_id = "private_attr_free_function_dump"

    finding_spec = finding_spec_template(
        PatternId.PRIVATE_ATTR_FREE_FUNCTION_DUMP,
        "Free-function cluster reaches into a repo class's private `_` attributes",
        "Multiple top-level free functions in one module taking the same repo class as "
        "argument 1 and reaching into its private `_` attributes horizontally slice the "
        "class without ownership; move them onto the owner or a cohesive collaborator.",
        "methods encapsulated on the owning class or an explicit composed collaborator",
        "a module cluster of free functions reaching into another class's private attributes",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.INTERFACE_IDENTITY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del slop_mods
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for mod in seal_mods:
            if in_scope_paths and mod.file_path not in in_scope_paths:
                continue
            by_owner: dict[str, list[PrivateAttrFreeFuncRecord]] = defaultdict(list)
            for rec in mod.private_attr_free_funcs:
                owner_cls = _is_repo_nominal_class(rec.first_param_type, class_index)
                if owner_cls is None:
                    continue
                by_owner[rec.first_param_type].append(rec)

            for owner_type, recs in sorted(by_owner.items()):
                if len(recs) < _MIN_FREE_FUNC_PRIVATE_CLUSTER:
                    continue
                sample_attrs = sorted(
                    {attr for r in recs for attr in r.private_attrs}
                )[:4]
                attr_str = ", ".join(f"`{a}`" for a in sample_attrs)
                summary = (
                    f"{len(recs)} top-level free functions in `{mod.module_name}` take "
                    f"`{owner_type}` as arg 1 and reach into private attributes ({attr_str}): "
                    "move this behavior onto the owning class or an explicit composed collaborator."
                )
                evidence = tuple(r.location for r in recs[:4])
                matches.append((summary, evidence))
        return matches



class NominalReflectionEscapeDetector(_AntiCheatSealDetector):
    """P150: Literal-attribute getattr/hasattr/setattr bypassing a repo nominal type."""

    detector_id = "nominal_reflection_escape"

    finding_spec = finding_spec_template(
        PatternId.NOMINAL_REFLECTION_ESCAPE,
        "Literal-attribute reflection bypasses a repo nominal type",
        "Literal-string `getattr`/`hasattr`/`setattr` on a repo-owned nominal type bypasses "
        "static typing and silently hides missing attributes; use direct attribute access, "
        "a `Protocol`, or subtype dispatch.",
        "direct typed attribute access or explicit Protocol/subtype dispatch",
        "literal-string getattr/hasattr/setattr on a statically typed repo nominal class",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.INTERFACE_IDENTITY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del slop_mods
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for mod in seal_mods:
            if in_scope_paths and mod.file_path not in in_scope_paths:
                continue
            for site in mod.reflection_sites:
                owner_cls = _is_repo_nominal_class(site.target_type_name, class_index)
                if owner_cls is None:
                    continue
                summary = (
                    f"`{site.builtin_name}(..., {site.attr_literal!r})` on repo nominal type "
                    f"`{site.target_type_name}` bypasses static typing: replace with direct "
                    "typed attribute access, a `Protocol`, or explicit subtype dispatch."
                )
                matches.append((summary, (site.location,)))
        return matches


class SilentExceptFallbackSwallowDetector(_AntiCheatSealDetector):
    """P151: Silent except handler swallowing broad or nominal-decoder errors into a trivial fallback."""

    detector_id = "silent_except_fallback_swallow"

    finding_spec = finding_spec_template(
        PatternId.SILENT_EXCEPT_FALLBACK_SWALLOW,
        "Silent `except` handler swallows failures into a trivial fallback",
        "A silent `except` handler catching broad `Exception` or nominal-decoder failures and "
        "returning `None`/empty defaults recreates silent opt-out bugs; propagate the error, "
        "log/surface it, or return a typed error union.",
        "explicit error propagation or typed error/result handling without silent swallowing",
        "broad or nominal-decoder `except` handler silently falling back to a trivial literal",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del class_index, slop_mods
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for mod in seal_mods:
            if in_scope_paths and mod.file_path not in in_scope_paths:
                continue
            for site in mod.silent_except_sites:
                caught_str = ", ".join(site.caught_names)
                decoder_note = (
                    " around a nominal lookup/decoder" if site.wraps_nominal_decoder else ""
                )
                summary = (
                    f"Silent `except ({caught_str})`{decoder_note} swallows failure via "
                    f"`{site.fallback_kind}` without logging or re-raising: propagate the "
                    "error or return an explicit typed error/result."
                )
                matches.append((summary, (site.location,)))
        return matches


class BaseClassVarDiscriminantOrNoopOptOutDetector(_AntiCheatSealDetector):
    """P152: Non-boolean ClassVar opt-out tag or silent no-op subclass override."""

    detector_id = "base_classvar_discriminant_or_noop_optout"

    finding_spec = finding_spec_template(
        PatternId.BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT,
        "Base `ClassVar` discriminant tag or silent no-op subclass override",
        "Base hierarchies must not bypass subtype contracts with non-boolean `ClassVar` "
        "discriminant tags branched on by consumers or concrete subclass no-op method "
        "overrides; remove the unused hook from the base or collapse the family — do NOT add a new intermediate base/mixin class solely to delete a 1-2 line no-op (negative MDL).",
        "distinct nominal subtypes or capability protocols without tag opt-outs or no-op overrides",
        "base ClassVar discriminant tag branched on by consumers or silent no-op subclass override",
        (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.CLOSED_FAMILY_DISPATCH),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        seal_mods: Sequence[AntiCheatSealsModuleProjection],
        slop_mods: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del slop_mods
        tags_by_class: dict[str, dict[str, ClassVarTagRecord]] = defaultdict(dict)
        methods_by_class: dict[str, dict[str, ClassMethodBodyRecord]] = defaultdict(dict)
        noop_methods_by_class: dict[str, dict[str, ClassMethodBodyRecord]] = defaultdict(dict)
        branches_by_attr: dict[str, list[AttrBranchSiteRecord]] = defaultdict(list)

        for mod in seal_mods:
            for tag in mod.classvar_tags:
                tags_by_class[tag.class_symbol][tag.attr_name] = tag
            for meth in mod.class_methods:
                methods_by_class[meth.class_symbol][meth.method_name] = meth
                if meth.is_noop and not meth.is_abstract_or_protocol:
                    noop_methods_by_class[meth.class_symbol][meth.method_name] = meth
            for br in mod.attr_branch_sites:
                branches_by_attr[br.attr_name].append(br)

        excluded_cache: dict[str, bool] = {}

        def _is_excluded(sym: str) -> bool:
            cached = excluded_cache.get(sym)
            if cached is not None:
                return cached
            cls_decl = class_index.classes_by_symbol.get(sym)
            val = cls_decl is None or _is_excluded_hierarchy_class(cls_decl, class_index)
            excluded_cache[sym] = val
            return val

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []

        for base_sym, base_tags in sorted(tags_by_class.items()):
            if _is_excluded(base_sym):
                continue
            base_cls = class_index.classes_by_symbol[base_sym]
            descendants = class_index.descendant_symbols(base_sym)
            if not descendants:
                continue
            for attr_name, base_tag in sorted(base_tags.items()):
                if not base_tag.is_explicit_classvar:
                    continue
                flipped = [
                    tags_by_class[d][attr_name]
                    for d in sorted(descendants)
                    if attr_name in tags_by_class.get(d, {})
                    and tags_by_class[d][attr_name].value_repr != base_tag.value_repr
                ]
                if not flipped:
                    continue
                declared_vals = {base_tag.value_repr, *(f.value_repr for f in flipped)}
                branch_locs = [
                    br.location
                    for br in branches_by_attr.get(attr_name, ())
                    if declared_vals.intersection(br.compared_values)
                ]
                if not branch_locs:
                    continue
                involved = (
                    base_tag.location.file_path,
                    *(f.location.file_path for f in flipped),
                    *(loc.file_path for loc in branch_locs[:2]),
                )
                if _path_outside_scope(involved, in_scope_paths):
                    continue
                summary = (
                    f"Base `{base_cls.simple_name}` declares non-boolean `ClassVar` discriminant "
                    f"`{attr_name}` (default {base_tag.value_repr}, overridden in {len(flipped)} "
                    f"subclass(es) and branched on at {len(branch_locs)} site(s)): split into "
                    "distinct nominal subtypes or a capability protocol."
                )
                matches.append((summary, (base_tag.location, flipped[0].location, branch_locs[0])))

        leaf_noop_classes = {
            desc_sym: noop_map
            for desc_sym, noop_map in noop_methods_by_class.items()
            if not _is_excluded(desc_sym) and not class_index.descendant_symbols(desc_sym)
        }
        if not leaf_noop_classes:
            return matches

        for base_sym, base_methods in sorted(methods_by_class.items()):
            if _is_excluded(base_sym):
                continue
            base_cls = class_index.classes_by_symbol[base_sym]
            descendants = class_index.descendant_symbols(base_sym)
            if not descendants:
                continue
            noop_descendants = sorted(
                desc_sym for desc_sym in descendants if desc_sym in leaf_noop_classes
            )
            if not noop_descendants:
                continue
            base_in_scope = not in_scope_paths or base_cls.file_path in in_scope_paths
            if not base_in_scope:
                noop_descendants = [
                    desc_sym
                    for desc_sym in noop_descendants
                    if class_index.classes_by_symbol[desc_sym].file_path in in_scope_paths
                ]
                if not noop_descendants:
                    continue
            for mname, base_m in sorted(base_methods.items()):
                if base_m.is_noop or base_m.is_abstract_or_protocol:
                    continue
                if mname in _NOOP_LIFECYCLE_METHODS:
                    continue
                if mname.startswith("visit_") and _is_ast_visitor_class(base_cls, class_index):
                    continue
                for desc_sym in noop_descendants:
                    desc_m = leaf_noop_classes[desc_sym].get(mname)
                    if desc_m is None:
                        continue
                    involved = (base_m.location.file_path, desc_m.location.file_path)
                    if _path_outside_scope(involved, in_scope_paths):
                        continue
                    desc_cls = class_index.classes_by_symbol[desc_sym]
                    summary = (
                        f"Concrete subclass `{desc_cls.simple_name}.{mname}` overrides non-empty "
                        f"base method `{base_cls.simple_name}.{mname}` with a silent no-op: "
                        "remove the unused hook from the base or collapse the family — do NOT add a new intermediate base/mixin class solely to delete a 1-2 line no-op (negative MDL)."
                    )
                    matches.append((summary, (desc_m.location, base_m.location)))

        return matches


__all__ = (
    "AntiCheatSealsModuleFamily",
    "AntiCheatSealsModuleProjection",
    "AttrBranchSiteRecord",
    "BaseClassVarDiscriminantOrNoopOptOutDetector",
    "ClassMethodBodyRecord",
    "ClassVarTagRecord",
    "FacadeCandidateRecord",
    "NominalReflectionEscapeDetector",
    "PrivateAttrFreeFunctionDumpDetector",
    "PrivateAttrFreeFuncRecord",
    "ReflectionEscapeSiteRecord",
    "SilentExceptFallbackSwallowDetector",
    "SilentExceptSiteRecord",
    "SingleOwnerPassthroughFacadeDetector",
)


class InlineDelegatingWrapperFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
):
    """Standalone proof-bearing synthesizer for P143 and P148 delegating wrappers."""

    @classmethod
    def target_detector_types(
        cls,
    ) -> tuple[type[CeremonyBoundWrapperDetector] | type[SingleOwnerPassthroughFacadeDetector], ...]:
        return (CeremonyBoundWrapperDetector, SingleOwnerPassthroughFacadeDetector)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "inlining a delegating wrapper requires source context",
                (NeededInput.PROOF,),
            )
        return evaluate_inline_delegating_wrapper_finding(self, finding, context)


class PrivateAttrFreeFunctionDumpFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
):
    """Standalone proof-bearing synthesizer for P149 & P170 free-function clusters."""

    @classmethod
    def target_detector_types(
        cls,
    ) -> tuple[
        type[PrivateAttrFreeFunctionDumpDetector]
        | type[FreeFunctionReceiverClusterDetector],
        ...,
    ]:
        return (PrivateAttrFreeFunctionDumpDetector, FreeFunctionReceiverClusterDetector)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "moving free functions onto their owner class requires source context",
                (NeededInput.PROOF,),
            )
        return evaluate_move_free_functions_finding(self, finding, context)
