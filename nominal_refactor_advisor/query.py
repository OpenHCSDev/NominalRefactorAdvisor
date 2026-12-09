"""Fast, compact static compiler queries (`nra query`) over Python repositories.

Reuses NRA's source discovery (`PythonSourcePathPolicy`, `PythonSourcePathDiscovery`),
module path identity (`PythonModulePathIdentity`), and cache layout
(`default_query_index_cache_dir`) while keeping imports strictly stdlib-light
and splitting the incremental stat-validated disk cache into core, references,
and field-access shards so repeat queries on 1,000-module repositories run in
~0.15-0.35s with zero runtime import tax.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import difflib
import fnmatch
import hashlib
import json
import os
import pickle
import re
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.adoption_reach import (
    Adoption,
    AdoptionCells,
    AdoptionMatrixPage,
    ClassGraph,
    ConsumerUnit,
    UnitReach,
)
from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
from nominal_refactor_advisor.import_cycle_cuts import (
    CycleCutEdge,
    TopLevelImportEdge,
    collect_module_lightweight_declarations,
    rank_scc_cut_edges,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.lexical_scopes import ScopeBindingProjection
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_report_rows import (
    CapabilityReportRow,
    QueryReportRow,
)
from nominal_refactor_advisor.role_suffixes import (
    EXTERNAL_NON_FAMILY_BASES,
    VISITOR_BASE_NAMES,
    is_non_dunder_method,
    trailing_role_suffix,
)
from nominal_refactor_advisor.source_identity import (
    PythonSourcePathDiscovery,
    PythonSourcePathPolicy,
)

_QUERY_CACHE_SCHEMA_VERSION = 10
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_STDLIB_ROOTS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    sys.builtin_module_names
)
_TOKEN_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")

# Compact tuple aliases stored inside the incremental pickle cache so warm
# loads deserialize in tens of milliseconds instead of constructing tens of
# thousands of per-site dataclass objects.
ImportEdgeTuple = tuple[str, tuple[str, ...], int, bool]
ClassMemberTuple = tuple[str, str, int, str, bool, bool]
DataclassFieldTuple = tuple[str, str, str]
ReferenceSiteTuple = tuple[str, int, str, str, str]
FieldAccessTuple = tuple[str, int, str, str, str, int]
CallSiteTuple = tuple[str, str, int, str, int, str]


@dataclass(frozen=True, slots=True)
class QueryDeclaration:
    """Shared static identity and lexical metadata for indexed declarations."""

    fqn: str
    owner_module: str
    local_qualname: str
    line_span: tuple[int, int]
    doc_summary: str
    decorator_names: tuple[str, ...]
    free_names: tuple[str, ...]

    @property
    def start_line(self) -> int:
        return self.line_span[0]

    @property
    def stop_line(self) -> int:
        return self.line_span[1]


@dataclass(frozen=True, slots=True)
class QueryClassRecord(QueryDeclaration):
    """Static class record indexed per module for fast C3 MRO and member lookup."""

    short_name: str
    raw_bases: tuple[str, ...]
    resolved_bases: tuple[str, ...]
    dataclass_flags: tuple[bool, bool, bool]
    is_nominal_family: bool
    is_abstract: bool
    members: tuple[ClassMemberTuple, ...]
    dataclass_fields: tuple[DataclassFieldTuple, ...]

    @property
    def is_dataclass_class(self) -> bool:
        return self.dataclass_flags[0]

    @property
    def is_frozen(self) -> bool:
        return self.dataclass_flags[1]

    @property
    def kw_only_default(self) -> bool:
        return self.dataclass_flags[2]


@dataclass(frozen=True, slots=True)
class QuerySymbolRecord(QueryDeclaration):
    """Top-level declaration record indexed for `symbol` and `slice` queries."""

    decl_kind: str
    call_sig: str
    registered_owner: str


@dataclass(frozen=True, slots=True)
class QueryModuleRecord:
    """Stat-validated core static summary of one Python source module."""

    import_name: str
    source_path: str
    mtime_ns: int
    byte_size: int
    import_edges: tuple[ImportEdgeTuple, ...]
    internal_imports: tuple[str, ...]
    all_internal_imports: tuple[str, ...]
    external_roots: tuple[str, ...]
    all_external_roots: tuple[str, ...]
    classes: tuple[QueryClassRecord, ...]
    symbols: tuple[QuerySymbolRecord, ...]
    type_aliases: tuple[str, ...] = ()
    marker_classes: tuple[str, ...] = ()

    def matches_stat(self, mtime_ns: int, byte_size: int) -> bool:
        if self.mtime_ns != mtime_ns:
            return False
        return self.byte_size == byte_size


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Rendered output of one `nra query` invocation."""

    text: str
    json_payload: Mapping[str, object]
    exit_code: int = 0

    @classmethod
    def not_found(
        cls,
        subject_kind: str,
        target: str,
        root: Path,
        *,
        suggestions: Sequence[str] = (),
    ) -> QueryResult:
        lines = [f"No {subject_kind} matching {target!r} in {root}"]
        if suggestions:
            lines.append("Did you mean:")
            lines.extend(f"  - {item}" for item in suggestions)
        payload: dict[str, object] = {
            "error": "not_found",
            "kind": subject_kind,
            "target": target,
        }
        if suggestions:
            payload["suggestions"] = list(suggestions)
        return cls(
            text="\n".join(lines),
            json_payload=payload,
            exit_code=1,
        )


def _constant_str(node: ast.expr) -> str | None:
    match node:
        case ast.Constant(value=raw) if isinstance(raw, str):
            return raw
        case _:
            return None


def _dotted_name(expr: ast.expr) -> str:
    """Extract a dotted identifier chain (`a.b.c`) in O(depth) without `ast.unparse`."""

    parts: list[str] = []
    cur: ast.expr = expr
    while True:
        match cur:
            case ast.Name(id=ident):
                parts.append(ident)
                parts.reverse()
                return ".".join(parts)
            case ast.Attribute(value=inner, attr=attr_name):
                parts.append(attr_name)
                cur = inner
            case ast.Subscript(value=inner):
                cur = inner
            case _:
                return ""


def _expr_label(expr: ast.expr) -> str:
    dotted = _dotted_name(expr)
    if dotted:
        return dotted
    return ast.unparse(expr)


def _compact_expr_label(expr: ast.expr, *, max_len: int = 48) -> str:
    """Compact single-line receiver label for arbitrary expressions (calls, subscripts, ops)."""

    match expr:
        case ast.Name(id=ident):
            return ident
        case ast.Attribute(value=inner, attr=attr_name):
            prefix = _compact_expr_label(inner, max_len=max_len)
            label = f"{prefix}.{attr_name}"
        case ast.Call(func=func_expr):
            prefix = _compact_expr_label(func_expr, max_len=max_len)
            label = f"{prefix}()"
        case ast.Subscript(value=inner):
            prefix = _compact_expr_label(inner, max_len=max_len)
            label = f"{prefix}[...]"
        case _:
            raw = " ".join(ast.unparse(expr).split())
            label = raw
    if len(label) <= max_len:
        return label
    return f"{label[: max_len - 3]}..."


def _name_tokens(text: str) -> frozenset[str]:
    return frozenset(tok.lower() for tok in _TOKEN_SPLIT_RE.findall(text))


def _suggest_close_names(
    query: str,
    candidates: Iterable[str],
    *,
    limit: int = 8,
) -> tuple[str, ...]:
    """Rank close-match suggestions combining substring, token overlap, and edit similarity."""

    cleaned_query = query.strip()
    if not cleaned_query:
        return ()
    q_low = cleaned_query.lower()
    q_tail = q_low.rsplit(".", 1)[-1]
    q_tokens = _name_tokens(cleaned_query)
    scored: list[tuple[int, float, int, str]] = []
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        c_low = cand.lower()
        c_tail = c_low.rsplit(".", 1)[-1]
        ratio = max(
            difflib.SequenceMatcher(None, q_low, c_low).ratio(),
            difflib.SequenceMatcher(None, q_tail, c_tail).ratio(),
        )
        c_tokens = _name_tokens(cand)
        overlap = len(q_tokens & c_tokens)
        token_coverage = overlap / max(len(q_tokens), 1) if q_tokens else 0.0
        token_jaccard = (
            overlap / max(len(q_tokens | c_tokens), 1)
            if (q_tokens and c_tokens)
            else 0.0
        )
        if c_low == q_low or c_tail == q_tail:
            scored.append((0, -1.0, len(cand), cand))
        elif (
            len(q_tail) >= 3
            and (
                q_tail in c_tail
                or (len(c_tail) >= max(6, len(q_tail) // 2) and c_tail in q_tail)
            )
        ):
            scored.append((1, -(ratio + token_jaccard), abs(len(cand) - len(cleaned_query)), cand))
        elif (overlap >= 2 and token_coverage >= 0.5) or ratio >= 0.55:
            scored.append((2, -(token_coverage + token_jaccard + ratio), abs(len(cand) - len(cleaned_query)), cand))
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return tuple(item[3] for item in scored[:limit])


def _normalize_subtree_prefixes(subtrees: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for raw in subtrees:
        cleaned = raw.strip().replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.strip("/")
        if cleaned:
            normalized.append(cleaned)
    return tuple(dict.fromkeys(normalized))


def _matches_subtrees(rel_path: str, subtrees: Sequence[str]) -> bool:
    if not subtrees:
        return True
    norm_rel = rel_path.replace("\\", "/")
    for sub in subtrees:
        if norm_rel == sub or norm_rel.startswith(f"{sub}/"):
            return True
    return False


def _first_docstring_line(
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return ""
    return doc.splitlines()[0].strip()


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_src = ast.unparse(node.args)
    ret_src = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix}{node.name}({args_src}){ret_src}"


def _decorator_label(decorator: ast.expr) -> str:
    match decorator:
        case ast.Call(func=func_expr):
            dotted = _dotted_name(func_expr)
            if dotted:
                return f"{dotted}(...)"
            return ast.unparse(decorator)
        case _:
            return _expr_label(decorator)


def _dataclass_decorator_flags(decorator: ast.expr) -> tuple[bool, bool, bool]:
    """Return `(is_dataclass, is_frozen, kw_only_default)` for one decorator."""

    match decorator:
        case ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"):
            return True, False, False
        case ast.Call(
            func=ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"),
            keywords=keywords,
        ):
            true_kw_args = {
                kw.arg
                for kw in keywords
                if kw.arg
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            }
            return True, "frozen" in true_kw_args, "kw_only" in true_kw_args
        case _:
            return False, False, False


def _singledispatch_register_owner(decorator: ast.expr) -> str:
    """Return `<owner>` if decorator is `@<owner>.register(...)`, else empty string."""

    target: ast.expr
    match decorator:
        case ast.Call(func=func_expr):
            target = func_expr
        case _:
            target = decorator
    match target:
        case ast.Attribute(value=ast.Name(id=owner_name), attr="register"):
            return owner_name
        case _:
            return ""


def _is_abstractmethod_decorator(decorator: ast.expr) -> bool:
    match decorator:
        case ast.Name(id="abstractmethod") | ast.Attribute(attr="abstractmethod"):
            return True
        case _:
            return False


def _is_property_decorator(decorator: ast.expr) -> bool:
    match decorator:
        case ast.Name(id="property" | "cached_property") | ast.Attribute(
            attr="property" | "cached_property" | "setter" | "deleter"
        ):
            return True
        case _:
            return False


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    match annotation:
        case ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar"):
            return True
        case ast.Subscript(
            value=ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar")
        ):
            return True
        case ast.Constant(value=raw):
            text = str(raw).strip()
            return text.startswith(("ClassVar", "typing.ClassVar"))
        case _:
            return False


def _is_initvar_annotation(annotation: ast.expr) -> bool:
    match annotation:
        case ast.Name(id="InitVar") | ast.Attribute(attr="InitVar"):
            return True
        case ast.Subscript(
            value=ast.Name(id="InitVar") | ast.Attribute(attr="InitVar")
        ):
            return True
        case _:
            return False


def _extract_field_default(value: ast.expr | None) -> str:
    if not value:
        return ""
    match value:
        case ast.Call(
            func=ast.Name(id="field") | ast.Attribute(attr="field"),
            keywords=keywords,
        ):
            parts = [f"{kw.arg}={ast.unparse(kw.value)}" for kw in keywords if kw.arg]
            rendered = ", ".join(parts) if parts else "field(...)"
            if len(rendered) > 64:
                return f"{rendered[:61]}..."
            return rendered
        case _:
            rendered = ast.unparse(value)
            if len(rendered) > 64:
                return f"{rendered[:61]}..."
            return rendered


def _extract_dataclass_fields(class_node: ast.ClassDef) -> tuple[DataclassFieldTuple, ...]:
    items: list[DataclassFieldTuple] = []
    for stmt in class_node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(id=field_name), annotation=ann, value=val):
                if _is_classvar_annotation(ann) or _is_initvar_annotation(ann):
                    continue
                items.append(
                    (field_name, ast.unparse(ann), _extract_field_default(val))
                )
    return tuple(items)


def _extract_class_members(class_node: ast.ClassDef) -> tuple[ClassMemberTuple, ...]:
    members: list[ClassMemberTuple] = []
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                is_prop = any(_is_property_decorator(d) for d in stmt.decorator_list)
                is_abs = any(_is_abstractmethod_decorator(d) for d in stmt.decorator_list)
                is_cls = any(
                    _decorator_label(d) == "classmethod" for d in stmt.decorator_list
                )
                is_static = any(
                    _decorator_label(d) == "staticmethod" for d in stmt.decorator_list
                )
                if is_prop:
                    kind = "property"
                elif is_cls:
                    kind = "classmethod"
                elif is_static:
                    kind = "staticmethod"
                else:
                    kind = "method"
                members.append(
                    (
                        stmt.name,
                        kind,
                        stmt.lineno,
                        _function_signature(stmt),
                        is_abs,
                        True,
                    )
                )
            case ast.AnnAssign(target=ast.Name(id=attr_name), annotation=ann):
                kind = "classvar" if _is_classvar_annotation(ann) else "field"
                sig = f"{attr_name}: {ast.unparse(ann)}"
                if stmt.value:
                    default_src = _extract_field_default(stmt.value)
                    if default_src:
                        sig = f"{sig} = {default_src}"
                members.append((attr_name, kind, stmt.lineno, sig, False, False))
            case ast.Assign(targets=targets):
                for target in targets:
                    match target:
                        case ast.Name(id=attr_name):
                            val_src = _extract_field_default(stmt.value)
                            sig = (
                                f"{attr_name} = {val_src}" if val_src else attr_name
                            )
                            members.append(
                                (attr_name, "attr", stmt.lineno, sig, False, False)
                            )
    return tuple(members)


def _is_nominal_family_class(
    class_node: ast.ClassDef,
    raw_bases: tuple[str, ...],
) -> bool:
    for base in raw_bases:
        tail = base.rsplit(".", 1)[-1]
        if tail.endswith("Family") or tail == "Case":
            return True
    kw_names = {kw.arg for kw in class_node.keywords if kw.arg}
    if not kw_names.isdisjoint({"affix", "declared_name"}):
        return True
    return any(
        _dotted_name(kw.value).rsplit(".", 1)[-1] == "AutoRegisterMeta"
        for kw in class_node.keywords
    )


def _resolve_expr_to_symbol(
    expr: ast.expr,
    import_bindings: Mapping[str, str],
    module_name: str,
    local_top_level: frozenset[str],
) -> str:
    dotted = _dotted_name(expr)
    if not dotted:
        return ast.unparse(expr)
    head, sep, rest = dotted.partition(".")
    if head in import_bindings:
        bound = import_bindings[head]
        return f"{bound}.{rest}" if sep else bound
    if head in local_top_level:
        return f"{module_name}.{dotted}"
    return dotted


def _collect_bound_targets(target: ast.expr, bound: set[str]) -> None:
    match target:
        case ast.Name(id=ident):
            bound.add(ident)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            for elt in elts:
                _collect_bound_targets(elt, bound)
        case ast.Starred(value=inner):
            _collect_bound_targets(inner, bound)


def _collect_free_names(node: ast.AST) -> tuple[str, ...]:
    """Fast pure-AST lexical free-name collector for one top-level declaration."""

    bound: set[str] = set()
    loaded: set[str] = set()

    def _collect_args(args: ast.arguments) -> None:
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
        ):
            bound.add(arg.arg)
        if args.vararg:
            bound.add(args.vararg.arg)
        if args.kwarg:
            bound.add(args.kwarg.arg)

    for sub in ast.walk(node):
        match sub:
            case ast.FunctionDef(name=fn_name, args=fn_args) | ast.AsyncFunctionDef(
                name=fn_name, args=fn_args
            ):
                if sub is not node:
                    bound.add(fn_name)
                _collect_args(fn_args)
            case ast.Lambda(args=lam_args):
                _collect_args(lam_args)
            case ast.ClassDef(name=cls_name):
                if sub is not node:
                    bound.add(cls_name)
            case ast.arg(arg=arg_name):
                bound.add(arg_name)
            case ast.ExceptHandler(name=exc_name) if exc_name:
                bound.add(exc_name)
            case ast.comprehension(target=comp_target):
                _collect_bound_targets(comp_target, bound)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    bound.add(alias.asname or alias.name.split(".", 1)[0])
            case ast.Name(id=ident, ctx=ast.Store() | ast.Del()):
                bound.add(ident)
            case ast.Name(id=ident, ctx=ast.Load()):
                loaded.add(ident)

    return tuple(sorted(loaded - bound - _BUILTIN_NAMES))


def _collect_imports(
    tree: ast.Module,
    identity: PythonModulePathIdentity,
) -> tuple[tuple[ImportEdgeTuple, ...], dict[str, str]]:
    """Collect top-level and local import edges plus top-level local-name bindings."""

    edges: list[ImportEdgeTuple] = []
    top_bindings: dict[str, str] = {}

    def _record_import(
        stmt: ast.Import | ast.ImportFrom,
        *,
        top_level: bool,
    ) -> None:
        match stmt:
            case ast.Import(names=aliases):
                for alias in aliases:
                    edges.append((alias.name, (), stmt.lineno, top_level))
                    if top_level:
                        if alias.asname:
                            top_bindings[alias.asname] = alias.name
                        else:
                            root = alias.name.split(".", 1)[0]
                            top_bindings[root] = root
            case ast.ImportFrom(module=mod, level=level, names=aliases):
                resolved = identity.resolve_import_from_module(
                    imported_module=mod,
                    level=level,
                )
                if not resolved:
                    return
                imported_names = tuple(alias.name for alias in aliases)
                edges.append((resolved, imported_names, stmt.lineno, top_level))
                if top_level:
                    for alias in aliases:
                        if "*" in alias.name:
                            continue
                        local = alias.asname or alias.name
                        top_bindings[local] = f"{resolved}.{alias.name}"

    def _walk_top_level(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            match stmt:
                case ast.Import() | ast.ImportFrom():
                    _record_import(stmt, top_level=True)
                case ast.If(
                    test=ast.Name(id="TYPE_CHECKING")
                    | ast.Attribute(attr="TYPE_CHECKING"),
                    body=body,
                    orelse=orelse,
                ):
                    _walk_top_level(body)
                    _walk_top_level(orelse)
                case ast.If(body=body, orelse=orelse):
                    _walk_top_level(body)
                    _walk_top_level(orelse)
                case ast.Try(
                    body=body,
                    handlers=handlers,
                    orelse=orelse,
                    finalbody=finalbody,
                ):
                    _walk_top_level(body)
                    for h in handlers:
                        _walk_top_level(h.body)
                    _walk_top_level(orelse)
                    _walk_top_level(finalbody)
                case _:
                    for sub in ast.walk(stmt):
                        match sub:
                            case ast.Import() | ast.ImportFrom():
                                _record_import(sub, top_level=False)

    _walk_top_level(tree.body)
    return tuple(edges), top_bindings


class _ReferenceAndFieldCollector(ast.NodeVisitor):
    """Single-pass AST collector for cross-module symbol references, field accesses, and call sites."""

    def __init__(
        self,
        *,
        module_name: str,
        top_bindings: Mapping[str, str],
        local_top_level: frozenset[str],
    ) -> None:
        self._module_name = module_name
        self._top_bindings = top_bindings
        self._local_top_level = local_top_level
        self._scope_stack: list[str] = []
        self._local_imports: dict[str, str] = {}
        self._local_bound_stack: list[frozenset[str]] = []
        self._covered_ref_node_ids: set[int] = set()
        self._loop_depth: int = 0
        self.references: list[ReferenceSiteTuple] = []
        self.field_accesses: list[FieldAccessTuple] = []
        self.call_sites: list[CallSiteTuple] = []

    def _scope(self) -> str:
        if not self._scope_stack:
            return self._module_name
        return f"{self._module_name}.{'.'.join(self._scope_stack)}"

    def _resolve_head(self, name: str) -> str | None:
        if name in self._local_imports:
            return self._local_imports[name]
        if any(name in frame for frame in self._local_bound_stack):
            return None
        if name in self._top_bindings:
            return self._top_bindings[name]
        if name in self._local_top_level:
            return f"{self._module_name}.{name}"
        return None

    def _mark_covered_dotted(self, node: ast.expr) -> None:
        for descendant in ast.walk(node):
            self._covered_ref_node_ids.add(id(descendant))

    def _add_ref(self, target: str, *, line: int, role: str, expr: str) -> None:
        self.references.append((target, line, self._scope(), role, expr))

    def _add_field(
        self,
        field_name: str,
        *,
        line: int,
        mode: str,
        owner_hint: str,
    ) -> None:
        self.field_accesses.append(
            (field_name, line, self._scope(), mode, owner_hint, self._loop_depth)
        )

    def _add_call(
        self,
        callee_leaf: str,
        callee_dotted: str,
        *,
        line: int,
        expr: str,
    ) -> None:
        self.call_sites.append(
            (callee_leaf, callee_dotted, line, self._scope(), self._loop_depth, expr)
        )

    def _visit_comprehension(
        self,
        generators: Sequence[ast.comprehension],
        value_nodes: Sequence[ast.expr],
    ) -> None:
        pushed = 0
        for gen in generators:
            self.visit(gen.iter)
            self._loop_depth += 1
            comp_bound: set[str] = set()
            _collect_bound_targets(gen.target, comp_bound)
            self._local_bound_stack.append(frozenset(comp_bound))
            pushed += 1
            self.visit(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        for value_node in value_nodes:
            self.visit(value_node)
        for _ in range(pushed):
            self._local_bound_stack.pop()
        self._loop_depth -= len(generators)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._loop_depth += 1
        self.visit(node.target)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self._loop_depth -= 1

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._loop_depth += 1
        self.visit(node.target)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self._loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self._loop_depth -= 1

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, (node.key, node.value))

    def visit_Import(self, node: ast.Import) -> None:
        if self._scope_stack:
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                self._local_imports[local] = (
                    alias.name if alias.asname else alias.name.split(".", 1)[0]
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._scope_stack and node.module:
            for alias in node.names:
                if "*" in alias.name:
                    continue
                local = alias.asname or alias.name
                self._local_imports[local] = f"{node.module}.{alias.name}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            dotted = _dotted_name(base)
            if dotted:
                head, sep, rest = dotted.partition(".")
                resolved = self._resolve_head(head)
                if resolved:
                    target = f"{resolved}.{rest}" if sep else resolved
                    self._add_ref(target, line=base.lineno, role="base", expr=dotted)
                    self._mark_covered_dotted(base)
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        saved_depth = self._loop_depth
        saved_local_imports = dict(self._local_imports)
        self._loop_depth = 0
        self._scope_stack.append(node.name)
        for stmt in node.body:
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=field_name)):
                    self._add_field(
                        field_name,
                        line=stmt.lineno,
                        mode="declare",
                        owner_hint=node.name,
                    )
                    if stmt.annotation:
                        self.visit(stmt.annotation)
                    if stmt.value:
                        self.visit(stmt.value)
                case ast.FunctionDef() | ast.AsyncFunctionDef() if any(
                    _is_property_decorator(d) for d in stmt.decorator_list
                ):
                    self._add_field(
                        stmt.name,
                        line=stmt.lineno,
                        mode="declare",
                        owner_hint=node.name,
                    )
                    self.visit(stmt)
                case _:
                    self.visit(stmt)
        self._scope_stack.pop()
        self._local_imports = saved_local_imports
        self._loop_depth = saved_depth

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *variadic_parameters(node.args),
        ):
            for annotation in declared_annotations(arg):
                self.visit(annotation)
        for annotation in declared_annotations(node):
            self.visit(annotation)
        saved_depth = self._loop_depth
        saved_local_imports = dict(self._local_imports)
        local_names = ScopeBindingProjection.from_nodes(
            node.body,
            LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node),
            node=node,
        ).local_names
        self._loop_depth = 0
        self._scope_stack.append(node.name)
        self._local_bound_stack.append(local_names)
        for stmt in node.body:
            self.visit(stmt)
        self._local_bound_stack.pop()
        self._scope_stack.pop()
        self._local_imports = saved_local_imports
        self._loop_depth = saved_depth

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        self._local_bound_stack.append(
            LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node)
        )
        self.visit(node.body)
        self._local_bound_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        match node.func:
            case ast.Name(id=("isinstance" | "issubclass") as fn_name) if len(node.args) >= 2:
                self._add_call(fn_name, fn_name, line=node.lineno, expr=f"{fn_name}(...)")
                self._record_type_test(node.args[1], node.lineno)
            case ast.Name(id=("getattr" | "hasattr") as fn_name) if len(node.args) >= 2:
                self._add_call(fn_name, fn_name, line=node.lineno, expr=f"{fn_name}(...)")
                attr_name = _constant_str(node.args[1])
                if attr_name:
                    self._add_field(
                        attr_name,
                        line=node.lineno,
                        mode="read",
                        owner_hint=_compact_expr_label(node.args[0]),
                    )
            case ast.Name(id="setattr") if len(node.args) >= 2:
                self._add_call("setattr", "setattr", line=node.lineno, expr="setattr(...)")
                attr_name = _constant_str(node.args[1])
                if attr_name:
                    self._add_field(
                        attr_name,
                        line=node.lineno,
                        mode="write",
                        owner_hint=_compact_expr_label(node.args[0]),
                    )
            case ast.Name(id=fn_name):
                self._add_call(fn_name, fn_name, line=node.lineno, expr=f"{fn_name}(...)")
                resolved = self._resolve_head(fn_name)
                if resolved:
                    self._add_ref(
                        resolved, line=node.lineno, role="call", expr=f"{fn_name}(...)"
                    )
                    self._mark_covered_dotted(node.func)
            case ast.Attribute(value=owner_expr, attr=attr_name):
                owner_label = _compact_expr_label(owner_expr)
                callee_dotted = f"{owner_label}.{attr_name}"
                self._add_call(
                    attr_name,
                    callee_dotted,
                    line=node.lineno,
                    expr=f"{callee_dotted}(...)",
                )
                dotted = _dotted_name(node.func)
                if dotted:
                    head, sep, rest = dotted.partition(".")
                    resolved = self._resolve_head(head)
                    if resolved:
                        target = f"{resolved}.{rest}" if sep else resolved
                        self._add_ref(
                            target,
                            line=node.lineno,
                            role="call",
                            expr=f"{dotted}(...)",
                        )
                        self._mark_covered_dotted(node.func)
        self.generic_visit(node)

    def _record_type_test(self, arg: ast.expr, line: int) -> None:
        match arg:
            case ast.Name(id=name):
                resolved = self._resolve_head(name)
                if resolved:
                    self._add_ref(resolved, line=line, role="type_test", expr=name)
                    self._mark_covered_dotted(arg)
            case ast.Attribute():
                dotted = _dotted_name(arg)
                if dotted:
                    head, sep, rest = dotted.partition(".")
                    resolved = self._resolve_head(head)
                    if resolved:
                        target = f"{resolved}.{rest}" if sep else resolved
                        self._add_ref(target, line=line, role="type_test", expr=dotted)
                        self._mark_covered_dotted(arg)
            case ast.Tuple(elts=elts):
                for elt in elts:
                    self._record_type_test(elt, line)
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                self._record_type_test(left, line)
                self._record_type_test(right, line)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        mode = "read"
        match node.ctx:
            case ast.Store() | ast.Del():
                mode = "write"
        owner_hint = _compact_expr_label(node.value)
        self._add_field(
            node.attr,
            line=node.lineno,
            mode=mode,
            owner_hint=owner_hint,
        )
        if id(node) not in self._covered_ref_node_ids:
            match node.value:
                case ast.Name() | ast.Attribute():
                    dotted_owner = _dotted_name(node.value)
                    if dotted_owner:
                        head, sep, rest = dotted_owner.partition(".")
                        resolved = self._resolve_head(head)
                        if resolved and head not in ("self", "cls"):
                            target = (
                                f"{resolved}.{rest}.{node.attr}"
                                if sep
                                else f"{resolved}.{node.attr}"
                            )
                            self._add_ref(
                                target,
                                line=node.lineno,
                                role="reference",
                                expr=f"{dotted_owner}.{node.attr}",
                            )
                            self._mark_covered_dotted(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if id(node) in self._covered_ref_node_ids:
            return
        match node.ctx:
            case ast.Load():
                if node.id in ("self", "cls"):
                    return
                resolved = self._resolve_head(node.id)
                if resolved:
                    self._add_ref(
                        resolved,
                        line=node.lineno,
                        role="reference",
                        expr=node.id,
                    )


def _classify_import_roots(
    import_edges: Sequence[ImportEdgeTuple],
    repo_roots: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    top_internal: set[str] = set()
    all_internal: set[str] = set()
    top_external: set[str] = set()
    all_external: set[str] = set()
    for target_mod, _names, _line, is_top_level in import_edges:
        root_pkg = target_mod.split(".", 1)[0]
        if root_pkg in repo_roots:
            all_internal.add(target_mod)
            if is_top_level:
                top_internal.add(target_mod)
        elif root_pkg and root_pkg not in _STDLIB_ROOTS:
            all_external.add(root_pkg)
            if is_top_level:
                top_external.add(root_pkg)
    return (
        tuple(sorted(top_internal)),
        tuple(sorted(all_internal)),
        tuple(sorted(top_external)),
        tuple(sorted(all_external)),
    )


class _BareNameIdProbe(ShallowAstNodeProbe):
    """Capture `node.id` for an `ast.Name` node without an `isinstance` test."""

    def __init__(self) -> None:
        self.name = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id

    @classmethod
    def name_of(cls, node: ast.AST) -> str:
        probe = cls()
        probe.visit(node)
        return probe.name


class _GuardTestProbe(ShallowAstNodeProbe):
    """Detect `TYPE_CHECKING` and `__name__ == '__main__'` branch guards."""

    _MAIN_COMPARE_TEXTS: ClassVar[frozenset[str]] = frozenset(
        ("__name__ == '__main__'", "'__main__' == __name__")
    )

    def __init__(self) -> None:
        self.is_guard = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_guard = node.id == "TYPE_CHECKING"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_guard = node.attr == "TYPE_CHECKING"

    def visit_Compare(self, node: ast.Compare) -> None:
        self.is_guard = ast.unparse(node) in self._MAIN_COMPARE_TEXTS

    @classmethod
    def matches(cls, test: ast.expr) -> bool:
        probe = cls()
        probe.visit(test)
        return probe.is_guard


class _PureDeclarationStmtProbe(ShallowAstNodeProbe):
    """Whether a statement inside a top-level `if` is a pure declaration."""

    def __init__(self) -> None:
        self.is_pure = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.is_pure = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node
        self.is_pure = True

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.is_pure = True

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        del node
        self.is_pure = True

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self.is_pure = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.is_pure = bool(_BareNameIdProbe.name_of(node.target))

    def visit_Assign(self, node: ast.Assign) -> None:
        self.is_pure = bool(node.targets) and all(
            bool(name := _BareNameIdProbe.name_of(target)) and name != "__all__"
            for target in node.targets
        )

    def visit_If(self, node: ast.If) -> None:
        self.is_pure = _is_pure_declaration_if(node)

    @classmethod
    def matches(cls, stmt: ast.stmt) -> bool:
        probe = cls()
        probe.visit(stmt)
        return probe.is_pure


def _is_pure_declaration_if(stmt: ast.If) -> bool:
    if _GuardTestProbe.matches(stmt.test):
        return False
    branch_stmts = (*stmt.body, *stmt.orelse)
    return bool(branch_stmts) and all(
        _PureDeclarationStmtProbe.matches(child) for child in branch_stmts
    )


class _TopLevelDeclarationFlattener(ShallowAstNodeProbe):
    """Flatten pure-declaration top-level `if` blocks while preserving guard refs."""

    def __init__(self) -> None:
        self.declarations: list[tuple[ast.stmt, tuple[str, ...]]] = []
        self._guard_free_names: tuple[str, ...] = ()

    def flatten(
        self, stmts: Sequence[ast.stmt], guard_free_names: tuple[str, ...] = ()
    ) -> None:
        previous = self._guard_free_names
        self._guard_free_names = guard_free_names
        try:
            for stmt in stmts:
                self.visit(stmt)
        finally:
            self._guard_free_names = previous

    def visit_If(self, node: ast.If) -> None:
        if _is_pure_declaration_if(node):
            next_guard = tuple(
                sorted({*self._guard_free_names, *_collect_free_names(node.test)})
            )
            self.flatten(node.body, next_guard)
            self.flatten(node.orelse, next_guard)
            return
        self.declarations.append((node, self._guard_free_names))

    def generic_visit(self, node: ast.AST) -> None:
        self.declarations.append((node, self._guard_free_names))  # type: ignore[arg-type]


def _iter_top_level_declaration_statements(
    stmts: Sequence[ast.stmt],
) -> tuple[tuple[ast.stmt, tuple[str, ...]], ...]:
    flattener = _TopLevelDeclarationFlattener()
    flattener.flatten(stmts)
    return tuple(flattener.declarations)


def _summarize_module(
    identity: PythonModulePathIdentity,
    *,
    mtime_ns: int,
    byte_size: int,
    repo_roots: frozenset[str],
) -> tuple[
    QueryModuleRecord,
    tuple[ReferenceSiteTuple, ...],
    tuple[FieldAccessTuple, ...],
    tuple[CallSiteTuple, ...],
]:
    source_path = identity.resolved_file_path
    module_name = identity.import_name
    text = identity.path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=source_path)

    import_edges, top_bindings = _collect_imports(tree, identity)
    top_internal, all_internal, top_external, all_external = _classify_import_roots(
        import_edges, repo_roots
    )

    top_level_decls = tuple(_iter_top_level_declaration_statements(tree.body))
    local_top_level_names: set[str] = set()
    for stmt, _guard_names in top_level_decls:
        match stmt:
            case ast.ClassDef(name=name) | ast.FunctionDef(
                name=name
            ) | ast.AsyncFunctionDef(name=name):
                local_top_level_names.add(name)
            case ast.AnnAssign(target=ast.Name(id=name)):
                local_top_level_names.add(name)
            case ast.TypeAlias(name=ast.Name(id=name)):
                local_top_level_names.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    match target:
                        case ast.Name(id=name):
                            local_top_level_names.add(name)
    local_top_level = frozenset(local_top_level_names)

    classes: list[QueryClassRecord] = []

    def _collect_classes(stmts: Sequence[ast.stmt], prefix: str) -> None:
        for stmt in stmts:
            match stmt:
                case ast.ClassDef():
                    qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                    raw_bases = tuple(_expr_label(b) for b in stmt.bases)
                    resolved_bases = tuple(
                        _resolve_expr_to_symbol(
                            b, top_bindings, module_name, local_top_level
                        )
                        for b in stmt.bases
                    )
                    is_dc = False
                    is_frozen = False
                    kw_only = False
                    for dec in stmt.decorator_list:
                        dc, frz, kwo = _dataclass_decorator_flags(dec)
                        if dc:
                            is_dc = True
                            is_frozen = is_frozen or frz
                            kw_only = kw_only or kwo
                    members = _extract_class_members(stmt)
                    dc_fields = _extract_dataclass_fields(stmt) if is_dc else ()
                    is_abs = any(m[4] for m in members) or any(
                        b.rsplit(".", 1)[-1] == "ABC" for b in raw_bases
                    )
                    free_names = _collect_free_names(stmt)
                    classes.append(
                        QueryClassRecord(
                            fqn=f"{module_name}.{qual}",
                            owner_module=module_name,
                            local_qualname=qual,
                            line_span=(stmt.lineno, stmt.end_lineno or stmt.lineno),
                            doc_summary=_first_docstring_line(stmt),
                            decorator_names=tuple(
                                _decorator_label(d) for d in stmt.decorator_list
                            ),
                            free_names=free_names,
                            short_name=stmt.name,
                            raw_bases=raw_bases,
                            resolved_bases=resolved_bases,
                            dataclass_flags=(is_dc, is_frozen, kw_only),
                            is_nominal_family=_is_nominal_family_class(stmt, raw_bases),
                            is_abstract=is_abs,
                            members=members,
                            dataclass_fields=dc_fields,
                        )
                    )
                    _collect_classes(stmt.body, qual)

    _collect_classes(tuple(stmt for stmt, _guard in top_level_decls), "")

    symbols: list[QuerySymbolRecord] = []
    seen_symbol_names: set[str] = set()
    handler_ordinals: dict[str, int] = defaultdict(int)

    def _collect_class_symbols(
        cls_stmt: ast.ClassDef,
        prefix: str,
        guard_free_names: tuple[str, ...] = (),
    ) -> None:
        qual = f"{prefix}.{cls_stmt.name}" if prefix else cls_stmt.name
        if qual not in seen_symbol_names:
            seen_symbol_names.add(qual)
            bases_str = ", ".join(_expr_label(b) for b in cls_stmt.bases)
            sig = (
                f"class {cls_stmt.name}({bases_str})"
                if bases_str
                else f"class {cls_stmt.name}"
            )
            cls_free = _collect_free_names(cls_stmt)
            if guard_free_names:
                cls_free = tuple(sorted({*cls_free, *guard_free_names}))
            symbols.append(
                QuerySymbolRecord(
                    fqn=f"{module_name}.{qual}",
                    owner_module=module_name,
                    local_qualname=qual,
                    line_span=(cls_stmt.lineno, cls_stmt.end_lineno or cls_stmt.lineno),
                    doc_summary=_first_docstring_line(cls_stmt),
                    decorator_names=tuple(
                        _decorator_label(d) for d in cls_stmt.decorator_list
                    ),
                    free_names=cls_free,
                    decl_kind="class",
                    call_sig=sig,
                    registered_owner="",
                )
            )
        for child in cls_stmt.body:
            if isinstance(child, ast.ClassDef):
                _collect_class_symbols(child, qual)

    for stmt, guard_free_names in top_level_decls:
        free_names = _collect_free_names(stmt)
        if guard_free_names:
            free_names = tuple(sorted({*free_names, *guard_free_names}))
        match stmt:
            case ast.ClassDef():
                _collect_class_symbols(stmt, "", guard_free_names)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                reg_owner = ""
                for dec in stmt.decorator_list:
                    owner = _singledispatch_register_owner(dec)
                    if owner:
                        reg_owner = owner
                        break
                qual = stmt.name
                if reg_owner and stmt.name == "_":
                    handler_ordinals[reg_owner] += 1
                    qual = f"{reg_owner}.__register_{handler_ordinals[reg_owner]}"
                if qual in seen_symbol_names:
                    continue
                seen_symbol_names.add(qual)
                kind = (
                    "async_function"
                    if isinstance(stmt, ast.AsyncFunctionDef)
                    else "function"
                )
                symbols.append(
                    QuerySymbolRecord(
                        fqn=f"{module_name}.{qual}",
                        owner_module=module_name,
                        local_qualname=qual,
                        line_span=(stmt.lineno, stmt.end_lineno or stmt.lineno),
                        doc_summary=_first_docstring_line(stmt),
                        decorator_names=tuple(
                            _decorator_label(d) for d in stmt.decorator_list
                        ),
                        free_names=free_names,
                        decl_kind=kind,
                        call_sig=_function_signature(stmt),
                        registered_owner=reg_owner,
                    )
                )
            case ast.AnnAssign(target=ast.Name(id=name)):
                if name not in seen_symbol_names:
                    seen_symbol_names.add(name)
                    sig = f"{name}: {ast.unparse(stmt.annotation)}"
                    symbols.append(
                        QuerySymbolRecord(
                            fqn=f"{module_name}.{name}",
                            owner_module=module_name,
                            local_qualname=name,
                            line_span=(stmt.lineno, stmt.end_lineno or stmt.lineno),
                            doc_summary="",
                            decorator_names=(),
                            free_names=free_names,
                            decl_kind="assignment",
                            call_sig=sig,
                            registered_owner="",
                        )
                    )
            case ast.TypeAlias(name=ast.Name(id=name)):
                if name not in seen_symbol_names:
                    seen_symbol_names.add(name)
                    val_src = _extract_field_default(stmt.value)
                    sig = f"type {name} = {val_src}" if val_src else f"type {name}"
                    symbols.append(
                        QuerySymbolRecord(
                            fqn=f"{module_name}.{name}",
                            owner_module=module_name,
                            local_qualname=name,
                            line_span=(stmt.lineno, stmt.end_lineno or stmt.lineno),
                            doc_summary="",
                            decorator_names=(),
                            free_names=free_names,
                            decl_kind="type_alias",
                            call_sig=sig,
                            registered_owner="",
                        )
                    )
            case ast.Assign(targets=targets):
                for target in targets:
                    match target:
                        case ast.Name(id=name) if name not in seen_symbol_names:
                            seen_symbol_names.add(name)
                            val_src = _extract_field_default(stmt.value)
                            sig = f"{name} = {val_src}" if val_src else name
                            symbols.append(
                                QuerySymbolRecord(
                                    fqn=f"{module_name}.{name}",
                                    owner_module=module_name,
                                    local_qualname=name,
                                    line_span=(
                                        stmt.lineno,
                                        stmt.end_lineno or stmt.lineno,
                                    ),
                                    doc_summary="",
                                    decorator_names=(),
                                    free_names=free_names,
                                    decl_kind="assignment",
                                    call_sig=sig,
                                    registered_owner="",
                                )
                            )

    collector = _ReferenceAndFieldCollector(
        module_name=module_name,
        top_bindings=top_bindings,
        local_top_level=local_top_level,
    )
    collector.visit(tree)

    lightweight = collect_module_lightweight_declarations(tree)
    record = QueryModuleRecord(
        import_name=module_name,
        source_path=source_path,
        mtime_ns=mtime_ns,
        byte_size=byte_size,
        import_edges=import_edges,
        internal_imports=top_internal,
        all_internal_imports=all_internal,
        external_roots=top_external,
        all_external_roots=all_external,
        classes=tuple(classes),
        symbols=tuple(symbols),
        type_aliases=lightweight.type_aliases,
        marker_classes=lightweight.marker_classes,
    )
    return (
        record,
        tuple(collector.references),
        tuple(collector.field_accesses),
        tuple(collector.call_sites),
    )


def _c3_merge(sequences: list[list[str]]) -> tuple[str, ...] | None:
    """Standard C3 linearization merge; returns None on inconsistent hierarchy."""

    result: list[str] = []
    seqs = [list(s) for s in sequences if s]
    while seqs:
        chosen: str | None = None
        for seq in seqs:
            candidate = seq[0]
            if all(candidate not in other[1:] for other in seqs):
                chosen = candidate
                break
        if not chosen:
            return None
        result.append(chosen)
        next_seqs: list[list[str]] = []
        for seq in seqs:
            if seq[0] == chosen:
                tail = seq[1:]
                if tail:
                    next_seqs.append(tail)
            else:
                next_seqs.append(seq)
        seqs = next_seqs
    return tuple(result)


def _tarjan_sccs(
    nodes: Sequence[str],
    edges: Mapping[str, Iterable[str]],
) -> list[tuple[str, ...]]:
    """Compute strongly connected components in reverse topological order (leaves first)."""

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[tuple[str, ...]] = []
    node_set = set(nodes)

    def _strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(set(edges.get(v, ())) & node_set):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(tuple(sorted(comp)))

    for node in sorted(nodes):
        if node not in indices:
            _strongconnect(node)
    return sccs


def _load_core_cache(
    cache_path: Path,
    *,
    resolved_root: Path,
    include_tests: bool,
) -> dict[str, QueryModuleRecord]:
    if not cache_path.is_file():
        return {}
    try:
        raw = pickle.loads(cache_path.read_bytes())
    except (OSError, pickle.UnpicklingError, AttributeError, EOFError, ValueError):
        return {}
    match raw:
        case (schema_ver, root_str, cached_inc_tests, cached_mods):
            if schema_ver != _QUERY_CACHE_SCHEMA_VERSION:
                return {}
            if root_str != str(resolved_root):
                return {}
            if cached_inc_tests != include_tests:
                return {}
            return {m.source_path: m for m in cached_mods}
        case _:
            return {}


def _load_shard_cache[ShardValueT](
    shard_path: Path,
    *,
    resolved_root: Path,
    include_tests: bool,
) -> dict[str, ShardValueT]:
    if not shard_path.is_file():
        return {}
    try:
        raw = pickle.loads(shard_path.read_bytes())
    except (OSError, pickle.UnpicklingError, AttributeError, EOFError, ValueError):
        return {}
    match raw:
        case (schema_ver, root_str, cached_inc_tests, mapping):
            if schema_ver != _QUERY_CACHE_SCHEMA_VERSION:
                return {}
            if root_str != str(resolved_root):
                return {}
            if cached_inc_tests != include_tests:
                return {}
            return dict(mapping)
        case _:
            return {}


def _write_pickle_atomic(path: Path, payload: object) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp_path, path)
    except OSError:
        pass


@dataclass(frozen=True)
class RepositoryQueryIndex:
    """Incrementally cached static repository index backing all `nra query` verbs."""

    root: Path
    modules: tuple[QueryModuleRecord, ...]
    cache_hit_count: int
    parsed_count: int
    load_seconds: float
    include_tests: bool
    refs_cache_path: Path
    fields_cache_path: Path
    calls_cache_path: Path
    _inline_refs: Mapping[str, tuple[ReferenceSiteTuple, ...]] | None = None
    _inline_fields: Mapping[str, tuple[FieldAccessTuple, ...]] | None = None
    _inline_calls: Mapping[str, tuple[CallSiteTuple, ...]] | None = None

    @classmethod
    def load(
        cls,
        root: Path,
        *,
        include_tests: bool = False,
        use_cache: bool = True,
        cache_dir: Path | None = None,
    ) -> RepositoryQueryIndex:
        t0 = time.perf_counter()
        resolved_root = root.resolve()
        active_cache_dir = cache_dir if cache_dir else default_query_index_cache_dir()
        core_path, refs_path, fields_path, calls_path = cls._cache_paths(
            resolved_root,
            include_tests=include_tests,
            cache_dir=active_cache_dir,
        )

        policy = PythonSourcePathPolicy(include_tests=include_tests)
        discovered_paths = PythonSourcePathDiscovery(
            resolved_root,
            source_policy=policy,
        ).paths()

        cached_by_path = (
            _load_core_cache(
                core_path,
                resolved_root=resolved_root,
                include_tests=include_tests,
            )
            if use_cache
            else {}
        )

        # Fast path: stat every discovered file and reuse cached records directly
        # without recomputing `PythonModulePathIdentity.from_path` on warm hits.
        modules: list[QueryModuleRecord] = []
        misses: list[tuple[Path, str, int, int]] = []
        seen_paths: set[str] = set()
        cache_hits = 0

        for path in discovered_paths:
            fpath = path.as_posix()
            if fpath in seen_paths:
                continue
            seen_paths.add(fpath)
            try:
                st = os.stat(fpath)
            except OSError:
                continue
            existing = cached_by_path.get(fpath)
            if existing and existing.matches_stat(st.st_mtime_ns, st.st_size):
                modules.append(existing)
                cache_hits += 1
            else:
                misses.append((path, fpath, st.st_mtime_ns, st.st_size))

        deleted_any = len(cached_by_path) != (cache_hits + len(misses))
        dirty = bool(misses) or deleted_any or not (
            use_cache
            and refs_path.is_file()
            and fields_path.is_file()
            and calls_path.is_file()
        )

        inline_refs: dict[str, tuple[ReferenceSiteTuple, ...]] | None = None
        inline_fields: dict[str, tuple[FieldAccessTuple, ...]] | None = None
        inline_calls: dict[str, tuple[CallSiteTuple, ...]] | None = None
        parsed_count = 0

        if misses or not use_cache or (use_cache and dirty):
            cached_refs: dict[str, tuple[ReferenceSiteTuple, ...]] = (
                _load_shard_cache(
                    refs_path,
                    resolved_root=resolved_root,
                    include_tests=include_tests,
                )
                if use_cache
                else {}
            )
            cached_fields: dict[str, tuple[FieldAccessTuple, ...]] = (
                _load_shard_cache(
                    fields_path,
                    resolved_root=resolved_root,
                    include_tests=include_tests,
                )
                if use_cache
                else {}
            )
            cached_calls: dict[str, tuple[CallSiteTuple, ...]] = (
                _load_shard_cache(
                    calls_path,
                    resolved_root=resolved_root,
                    include_tests=include_tests,
                )
                if use_cache
                else {}
            )

            # If a shard file was missing for previously cached modules, reparse them.
            if (
                use_cache
                and (not cached_refs or not cached_fields or not cached_calls)
                and modules
            ):
                for rec in modules:
                    if (
                        rec.source_path not in cached_refs
                        or rec.source_path not in cached_fields
                        or rec.source_path not in cached_calls
                    ):
                        misses.append(
                            (Path(rec.source_path), rec.source_path, rec.mtime_ns, rec.byte_size)
                        )
                reparsing_paths = {m[1] for m in misses}
                modules = [m for m in modules if m.source_path not in reparsing_paths]
                cache_hits = len(modules)

            if misses:
                import_root = (
                    resolved_root.parent if resolved_root.is_file() else resolved_root
                )
                miss_identities = [
                    (
                        PythonModulePathIdentity.from_path(path, import_root),
                        mtime_ns,
                        byte_size,
                    )
                    for path, _fpath, mtime_ns, byte_size in misses
                ]
                repo_roots = frozenset(
                    [
                        *(m.import_name.split(".", 1)[0] for m in modules),
                        *(
                            ident.import_name.split(".", 1)[0]
                            for ident, _, _ in miss_identities
                        ),
                    ]
                )
                for identity, mtime_ns, byte_size in miss_identities:
                    try:
                        rec, refs, f_accesses, c_sites = _summarize_module(
                            identity,
                            mtime_ns=mtime_ns,
                            byte_size=byte_size,
                            repo_roots=repo_roots,
                        )
                    except SyntaxError:
                        continue
                    modules.append(rec)
                    cached_refs[rec.source_path] = refs
                    cached_fields[rec.source_path] = f_accesses
                    cached_calls[rec.source_path] = c_sites
                    parsed_count += 1

            live_paths = {m.source_path for m in modules}
            pruned_refs = {k: v for k, v in cached_refs.items() if k in live_paths}
            pruned_fields = {k: v for k, v in cached_fields.items() if k in live_paths}
            pruned_calls = {k: v for k, v in cached_calls.items() if k in live_paths}

            if use_cache:
                _write_pickle_atomic(
                    core_path,
                    (
                        _QUERY_CACHE_SCHEMA_VERSION,
                        str(resolved_root),
                        include_tests,
                        tuple(modules),
                    ),
                )
                _write_pickle_atomic(
                    refs_path,
                    (
                        _QUERY_CACHE_SCHEMA_VERSION,
                        str(resolved_root),
                        include_tests,
                        pruned_refs,
                    ),
                )
                _write_pickle_atomic(
                    fields_path,
                    (
                        _QUERY_CACHE_SCHEMA_VERSION,
                        str(resolved_root),
                        include_tests,
                        pruned_fields,
                    ),
                )
                _write_pickle_atomic(
                    calls_path,
                    (
                        _QUERY_CACHE_SCHEMA_VERSION,
                        str(resolved_root),
                        include_tests,
                        pruned_calls,
                    ),
                )
            else:
                inline_refs = pruned_refs
                inline_fields = pruned_fields
                inline_calls = pruned_calls

        return cls(
            root=resolved_root,
            modules=tuple(modules),
            cache_hit_count=cache_hits,
            parsed_count=parsed_count,
            load_seconds=time.perf_counter() - t0,
            include_tests=include_tests,
            refs_cache_path=refs_path,
            fields_cache_path=fields_path,
            calls_cache_path=calls_path,
            _inline_refs=inline_refs,
            _inline_fields=inline_fields,
            _inline_calls=inline_calls,
        )

    @staticmethod
    def _cache_paths(
        resolved_root: Path,
        *,
        include_tests: bool,
        cache_dir: Path,
    ) -> tuple[Path, Path, Path, Path]:
        digest = hashlib.sha256(
            f"{resolved_root}::tests={include_tests}".encode()
        ).hexdigest()[:20]
        prefix = f"v{_QUERY_CACHE_SCHEMA_VERSION}-{digest}"
        return (
            cache_dir / f"{prefix}.core.pkl",
            cache_dir / f"{prefix}.refs.pkl",
            cache_dir / f"{prefix}.fields.pkl",
            cache_dir / f"{prefix}.calls.pkl",
        )

    @cached_property
    def references_by_path(self) -> Mapping[str, tuple[ReferenceSiteTuple, ...]]:
        if self._inline_refs is not None:
            return self._inline_refs
        return _load_shard_cache(
            self.refs_cache_path,
            resolved_root=self.root,
            include_tests=self.include_tests,
        )

    @cached_property
    def field_accesses_by_path(self) -> Mapping[str, tuple[FieldAccessTuple, ...]]:
        if self._inline_fields is not None:
            return self._inline_fields
        return _load_shard_cache(
            self.fields_cache_path,
            resolved_root=self.root,
            include_tests=self.include_tests,
        )

    @cached_property
    def call_sites_by_path(self) -> Mapping[str, tuple[CallSiteTuple, ...]]:
        if self._inline_calls is not None:
            return self._inline_calls
        return _load_shard_cache(
            self.calls_cache_path,
            resolved_root=self.root,
            include_tests=self.include_tests,
        )

    def relpath(self, source_path: str) -> str:
        path = Path(source_path)
        if self.root.is_file():
            if path == self.root:
                return path.name
            try:
                return str(path.relative_to(self.root.parent))
            except ValueError:
                return source_path
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return source_path

    def module_source_path(self, module_name: str) -> str:
        mod = self.modules_by_name.get(module_name)
        return mod.source_path if mod else ""

    @cached_property
    def modules_by_name(self) -> dict[str, QueryModuleRecord]:
        return {m.import_name: m for m in self.modules}

    @cached_property
    def classes_by_fqn(self) -> dict[str, QueryClassRecord]:
        out: dict[str, QueryClassRecord] = {}
        for mod in self.modules:
            for cls_rec in mod.classes:
                out[cls_rec.fqn] = cls_rec
        return out

    @cached_property
    def classes_by_short_name(self) -> dict[str, tuple[QueryClassRecord, ...]]:
        grouped: dict[str, list[QueryClassRecord]] = defaultdict(list)
        for cls_rec in self.classes_by_fqn.values():
            grouped[cls_rec.short_name].append(cls_rec)
        return {k: tuple(v) for k, v in grouped.items()}

    @cached_property
    def symbols_by_fqn(self) -> dict[str, QuerySymbolRecord]:
        out: dict[str, QuerySymbolRecord] = {}
        for mod in self.modules:
            for sym in mod.symbols:
                out[sym.fqn] = sym
        return out

    @cached_property
    def symbols_by_short_name(self) -> dict[str, tuple[QuerySymbolRecord, ...]]:
        grouped: dict[str, list[QuerySymbolRecord]] = defaultdict(list)
        for sym in self.symbols_by_fqn.values():
            grouped[sym.local_qualname].append(sym)
        return {k: tuple(v) for k, v in grouped.items()}

    @cached_property
    def direct_subclasses(self) -> dict[str, tuple[QueryClassRecord, ...]]:
        grouped: dict[str, list[QueryClassRecord]] = defaultdict(list)
        for cls_rec in self.classes_by_fqn.values():
            for base in cls_rec.resolved_bases:
                target = self._resolve_class_fqn(base)
                if target:
                    grouped[target].append(cls_rec)
        return {
            k: tuple(sorted(v, key=lambda c: c.fqn))
            for k, v in grouped.items()
        }

    def _resolve_class_fqn(self, base_ref: str) -> str | None:
        if base_ref in self.classes_by_fqn:
            return base_ref
        tail = base_ref.rsplit(".", 1)[-1]
        candidates = self.classes_by_short_name.get(tail, ())
        if len(candidates) == 1:
            return candidates[0].fqn
        return None

    def find_classes(self, query: str) -> tuple[QueryClassRecord, ...]:
        if query in self.classes_by_fqn:
            return (self.classes_by_fqn[query],)
        by_short = self.classes_by_short_name.get(query)
        if by_short:
            return by_short
        suffix = f".{query}"
        matches = [c for fqn, c in self.classes_by_fqn.items() if fqn.endswith(suffix)]
        return tuple(sorted(matches, key=lambda c: c.fqn))

    def find_symbols(self, query: str) -> tuple[QuerySymbolRecord, ...]:
        if query in self.symbols_by_fqn:
            return (self.symbols_by_fqn[query],)
        by_short = self.symbols_by_short_name.get(query)
        if by_short:
            return by_short
        suffix = f".{query}"
        matches = [s for fqn, s in self.symbols_by_fqn.items() if fqn.endswith(suffix)]
        return tuple(sorted(matches, key=lambda s: s.fqn))

    def find_module(self, query: str) -> QueryModuleRecord | None:
        if query in self.modules_by_name:
            return self.modules_by_name[query]
        normalized = query.removesuffix(".py").replace("/", ".").strip(".")
        if normalized in self.modules_by_name:
            return self.modules_by_name[normalized]
        suffix = f".{normalized}"
        matches = [
            m for name, m in self.modules_by_name.items() if name.endswith(suffix)
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def suggest_classes(self, query: str, *, limit: int = 8) -> tuple[str, ...]:
        candidates: Iterable[str] = (
            self.classes_by_fqn.keys()
            if "." in query
            else self.classes_by_short_name.keys()
        )
        return _suggest_close_names(query, candidates, limit=limit)

    def suggest_symbols(self, query: str, *, limit: int = 8) -> tuple[str, ...]:
        if "." in query:
            cls_part, _member_part = query.rsplit(".", 1)
            cls_hits = self.find_classes(cls_part)
            if cls_hits:
                member_candidates: list[str] = []
                for cls_rec in cls_hits:
                    for anc_fqn in self.c3_mro(cls_rec.fqn):
                        anc = self.classes_by_fqn.get(anc_fqn)
                        if anc:
                            member_candidates.extend(
                                f"{cls_rec.short_name}.{m[0]}" for m in anc.members
                            )
                direct = _suggest_close_names(query, member_candidates, limit=limit)
                if direct:
                    return direct
            return _suggest_close_names(
                query,
                (*self.symbols_by_fqn.keys(), *self.classes_by_fqn.keys()),
                limit=limit,
            )
        candidates: list[str] = list(self.symbols_by_short_name.keys())
        candidates.extend(self.classes_by_short_name.keys())
        for cls_rec in self.classes_by_fqn.values():
            candidates.extend(m[0] for m in cls_rec.members)
        return _suggest_close_names(query, candidates, limit=limit)

    def suggest_modules(self, query: str, *, limit: int = 8) -> tuple[str, ...]:
        normalized = query.removesuffix(".py").replace("/", ".").strip(".")
        return _suggest_close_names(
            normalized or query, self.modules_by_name.keys(), limit=limit
        )

    def c3_mro(self, fqn: str) -> tuple[str, ...]:
        """Compute static C3 MRO for one indexed class."""

        memo: dict[str, tuple[str, ...]] = {}
        visiting: set[str] = set()

        def _linearize(cur: str) -> tuple[str, ...]:
            if cur in memo:
                return memo[cur]
            if cur in visiting:
                return (cur,)
            cls_rec = self.classes_by_fqn.get(cur)
            if not cls_rec:
                return (cur,)
            visiting.add(cur)
            base_keys: list[str] = []
            for raw, resolved in zip(cls_rec.raw_bases, cls_rec.resolved_bases):
                resolved_target = self._resolve_class_fqn(resolved)
                base_keys.append(resolved_target if resolved_target else raw)
            if not base_keys:
                out = (cur,)
            else:
                parent_mros = [list(_linearize(b)) for b in base_keys]
                merged = _c3_merge([*parent_mros, list(base_keys)])
                if merged:
                    out = (cur, *merged)
                else:
                    seen: set[str] = {cur}
                    fallback: list[str] = [cur]
                    for pm in parent_mros:
                        for item in pm:
                            if item not in seen:
                                seen.add(item)
                                fallback.append(item)
                    out = tuple(fallback)
            visiting.remove(cur)
            memo[cur] = out
            return out

        return _linearize(fqn)

    def all_subclasses(self, fqn: str) -> tuple[QueryClassRecord, ...]:
        seen: set[str] = set()
        queue: deque[str] = deque([fqn])
        result: list[QueryClassRecord] = []
        while queue:
            cur = queue.popleft()
            for sub in self.direct_subclasses.get(cur, ()):
                if sub.fqn not in seen:
                    seen.add(sub.fqn)
                    result.append(sub)
                    queue.append(sub.fqn)
        return tuple(sorted(result, key=lambda c: c.fqn))

    def internal_graph(
        self,
        *,
        include_local: bool = False,
    ) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
        """Return `(upstream_by_mod, downstream_by_mod)` across internal modules."""

        known = set(self.modules_by_name)
        upstream: dict[str, set[str]] = {m: set() for m in known}
        downstream: dict[str, set[str]] = {m: set() for m in known}
        for mod in self.modules:
            targets = (
                mod.all_internal_imports if include_local else mod.internal_imports
            )
            for tgt in targets:
                if tgt in known and tgt != mod.import_name:
                    upstream[mod.import_name].add(tgt)
                    downstream[tgt].add(mod.import_name)
                else:
                    parent = tgt.rsplit(".", 1)[0] if "." in tgt else ""
                    if parent in known and parent != mod.import_name:
                        upstream[mod.import_name].add(parent)
                        downstream[parent].add(mod.import_name)
        return (
            {k: tuple(sorted(v)) for k, v in upstream.items()},
            {k: tuple(sorted(v)) for k, v in downstream.items()},
        )

    def shortest_internal_paths(
        self,
        start: str,
        *,
        include_local: bool = False,
    ) -> dict[str, tuple[str, ...]]:
        upstream, _ = self.internal_graph(include_local=include_local)
        paths: dict[str, tuple[str, ...]] = {start: (start,)}
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            cur_path = paths[cur]
            for nxt in upstream.get(cur, ()):
                if nxt not in paths:
                    paths[nxt] = (*cur_path, nxt)
                    queue.append(nxt)
        return paths

    @cached_property
    def _reexport_aliases_by_target(self) -> dict[str, tuple[str, ...]]:
        """Reverse re-export edges across top-level `from X import Y` imports."""

        reexports: dict[str, set[str]] = defaultdict(set)
        for mod in self.modules:
            mod_prefix = f"{mod.import_name}."
            for imported_mod, imported_names, _lineno, top_level in mod.import_edges:
                if not top_level or not imported_names:
                    continue
                for name in imported_names:
                    if name == "*":
                        continue
                    origin = f"{imported_mod}.{name}"
                    alias = f"{mod_prefix}{name}"
                    if alias != origin:
                        reexports[origin].add(alias)
        return {
            origin: tuple(sorted(aliases)) for origin, aliases in reexports.items()
        }

    def _reexport_fqns_for(self, symbol_fqn: str) -> tuple[str, ...]:
        """`symbol_fqn` plus every transitive module re-export alias pointing to it."""

        def _expand(seed: str) -> set[str]:
            seen: set[str] = {seed}
            queue: deque[str] = deque([seed])
            reexports = self._reexport_aliases_by_target
            while queue:
                cur = queue.popleft()
                for alias in reexports.get(cur, ()):
                    if alias not in seen:
                        seen.add(alias)
                        queue.append(alias)
            return seen

        all_fqns = _expand(symbol_fqn)
        sym = self.symbols_by_fqn.get(symbol_fqn)
        if sym is not None and "." in sym.local_qualname:
            outer_name, nested_tail = sym.local_qualname.split(".", 1)
            outer_fqn = f"{sym.owner_module}.{outer_name}"
            for outer_alias in _expand(outer_fqn):
                all_fqns.add(f"{outer_alias}.{nested_tail}")
        return tuple(sorted(all_fqns))

    def references_to(
        self,
        symbol_fqn: str,
        *,
        short_name: str,
    ) -> tuple[tuple[str, int, str, str, str], ...]:
        """Return `(source_path, line, scope, role, expr)` matching `symbol_fqn`
        directly or via any top-level module re-export."""

        target_fqns = self._reexport_fqns_for(symbol_fqn)
        target_fqn_set = frozenset(target_fqns)
        target_prefixes = tuple(f"{fqn}." for fqn in target_fqns)
        refs_by_path = self.references_by_path
        seen: set[tuple[str, int, str, str, str]] = set()
        out: list[tuple[str, int, str, str, str]] = []
        for mod in self.modules:
            for target, lineno, scope, role, expr in refs_by_path.get(
                mod.source_path, ()
            ):
                if (
                    target in target_fqn_set
                    or target.startswith(target_prefixes)
                    or (short_name and target == short_name)
                ):
                    entry = (mod.source_path, lineno, scope, role, expr)
                    if entry not in seen:
                        seen.add(entry)
                        out.append(entry)
        out.sort(key=lambda item: (item[0], item[1], item[3]))
        return tuple(out)


class QueryVerb(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of interactive `nra query` subcommands."""

    __registry_key__: ClassVar[str] = "verb_name"
    verb_name: ClassVar[str]
    help_text: ClassVar[str]

    @classmethod
    @abstractmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None: ...

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        return Path(args.root)

    @classmethod
    @abstractmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult: ...


class MroQueryVerb(QueryVerb):
    verb_name = "mro"
    help_text = "C3 MRO, method override table, MRO dataclass fields, and subclasses"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Class name or dotted qualname")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--method",
            default="",
            help="Filter override table to one method/attribute name",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        matches = index.find_classes(args.target)
        if not matches:
            return QueryResult.not_found(
                "class",
                args.target,
                index.root,
                suggestions=index.suggest_classes(args.target),
            )
        if len(matches) > 1:
            lines = [f"Multiple classes match {args.target!r}; qualify with module:"]
            for m in matches:
                loc = f"{index.relpath(index.module_source_path(m.owner_module))}:{m.start_line}"
                lines.append(f"  {m.fqn}  ({loc})")
            return QueryResult(
                text="\n".join(lines),
                json_payload={
                    "ambiguous": [
                        {
                            "fqn": m.fqn,
                            "file": index.relpath(
                                index.module_source_path(m.owner_module)
                            ),
                            "line": m.start_line,
                        }
                        for m in matches
                    ]
                },
                exit_code=2,
            )

        target = matches[0]
        mro = index.c3_mro(target.fqn)
        subclasses = index.all_subclasses(target.fqn)

        method_owners: dict[str, list[tuple[str, ClassMemberTuple, str]]] = defaultdict(
            list
        )
        mro_fields: list[tuple[str, DataclassFieldTuple]] = []
        seen_field_names: set[str] = set()
        for anc_fqn in mro:
            anc = index.classes_by_fqn.get(anc_fqn)
            if not anc:
                continue
            anc_file = index.relpath(index.module_source_path(anc.owner_module))
            for member in anc.members:
                method_owners[member[0]].append((anc.fqn, member, anc_file))
            for dc_field in anc.dataclass_fields:
                if dc_field[0] not in seen_field_names:
                    seen_field_names.add(dc_field[0])
                    mro_fields.append((anc.fqn, dc_field))

        tags: list[str] = []
        if target.is_dataclass_class:
            dc_tag = "dataclass(frozen)" if target.is_frozen else "dataclass"
            tags.append(dc_tag)
        if target.is_nominal_family:
            tags.append("family")
        if target.is_abstract:
            tags.append("ABC")
        tag_str = f" [{' '.join(tags)}]" if tags else ""

        target_file = index.relpath(index.module_source_path(target.owner_module))
        lines = [
            f"CLASS {target.fqn}{tag_str}",
            f"  loc: {target_file}:{target.start_line}-{target.stop_line}",
        ]
        if target.doc_summary:
            lines.append(f"  doc: {target.doc_summary}")
        if target.decorator_names:
            lines.append(
                f"  decorators: {', '.join('@' + d for d in target.decorator_names)}"
            )
        lines.append(f"  mro ({len(mro)}):")
        for idx, anc_fqn in enumerate(mro):
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc:
                anc_loc = f"{index.relpath(index.module_source_path(anc.owner_module))}:{anc.start_line}"
                lines.append(f"    {idx}. {anc_fqn}  ({anc_loc})")
            else:
                lines.append(f"    {idx}. {anc_fqn}  [external]")

        if mro_fields:
            lines.append(f"  mro fields ({len(mro_fields)}):")
            for owner_fqn, (fname, ftype, fdefault) in mro_fields:
                owner_short = owner_fqn.rsplit(".", 1)[-1]
                default_part = f" = {fdefault}" if fdefault else ""
                lines.append(
                    f"    {fname}: {ftype}{default_part}  <- {owner_short}"
                )

        filter_method = args.method
        selected_names = (
            [filter_method]
            if filter_method
            else sorted(
                name
                for name, entries in method_owners.items()
                if entries[0][1][5]
            )
        )
        if selected_names:
            lines.append(f"  methods / overrides ({len(selected_names)}):")
            for name in selected_names:
                entries = method_owners.get(name, [])
                if not entries:
                    lines.append(f"    {name}: <not found in MRO>")
                    continue
                winner_fqn, winner_member, winner_file = entries[0]
                winner_short = winner_fqn.rsplit(".", 1)[-1]
                abs_flag = " [abstract]" if winner_member[4] else ""
                chain = ""
                if len(entries) > 1:
                    overridden = ", ".join(e[0].rsplit(".", 1)[-1] for e in entries[1:])
                    chain = f"  overrides: {overridden}"
                lines.append(
                    f"    {name} -> {winner_short} ({winner_file}:{winner_member[2]}){abs_flag}{chain}"
                )

        if subclasses:
            lines.append(f"  subclasses ({len(subclasses)}):")
            for sub in subclasses[:40]:
                sub_loc = f"{index.relpath(index.module_source_path(sub.owner_module))}:{sub.start_line}"
                lines.append(f"    {sub.fqn}  ({sub_loc})")
            if len(subclasses) > 40:
                lines.append(f"    ... +{len(subclasses) - 40} more")

        payload: dict[str, object] = {
            "fqn": target.fqn,
            "file": target_file,
            "line": target.start_line,
            "end_line": target.stop_line,
            "mro": list(mro),
            "fields": [
                {
                    "name": f[0],
                    "type": f[1],
                    "default": f[2],
                    "owner": owner,
                }
                for owner, f in mro_fields
            ],
            "methods": {
                name: [
                    {
                        "owner": o,
                        "kind": m[1],
                        "line": m[2],
                        "file": mf,
                        "abstract": m[4],
                        "signature": m[3],
                    }
                    for o, m, mf in method_owners.get(name, [])
                ]
                for name in selected_names
            },
            "subclasses": [
                {
                    "fqn": s.fqn,
                    "file": index.relpath(index.module_source_path(s.owner_module)),
                    "line": s.start_line,
                }
                for s in subclasses
            ],
        }
        return QueryResult(text="\n".join(lines), json_payload=payload)


class SymbolQueryVerb(QueryVerb):
    verb_name = "symbol"
    help_text = "Declaration location, signature, lexical deps, callers, and optional source"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help="Symbol name, bare method/member name, Module.Symbol, or Class.method",
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--source",
            action="store_true",
            help="Print the declaration's exact source lines",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max caller/reference sites to print (default: 40)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        matches = index.find_symbols(args.target)
        if not matches:
            return cls._execute_method_fallback(index, args)
        if len(matches) > 1:
            lines = [f"Multiple symbols match {args.target!r}; qualify with module:"]
            for m in matches:
                loc = f"{index.relpath(index.module_source_path(m.owner_module))}:{m.start_line}"
                lines.append(f"  {m.fqn}  [{m.decl_kind}]  ({loc})")
            return QueryResult(
                text="\n".join(lines),
                json_payload={
                    "ambiguous": [
                        {
                            "fqn": m.fqn,
                            "kind": m.decl_kind,
                            "file": index.relpath(
                                index.module_source_path(m.owner_module)
                            ),
                            "line": m.start_line,
                        }
                        for m in matches
                    ]
                },
                exit_code=2,
            )

        sym = matches[0]
        mod_path = index.module_source_path(sym.owner_module)
        rel_file = index.relpath(mod_path)
        refs = index.references_to(sym.fqn, short_name=sym.local_qualname)
        by_role: dict[str, list[tuple[str, int, str, str, str]]] = defaultdict(list)
        for ref in refs:
            by_role[ref[3]].append(ref)

        lines = [
            f"SYMBOL {sym.fqn} [{sym.decl_kind}]",
            f"  loc: {rel_file}:{sym.start_line}-{sym.stop_line} ({sym.stop_line - sym.start_line + 1} lines)",
            f"  sig: {sym.call_sig}",
        ]
        if sym.doc_summary:
            lines.append(f"  doc: {sym.doc_summary}")
        if sym.decorator_names:
            lines.append(
                f"  decorators: {', '.join('@' + d for d in sym.decorator_names)}"
            )
        if sym.free_names:
            shown_deps = ", ".join(sym.free_names[:24])
            extra = (
                f" (+{len(sym.free_names) - 24} more)"
                if len(sym.free_names) > 24
                else ""
            )
            lines.append(f"  free refs ({len(sym.free_names)}): {shown_deps}{extra}")

        lines.append(f"  references ({len(refs)} total):")
        shown = 0
        for role in ("call", "base", "type_test", "reference"):
            role_refs = by_role.get(role, [])
            if not role_refs:
                continue
            lines.append(f"    [{role}] ({len(role_refs)}):")
            for r_file, r_line, r_scope, _r_role, r_expr in role_refs:
                if shown >= args.limit:
                    break
                lines.append(
                    f"      {index.relpath(r_file)}:{r_line}  in {r_scope}  :: {r_expr}"
                )
                shown += 1
            if shown >= args.limit:
                break
        if len(refs) > shown:
            lines.append(
                f"    ... +{len(refs) - shown} more (pass --limit N to expand)"
            )

        source_snippet = ""
        if args.source and mod_path:
            raw_lines = Path(mod_path).read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            start = max(sym.start_line - 1, 0)
            stop = min(sym.stop_line, len(raw_lines))
            numbered = [
                f"{ln:5d} | {raw_lines[ln - 1]}" for ln in range(start + 1, stop + 1)
            ]
            source_snippet = "\n".join(numbered)
            lines.append("  source:")
            lines.extend(f"  {line}" for line in numbered)

        payload: dict[str, object] = {
            "fqn": sym.fqn,
            "kind": sym.decl_kind,
            "file": rel_file,
            "line": sym.start_line,
            "end_line": sym.stop_line,
            "signature": sym.call_sig,
            "free_refs": list(sym.free_names),
            "references": [
                {
                    "file": index.relpath(r[0]),
                    "line": r[1],
                    "scope": r[2],
                    "role": r[3],
                    "expr": r[4],
                }
                for r in refs
            ],
        }
        if args.source:
            payload["source"] = source_snippet
        return QueryResult(text="\n".join(lines), json_payload=payload)

    @staticmethod
    def _member_source_span(
        source_text: str,
        member_line: int,
    ) -> tuple[int, int]:
        tree = ast.parse(source_text)
        for node in ast.walk(tree):
            match node:
                case (
                    ast.FunctionDef(lineno=lineno, end_lineno=end_lineno, decorator_list=decorators)
                    | ast.AsyncFunctionDef(lineno=lineno, end_lineno=end_lineno, decorator_list=decorators)
                ) if lineno == member_line:
                    start = min((d.lineno for d in decorators), default=lineno)
                    return start, end_lineno or lineno
                case (
                    ast.Assign(lineno=lineno, end_lineno=end_lineno)
                    | ast.AnnAssign(lineno=lineno, end_lineno=end_lineno)
                ) if lineno == member_line:
                    return lineno, end_lineno or lineno
        return member_line, member_line

    @classmethod
    def _render_member_result(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        requested_cls: QueryClassRecord,
        owner_cls: QueryClassRecord,
        member_row: ClassMemberTuple,
    ) -> QueryResult:
        m_name, m_kind, m_line, m_sig, _m_abs, _m_call = member_row
        mod_path = index.module_source_path(owner_cls.owner_module)
        cls_file = index.relpath(mod_path)
        refs = index.references_to(
            f"{owner_cls.fqn}.{m_name}",
            short_name="",
        )
        if requested_cls.fqn != owner_cls.fqn:
            req_refs = index.references_to(
                f"{requested_cls.fqn}.{m_name}",
                short_name="",
            )
            seen_refs = set(refs)
            refs = tuple((*refs, *(r for r in req_refs if r not in seen_refs)))
        direct_keys = {(r[0], r[1]) for r in refs}
        attr_refs: list[tuple[str, int, str, str, str]] = []
        fields_by_path = index.field_accesses_by_path
        for mod in index.modules:
            for fname, lineno, scope, mode, owner_hint, _loop_depth in fields_by_path.get(
                mod.source_path, ()
            ):
                if (
                    fname == m_name
                    and mode != "declare"
                    and (mod.source_path, lineno) not in direct_keys
                ):
                    attr_refs.append(
                        (mod.source_path, lineno, scope, mode, owner_hint)
                    )
        attr_refs.sort(key=lambda item: (item[0], item[1]))

        header = f"MEMBER {owner_cls.fqn}.{m_name} [{m_kind}]"
        if requested_cls.fqn != owner_cls.fqn:
            header = f"{header} (inherited by {requested_cls.fqn})"
        end_line = m_line
        source_snippet = ""
        if args.source and mod_path:
            raw_text = Path(mod_path).read_text(
                encoding="utf-8", errors="replace"
            )
            start_line, end_line = cls._member_source_span(raw_text, m_line)
            raw_lines = raw_text.splitlines()
            start = max(start_line - 1, 0)
            stop = min(end_line, len(raw_lines))
            numbered = [
                f"{ln:5d} | {raw_lines[ln - 1]}"
                for ln in range(start + 1, stop + 1)
            ]
            source_snippet = "\n".join(numbered)
            loc_str = (
                f"{cls_file}:{start_line}-{end_line} "
                f"({end_line - start_line + 1} lines)"
            )
        else:
            loc_str = f"{cls_file}:{m_line}"

        lines = [
            header,
            f"  loc: {loc_str}",
            f"  sig: {m_sig}",
            f"  direct qualified refs ({len(refs)}):",
        ]
        for r in refs[: args.limit]:
            lines.append(
                f"    {index.relpath(r[0])}:{r[1]}  in {r[2]}  :: {r[4]}"
            )
        if len(refs) > args.limit:
            lines.append(
                f"    ... +{len(refs) - args.limit} more (pass --limit N to expand)"
            )
        lines.append(f"  attribute refs across repo ({len(attr_refs)}):")
        for a_path, a_line, a_scope, a_mode, a_owner in attr_refs[: args.limit]:
            lines.append(
                f"    {index.relpath(a_path)}:{a_line}  in {a_scope}  "
                f"({a_owner}.{m_name}) [{a_mode}]"
            )
        if len(attr_refs) > args.limit:
            lines.append(
                f"    ... +{len(attr_refs) - args.limit} more (pass --limit N to expand)"
            )
        if args.source and source_snippet:
            lines.append("  source:")
            lines.extend(f"  {line}" for line in source_snippet.splitlines())

        payload: dict[str, object] = {
            "fqn": f"{owner_cls.fqn}.{m_name}",
            "kind": m_kind,
            "file": cls_file,
            "line": m_line,
            "end_line": end_line,
            "signature": m_sig,
            "references": [
                {
                    "file": index.relpath(r[0]),
                    "line": r[1],
                    "scope": r[2],
                    "role": r[3],
                    "expr": r[4],
                }
                for r in refs
            ],
            "attribute_references": [
                {
                    "file": index.relpath(a[0]),
                    "line": a[1],
                    "scope": a[2],
                    "mode": a[3],
                    "owner_hint": a[4],
                }
                for a in attr_refs
            ],
        }
        if requested_cls.fqn != owner_cls.fqn:
            payload["inherited_by"] = requested_cls.fqn
        if args.source:
            payload["source"] = source_snippet
        return QueryResult(text="\n".join(lines), json_payload=payload)

    @staticmethod
    def _resolve_mro_member(
        index: RepositoryQueryIndex,
        requested_cls: QueryClassRecord,
        member_name: str,
    ) -> tuple[QueryClassRecord, ClassMemberTuple] | None:
        for mro_fqn in index.c3_mro(requested_cls.fqn):
            mro_cls = index.classes_by_fqn.get(mro_fqn)
            if mro_cls is None:
                continue
            for entry in mro_cls.members:
                if entry[0] == member_name:
                    return mro_cls, entry
        return None

    @staticmethod
    def _ambiguous_members_result(
        index: RepositoryQueryIndex,
        target: str,
        matches: Sequence[tuple[QueryClassRecord, ClassMemberTuple]],
    ) -> QueryResult:
        lines = [f"Multiple class members match {target!r}; qualify with Class.member:"]
        ambiguous_items: list[dict[str, object]] = []
        for owner_cls, member_row in matches:
            m_name, m_kind, m_line, _m_sig, _m_abs, _m_call = member_row
            rel_file = index.relpath(index.module_source_path(owner_cls.owner_module))
            fqn = f"{owner_cls.fqn}.{m_name}"
            lines.append(f"  {fqn}  [{m_kind}]  ({rel_file}:{m_line})")
            ambiguous_items.append(
                {
                    "fqn": fqn,
                    "kind": m_kind,
                    "file": rel_file,
                    "line": m_line,
                }
            )
        return QueryResult(
            text="\n".join(lines),
            json_payload={"ambiguous": ambiguous_items},
            exit_code=2,
        )

    @classmethod
    def _execute_method_fallback(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        if "." in args.target:
            cls_query, method_name = args.target.rsplit(".", 1)
            cls_matches = index.find_classes(cls_query)
            resolved: list[tuple[QueryClassRecord, QueryClassRecord, ClassMemberTuple]] = []
            seen_owners: set[tuple[str, str]] = set()
            for requested_cls in cls_matches:
                hit = cls._resolve_mro_member(index, requested_cls, method_name)
                if hit is None:
                    continue
                owner_cls, member_row = hit
                key = (owner_cls.fqn, member_row[0])
                if key not in seen_owners:
                    seen_owners.add(key)
                    resolved.append((requested_cls, owner_cls, member_row))
            if len(resolved) == 1:
                requested_cls, owner_cls, member_row = resolved[0]
                return cls._render_member_result(
                    index, args, requested_cls, owner_cls, member_row
                )
            if len(resolved) > 1:
                return cls._ambiguous_members_result(
                    index,
                    args.target,
                    [(owner_cls, member_row) for _req, owner_cls, member_row in resolved],
                )
            return QueryResult.not_found(
                "symbol",
                args.target,
                index.root,
                suggestions=index.suggest_symbols(args.target),
            )

        member_name = args.target
        direct_matches: list[tuple[QueryClassRecord, ClassMemberTuple]] = []
        for owner_cls in sorted(
            index.classes_by_fqn.values(), key=lambda c: c.fqn
        ):
            for entry in owner_cls.members:
                if entry[0] == member_name:
                    direct_matches.append((owner_cls, entry))
                    break
        if len(direct_matches) == 1:
            owner_cls, member_row = direct_matches[0]
            return cls._render_member_result(
                index, args, owner_cls, owner_cls, member_row
            )
        if len(direct_matches) > 1:
            return cls._ambiguous_members_result(index, args.target, direct_matches)
        return QueryResult.not_found(
            "symbol",
            args.target,
            index.root,
            suggestions=index.suggest_symbols(args.target),
        )


class DepsQueryVerb(QueryVerb):
    verb_name = "deps"
    help_text = "Direct/transitive upstream and downstream module dependencies & cycles"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or path")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports in addition to top-level imports",
        )
        parser.add_argument(
            "--transitive",
            action="store_true",
            help="List full transitive upstream closure",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        upstream, downstream = index.internal_graph(include_local=args.include_local)
        direct_up = upstream.get(mod.import_name, ())
        direct_down = downstream.get(mod.import_name, ())
        paths = index.shortest_internal_paths(
            mod.import_name,
            include_local=args.include_local,
        )
        transitive_up = sorted(k for k in paths if k != mod.import_name)

        sccs = _tarjan_sccs(list(upstream.keys()), upstream)
        cycle_scc: tuple[str, ...] = ()
        for scc in sccs:
            if mod.import_name in scc and len(scc) > 1:
                cycle_scc = scc
                break

        rel_file = index.relpath(mod.source_path)
        lines = [
            f"MODULE {mod.import_name} ({rel_file})",
            f"  direct upstream ({len(direct_up)}): {', '.join(direct_up) if direct_up else '(none)'}",
            f"  direct downstream ({len(direct_down)}): {', '.join(direct_down[:20]) if direct_down else '(none)'}"
            + (f" (+{len(direct_down) - 20} more)" if len(direct_down) > 20 else ""),
            f"  transitive upstream: {len(transitive_up)} modules",
            f"  direct external roots ({len(mod.external_roots)}): {', '.join(mod.external_roots) if mod.external_roots else '(none)'}",
        ]
        cut_edges: tuple[CycleCutEdge, ...] = ()
        if cycle_scc:
            lines.append(
                f"  CYCLE SCC ({len(cycle_scc)} modules): {', '.join(cycle_scc)}"
            )
            scc_set = frozenset(cycle_scc)
            scc_adj = {m: frozenset(upstream.get(m, ())) for m in cycle_scc}
            scc_edge_imports_mut: dict[tuple[str, str], list[TopLevelImportEdge]] = defaultdict(list)
            scc_aliases: dict[str, frozenset[str]] = {}
            scc_markers: dict[str, frozenset[str]] = {}
            by_name = index.modules_by_name
            for m_name in cycle_scc:
                rec = by_name.get(m_name)
                if rec is None:
                    continue
                if rec.type_aliases:
                    scc_aliases[m_name] = frozenset(rec.type_aliases)
                if rec.marker_classes:
                    scc_markers[m_name] = frozenset(rec.marker_classes)
                for target, imported_names, lineno, is_top_level in rec.import_edges:
                    if not args.include_local and not is_top_level:
                        continue
                    if target in scc_set and target != m_name:
                        scc_edge_imports_mut[(m_name, target)].append(
                            TopLevelImportEdge(
                                target=target,
                                lineno=lineno,
                                members=imported_names,
                                is_import_from=bool(imported_names),
                            )
                        )
            cut_edges = rank_scc_cut_edges(
                scc_modules=cycle_scc,
                adj=scc_adj,
                edge_imports={
                    pair: tuple(items) for pair, items in scc_edge_imports_mut.items()
                },
                type_aliases_by_module=scc_aliases,
                marker_classes_by_module=scc_markers,
                limit=5,
            )
            if cut_edges:
                lines.append(f"  cheapest cut edges ({len(cut_edges)}):")
                for edge in cut_edges:
                    lines.append(f"    {edge.format_prescription()}")
        else:
            lines.append("  cycle scc: acyclic")

        if args.transitive and transitive_up:
            lines.append("  transitive upstream paths:")
            for target_mod in transitive_up:
                lines.append(f"    {' -> '.join(paths[target_mod])}")

        payload: dict[str, object] = {
            "module": mod.import_name,
            "file": rel_file,
            "direct_upstream": list(direct_up),
            "direct_downstream": list(direct_down),
            "transitive_upstream": transitive_up,
            "direct_external_roots": list(mod.external_roots),
            "cycle_scc": list(cycle_scc),
            "cheapest_cut_edges": [edge.to_json_dict() for edge in cut_edges],
        }
        return QueryResult(text="\n".join(lines), json_payload=payload)


class ExternalDepsQueryVerb(QueryVerb):
    verb_name = "external-deps"
    help_text = "Transitive third-party package roots and shortest import chains"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help="Module to inspect (omit when using --pkg for reverse lookup)",
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--pkg",
            default="",
            help="Filter to one third-party root (or reverse-find every importer across the repo)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports as well as top-level imports",
        )

    @classmethod
    def _target_is_root_override(cls, args: argparse.Namespace) -> bool:
        if not args.pkg or not args.target:
            return False
        if args.root != ".":
            return False
        return Path(args.target).is_dir()

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        if cls._target_is_root_override(args):
            return Path(args.target)
        return Path(args.root)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        if args.pkg and (not args.target or cls._target_is_root_override(args)):
            return cls._reverse_pkg_lookup(index, args)

        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        paths = index.shortest_internal_paths(
            mod.import_name,
            include_local=args.include_local,
        )
        pkg_chains: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for reachable_mod, chain in paths.items():
            rec = index.modules_by_name.get(reachable_mod)
            if not rec:
                continue
            roots = rec.all_external_roots if args.include_local else rec.external_roots
            for ext in roots:
                if args.pkg and ext != args.pkg:
                    continue
                pkg_chains[ext].append(chain)

        sorted_pkgs = sorted(pkg_chains)
        lines = [
            f"EXTERNAL DEPS {mod.import_name} ({index.relpath(mod.source_path)})",
            f"  reachable internal modules: {len(paths)}",
            f"  transitive external roots ({len(sorted_pkgs)}): {', '.join(sorted_pkgs) if sorted_pkgs else '(none)'}",
        ]
        chains_json: dict[str, list[list[str]]] = {}
        for pkg in sorted_pkgs:
            chains = sorted(pkg_chains[pkg], key=lambda c: (len(c), c))
            shortest = chains[0]
            lines.append(
                f"  {pkg}  (via {len(chains)} module(s); shortest={len(shortest) - 1} hop(s)): {' -> '.join(shortest)}"
            )
            chains_json[pkg] = [list(c) for c in chains[:10]]

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "module": mod.import_name,
                "reachable_internal_count": len(paths),
                "external_roots": sorted_pkgs,
                "chains": chains_json,
            },
        )

    @classmethod
    def _reverse_pkg_lookup(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        pkg = args.pkg
        direct_importers: list[tuple[str, str, int, bool]] = []
        for mod in index.modules:
            for target_mod, _names, lineno, is_top_level in mod.import_edges:
                if not args.include_local and not is_top_level:
                    continue
                if target_mod.split(".", 1)[0] == pkg:
                    direct_importers.append(
                        (
                            mod.import_name,
                            index.relpath(mod.source_path),
                            lineno,
                            is_top_level,
                        )
                    )
                    break

        _, downstream = index.internal_graph(include_local=args.include_local)
        tainted: set[str] = {m[0] for m in direct_importers}
        queue: deque[str] = deque(tainted)
        while queue:
            cur = queue.popleft()
            for dep in downstream.get(cur, ()):
                if dep not in tainted:
                    tainted.add(dep)
                    queue.append(dep)

        direct_importers.sort()
        lines = [
            f"EXTERNAL PACKAGE {pkg!r} in {index.root}",
            f"  direct importers ({len(direct_importers)}), transitive dependents ({len(tainted)}):",
        ]
        for mod_name, rel_file, lineno, is_top in direct_importers:
            scope_tag = "top-level" if is_top else "local"
            lines.append(f"    {mod_name}  ({rel_file}:{lineno})  [{scope_tag}]")

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "package": pkg,
                "direct_importers": [
                    {
                        "module": m[0],
                        "file": m[1],
                        "line": m[2],
                        "top_level": m[3],
                    }
                    for m in direct_importers
                ],
                "transitive_dependent_count": len(tainted),
            },
        )


class FieldQueryVerb(QueryVerb):
    verb_name = "field"
    help_text = "Cross-repo declarations, writes, and reads for one attribute/field name"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Attribute or field name")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict results to relative file/directory prefix (repeatable)",
        )
        parser.add_argument(
            "--in-loop",
            action="store_true",
            help="Only show accesses inside for/async for/while/comprehension loops",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=30,
            help="Max sites per category (declare/write/read) to print (default: 30; 0=all)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        field_name = args.target
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)
        by_mode: dict[str, list[tuple[str, int, str, str, int]]] = defaultdict(list)

        fields_by_path = index.field_accesses_by_path
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if not _matches_subtrees(rel_path, subtrees):
                continue
            for fname, lineno, scope, mode, owner_hint, loop_depth in fields_by_path.get(
                mod.source_path, ()
            ):
                if fname != field_name:
                    continue
                if in_loop_only and loop_depth <= 0:
                    continue
                by_mode[mode].append((mod.source_path, lineno, scope, owner_hint, loop_depth))

        categories = tuple(
            (label, sorted(by_mode.get(label, ()), key=lambda s: (s[0], s[1])))
            for label in ("declare", "write", "read")
        )
        summary_counts = ", ".join(f"{len(sites)} {label}" for label, sites in categories)
        total = sum(len(sites) for _label, sites in categories)
        lines = [f"FIELD {field_name!r} in {index.root} ({total} sites: {summary_counts})"]
        counts_json: dict[str, int] = {}
        sites_json: dict[str, list[dict[str, object]]] = {}
        limit = args.limit
        for label, sites in categories:
            counts_json[label] = len(sites)
            sites_json[label] = [
                {
                    "file": index.relpath(s[0]),
                    "line": s[1],
                    "scope": s[2],
                    "owner_hint": s[3],
                    "loop_depth": s[4],
                }
                for s in sites
            ]
            if not sites:
                continue
            lines.append(f"  [{label}] ({len(sites)}):")
            shown = sites if limit <= 0 else sites[:limit]
            for s_path, s_line, s_scope, s_owner, s_loop in shown:
                loop_tag = f" [loop={s_loop}]" if s_loop > 0 else ""
                lines.append(
                    f"    {index.relpath(s_path)}:{s_line}  in {s_scope}  "
                    f"({s_owner}.{field_name}){loop_tag}"
                )
            if limit > 0 and len(sites) > limit:
                lines.append(f"    ... +{len(sites) - limit} more")

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "field": field_name,
                "in_subtrees": list(subtrees),
                "in_loop_only": in_loop_only,
                "counts": counts_json,
                "sites": sites_json,
            },
        )


class CallsQueryVerb(QueryVerb):
    verb_name = "calls"
    help_text = (
        "Cross-repo call sites (including external/tensor methods) & dotted attribute "
        "probes with loop-depth ranking"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help=(
                "Comma-separated call/method names or dotted attribute probes "
                "(e.g. item,tolist,nonzero,cpu or config.hidden_size,config.num_hidden_layers)"
            ),
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict results to relative file/directory prefix (repeatable)",
        )
        parser.add_argument(
            "--in-loop",
            action="store_true",
            help="Only show sites inside for/async for/while/comprehension loops",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=80,
            help="Max matching sites to print (default: 80; 0=all)",
        )

    @staticmethod
    def _matches_dotted(full_chain: str, token: str) -> bool:
        return full_chain == token or full_chain.endswith(f".{token}")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        targets = tuple(
            dict.fromkeys(part.strip() for part in args.target.split(",") if part.strip())
        )
        if not targets:
            return QueryResult.not_found("call target", args.target, index.root)

        bare_targets = frozenset(tok for tok in targets if "." not in tok)
        dotted_targets = tuple(tok for tok in targets if "." in tok)
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)

        hits: list[tuple[str, int, str, str, str, int, str]] = []
        called_dotted_keys: set[tuple[str, int, str]] = set()
        calls_by_path = index.call_sites_by_path
        fields_by_path = index.field_accesses_by_path if dotted_targets else {}

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if not _matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, callee_dotted, lineno, scope, loop_depth, expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if in_loop_only and loop_depth <= 0:
                    continue
                matched_target = ""
                if callee_leaf in bare_targets:
                    matched_target = callee_leaf
                else:
                    for tok in dotted_targets:
                        if cls._matches_dotted(callee_dotted, tok):
                            matched_target = tok
                            called_dotted_keys.add((rel_path, lineno, callee_dotted))
                            break
                if matched_target:
                    hits.append(
                        (rel_path, lineno, scope, matched_target, "call", loop_depth, expr)
                    )

            if dotted_targets:
                for fname, lineno, scope, mode, owner_hint, loop_depth in fields_by_path.get(
                    mod.source_path, ()
                ):
                    if mode == "declare":
                        continue
                    if in_loop_only and loop_depth <= 0:
                        continue
                    full_chain = f"{owner_hint}.{fname}"
                    if (rel_path, lineno, full_chain) in called_dotted_keys:
                        continue
                    for tok in dotted_targets:
                        if cls._matches_dotted(full_chain, tok):
                            hits.append(
                                (
                                    rel_path,
                                    lineno,
                                    scope,
                                    tok,
                                    f"attr:{mode}",
                                    loop_depth,
                                    full_chain,
                                )
                            )
                            break

        hits.sort(key=lambda item: (-item[5], item[0], item[1], item[3], item[6]))
        in_loop_count = sum(1 for item in hits if item[5] > 0)
        counts_by_target: dict[str, int] = {tok: 0 for tok in targets}
        for item in hits:
            counts_by_target[item[3]] = counts_by_target.get(item[3], 0) + 1

        breakdown = ", ".join(f"{tok}={counts_by_target[tok]}" for tok in targets)
        scope_note = f" --in {','.join(subtrees)}" if subtrees else ""
        loop_note = " --in-loop" if in_loop_only else ""
        lines = [
            f"CALLS {','.join(targets)!r} in {index.root}{scope_note}{loop_note} "
            f"({len(hits)} sites, {in_loop_count} in-loop; {breakdown})"
        ]
        limit = args.limit
        shown = hits if limit <= 0 else hits[:limit]
        for rel_path, lineno, scope, matched_target, kind, loop_depth, expr in shown:
            loop_tag = f"[loop={loop_depth}]"
            lines.append(
                f"  {loop_tag:<8s} {rel_path}:{lineno}  in {scope}  :: {expr}  [{kind}]"
            )
        if limit > 0 and len(hits) > limit:
            lines.append(
                f"  ... +{len(hits) - limit} more (pass --limit 0 to show all)"
            )

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "targets": list(targets),
                "in_subtrees": list(subtrees),
                "in_loop_only": in_loop_only,
                "total": len(hits),
                "in_loop_count": in_loop_count,
                "counts_by_target": counts_by_target,
                "sites": [
                    {
                        "file": item[0],
                        "line": item[1],
                        "scope": item[2],
                        "target": item[3],
                        "kind": item[4],
                        "loop_depth": item[5],
                        "expr": item[6],
                    }
                    for item in hits
                ],
            },
        )


class SliceQueryVerb(QueryVerb):
    verb_name = "slice"
    help_text = "Intra-module declaration SCCs & extractable closures for monolith carving"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or file path")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--min-lines",
            type=int,
            default=1,
            help="Only show SCCs with at least this many total lines (default: 1)",
        )
        parser.add_argument(
            "--full-sccs",
            action="store_true",
            help="List every symbol in each SCC instead of truncating after 6",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        sym_by_name: dict[str, QuerySymbolRecord] = {}
        attached_handlers: dict[str, list[QuerySymbolRecord]] = defaultdict(list)
        for sym in mod.symbols:
            if sym.registered_owner:
                attached_handlers[sym.registered_owner].append(sym)
            elif "." not in sym.local_qualname:
                sym_by_name[sym.local_qualname] = sym

        local_names = frozenset(sym_by_name)
        edges: dict[str, set[str]] = {name: set() for name in local_names}
        for name, sym in sym_by_name.items():
            combined_refs = set(sym.free_names)
            for handler in attached_handlers.get(name, ()):
                combined_refs.update(handler.free_names)
            for dep in combined_refs:
                if dep in local_names and dep != name:
                    edges[name].add(dep)

        sccs = _tarjan_sccs(list(local_names), edges)
        scc_index: dict[str, int] = {}
        for idx, scc in enumerate(sccs):
            for name in scc:
                scc_index[name] = idx

        ext_caller_counts: dict[str, int] = defaultdict(int)
        mod_prefix = f"{mod.import_name}."
        refs_by_path = index.references_by_path
        for other in index.modules:
            if other.import_name == mod.import_name:
                continue
            for target_sym, _line, _scope, _role, _expr in refs_by_path.get(
                other.source_path, ()
            ):
                if target_sym.startswith(mod_prefix):
                    top_sym = target_sym[len(mod_prefix) :].split(".", 1)[0]
                    if top_sym in local_names:
                        ext_caller_counts[top_sym] += 1

        rel_file = index.relpath(mod.source_path)
        total_lines = sum(
            s.stop_line - s.start_line + 1
            for s in mod.symbols
            if s.registered_owner or "." not in s.local_qualname
        )
        lines = [
            f"SLICE {mod.import_name} ({rel_file})",
            f"  declarations: {len(sym_by_name)} (+{sum(len(v) for v in attached_handlers.values())} @register handlers), {len(sccs)} SCCs (bottom-up leaf order), ~{total_lines} decl lines",
        ]
        scc_payloads: list[dict[str, object]] = []
        for idx, scc in enumerate(sccs):
            scc_lines = sum(
                sym_by_name[n].stop_line
                - sym_by_name[n].start_line
                + 1
                + sum(
                    h.stop_line - h.start_line + 1
                    for h in attached_handlers.get(n, ())
                )
                for n in scc
            )
            if scc_lines < args.min_lines:
                continue
            dep_sccs = sorted(
                {
                    scc_index[d]
                    for n in scc
                    for d in edges[n]
                    if scc_index[d] != idx
                }
            )
            ext_refs = sum(ext_caller_counts.get(n, 0) for n in scc)
            if args.full_sccs or len(scc) <= 6:
                head_names = ", ".join(scc)
            else:
                head_names = f"{', '.join(scc[:6])} (+{len(scc) - 6} more)"
            deps_tag = (
                f"deps=[{','.join(f'#{d}' for d in dep_sccs)}]"
                if dep_sccs
                else "LEAF"
            )
            lines.append(
                f"  #{idx:<2d} ({len(scc):2d} sym, {scc_lines:4d}L, {ext_refs:3d} ext refs, {deps_tag}): {head_names}"
            )
            scc_payloads.append(
                {
                    "id": idx,
                    "symbols": list(scc),
                    "lines": scc_lines,
                    "external_refs": ext_refs,
                    "deps": dep_sccs,
                    "is_leaf": not dep_sccs,
                }
            )

        extract_example: str | None = None
        if scc_payloads:
            leaf_sccs = [item for item in scc_payloads if item["is_leaf"]]
            sample_scc = max(
                leaf_sccs or scc_payloads,
                key=lambda item: int(item["lines"]) if isinstance(item["lines"], int) else 0,
            )
            sample_syms = sample_scc["symbols"]
            if isinstance(sample_syms, list) and sample_syms:
                roots_arg = ",".join(str(sym) for sym in sample_syms[:4])
                src_path = Path(rel_file)
                dst_hint = src_path.with_name(f"{src_path.stem}_slice.py").as_posix()
                extract_example = (
                    f"nra codemod extract {rel_file} {dst_hint} "
                    f"--roots {roots_arg} [--stop BaseSym] [--apply]"
                )
                lines.append("")
                lines.append(
                    "Next (dry-run first, add --apply to write; zero TIME-3 re-export shims):"
                )
                lines.append(f"  {extract_example}")
                lines.append(
                    "Python (multi-stage, zero JSON): from nominal_refactor_advisor.codemod import "
                    "extract_symbol_closure, relocate_module, run_codemod"
                )

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "module": mod.import_name,
                "file": rel_file,
                "declaration_count": len(sym_by_name),
                "scc_count": len(sccs),
                "sccs": scc_payloads,
                "extract_example_command": extract_example,
            },
        )


@dataclass(frozen=True)
class ZeroCallerCapabilityMethod(CapabilityReportRow):
    """One public concrete capability method with zero external callers."""

    method: str
    subclass_count: int


@dataclass(frozen=True)
class CapabilityAdoptionRow(CapabilityReportRow):
    """Adoption coverage of one capability class across consumer units."""

    total_units: int
    mro_units: tuple[str, ...]
    ref_units: tuple[str, ...]
    adopted_units: tuple[str, ...]
    missing_units: tuple[str, ...]

    @property
    def adopted_count(self) -> int:
        return len(self.adopted_units)

    def to_payload(self) -> dict[str, object]:
        return {**super().to_payload(), "adopted_count": self.adopted_count}


class AdoptionMatrixQueryVerb(QueryVerb):
    verb_name = "adoption-matrix"
    help_text = (
        "Capability x Consumer adoption skew matrix and 0-caller suitcase capability methods"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--consumers",
            dest="consumer_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help=(
                "Relative path prefix(es) for consumer modules/stages "
                "(repeatable or comma-separated, e.g. train_offbox/stages/)"
            ),
        )
        parser.add_argument(
            "--capabilities",
            default="*Capability,*Policy,*Mixin,*Controller",
            help=(
                "Comma-separated fnmatch globs for capability class names "
                '(default: "*Capability,*Policy,*Mixin,*Controller")'
            ),
        )
        parser.add_argument(
            "--consumer-base",
            dest="consumer_bases",
            action="append",
            default=[],
            metavar="CLASS",
            help=(
                "Use concrete leaf subclasses of the named base class(es) as consumer "
                "columns instead of subpackages under --consumers"
            ),
        )
        parser.add_argument(
            "--consumer-entry",
            dest="consumer_entries",
            action="append",
            default=[],
            metavar="[LABEL=]MODULE_PATH",
            help=(
                "Use one module as a consumer column (repeatable), e.g. "
                "vision=train_offbox/stages/vision/integrated_vision_stage.py. "
                "Takes precedence over --consumer-base and subtree units"
            ),
        )
        parser.add_argument(
            "--hops",
            type=int,
            default=2,
            help=(
                "How far to follow the classes a consumer names when asking whether it "
                "inherits a capability (default: 2; 0 = only the consumer's own classes)"
            ),
        )
        parser.add_argument(
            "--html",
            dest="html_path",
            default="",
            metavar="PATH",
            help="Also write the consumer x capability matrix as one HTML page",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max rows per section to print (default: 40; 0=all)",
        )

    @staticmethod
    def _normalize_consumer_prefixes(
        raw_values: Sequence[str],
        root_name: str,
    ) -> tuple[str, ...]:
        parts: list[str] = []
        for raw in raw_values:
            for item in raw.split(","):
                stripped = item.strip().replace("\\", "/").strip("/")
                if stripped:
                    parts.append(stripped)
        if not parts:
            return ()
        normalized: list[str] = []
        root_prefix = f"{root_name}/"
        for item in parts:
            normalized.append(item)
            if item == root_name:
                continue
            if item.startswith(root_prefix):
                tail = item[len(root_prefix) :].strip("/")
                if tail and tail not in normalized:
                    normalized.append(tail)
        return tuple(dict.fromkeys(normalized))

    @staticmethod
    def _matched_consumer_prefix(
        rel_path: str,
        prefixes: tuple[str, ...],
    ) -> str:
        norm = rel_path.replace("\\", "/").lstrip("./")
        for prefix in prefixes:
            if norm == prefix or norm.startswith(f"{prefix}/"):
                return prefix
        return ""

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        cap_globs = tuple(
            dict.fromkeys(
                part.strip()
                for part in str(args.capabilities).split(",")
                if part.strip()
            )
        )
        consumer_prefixes = cls._normalize_consumer_prefixes(
            args.consumer_subtrees,
            index.root.name,
        )
        consumer_base_names = tuple(
            dict.fromkeys(
                part.strip()
                for raw in args.consumer_bases
                for part in raw.split(",")
                if part.strip()
            )
        )

        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        capability_classes = sorted(
            (
                rec
                for rec in classes_by_fqn.values()
                if "." not in rec.local_qualname
                and not rec.short_name.startswith("_")
                and any(fnmatch.fnmatchcase(rec.short_name, pat) for pat in cap_globs)
            ),
            key=lambda rec: (rec.short_name, rec.fqn),
        )

        # Resolve consumer modules.
        consumer_modules: list[tuple[QueryModuleRecord, str]] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if consumer_prefixes:
                matched = cls._matched_consumer_prefix(rel_path, consumer_prefixes)
                if not matched:
                    continue
                consumer_modules.append((mod, matched))
            else:
                consumer_modules.append((mod, ""))

        consumer_source_paths = frozenset(mod.source_path for mod, _ in consumer_modules)

        # Build consumer units: either concrete leaves of --consumer-base or immediate sub-units under --consumers.
        unit_modules: dict[str, set[str]] = defaultdict(set)
        unit_classes: dict[str, set[str]] = defaultdict(set)
        unit_mode = "subtrees"
        consumer_entries = tuple(
            (label or Path(path).stem, path.replace("\\", "/").lstrip("./"))
            for label, _sep, path in (
                raw.rpartition("=") for raw in args.consumer_entries if raw.strip()
            )
        )
        if consumer_entries:
            unit_mode = "consumer-entry"
            modules_by_relpath = {
                index.relpath(mod.source_path).replace("\\", "/").lstrip("./"): mod
                for mod in index.modules
            }
            unknown_entries = [path for _label, path in consumer_entries if path not in modules_by_relpath]
            if unknown_entries:
                raise SystemExit(
                    f"adoption-matrix: no indexed module at {', '.join(unknown_entries)}"
                )
            for label, path in consumer_entries:
                entry_mod = modules_by_relpath[path]
                unit_modules[label].add(entry_mod.source_path)
                unit_classes[label].update(cls_rec.fqn for cls_rec in entry_mod.classes)
        elif consumer_base_names:
            unit_mode = "consumer-base"
            base_fqns: list[str] = []
            for base_name in consumer_base_names:
                for rec in index.find_classes(base_name):
                    if rec.fqn not in base_fqns:
                        base_fqns.append(rec.fqn)
            for base_fqn in base_fqns:
                for sub in index.all_subclasses(base_fqn):
                    if sub.is_abstract:
                        continue
                    if index.all_subclasses(sub.fqn):
                        continue
                    mod_rec = modules_by_name.get(sub.owner_module)
                    if consumer_prefixes and (
                        not mod_rec or mod_rec.source_path not in consumer_source_paths
                    ):
                        continue
                    unit_classes[sub.short_name].add(sub.fqn)
                    if mod_rec:
                        unit_modules[sub.short_name].add(mod_rec.source_path)
        else:
            for mod, matched_prefix in consumer_modules:
                rel_path = index.relpath(mod.source_path).replace("\\", "/").lstrip("./")
                remainder = (
                    rel_path[len(matched_prefix) :].lstrip("/")
                    if matched_prefix
                    else rel_path
                )
                if "/" in remainder:
                    unit_name = remainder.split("/", 1)[0]
                else:
                    stem = Path(remainder).stem
                    if stem == "__init__":
                        continue
                    unit_name = stem
                unit_modules[unit_name].add(mod.source_path)
                for cls_rec in mod.classes:
                    unit_classes[unit_name].add(cls_rec.fqn)

        consumer_unit_names = (
            tuple(label for label, _path in consumer_entries)
            if consumer_entries
            else tuple(sorted(set(unit_modules) | set(unit_classes)))
        )
        calls_by_path = index.call_sites_by_path
        refs_by_path = index.references_by_path
        fields_by_path = index.field_accesses_by_path

        # Precompute repo-wide and consumer-wide method call/reference/attribute indices.
        external_call_scopes_by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        consumer_call_scopes_by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for mod in index.modules:
            in_consumers = mod.source_path in consumer_source_paths
            for callee_leaf, _dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                key = (mod.import_name, scope)
                external_call_scopes_by_name[callee_leaf].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[callee_leaf].add(key)
            for target_sym, _ln, scope, _role, _expr in refs_by_path.get(
                mod.source_path, ()
            ):
                leaf = target_sym.rsplit(".", 1)[-1]
                key = (mod.import_name, scope)
                external_call_scopes_by_name[leaf].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[leaf].add(key)
            for fname, _ln, scope, mode, _owner_hint, _depth in fields_by_path.get(
                mod.source_path, ()
            ):
                if mode not in {"read", "write"}:
                    continue
                key = (mod.import_name, scope)
                external_call_scopes_by_name[fname].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[fname].add(key)

        declared_callables_by_fqn: dict[str, frozenset[str]] = {
            cls_fqn: frozenset(
                m_name for m_name, _kind, _ln, _sig, _abs, is_call in cls_rec.members if is_call
            )
            for cls_fqn, cls_rec in classes_by_fqn.items()
        }

        # Precompute per-unit adopted class FQNs (via MRO of unit classes + direct references in unit modules).
        unit_mro_fqns: dict[str, set[str]] = defaultdict(set)
        unit_ref_fqns: dict[str, set[str]] = defaultdict(set)
        for unit_name in consumer_unit_names:
            for cls_fqn in unit_classes.get(unit_name, ()):
                for anc_fqn in index.c3_mro(cls_fqn):
                    unit_mro_fqns[unit_name].add(anc_fqn)
            for src_path in unit_modules.get(unit_name, ()):
                for target_sym, _ln, _scope, _role, _expr in refs_by_path.get(
                    src_path, ()
                ):
                    unit_ref_fqns[unit_name].add(target_sym)

        # 1. 0-caller "suitcase" capability methods.
        zero_caller_rows: list[ZeroCallerCapabilityMethod] = []
        for cap in capability_classes:
            subclasses = index.all_subclasses(cap.fqn)
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            own_scope_prefix = f"{cap.local_qualname}."
            cap_mro_ancestors = index.c3_mro(cap.fqn)[1:]
            for member_name, kind, lineno, _sig, is_abs, is_callable in cap.members:
                if not is_callable or is_abs or member_name.startswith("_"):
                    continue
                if kind == "property":
                    continue
                # Polymorphic leaf override: callers target the declaring base in MRO.
                if any(
                    member_name in declared_callables_by_fqn.get(anc_fqn, ())
                    for anc_fqn in cap_mro_ancestors
                ):
                    continue
                ext_scopes = external_call_scopes_by_name.get(member_name, set())
                non_self_ext = [
                    (mod_name, scope)
                    for mod_name, scope in ext_scopes
                    if not (
                        mod_name == cap.owner_module
                        and (scope == cap.local_qualname or scope.startswith(own_scope_prefix))
                    )
                ]
                if non_self_ext:
                    continue
                zero_caller_rows.append(
                    ZeroCallerCapabilityMethod(
                        capability=cap.short_name,
                        capability_fqn=cap.fqn,
                        method=member_name,
                        location=f"{cap_rel}:{lineno}",
                        subclass_count=len(subclasses),
                    )
                )
        zero_caller_rows.sort(
            key=lambda row: (-row.subclass_count, row.capability, row.method)
        )

        # 2. Partial-adoption skew matrix (Capability x Consumer unit).
        partial_rows: list[CapabilityAdoptionRow] = []
        full_rows: list[CapabilityAdoptionRow] = []
        unadopted_rows: list[CapabilityAdoptionRow] = []
        total_units = len(consumer_unit_names)

        for cap in capability_classes:
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            mro_units = tuple(
                u for u in consumer_unit_names if cap.fqn in unit_mro_fqns[u]
            )
            ref_units = tuple(
                u
                for u in consumer_unit_names
                if u not in mro_units and cap.fqn in unit_ref_fqns[u]
            )
            adopted = tuple(sorted(set(mro_units) | set(ref_units)))
            missing = tuple(u for u in consumer_unit_names if u not in adopted)
            row = CapabilityAdoptionRow(
                capability=cap.short_name,
                capability_fqn=cap.fqn,
                location=f"{cap_rel}:{cap.line_span[0]}",
                total_units=total_units,
                mro_units=mro_units,
                ref_units=ref_units,
                adopted_units=adopted,
                missing_units=missing,
            )
            if not adopted:
                unadopted_rows.append(row)
            elif len(adopted) == total_units:
                full_rows.append(row)
            else:
                partial_rows.append(row)

        partial_rows.sort(key=lambda row: (-row.adopted_count, row.capability))

        limit = int(args.limit)
        lines = [
            f"ADOPTION-MATRIX root={index.root} mode={unit_mode}",
            (
                f"  capabilities={len(capability_classes)} (globs={','.join(cap_globs)}) "
                f"| consumer_units={total_units} ({', '.join(consumer_unit_names[:12])}"
                f"{' ...' if total_units > 12 else ''})"
            ),
            (
                f"  summary: zero_caller_methods={len(zero_caller_rows)} | "
                f"partial_adoption={len(partial_rows)} | full_adoption={len(full_rows)} | "
                f"unadopted={len(unadopted_rows)}"
            ),
        ]

        lines.append("")
        lines.append(f"ZERO-CALLER CAPABILITY METHODS (SUITCASES) ({len(zero_caller_rows)}):")
        shown_zero = zero_caller_rows if limit <= 0 else zero_caller_rows[:limit]
        for zero_row in shown_zero:
            lines.append(
                f"  {zero_row.capability}.{zero_row.method}  ({zero_row.location}, "
                f"inherited_by={zero_row.subclass_count}, external_callers=0)"
            )
        if limit > 0 and len(zero_caller_rows) > limit:
            lines.append(
                f"  ... +{len(zero_caller_rows) - limit} more (pass --limit 0 to expand)"
            )

        lines.append("")
        lines.append(f"PARTIAL-ADOPTION SKEW ({len(partial_rows)}):")
        shown_partial = partial_rows if limit <= 0 else partial_rows[:limit]
        for adopt_row in shown_partial:
            adopted_str = ", ".join(adopt_row.adopted_units[:6])
            missing_str = ", ".join(adopt_row.missing_units[:6])
            missing_more = (
                f" (+{len(adopt_row.missing_units) - 6})"
                if len(adopt_row.missing_units) > 6
                else ""
            )
            lines.append(
                f"  {adopt_row.adopted_count}/{adopt_row.total_units}  {adopt_row.capability} "
                f"({adopt_row.location})  has=[{adopted_str}]  missing=[{missing_str}{missing_more}]"
            )
        if limit > 0 and len(partial_rows) > limit:
            lines.append(
                f"  ... +{len(partial_rows) - limit} more (pass --limit 0 to expand)"
            )

        # 3. Inherited-versus-hand-wired cells (Capability x Consumer unit, by reach).
        named_in_module: dict[str, set[str]] = defaultdict(set)
        named_in_class: dict[str, set[str]] = defaultdict(set)
        for mod in index.modules:
            scopes = sorted((cls_rec.fqn for cls_rec in mod.classes), key=len, reverse=True)
            for target_sym, _ln, scope, role, _expr in refs_by_path.get(mod.source_path, ()):
                if role == "base" or target_sym not in classes_by_fqn:
                    continue
                named_in_module[mod.source_path].add(target_sym)
                for owner_fqn in scopes:
                    if scope == owner_fqn or scope.startswith(f"{owner_fqn}."):
                        named_in_class[owner_fqn].add(target_sym)
                        break
        mro_cache: dict[str, tuple[str, ...]] = {}

        def _cached_mro(fqn: str) -> tuple[str, ...]:
            cached_mro = mro_cache.get(fqn)
            if cached_mro is None:
                cached_mro = index.c3_mro(fqn)
                mro_cache[fqn] = cached_mro
            return cached_mro

        class_graph = ClassGraph(
            lineage=_cached_mro,
            named_in_class={fqn: frozenset(named) for fqn, named in named_in_class.items()},
            named_in_module={path: frozenset(named) for path, named in named_in_module.items()},
        )
        hops = max(0, int(args.hops))
        reach_by_unit = {
            unit_name: UnitReach.of(
                ConsumerUnit(
                    name=unit_name,
                    classes=frozenset(unit_classes.get(unit_name, ())),
                    modules=frozenset(unit_modules.get(unit_name, ())),
                ),
                class_graph,
                hops,
            )
            for unit_name in consumer_unit_names
        }
        cell_rows: list[AdoptionCells] = []
        for cap in capability_classes:
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            cell_rows.append(
                AdoptionCells(
                    capability=cap.short_name,
                    capability_fqn=cap.fqn,
                    location=f"{cap_rel}:{cap.line_span[0]}",
                    units=consumer_unit_names,
                    cells=tuple(
                        Adoption.of(cap.fqn, reach_by_unit[unit_name])
                        for unit_name in consumer_unit_names
                    ),
                )
            )
        hand_wired_rows = sorted(
            (row for row in cell_rows if row.is_hand_wired_beside_inheritors),
            key=lambda row: (-len(row.hand_wired_units), row.capability),
        )
        lines.append("")
        lines.append(
            f"INHERITED BY SOME, WIRED BY HAND BY OTHERS ({len(hand_wired_rows)}, hops={hops}):"
        )
        shown_hand_wired = hand_wired_rows if limit <= 0 else hand_wired_rows[:limit]
        for cell_row in shown_hand_wired:
            lines.append(
                f"  {cell_row.capability} ({cell_row.location})  "
                f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                f"by_hand=[{', '.join(cell_row.hand_wired_units)}]  "
                f"missing=[{', '.join(cell_row.missing_units)}]"
            )
        if limit > 0 and len(hand_wired_rows) > limit:
            lines.append(
                f"  ... +{len(hand_wired_rows) - limit} more (pass --limit 0 to expand)"
            )
        if args.html_path:
            html_path = Path(args.html_path)
            html_path.write_text(
                AdoptionMatrixPage(
                    root=str(index.root), globs=cap_globs, hops=hops, rows=cell_rows
                ).render(),
                encoding="utf-8",
            )
            lines.append("")
            lines.append(f"matrix page written to {html_path}")

        if unadopted_rows:
            lines.append("")
            lines.append(f"UNADOPTED IN CONSUMERS ({len(unadopted_rows)}):")
            shown_unadopted = (
                unadopted_rows if limit <= 0 else unadopted_rows[: min(limit, 20)]
            )
            for unadopted_row in shown_unadopted:
                lines.append(
                    f"  0/{unadopted_row.total_units}  {unadopted_row.capability} ({unadopted_row.location})"
                )
            if len(unadopted_rows) > len(shown_unadopted):
                lines.append(
                    f"  ... +{len(unadopted_rows) - len(shown_unadopted)} more (pass --limit 0 to expand)"
                )

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "root": str(index.root),
                "mode": unit_mode,
                "capability_globs": list(cap_globs),
                "consumer_prefixes": list(consumer_prefixes),
                "consumer_units": list(consumer_unit_names),
                "capability_count": len(capability_classes),
                "zero_caller_methods": [r.to_payload() for r in zero_caller_rows],
                "partial_adoption": [r.to_payload() for r in partial_rows],
                "full_adoption": [r.to_payload() for r in full_rows],
                "unadopted": [r.to_payload() for r in unadopted_rows],
                "hops": hops,
                "adoption_cells": [row.to_payload() for row in cell_rows if row.holders],
                "hand_wired_beside_inheritors": [row.to_payload() for row in hand_wired_rows],
            },
        )


@dataclass(frozen=True)
class ProducerReportRow(QueryReportRow):
    """Shared identity and source location for `nra query producers` report rows."""

    name: str


@dataclass(frozen=True)
class OwnedFactoryRow(ProducerReportRow):
    """One `@classmethod`/`@staticmethod` factory or direct constructor on a target type."""

    kind: str
    owner: str
    signature: str
    caller_count: int
    consumer_modules: tuple[str, ...]


@dataclass(frozen=True)
class ExternalProducerRow(ProducerReportRow):
    """One external function or method returning the target type."""

    signature: str
    called_factories: tuple[str, ...]


def _is_owned_factory_member(
    member_name: str,
    kind: str,
    is_abs: bool,
    is_callable: bool,
) -> bool:
    if not is_callable or is_abs or member_name.startswith("_"):
        return False
    return kind in {"classmethod", "staticmethod"}


def _return_annotation_names_type(signature: str, type_short_name: str) -> bool:
    if "->" not in signature:
        return False
    ret_part = signature.rsplit("->", 1)[-1].strip()
    if not ret_part:
        return False
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ret_part)
    return type_short_name in tokens


class ProducersQueryVerb(QueryVerb):
    verb_name = "producers"
    help_text = (
        "List every factory/sampler producing a domain type and group callers by consumer module"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Target class name or dotted qualname")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict caller/external-producer reporting to relative subtree prefix(es)",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max rows per section to print (default: 40; 0=all)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        matches = index.find_classes(args.target)
        if not matches:
            return QueryResult.not_found(
                "class",
                args.target,
                index.root,
                suggestions=index.suggest_classes(args.target),
            )
        if len(matches) > 1:
            lines = [f"Multiple classes match {args.target!r}; qualify with module:"]
            for m in matches:
                loc = f"{index.relpath(index.module_source_path(m.owner_module))}:{m.start_line}"
                lines.append(f"  {m.fqn}  ({loc})")
            return QueryResult(
                text="\n".join(lines),
                json_payload={
                    "ambiguous": [
                        {
                            "fqn": m.fqn,
                            "file": index.relpath(
                                index.module_source_path(m.owner_module)
                            ),
                            "line": m.start_line,
                        }
                        for m in matches
                    ]
                },
                exit_code=1,
            )

        target = matches[0]
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        subclasses = index.all_subclasses(target.fqn)
        family_fqns = frozenset({target.fqn, *(sub.fqn for sub in subclasses)})
        family_short_names = frozenset(
            {target.short_name, *(sub.short_name for sub in subclasses)}
        )

        # 1. Collect owned @classmethod / @staticmethod factories across C3 MRO.
        seen_factory_names: set[str] = set()
        factory_meta: list[tuple[str, str, str, str, str]] = []
        for anc_fqn in index.c3_mro(target.fqn):
            anc_rec = classes_by_fqn.get(anc_fqn)
            if not anc_rec:
                continue
            anc_mod = modules_by_name.get(anc_rec.owner_module)
            anc_rel = index.relpath(anc_mod.source_path) if anc_mod else anc_rec.owner_module
            for m_name, kind, lineno, sig, is_abs, is_callable in anc_rec.members:
                if (
                    m_name in seen_factory_names
                    or not _is_owned_factory_member(m_name, kind, is_abs, is_callable)
                ):
                    continue
                seen_factory_names.add(m_name)
                factory_meta.append(
                    (m_name, kind, anc_rec.short_name, f"{anc_rel}:{lineno}", sig)
                )

        target_mod = modules_by_name.get(target.owner_module)
        target_rel = (
            index.relpath(target_mod.source_path) if target_mod else target.owner_module
        )

        # 2. Scan call sites across the repo to attribute calls to owned factories & direct construction.
        calls_by_path = index.call_sites_by_path
        factory_caller_modules: dict[str, Counter[str]] = defaultdict(Counter)
        consumer_module_factories: dict[str, Counter[str]] = defaultdict(Counter)
        scope_called_factories: dict[tuple[str, str], set[str]] = defaultdict(set)

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not _matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if callee_leaf in family_short_names:
                    factory_caller_modules["__init__"][rel_path] += 1
                    consumer_module_factories[rel_path][f"{callee_leaf}(...)"] += 1
                    scope_called_factories[(mod.source_path, scope)].add(
                        f"{callee_leaf}(...)"
                    )
                    continue
                if callee_leaf in seen_factory_names:
                    owner_part = dotted.rsplit(".", 1)[0] if "." in dotted else ""
                    owner_tail = owner_part.rsplit(".", 1)[-1] if owner_part else ""
                    if owner_tail in family_short_names or owner_tail in {"cls", "self"}:
                        if owner_tail in {"cls", "self"} and mod.import_name != target.owner_module:
                            continue
                        factory_caller_modules[callee_leaf][rel_path] += 1
                        consumer_module_factories[rel_path][callee_leaf] += 1
                        scope_called_factories[(mod.source_path, scope)].add(
                            f"{target.short_name}.{callee_leaf}"
                        )

        owned_rows: list[OwnedFactoryRow] = [
            OwnedFactoryRow(
                name="__init__",
                location=f"{target_rel}:{target.start_line}",
                kind="constructor",
                owner=target.short_name,
                signature=f"{target.short_name}(...)",
                caller_count=sum(factory_caller_modules["__init__"].values()),
                consumer_modules=tuple(sorted(factory_caller_modules["__init__"])),
            )
        ]
        for m_name, kind, owner_short, loc, sig in factory_meta:
            counts = factory_caller_modules.get(m_name, Counter())
            owned_rows.append(
                OwnedFactoryRow(
                    name=m_name,
                    location=loc,
                    kind=kind,
                    owner=owner_short,
                    signature=sig,
                    caller_count=sum(counts.values()),
                    consumer_modules=tuple(sorted(counts)),
                )
            )
        owned_rows.sort(key=lambda r: (-r.caller_count, r.name))

        # 3. External functions/methods returning -> TargetType.
        external_producers: list[ExternalProducerRow] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not _matches_subtrees(rel_path, subtrees):
                continue
            for sym in mod.symbols:
                if sym.decl_kind not in {"function", "async_function"}:
                    continue
                if _return_annotation_names_type(sym.call_sig, target.short_name):
                    scope_key = (mod.source_path, f"{mod.import_name}.{sym.local_qualname}")
                    called = tuple(sorted(scope_called_factories.get(scope_key, ())))
                    external_producers.append(
                        ExternalProducerRow(
                            name=sym.fqn,
                            location=f"{rel_path}:{sym.start_line}",
                            signature=sym.call_sig,
                            called_factories=called,
                        )
                    )
            for cls_rec in mod.classes:
                if cls_rec.fqn in family_fqns:
                    continue
                for m_name, _kind, lineno, sig, is_abs, is_callable in cls_rec.members:
                    if not is_callable or is_abs:
                        continue
                    if _return_annotation_names_type(sig, target.short_name):
                        scope_key = (
                            mod.source_path,
                            f"{mod.import_name}.{cls_rec.local_qualname}.{m_name}",
                        )
                        called = tuple(
                            sorted(scope_called_factories.get(scope_key, ()))
                        )
                        external_producers.append(
                            ExternalProducerRow(
                                name=f"{cls_rec.short_name}.{m_name}",
                                location=f"{rel_path}:{lineno}",
                                signature=sig,
                                called_factories=called,
                            )
                        )
        external_producers.sort(key=lambda r: (r.location, r.name))

        limit = int(args.limit)
        lines = [
            f"PRODUCERS {target.fqn}  ({target_rel}:{target.start_line})",
            (
                f"  owned_factories={len(owned_rows)} | "
                f"external_producers={len(external_producers)} | "
                f"consumer_modules={len(consumer_module_factories)}"
            ),
            "",
            f"OWNED FACTORIES ({len(owned_rows)}):",
        ]
        shown_owned = owned_rows if limit <= 0 else owned_rows[:limit]
        for row in shown_owned:
            mods_preview = ", ".join(row.consumer_modules[:4])
            extra = (
                f" (+{len(row.consumer_modules) - 4})"
                if len(row.consumer_modules) > 4
                else ""
            )
            mod_note = f"  callers=[{mods_preview}{extra}]" if row.consumer_modules else ""
            lines.append(
                f"  [{row.kind}] {row.owner}.{row.name}  ({row.location})  "
                f"calls={row.caller_count}{mod_note}"
            )

        lines.append("")
        lines.append(f"EXTERNAL PRODUCERS (-> {target.short_name}) ({len(external_producers)}):")
        shown_ext = external_producers if limit <= 0 else external_producers[:limit]
        for ext_row in shown_ext:
            via = (
                f"  via=[{', '.join(ext_row.called_factories)}]"
                if ext_row.called_factories
                else ""
            )
            lines.append(f"  {ext_row.name}  ({ext_row.location}){via}")
        if limit > 0 and len(external_producers) > limit:
            lines.append(
                f"  ... +{len(external_producers) - limit} more (pass --limit 0 to expand)"
            )

        lines.append("")
        lines.append(f"CONSUMER MODULES ({len(consumer_module_factories)}):")
        consumer_items = sorted(
            consumer_module_factories.items(),
            key=lambda item: (-sum(item[1].values()), item[0]),
        )
        shown_consumers = consumer_items if limit <= 0 else consumer_items[:limit]
        for mod_rel, counter in shown_consumers:
            summary = ", ".join(
                f"{fname} x{cnt}"
                for fname, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
            )
            lines.append(f"  {mod_rel} -> {summary}")
        if limit > 0 and len(consumer_items) > limit:
            lines.append(
                f"  ... +{len(consumer_items) - limit} more (pass --limit 0 to expand)"
            )

        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "target": target.fqn,
                "location": f"{target_rel}:{target.start_line}",
                "owned_factories": [r.to_payload() for r in owned_rows],
                "external_producers": [r.to_payload() for r in external_producers],
                "consumer_modules": {
                    mod_rel: dict(counter) for mod_rel, counter in consumer_items
                },
            },
        )


def _query_class_non_dunder_methods(cls_rec: QueryClassRecord) -> frozenset[str]:
    return frozenset(
        member[0] for member in cls_rec.members if is_non_dunder_method(member[0])
    )


def _query_class_is_unrooted_concrete(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    if cls_rec.is_abstract or cls_rec.short_name.startswith("Test"):
        return False
    if any(
        base.rsplit(".", 1)[-1] in EXTERNAL_NON_FAMILY_BASES
        or base.rsplit(".", 1)[-1] in VISITOR_BASE_NAMES
        for base in cls_rec.raw_bases
    ):
        return False
    repo_ancs = [
        anc for anc in index.c3_mro(cls_rec.fqn)[1:] if anc in index.classes_by_fqn
    ]
    if repo_ancs or index.all_subclasses(cls_rec.fqn):
        return False
    return True


class FileContextQueryVerb(QueryVerb):
    verb_name = "file-context"
    help_text = "Pre-edit family context (MRO, siblings, repeated sibling methods, unrooted peers) for every class in a file"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Python file path or dotted module name")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if mod is None:
            return QueryResult.not_found("module/file", args.target, index.root)
        rel_file = index.relpath(mod.source_path)
        classes = sorted(mod.classes, key=lambda item: (item.start_line, item.fqn))
        lines = [
            f"FILE CONTEXT {mod.import_name} ({rel_file}) — {len(classes)} class(es)"
        ]
        entries_payload: list[dict[str, object]] = []
        for cls_rec in classes:
            mro = index.c3_mro(cls_rec.fqn)
            repo_ancs = [anc for anc in mro[1:] if anc in index.classes_by_fqn]
            mro_len = 1 + len(repo_ancs)
            primary_base = ""
            concrete_subs: list[QueryClassRecord] = []
            for anc_fqn in repo_ancs:
                subs = [
                    sub
                    for sub in index.all_subclasses(anc_fqn)
                    if not sub.is_abstract
                ]
                if len(subs) >= 2:
                    primary_base = anc_fqn
                    concrete_subs = subs
                    break
            if not primary_base and repo_ancs:
                primary_base = repo_ancs[0]
                concrete_subs = [
                    sub
                    for sub in index.all_subclasses(primary_base)
                    if not sub.is_abstract
                ]
            sibling_count = len(concrete_subs)
            repeated_methods: list[str] = []
            if primary_base and sibling_count >= 2:
                base_abstract: set[str] = set()
                base_declared: set[str] = set()
                for anc_fqn in index.c3_mro(primary_base):
                    anc_rec = index.classes_by_fqn.get(anc_fqn)
                    if anc_rec is None:
                        continue
                    base_abstract.update(
                        member[0] for member in anc_rec.members if member[5]
                    )
                    base_declared.update(member[0] for member in anc_rec.members)
                by_method: dict[str, int] = defaultdict(int)
                for sub in concrete_subs:
                    for mname in _query_class_non_dunder_methods(sub):
                        by_method[mname] += 1
                for mname, count in sorted(
                    by_method.items(), key=lambda kv: (-kv[1], kv[0])
                ):
                    if count < 2:
                        continue
                    status = (
                        "abstract"
                        if mname in base_abstract
                        else ("override" if mname in base_declared else "unhooked")
                    )
                    repeated_methods.append(f"{mname} ({count}, {status})")

            unrooted_peers: list[str] = []
            suffix = trailing_role_suffix(cls_rec.short_name)
            if suffix and _query_class_is_unrooted_concrete(cls_rec, index):
                own_methods = _query_class_non_dunder_methods(cls_rec)
                if len(own_methods) >= 2:
                    for other_fqn, other in sorted(index.classes_by_fqn.items()):
                        if (
                            other_fqn == cls_rec.fqn
                            or other.owner_module == cls_rec.owner_module
                        ):
                            continue
                        if trailing_role_suffix(other.short_name) != suffix:
                            continue
                        if not _query_class_is_unrooted_concrete(other, index):
                            continue
                        shared = sorted(
                            own_methods & _query_class_non_dunder_methods(other)
                        )
                        if len(shared) >= 2:
                            unrooted_peers.append(
                                f"{other.local_qualname} ({', '.join(shared[:3])})"
                            )

            bases_text = ", ".join(cls_rec.raw_bases) if cls_rec.raw_bases else "object"
            parts = [
                f"{cls_rec.local_qualname} ({rel_file}:{cls_rec.start_line}): "
                f"mro_len={mro_len} | bases=[{bases_text}]"
            ]
            if primary_base:
                parts.append(f"siblings={sibling_count} under {primary_base}")
            if repeated_methods:
                parts.append(
                    f"repeated_sibling_methods=[{', '.join(repeated_methods[:6])}]"
                )
            if unrooted_peers:
                parts.append(f"unrooted_peers=[{', '.join(unrooted_peers[:4])}]")
            lines.append("  " + " | ".join(parts))
            entries_payload.append(
                {
                    "fqn": cls_rec.fqn,
                    "line": cls_rec.start_line,
                    "mro_length": mro_len,
                    "direct_bases": list(cls_rec.raw_bases),
                    "primary_base": primary_base,
                    "sibling_count": sibling_count,
                    "repeated_sibling_methods": repeated_methods[:8],
                    "unrooted_peers": unrooted_peers[:4],
                }
            )
        return QueryResult(
            text="\n".join(lines),
            json_payload={
                "module": mod.import_name,
                "file": rel_file,
                "classes": entries_payload,
            },
        )


def _registered_verbs() -> dict[str, type[QueryVerb]]:
    return {
        verb.verb_name: verb
        for verb in sorted(QueryVerb.__subclasses__(), key=lambda v: v.verb_name)
    }


def _build_query_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nra query",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Sub-second cached static Python compiler queries (zero runtime import tax).\n\n"
            "Examples:\n"
            "  nra query mro PbtBackend .\n"
            "  nra query symbol train_offbox.pbt.PbtBackend --source .\n"
            "  nra query deps train_offbox.specs.pbt_spec .\n"
            "  nra query external-deps --pkg keystone .\n"
            "  nra query field declared_name .\n"
            "  nra query calls item,tolist,nonzero,cpu . --in train_offbox/stages --in-loop\n"
            "  nra query slice train_offbox.compact_prune_stage .\n"
            '  nra query adoption-matrix train_offbox/ --consumers train_offbox/stages/ --capabilities "*Capability,*Policy,*Mixin,*Controller"\n'
            "  nra query producers LayerProgram ."
        ),
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include tests/ and test_*.py modules in the query index",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the incremental stat-validated disk cache",
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help="Override the query index cache directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of compact text",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Print cache hit/miss counts and load timing to stderr",
    )

    subparsers = parser.add_subparsers(dest="verb", metavar="VERB")
    for verb_name, verb_cls in _registered_verbs().items():
        sub = subparsers.add_parser(
            verb_name,
            help=verb_cls.help_text,
            description=verb_cls.help_text,
        )
        sub.add_argument(
            "--include-tests", action="store_true", default=argparse.SUPPRESS
        )
        sub.add_argument("--no-cache", action="store_true", default=argparse.SUPPRESS)
        sub.add_argument("--cache-dir", default=argparse.SUPPRESS)
        sub.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        sub.add_argument("--timing", action="store_true", default=argparse.SUPPRESS)
        verb_cls.configure_parser(sub)
    return parser


def run_query_argv(argv: Sequence[str]) -> int:
    """Execute `nra query ...` from CLI argv and print result to stdout."""

    parser = _build_query_parser()
    if not argv:
        parser.print_help()
        return 0

    args = parser.parse_args(list(argv))
    verbs = _registered_verbs()
    verb_cls = verbs.get(args.verb or "")
    if not verb_cls:
        parser.print_help()
        return 2

    root_path = verb_cls.resolve_root(args)
    cache_dir_override = Path(args.cache_dir) if args.cache_dir else None
    index = RepositoryQueryIndex.load(
        root_path,
        include_tests=bool(args.include_tests),
        use_cache=not bool(args.no_cache),
        cache_dir=cache_dir_override,
    )
    result = verb_cls.execute(index, args)

    if args.timing:
        print(
            f"[nra query] modules={len(index.modules)} "
            f"cached={index.cache_hit_count} parsed={index.parsed_count} "
            f"load={index.load_seconds:.3f}s",
            file=sys.stderr,
        )

    if args.json:
        print(json.dumps(result.json_payload, indent=2, sort_keys=True))
    else:
        print(result.text)
    return result.exit_code


def process_main() -> int:
    """Entry point for the standalone `nra-query` console script."""

    code = run_query_argv(tuple(sys.argv[1:]))
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(code)
