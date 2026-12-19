"""Static cross-family `DeclaredFamily` / `ModuleMembers` join tracing for `mro` and `family-keys`.

Traces a `DeclaredFamily` (or one of its concrete members) through key-producing
classmethods/attributes (e.g. `panel_type.qt_panel_module()`) into companion
`TargetFamily.member_named(...)` / `member_or_default(...)` lookups, including
one-hop helper / `functools.partial` forwarding, and reports matched vs. missing
companion members.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import QueryClassRecord

_LOOKUP_METHODS = frozenset({"member_named", "member_or_default"})
_SELF_OR_CLS_NAMES = frozenset({"self", "cls"})


def _ast_expr_tuple(expr: ast.expr | None) -> tuple[ast.expr, ...]:
    return () if expr is None else (expr,)


def _string_constant_value(node: ast.Constant) -> tuple[bool, str]:
    raw: Any = node.value
    if raw is None:
        return False, ""
    try:
        text: str = "" + raw
    except TypeError:
        return False, ""
    return True, text


@dataclass(frozen=True)
class _DirectKeyExpr:
    """An attribute or zero-arg method call on a receiver (`x.attr` or `x.method()`)."""

    attr_name: str
    is_call: bool


@dataclass(frozen=True)
class _HelperForwardSite:
    """One call or `partial(helper, ...)` passing a key expression to a helper."""

    callee_name: str
    arg_index: int
    key_expr: _DirectKeyExpr


@dataclass(frozen=True)
class _MemberNamedCallSite:
    """One `<Target>.member_named(<arg>)` site found in a module."""

    target_name: str
    lookup_method: str
    lineno: int
    direct_keys: tuple[_DirectKeyExpr, ...]
    enclosing_func: str
    param_index: int

    def candidate_key_exprs(
        self,
        forward_sites: Sequence[_HelperForwardSite],
    ) -> list[_DirectKeyExpr]:
        if self.direct_keys:
            return list(self.direct_keys)
        if not self.enclosing_func:
            return []
        return [
            fwd.key_expr
            for fwd in forward_sites
            if fwd.callee_name == self.enclosing_func and fwd.arg_index == self.param_index
        ]


@dataclass(frozen=True)
class CompanionFamilyJoinEntry:
    """One member's resolved key and companion-family lookup outcome."""

    source_fqn: str
    source_short: str
    resolved_key: str
    target_fqn: str
    target_location: str
    expected_module: str

    @property
    def is_missing(self) -> bool:
        return not self.target_fqn

    def to_payload(self) -> dict[str, object]:
        return {
            "source_fqn": self.source_fqn,
            "key": self.resolved_key,
            "matched": not self.is_missing,
            "target_fqn": self.target_fqn or None,
            "target_location": self.target_location or None,
            "expected_module": self.expected_module or None,
        }


@dataclass(frozen=True)
class CompanionFamilyJoin:
    """A traced join from a source `DeclaredFamily` into a companion `member_named` family."""

    source_family_fqn: str
    key_producer: str
    key_is_call: bool
    target_family_fqn: str
    lookup_method: str
    site_file: str
    site_line: int
    entries: tuple[CompanionFamilyJoinEntry, ...]

    @property
    def matched_count(self) -> int:
        return sum(1 for entry in self.entries if not entry.is_missing)

    @property
    def missing_count(self) -> int:
        return sum(1 for entry in self.entries if entry.is_missing)

    def render_lines(self, focus_member_fqn: str = "") -> list[str]:
        producer_label = f"{self.key_producer}()" if self.key_is_call else self.key_producer
        target_short = self.target_family_fqn.rsplit(".", 1)[-1]
        status = (
            f"{self.matched_count}/{len(self.entries)} matched, {self.missing_count} MISSING"
            if self.missing_count
            else f"{self.matched_count}/{len(self.entries)} matched"
        )
        lines = [
            f"    via {producer_label} -> {target_short}.{self.lookup_method} "
            f"({self.site_file}:{self.site_line}) [{status}]:"
        ]
        selected = (
            tuple(entry for entry in self.entries if entry.source_fqn == focus_member_fqn)
            if focus_member_fqn
            else self.entries
        )
        for entry in selected:
            if entry.is_missing:
                mod_hint = f" (expected under {entry.expected_module})" if entry.expected_module else ""
                lines.append(
                    f"      {entry.source_short} -> {entry.resolved_key!r} -> "
                    f"MISSING in {target_short}{mod_hint}"
                )
            else:
                target_member = entry.target_fqn.rsplit(".", 1)[-1]
                lines.append(
                    f"      {entry.source_short} -> {entry.resolved_key!r} -> "
                    f"{target_member} ({entry.target_location})"
                )
        return lines

    def to_payload(self) -> dict[str, object]:
        return {
            "source_family": self.source_family_fqn,
            "key_producer": self.key_producer,
            "key_is_call": self.key_is_call,
            "target_family": self.target_family_fqn,
            "lookup_method": self.lookup_method,
            "site_file": self.site_file,
            "site_line": self.site_line,
            "matched_count": self.matched_count,
            "missing_count": self.missing_count,
            "entries": [entry.to_payload() for entry in self.entries],
        }


class _ShallowNodeProbe(ast.NodeVisitor):
    """Single-node AST matcher that never recurses into child nodes."""

    def generic_visit(self, node: ast.AST) -> None:
        del node


class _NameProbe(_ShallowNodeProbe):
    """Extract a bare `ast.Name.id` without raw type checks."""

    def __init__(self) -> None:
        self.identifier: str = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.identifier = node.id


class _AttrProbe(_ShallowNodeProbe):
    """Extract `(base_name, attr_name)` for a direct `base.attr` node."""

    def __init__(self) -> None:
        self.base_name: str = ""
        self.attr_name: str = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.attr_name = node.attr
        probe = _NameProbe()
        probe.visit(node.value)
        self.base_name = probe.identifier


class _StringLiteralProbe(_ShallowNodeProbe):
    """Extract a string constant value (or distinguish `None` vs non-string)."""

    def __init__(self) -> None:
        self.has_string: bool = False
        self.string_value: str = ""
        self.is_none: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is None:
            self.is_none = True
            return
        is_str, text = _string_constant_value(node)
        if is_str:
            self.has_string = True
            self.string_value = text


class _KeyArgExtractor(_ShallowNodeProbe):
    """Extract `_DirectKeyExpr` from `x.attr` or `x.method()`."""

    def __init__(self) -> None:
        self.keys: list[_DirectKeyExpr] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.keys.append(_DirectKeyExpr(attr_name=node.attr, is_call=False))

    def visit_Call(self, node: ast.Call) -> None:
        if node.args or node.keywords:
            return
        attr_probe = _AttrProbe()
        attr_probe.visit(node.func)
        if attr_probe.attr_name:
            self.keys.append(_DirectKeyExpr(attr_name=attr_probe.attr_name, is_call=True))


def _extract_key_exprs(expr: ast.AST) -> tuple[_DirectKeyExpr, ...]:
    extractor = _KeyArgExtractor()
    extractor.visit(expr)
    return tuple(extractor.keys)


def _bare_name(expr: ast.AST) -> str:
    probe = _NameProbe()
    probe.visit(expr)
    return probe.identifier


def _callee_simple_name(func_expr: ast.AST) -> str:
    direct = _bare_name(func_expr)
    if direct:
        return direct
    attr_probe = _AttrProbe()
    attr_probe.visit(func_expr)
    return attr_probe.attr_name


class _ModuleJoinScanner(ast.NodeVisitor):
    """Scan one module for `Target.member_named(...)` sites and helper/partial forwarders."""

    def __init__(self) -> None:
        self.lookup_sites: list[_MemberNamedCallSite] = []
        self.forward_sites: list[_HelperForwardSite] = []
        self.imports: dict[str, str] = {}
        self.local_classes: set[str] = set()
        self._func_stack: list[tuple[str, tuple[str, ...]]] = []

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.level == 0:
            for alias in node.names:
                bound = alias.asname or alias.name
                self.imports[bound] = f"{node.module}.{alias.name}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.local_classes.add(node.name)
        self.generic_visit(node)

    def _enter_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        params = [arg.arg for arg in node.args.posonlyargs + node.args.args]
        if params and params[0] in _SELF_OR_CLS_NAMES:
            params = params[1:]
        self._func_stack.append((node.name, tuple(params)))
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter_function(node)

    def _resolve_enclosing_param(self, arg_name: str) -> tuple[str, int]:
        if not arg_name or not self._func_stack:
            return "", -1
        fn_name, fn_params = self._func_stack[-1]
        if arg_name in fn_params:
            return fn_name, fn_params.index(arg_name)
        return "", -1

    def _maybe_record_lookup_site(self, node: ast.Call, attr_probe: _AttrProbe) -> None:
        if not attr_probe.base_name or attr_probe.attr_name not in _LOOKUP_METHODS:
            return
        if not node.args:
            return
        arg0 = node.args[0]
        direct_keys = _extract_key_exprs(arg0)
        enclosing_func = ""
        param_index = -1
        if not direct_keys:
            enclosing_func, param_index = self._resolve_enclosing_param(_bare_name(arg0))
        self.lookup_sites.append(
            _MemberNamedCallSite(
                target_name=attr_probe.base_name,
                lookup_method=attr_probe.attr_name,
                lineno=node.lineno,
                direct_keys=direct_keys,
                enclosing_func=enclosing_func,
                param_index=param_index,
            )
        )

    def _record_forwarded_args(self, callee_name: str, args: Sequence[ast.expr]) -> None:
        for idx, arg in enumerate(args):
            for key_expr in _extract_key_exprs(arg):
                self.forward_sites.append(
                    _HelperForwardSite(
                        callee_name=callee_name,
                        arg_index=idx,
                        key_expr=key_expr,
                    )
                )

    def visit_Call(self, node: ast.Call) -> None:
        attr_probe = _AttrProbe()
        attr_probe.visit(node.func)
        self._maybe_record_lookup_site(node, attr_probe)
        callee = _callee_simple_name(node.func)
        if callee == "partial" and len(node.args) >= 2:
            target_callee = _callee_simple_name(node.args[0])
            if target_callee:
                self._record_forwarded_args(target_callee, node.args[1:])
        elif callee:
            self._record_forwarded_args(callee, node.args)
        self.generic_visit(node)


class _ClassMetadataCollector(ast.NodeVisitor):
    """Collect string `ClassVar` assignments, `discovery_package`, and method return ASTs."""

    def __init__(self, target_class_name: str) -> None:
        self.target_class_name = target_class_name
        self.string_attrs: dict[str, str] = {}
        self.none_attrs: set[str] = set()
        self.method_returns: dict[str, ast.expr] = {}
        self.discovery_package: str = ""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name != self.target_class_name:
            self.generic_visit(node)
            return
        for kw in node.keywords:
            if kw.arg == "discovery_package":
                lit = _StringLiteralProbe()
                lit.visit(kw.value)
                if lit.has_string:
                    self.discovery_package = lit.string_value
        for stmt in node.body:
            self._collect_body_stmt(stmt)

    def _record_attr(self, attr_name: str, value_node: ast.expr) -> None:
        lit = _StringLiteralProbe()
        lit.visit(value_node)
        if lit.has_string:
            self.string_attrs[attr_name] = lit.string_value
        elif lit.is_none:
            self.none_attrs.add(attr_name)

    def _collect_body_stmt(self, stmt: ast.stmt) -> None:
        collector = _ClassBodyItemCollector(self)
        collector.visit(stmt)


class _ClassBodyItemCollector(_ShallowNodeProbe):
    """Inspect one top-level statement inside a class body."""

    def __init__(self, parent: _ClassMetadataCollector) -> None:
        self._parent = parent

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = _bare_name(target)
            if name:
                self._parent._record_attr(name, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = _bare_name(node.target)
        if not name:
            return
        for value_node in _ast_expr_tuple(node.value):
            self._parent._record_attr(name, value_node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        ret_probe = _SingleReturnProbe()
        for body_stmt in node.body:
            ret_probe.visit(body_stmt)
        if ret_probe.values:
            self._parent.method_returns[node.name] = ret_probe.values[0]


class _SingleReturnProbe(ast.NodeVisitor):
    """Capture the return expression of a simple helper method."""

    def __init__(self) -> None:
        self.values: list[ast.expr] = []

    def visit_Return(self, node: ast.Return) -> None:
        if not self.values:
            self.values.extend(_ast_expr_tuple(node.value))


class _KeyExprEvaluator(_ShallowNodeProbe):
    """Statically evaluate simple classmethod key expressions (`cls.x or f'{cls.declared_name}_panel'`)."""

    def __init__(self, declared_name: str, attrs: dict[str, str]) -> None:
        self.declared_name = declared_name
        self.attrs = attrs
        self.resolved: str = ""
        self.ok: bool = False

    def _eval(self, expr: ast.AST) -> tuple[bool, str]:
        sub = _KeyExprEvaluator(self.declared_name, self.attrs)
        sub.visit(expr)
        return sub.ok, sub.resolved

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is None:
            self.resolved = ""
            self.ok = True
            return
        is_str, text = _string_constant_value(node)
        if is_str:
            self.resolved = text
            self.ok = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = _bare_name(node.value)
        if base not in _SELF_OR_CLS_NAMES:
            return
        if node.attr == "declared_name":
            self.resolved = self.declared_name
            self.ok = True
        elif node.attr in self.attrs:
            self.resolved = self.attrs[node.attr]
            self.ok = True

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if ast.dump(node.op) != "Or()":
            return
        for operand in node.values:
            ok, value = self._eval(operand)
            if ok and value:
                self.resolved = value
                self.ok = True
                return

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        parts: list[str] = []
        for item in node.values:
            ok, value = self._eval(item)
            if not ok:
                return
            parts.append(value)
        self.resolved = "".join(parts)
        self.ok = True

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        ok, value = self._eval(node.value)
        if ok:
            self.resolved = value
            self.ok = True


def _parse_module_cached(
    index: RepositoryQueryIndex,
    module_name: str,
    cache: dict[str, ast.Module | None],
) -> ast.Module | None:
    if module_name in cache:
        return cache[module_name]
    source_path = index.module_source_path(module_name)
    try:
        tree = ast.parse(Path(source_path).read_text(encoding="utf-8"), filename=str(source_path))
    except (OSError, SyntaxError):
        tree = None
    cache[module_name] = tree
    return tree


def _class_metadata(
    index: RepositoryQueryIndex,
    cls_record: QueryClassRecord,
    ast_cache: dict[str, ast.Module | None],
    meta_cache: dict[str, _ClassMetadataCollector],
) -> _ClassMetadataCollector:
    if cls_record.fqn in meta_cache:
        return meta_cache[cls_record.fqn]
    collector = _ClassMetadataCollector(cls_record.short_name)
    tree = _parse_module_cached(index, cls_record.owner_module, ast_cache)
    if tree is not None:
        collector.visit(tree)
    meta_cache[cls_record.fqn] = collector
    return collector


def _mro_attrs_and_return(
    index: RepositoryQueryIndex,
    member_cls: QueryClassRecord,
    key_producer: str,
    ast_cache: dict[str, ast.Module | None],
    meta_cache: dict[str, _ClassMetadataCollector],
) -> tuple[dict[str, str], ast.expr | None]:
    attrs: dict[str, str] = {}
    return_expr: ast.expr | None = None
    for anc_fqn in index.c3_mro(member_cls.fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        meta = _class_metadata(index, anc, ast_cache, meta_cache)
        for attr_name, val in meta.string_attrs.items():
            attrs.setdefault(attr_name, val)
        for attr_name in meta.none_attrs:
            attrs.setdefault(attr_name, "")
        if return_expr is None and key_producer in meta.method_returns:
            return_expr = meta.method_returns[key_producer]
    return attrs, return_expr


def _evaluate_member_key(
    index: RepositoryQueryIndex,
    member_cls: QueryClassRecord,
    declared_name: str,
    key_expr: _DirectKeyExpr,
    ast_cache: dict[str, ast.Module | None],
    meta_cache: dict[str, _ClassMetadataCollector],
) -> str:
    if key_expr.attr_name == "declared_name" and not key_expr.is_call:
        return declared_name
    attrs, return_expr = _mro_attrs_and_return(
        index, member_cls, key_expr.attr_name, ast_cache, meta_cache
    )
    if not key_expr.is_call:
        return attrs.get(key_expr.attr_name, "")
    if return_expr is None:
        return ""
    evaluator = _KeyExprEvaluator(declared_name, attrs)
    evaluator.visit(return_expr)
    return evaluator.resolved if evaluator.ok else ""


def enclosing_declared_family_root(
    index: RepositoryQueryIndex,
    target: QueryClassRecord,
) -> QueryClassRecord | None:
    """Return `target` if it is a `DeclaredFamily` root with members, else its outermost
    ancestor `DeclaredFamily` root that contains `target` as a member."""

    if index.family_member_names(target):
        return target
    outermost: QueryClassRecord | None = None
    for anc_fqn in index.c3_mro(target.fqn)[1:]:
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        anc_members = index.family_member_names(anc)
        if target.fqn in anc_members.values():
            outermost = anc
    return outermost


def _resolve_target_class(
    index: RepositoryQueryIndex,
    module_name: str,
    scanner: _ModuleJoinScanner,
    target_name: str,
) -> QueryClassRecord | None:
    if target_name in scanner.local_classes:
        local = index.classes_by_fqn.get(f"{module_name}.{target_name}")
        if local is not None:
            return local
    imported_fqn = scanner.imports.get(target_name)
    if imported_fqn:
        resolved = index.classes_by_fqn.get(imported_fqn)
        if resolved is not None:
            return resolved
    matches = index.find_classes(target_name)
    return matches[0] if len(matches) == 1 else None


def _source_family_member_attrs(
    index: RepositoryQueryIndex,
    source_root: QueryClassRecord,
) -> frozenset[str]:
    names: set[str] = {"declared_name"}
    for anc_fqn in index.c3_mro(source_root.fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        names.update(member[0] for member in anc.members)
        names.update(field[0] for field in anc.dataclass_fields)
    return frozenset(names)


def find_companion_family_joins(
    index: RepositoryQueryIndex,
    target: QueryClassRecord,
) -> tuple[CompanionFamilyJoin, ...]:
    """Trace `DeclaredFamily` -> companion `TargetFamily.member_named(...)` joins."""

    source_root = enclosing_declared_family_root(index, target)
    if source_root is None:
        return ()
    source_members = index.family_member_names(source_root)
    if not source_members:
        return ()
    valid_producers = _source_family_member_attrs(index, source_root)
    source_family_tokens = frozenset(
        {source_root.short_name}
        | {fqn.rsplit(".", 1)[-1] for fqn in source_members.values()}
    )
    ast_cache: dict[str, ast.Module | None] = {}
    meta_cache: dict[str, _ClassMetadataCollector] = {}

    joins: list[CompanionFamilyJoin] = []
    seen_joins: set[tuple[str, str, str, int]] = set()
    for module_name, mod in index.modules_by_name.items():
        try:
            source_text = Path(mod.source_path).read_text(encoding="utf-8")
        except OSError:
            continue
        if "member_named" not in source_text and "member_or_default" not in source_text:
            continue
        tree = _parse_module_cached(index, module_name, ast_cache)
        if tree is None:
            continue
        scanner = _ModuleJoinScanner()
        scanner.visit(tree)
        rel_file = index.relpath(mod.source_path)
        mentions_source = any(tok in source_text for tok in source_family_tokens)
        for site in scanner.lookup_sites:
            target_cls = _resolve_target_class(index, module_name, scanner, site.target_name)
            if target_cls is None or target_cls.fqn == source_root.fqn:
                continue
            target_members = index.family_member_names(target_cls)
            if not target_members:
                continue
            target_meta = _class_metadata(index, target_cls, ast_cache, meta_cache)
            discovery_pkg = target_meta.discovery_package
            for key_expr in site.candidate_key_exprs(scanner.forward_sites):
                if key_expr.attr_name not in valid_producers:
                    continue
                if key_expr.attr_name == "declared_name" and not mentions_source:
                    continue
                dedup_key = (key_expr.attr_name, target_cls.fqn, rel_file, site.lineno)
                if dedup_key in seen_joins:
                    continue
                entries: list[CompanionFamilyJoinEntry] = []
                for declared_name, member_fqn in sorted(source_members.items()):
                    member_cls = index.classes_by_fqn.get(member_fqn)
                    if member_cls is None:
                        continue
                    resolved_key = _evaluate_member_key(
                        index, member_cls, declared_name, key_expr, ast_cache, meta_cache
                    )
                    if not resolved_key:
                        continue
                    matched_fqn = target_members.get(resolved_key, "")
                    matched_loc = ""
                    if matched_fqn:
                        matched_cls = index.classes_by_fqn.get(matched_fqn)
                        if matched_cls is not None:
                            matched_loc = (
                                f"{index.relpath(index.module_source_path(matched_cls.owner_module))}"
                                f":{matched_cls.start_line}"
                            )
                    expected_mod = f"{discovery_pkg}.{resolved_key}" if discovery_pkg and not matched_fqn else ""
                    entries.append(
                        CompanionFamilyJoinEntry(
                            source_fqn=member_fqn,
                            source_short=member_cls.short_name,
                            resolved_key=resolved_key,
                            target_fqn=matched_fqn,
                            target_location=matched_loc,
                            expected_module=expected_mod,
                        )
                    )
                matched_any = any(not entry.is_missing for entry in entries)
                if entries and (mentions_source or matched_any):
                    seen_joins.add(dedup_key)
                    joins.append(
                        CompanionFamilyJoin(
                            source_family_fqn=source_root.fqn,
                            key_producer=key_expr.attr_name,
                            key_is_call=key_expr.is_call,
                            target_family_fqn=target_cls.fqn,
                            lookup_method=site.lookup_method,
                            site_file=rel_file,
                            site_line=site.lineno,
                            entries=tuple(entries),
                        )
                    )
    return tuple(joins)



def _insert_before_next_hint(lines: list[str], extra: Sequence[str]) -> list[str]:
    for idx, line in enumerate(lines):
        if line.startswith("Next:"):
            insert_at = idx - 1 if idx > 0 and not lines[idx - 1] else idx
            return [*lines[:insert_at], *extra, *lines[insert_at:]]
    return [*lines, *extra]


def _with_companion_joins(
    index: RepositoryQueryIndex,
    result: QueryResult,
    target_cls: QueryClassRecord,
    *,
    focus_member_fqn: str,
) -> QueryResult:
    companion_joins = find_companion_family_joins(index, target_cls)
    serialized = [join.to_payload() for join in companion_joins]
    if not companion_joins:
        return result.extended((), companion_family_joins=serialized)
    join_lines = [f"  companion family joins ({len(companion_joins)}):"]
    for join in companion_joins:
        join_lines.extend(join.render_lines(focus_member_fqn=focus_member_fqn))
    updated_lines = _insert_before_next_hint(result.text.splitlines(), join_lines)
    return QueryResult.from_lines(
        updated_lines,
        {**result.json_payload, "companion_family_joins": serialized},
        exit_code=result.exit_code,
    )


def attach_mro_companion_joins(
    index: RepositoryQueryIndex,
    result: QueryResult,
) -> QueryResult:
    """Attach traced `DeclaredFamily` -> companion `member_named` joins to an `mro` result."""

    raw_fqn = result.json_payload.get("fqn")
    fqn_key = f"{raw_fqn}" if raw_fqn else ""
    target_cls = index.classes_by_fqn.get(fqn_key) if fqn_key else None
    if target_cls is None:
        return result
    source_root = enclosing_declared_family_root(index, target_cls)
    focus_member_fqn = "" if source_root is target_cls else target_cls.fqn
    return _with_companion_joins(index, result, target_cls, focus_member_fqn=focus_member_fqn)


def attach_family_keys_companion_joins(
    index: RepositoryQueryIndex,
    result: QueryResult,
    re_execute: Callable[[str], QueryResult],
) -> QueryResult:
    """Attach traced `DeclaredFamily` -> companion `member_named` joins to a `family-keys` result."""

    raw_family = result.json_payload.get("family")
    family_key = f"{raw_family}" if raw_family else ""
    requested = index.classes_by_fqn.get(family_key) if family_key else None
    if requested is None:
        return result
    target_cls = requested
    focus_member_fqn = ""
    if not index.family_member_names(requested):
        enclosing = enclosing_declared_family_root(index, requested)
        if enclosing is not None:
            result = re_execute(enclosing.fqn)
            target_cls = enclosing
            focus_member_fqn = requested.fqn
    return _with_companion_joins(index, result, target_cls, focus_member_fqn=focus_member_fqn)
