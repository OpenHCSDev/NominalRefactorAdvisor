from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import QueryClassRecord
_LOOKUP_METHODS = frozenset({'member_named', 'member_or_default'})
_SELF_OR_CLS_NAMES = frozenset({'self', 'cls'})

_DirectKeyExpr = declare_record('_DirectKeyExpr', [('attr_name', 'str'), ('is_call', 'bool')])
_HelperForwardSite = declare_record('_HelperForwardSite', [('callee_name', 'str'), ('arg_index', 'int'), ('key_expr', '_DirectKeyExpr')])
_MemberNamedCallSite = declare_record('_MemberNamedCallSite', [('target_name', 'str'), ('lookup_method', 'str'), ('lineno', 'int'), ('direct_keys', 'tuple[_DirectKeyExpr, ...]'), ('enclosing_func', 'str'), ('param_index', 'int')], namespace={'candidate_key_exprs': lambda self, forward_sites: list(self.direct_keys) if self.direct_keys else [] if not self.enclosing_func else [fwd.key_expr for fwd in forward_sites if fwd.callee_name == self.enclosing_func and fwd.arg_index == self.param_index]})
CompanionFamilyJoinEntry = declare_record('CompanionFamilyJoinEntry', [('source_fqn', 'str'), ('source_short', 'str'), ('resolved_key', 'str'), ('target_fqn', 'str'), ('target_location', 'str'), ('expected_module', 'str')], namespace={'is_missing': property(lambda self: not self.target_fqn), 'to_payload': lambda self: {'source_fqn': self.source_fqn, 'key': self.resolved_key, 'matched': not self.is_missing, 'target_fqn': self.target_fqn or None, 'target_location': self.target_location or None, 'expected_module': self.expected_module or None}})

@dataclass(frozen=True)
class CompanionFamilyJoin:
    source_family_fqn: str
    key_producer: str
    key_is_call: bool
    target_family_fqn: str
    lookup_method: str
    site_file: str
    site_line: int
    entries: tuple[CompanionFamilyJoinEntry, ...]
    @property
    def matched_count(self) -> int: return sum((1 for entry in self.entries if not entry.is_missing))
    @property
    def missing_count(self) -> int: return sum((1 for entry in self.entries if entry.is_missing))
    def render_lines(self, focus_member_fqn: str='') -> list[str]:
        producer_label = f'{self.key_producer}()' if self.key_is_call else self.key_producer
        target_short = self.target_family_fqn.rsplit('.', 1)[-1]
        lines = [f"    via {producer_label} -> {target_short}.{self.lookup_method} ({self.site_file}:{self.site_line}) [{(f'{self.matched_count}/{len(self.entries)} matched, {self.missing_count} MISSING' if self.missing_count else f'{self.matched_count}/{len(self.entries)} matched')}]:"]
        for entry in tuple((entry for entry in self.entries if entry.source_fqn == focus_member_fqn)) if focus_member_fqn else self.entries:
            if entry.is_missing: lines.append(f"      {entry.source_short} -> {entry.resolved_key!r} -> MISSING in {target_short}{(f' (expected under {entry.expected_module})' if entry.expected_module else '')}")
            else: lines.append(f"      {entry.source_short} -> {entry.resolved_key!r} -> {entry.target_fqn.rsplit('.', 1)[-1]} ({entry.target_location})")
        return lines
    def to_payload(self) -> dict[str, object]:
        return {'source_family': self.source_family_fqn, 'key_producer': self.key_producer, 'key_is_call': self.key_is_call, 'target_family': self.target_family_fqn, 'lookup_method': self.lookup_method, 'site_file': self.site_file, 'site_line': self.site_line, 'matched_count': self.matched_count, 'missing_count': self.missing_count, 'entries': [entry.to_payload() for entry in self.entries]}
def _extract_key_exprs(expr: ast.AST) -> tuple[_DirectKeyExpr, ...]:
    if isinstance(expr, ast.Attribute): return (_DirectKeyExpr(attr_name=expr.attr, is_call=False),)
    if isinstance(expr, ast.Call) and not expr.args and not expr.keywords and isinstance(expr.func, ast.Attribute):
        return (_DirectKeyExpr(attr_name=expr.func.attr, is_call=True),)
    return ()

def _callee_simple_name(func_expr: ast.AST) -> str:
    return func_expr.id if isinstance(func_expr, ast.Name) else func_expr.attr if isinstance(func_expr, ast.Attribute) else ''

def _scan_module_joins(tree: ast.Module) -> tuple[list[_MemberNamedCallSite], list[_HelperForwardSite], dict[str, str], set[str]]:
    lookup_sites: list[_MemberNamedCallSite] = []
    forward_sites: list[_HelperForwardSite] = []
    imports: dict[str, str] = {}
    local_classes: set[str] = set()
    func_stack: list[tuple[str, tuple[str, ...]]] = []
    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                for alias in node.names: imports[alias.asname or alias.name] = f'{node.module}.{alias.name}'
            return
        if isinstance(node, ast.ClassDef): local_classes.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [arg.arg for arg in node.args.posonlyargs + node.args.args]
            if params and params[0] in _SELF_OR_CLS_NAMES: params = params[1:]
            func_stack.append((node.name, tuple(params)))
            for child in ast.iter_child_nodes(node): walk(child)
            func_stack.pop()
            return
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.attr in _LOOKUP_METHODS and node.args:
                arg0 = node.args[0]
                direct_keys = _extract_key_exprs(arg0)
                if not direct_keys and isinstance(arg0, ast.Name) and func_stack and arg0.id in func_stack[-1][1]:
                    enclosing_func, param_index = (func_stack[-1][0], func_stack[-1][1].index(arg0.id))
                else: enclosing_func, param_index = ('', -1)
                lookup_sites.append(_MemberNamedCallSite(target_name=node.func.value.id, lookup_method=node.func.attr, lineno=node.lineno, direct_keys=direct_keys, enclosing_func=enclosing_func, param_index=param_index))
            callee = _callee_simple_name(node.func)
            if callee == 'partial' and len(node.args) >= 2:
                if (target_callee := _callee_simple_name(node.args[0])):
                    for idx, arg in enumerate(node.args[1:]): forward_sites.extend((_HelperForwardSite(callee_name=target_callee, arg_index=idx, key_expr=k) for k in _extract_key_exprs(arg)))
            elif callee:
                for idx, arg in enumerate(node.args): forward_sites.extend((_HelperForwardSite(callee_name=callee, arg_index=idx, key_expr=k) for k in _extract_key_exprs(arg)))
        for child in ast.iter_child_nodes(node): walk(child)
    walk(tree)
    return (lookup_sites, forward_sites, imports, local_classes)

_ClassMeta = tuple[dict[str, str], set[str], dict[str, ast.expr], str]

def _collect_class_metadata(tree: ast.Module | None, target_class_name: str) -> _ClassMeta:
    string_attrs: dict[str, str] = {}
    none_attrs: set[str] = set()
    method_returns: dict[str, ast.expr] = {}
    discovery_package = ''
    if tree is None: return (string_attrs, none_attrs, method_returns, discovery_package)
    def record_attr(name: str, val: ast.expr) -> None:
        if isinstance(val, ast.Constant):
            if val.value is None: none_attrs.add(name)
            elif isinstance(val.value, str): string_attrs[name] = val.value
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef) and node.name == target_class_name:
            for kw in node.keywords:
                if kw.arg == 'discovery_package' and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str): discovery_package = kw.value.value
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name): record_attr(target.id, stmt.value)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    record_attr(stmt.target.id, stmt.value)
                elif isinstance(stmt, ast.FunctionDef):
                    ret = next((n.value for s in stmt.body for n in ast.walk(s) if isinstance(n, ast.Return) and n.value is not None), None)
                    if ret is not None: method_returns[stmt.name] = ret
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return (string_attrs, none_attrs, method_returns, discovery_package)

def _eval_key_expr(expr: ast.AST, declared_name: str, attrs: dict[str, str]) -> tuple[bool, str]:
    if isinstance(expr, ast.Constant):
        if expr.value is None: return (True, '')
        if isinstance(expr.value, str): return (True, expr.value)
    elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in _SELF_OR_CLS_NAMES:
        if expr.attr == 'declared_name': return (True, declared_name)
        if expr.attr in attrs: return (True, attrs[expr.attr])
    elif isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
        for operand in expr.values:
            ok, value = _eval_key_expr(operand, declared_name, attrs)
            if ok and value: return (True, value)
    elif isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for item in expr.values:
            ok, value = _eval_key_expr(item, declared_name, attrs)
            if not ok: return (False, '')
            parts.append(value)
        return (True, ''.join(parts))
    elif isinstance(expr, ast.FormattedValue): return _eval_key_expr(expr.value, declared_name, attrs)
    return (False, '')

def _parse_module_cached(index: RepositoryQueryIndex, module_name: str, cache: dict[str, ast.Module | None]) -> ast.Module | None:
    if module_name in cache: return cache[module_name]
    source_path = index.module_source_path(module_name)
    try: tree = ast.parse(Path(source_path).read_text(encoding='utf-8'), filename=str(source_path))
    except (OSError, SyntaxError): tree = None
    cache[module_name] = tree
    return tree

def _class_metadata(index: RepositoryQueryIndex, cls_record: QueryClassRecord, ast_cache: dict[str, ast.Module | None], meta_cache: dict[str, _ClassMeta]) -> _ClassMeta:
    if cls_record.fqn not in meta_cache: meta_cache[cls_record.fqn] = _collect_class_metadata(_parse_module_cached(index, cls_record.owner_module, ast_cache), cls_record.short_name)
    return meta_cache[cls_record.fqn]

def _evaluate_member_key(index: RepositoryQueryIndex, member_cls: QueryClassRecord, declared_name: str, key_expr: _DirectKeyExpr, ast_cache: dict[str, ast.Module | None], meta_cache: dict[str, _ClassMeta]) -> str:
    if key_expr.attr_name == 'declared_name' and (not key_expr.is_call): return declared_name
    attrs: dict[str, str] = {}
    return_expr: ast.expr | None = None
    for anc_fqn in index.c3_mro(member_cls.fqn):
        if (anc := index.classes_by_fqn.get(anc_fqn)) is None: continue
        string_attrs, none_attrs, method_returns, _ = _class_metadata(index, anc, ast_cache, meta_cache)
        for attr_name, val in string_attrs.items(): attrs.setdefault(attr_name, val)
        for attr_name in none_attrs: attrs.setdefault(attr_name, '')
        if return_expr is None and key_expr.attr_name in method_returns: return_expr = method_returns[key_expr.attr_name]
    if not key_expr.is_call: return attrs.get(key_expr.attr_name, '')
    if return_expr is None: return ''
    ok, resolved = _eval_key_expr(return_expr, declared_name, attrs)
    return resolved if ok else ''

def enclosing_declared_family_root(index: RepositoryQueryIndex, target: QueryClassRecord) -> QueryClassRecord | None:
    if index.family_member_names(target): return target
    outermost: QueryClassRecord | None = None
    for anc_fqn in index.c3_mro(target.fqn)[1:]:
        if (anc := index.classes_by_fqn.get(anc_fqn)) is not None and target.fqn in index.family_member_names(anc).values(): outermost = anc
    return outermost

def _resolve_target_class(index: RepositoryQueryIndex, module_name: str, imports: dict[str, str], local_classes: set[str], target_name: str) -> QueryClassRecord | None:
    return local if target_name in local_classes and (local := index.classes_by_fqn.get(f'{module_name}.{target_name}')) is not None else resolved if (imported_fqn := imports.get(target_name)) and (resolved := index.classes_by_fqn.get(imported_fqn)) is not None else matches[0] if len((matches := index.find_classes(target_name))) == 1 else None

def find_companion_family_joins(index: RepositoryQueryIndex, target: QueryClassRecord) -> tuple[CompanionFamilyJoin, ...]:
    if (source_root := enclosing_declared_family_root(index, target)) is None or not (source_members := index.family_member_names(source_root)): return ()
    names: set[str] = {'declared_name'}
    for anc_fqn in index.c3_mro(source_root.fqn):
        if (anc := index.classes_by_fqn.get(anc_fqn)) is None: continue
        names.update((member[0] for member in anc.members))
        names.update((field[0] for field in anc.dataclass_fields))
    valid_producers = frozenset(names)
    source_family_tokens = frozenset({source_root.short_name} | {fqn.rsplit('.', 1)[-1] for fqn in source_members.values()})
    ast_cache: dict[str, ast.Module | None] = {}
    meta_cache: dict[str, _ClassMeta] = {}
    joins: list[CompanionFamilyJoin] = []
    seen_joins: set[tuple[str, str, str, int]] = set()
    for module_name, mod in index.modules_by_name.items():
        try: source_text = Path(mod.source_path).read_text(encoding='utf-8')
        except OSError: continue
        if 'member_named' not in source_text and 'member_or_default' not in source_text or (tree := _parse_module_cached(index, module_name, ast_cache)) is None: continue
        lookup_sites, forward_sites, imports, local_classes = _scan_module_joins(tree)
        rel_file = index.relpath(mod.source_path)
        mentions_source = any((tok in source_text for tok in source_family_tokens))
        for site in lookup_sites:
            if (target_cls := _resolve_target_class(index, module_name, imports, local_classes, site.target_name)) is None or target_cls.fqn == source_root.fqn or (not (target_members := index.family_member_names(target_cls))):
                continue
            discovery_pkg = _class_metadata(index, target_cls, ast_cache, meta_cache)[3]
            for key_expr in site.candidate_key_exprs(forward_sites):
                if key_expr.attr_name not in valid_producers or (key_expr.attr_name == 'declared_name' and (not mentions_source)) or (dedup_key := (key_expr.attr_name, target_cls.fqn, rel_file, site.lineno)) in seen_joins:
                    continue
                entries: list[CompanionFamilyJoinEntry] = []
                for declared_name, member_fqn in sorted(source_members.items()):
                    if (member_cls := index.classes_by_fqn.get(member_fqn)) is None or not (resolved_key := _evaluate_member_key(index, member_cls, declared_name, key_expr, ast_cache, meta_cache)): continue
                    matched_fqn = target_members.get(resolved_key, '')
                    matched_loc = f'{index.relpath(index.module_source_path(matched_cls.owner_module))}:{matched_cls.start_line}' if matched_fqn and (matched_cls := index.classes_by_fqn.get(matched_fqn)) is not None else ''
                    entries.append(CompanionFamilyJoinEntry(source_fqn=member_fqn, source_short=member_cls.short_name, resolved_key=resolved_key, target_fqn=matched_fqn, target_location=matched_loc, expected_module=f'{discovery_pkg}.{resolved_key}' if discovery_pkg and (not matched_fqn) else ''))
                if entries and (mentions_source or any((not entry.is_missing for entry in entries))):
                    seen_joins.add(dedup_key)
                    joins.append(CompanionFamilyJoin(source_family_fqn=source_root.fqn, key_producer=key_expr.attr_name, key_is_call=key_expr.is_call, target_family_fqn=target_cls.fqn, lookup_method=site.lookup_method, site_file=rel_file, site_line=site.lineno, entries=tuple(entries)))
    return tuple(joins)

def _insert_before_next_hint(lines: list[str], extra: Sequence[str]) -> list[str]:
    for idx, line in enumerate(lines):
        if line.startswith('Next:'):
            insert_at = idx - 1 if idx > 0 and (not lines[idx - 1]) else idx
            return [*lines[:insert_at], *extra, *lines[insert_at:]]
    return [*lines, *extra]

def _with_companion_joins(index: RepositoryQueryIndex, result: QueryResult, target_cls: QueryClassRecord, *, focus_member_fqn: str) -> QueryResult:
    companion_joins = find_companion_family_joins(index, target_cls)
    serialized = [join.to_payload() for join in companion_joins]
    if not companion_joins: return result.extended((), companion_family_joins=serialized)
    join_lines = [f'  companion family joins ({len(companion_joins)}):']
    for join in companion_joins: join_lines.extend(join.render_lines(focus_member_fqn=focus_member_fqn))
    return QueryResult.from_lines(_insert_before_next_hint(result.text.splitlines(), join_lines), {**result.json_payload, 'companion_family_joins': serialized}, exit_code=result.exit_code)

def attach_mro_companion_joins(index: RepositoryQueryIndex, result: QueryResult) -> QueryResult:
    raw_fqn = result.json_payload.get('fqn')
    fqn_key = f'{raw_fqn}' if raw_fqn else ''
    return result if (target_cls := (index.classes_by_fqn.get(fqn_key) if fqn_key else None)) is None else _with_companion_joins(index, result, target_cls, focus_member_fqn='' if enclosing_declared_family_root(index, target_cls) is target_cls else target_cls.fqn)

def attach_family_keys_companion_joins(index: RepositoryQueryIndex, result: QueryResult, re_execute: Callable[[str], QueryResult]) -> QueryResult:
    if (requested := (index.classes_by_fqn.get(family_key) if (family_key := (f'{raw_family}' if (raw_family := result.json_payload.get('family')) else '')) else None)) is None: return result
    target_cls = requested
    focus_member_fqn = ''
    if not index.family_member_names(requested) and (enclosing := enclosing_declared_family_root(index, requested)) is not None:
        result = re_execute(enclosing.fqn)
        target_cls = enclosing
        focus_member_fqn = requested.fqn
    return _with_companion_joins(index, result, target_cls, focus_member_fqn=focus_member_fqn)
