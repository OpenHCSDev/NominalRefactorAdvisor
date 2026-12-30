from __future__ import annotations
from typing import Any
import ast
from collections import defaultdict
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import DetectorConfig, PerModuleIssueDetector, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.extract_predicate import narrowing_loss_sites
from nominal_refactor_advisor.refactors.sibling_predicate import class_body_collector_visit, _has_skipped_decorator, _is_bool_literal, _is_dunder, _is_none_literal, _iter_method_predicates, _name_only, _terminal_name
from nominal_refactor_advisor.relocation_observations import ScopedDefinition, function_nodes, optional_annotation, scoped_definitions
from nominal_refactor_advisor.semantic_match import as_ast
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_MIN_OPTIONAL_PARAMS = 2
_MIN_SIBLING_PREDICATE_METHODS = 3
_RECEIVER_NAMES = frozenset({'self', 'cls'})

def _paired_has_presence_sentinels(cls_node: ast.ClassDef) -> list[tuple[str, str, int]]:
    if any((_terminal_name(b) == 'Protocol' for b in cls_node.bases)):
        return []
    has_flags: list[tuple[str, str, int]] = []
    defaulted_slots: list[str] = []
    for stmt in cls_node.body:
        ann = as_ast(stmt, ast.AnnAssign)
        if not ann or not ann.value:
            continue
        tgt = as_ast(ann.target, ast.Name)
        if not tgt:
            continue
        fname = tgt.id
        if fname.startswith('has_') and len(fname) > 4:
            if _terminal_name(ann.annotation) == 'bool' and ast.unparse(ann.value) == 'False':
                has_flags.append((fname, fname[4:], ann.lineno))
                continue
        defaulted_slots.append(fname)
    if len(has_flags) < 2 or not defaulted_slots:
        return []
    pairs: list[tuple[str, str, int]] = []
    for flag_nm, stem, ln in has_flags:
        companion = next(
            (slot for slot in defaulted_slots if slot == stem or slot.startswith(f'{stem}_') or slot.endswith(f'_{stem}')),
            '',
        )
        if companion:
            pairs.append((flag_nm, companion, ln))
    return pairs


def _mode_bag_signature(defn: ScopedDefinition) -> tuple[ScopedDefinition, frozenset[str], frozenset[str]] | None:
    fn = defn.node
    pos = (*fn.args.posonlyargs, *fn.args.args)
    pad = len(pos) - len(fn.args.defaults)
    defaults = {a.arg: (fn.args.defaults[i - pad] if i >= pad else None) for i, a in enumerate(pos)}
    defaults.update(zip((a.arg for a in fn.args.kwonlyargs), fn.args.kw_defaults, strict=True))
    is_method = isinstance(defn.owner, ast.ClassDef)
    bools, opts = (set(), set())
    for idx, arg in enumerate((*pos, *fn.args.kwonlyargs)):
        if is_method and idx == 0 and arg.arg in _RECEIVER_NAMES: continue
        if optional_annotation(arg.annotation): opts.add(arg.arg)
        elif (arg.annotation and _terminal_name(arg.annotation) == 'bool') or ((d := defaults.get(arg.arg)) is not None and _is_bool_literal(d)): bools.add(arg.arg)
    return (defn, frozenset(bools), frozenset(opts)) if bools and len(opts) >= _MIN_OPTIONAL_PARAMS else None

class ModeBagParametersDetector(PerModuleIssueDetector):
    detector_id = 'mode_bag_parameters'
    finding_spec = finding_spec_template(PatternId.MODE_BAG_PARAMETERS, 'Boolean mode switch and multiple optional parameters form a mode bag', 'A function or method taking a `bool` mode switch alongside two or more `X | None` parameters that select execution branches (even when `is not None` checks are inlined at the leaf instead of passed to a helper) restates a polymorphic policy/mode family across its signature and callers (Paper1 Thm 4.6; IMPL-7, IMPL-9).', 'replace the `(bool, X | None, Y | None, ...)` parameter bag with a single polymorphic policy/mode family member', 'a non-dunder function or method with >= 1 `bool` parameter and >= 2 `X | None` parameters where the body branches on both, or a caller forwarding that mode bag into such a callee', (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.ATTRIBUTE_PROBE))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if is_test_module_path(module.file_path) or 'def ' not in module.source: return []
        cands = [sig for d in scoped_definitions(module) if not _is_dunder(d.node.name) and not _has_skipped_decorator(d.node) and (sig := _mode_bag_signature(d)) is not None]
        if not cands: return []
        findings: list[RefactorFinding] = []
        leaf_names, leaf_ids = (set(), set())
        for defn, bool_params, opt_params in cands:
            b_hit, o_hit, lines = (set(), set(), set())
            for node in function_nodes(defn.node):
                if isinstance(node, (ast.If, ast.IfExp)):
                    tnames = frozenset((node.test.id,)) if isinstance(node.test, ast.Name) else frozenset()
                    hb = tnames & bool_params
                    if isinstance(node, ast.If):
                        is_default_init = not node.orelse and len(node.body) == 1 and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Is) and _is_none_literal(node.test.comparators[0]) and isinstance(node.body[0], ast.Assign) and len(node.body[0].targets) == 1 and _name_only(node.test.left) == _name_only(node.body[0].targets[0])
                        init_name = _name_only(node.test.left) if is_default_init else ''
                        ho = {o for o in tnames & opt_params if o != init_name}
                    else: ho = {o for o in tnames & opt_params if _name_only(node.body) != o and _name_only(node.orelse) != o}
                    if hb or ho:
                        b_hit.update(hb)
                        o_hit.update(ho)
                        lines.add(node.lineno)
            if not b_hit or len(o_hit) < _MIN_OPTIONAL_PARAMS: continue
            leaf_names.add(defn.node.name)
            leaf_ids.add(id(defn.node))
            sym = f'{module.module_name}.{defn.qualname}'
            ev = (SourceLocation(file_path=module.file_path, line=defn.node.lineno, symbol=sym), *(SourceLocation(file_path=module.file_path, line=ln, symbol=sym) for ln in sorted(lines)[:5]))
            findings.append(self.build_finding(f"`{sym}` branches on a mode bag: bool switch ({', '.join(sorted(b_hit))}) plus {len(o_hit)} optional parameters ({', '.join(sorted(o_hit))}); replace the parameter bag with a polymorphic policy/mode family instead of inlining `is not None` branches.", ev))
        if not leaf_names: return findings
        for defn, bool_params, opt_params in cands:
            if id(defn.node) in leaf_ids: continue
            for node in function_nodes(defn.node):
                if not isinstance(node, ast.Call) or (callee := _terminal_name(node.func)) not in leaf_names: continue
                fwd = {n for e in (*node.args, *(kw.value for kw in node.keywords)) if (n := _name_only(e))}
                fb, fo = (fwd & bool_params, fwd & opt_params)
                if fb and len(fo) >= _MIN_OPTIONAL_PARAMS:
                    sym = f'{module.module_name}.{defn.qualname}'
                    findings.append(self.build_finding(f"`{sym}` forwards mode bag ({', '.join(sorted(fb))}; {', '.join(sorted(fo))}) to `{callee}`; pass a single polymorphic policy/mode family member across the call boundary.", (SourceLocation(file_path=module.file_path, line=defn.node.lineno, symbol=sym), SourceLocation(file_path=module.file_path, line=node.lineno, symbol=sym))))
                    break
        return findings

class RepeatedSiblingPredicateDetector(PerModuleIssueDetector):
    detector_id = 'repeated_sibling_predicate'
    finding_spec = finding_spec_template(PatternId.REPEATED_SIBLING_PREDICATE, 'Sibling methods on one class repeat the same non-trivial boolean predicate', 'Three or more sibling methods or staticmethods on the same class duplicate the same non-trivial boolean predicate (such as an `all(...)`/`any(...)` comprehension or compound comparison), restating a shared invariant at every sibling instead of declaring one predicate helper or shared policy method (Paper1 Thm 4.7; IMPL-12).', 'extract the repeated predicate into one shared helper method on the class or policy base', 'three or more distinct non-dunder methods/staticmethods/classmethods on one class evaluating the exact same normalized non-trivial boolean predicate', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.METHOD_ROLE, ObservationTag.BRANCH_DISPATCH))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if is_test_module_path(module.file_path) or 'class ' not in module.source: return []
        _collector_coll_classes: list[Any] = []
        _collector_coll_class_bases: dict[Any, Any] = {}
        class_body_collector_visit(module.module, _f_coll_classes=_collector_coll_classes, _f_coll_class_bases=_collector_coll_class_bases)
        findings: list[RefactorFinding] = []
        class_names = {qn for qn, _ in (_collector_coll_classes)}
        emitted: set[tuple[str, str]] = set()
        family_hits: dict[tuple[str, str], dict[str, tuple[int, str, str]]] = defaultdict(dict)
        for qn, methods in (_collector_coll_classes):
            by_key: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
            for m in methods:
                for ln, key, disp in _iter_method_predicates(m): by_key[key].setdefault(m.name, (ln, disp))
            cur, seen = (qn, set())
            while cur not in seen and (ps := [b for b in (_collector_coll_class_bases).get(cur, ()) if b in class_names]):
                seen.add(cur)
                cur = ps[0]
            root, cls_sym = (cur, f'{module.module_name}.{qn}')
            methods_by_name = {m.name: m for m in methods}
            for key in sorted(by_key):
                matched = by_key[key]
                fm, (fln, fdisp) = min(matched.items(), key=lambda x: (x[1][0], x[0]))
                family_hits[root, key].setdefault(qn, (fln, fm, fdisp))
                if len(matched) < _MIN_SIBLING_PREDICATE_METHODS: continue
                emitted.add((root, key))
                ordered = sorted(matched.items(), key=lambda x: x[1][0])
                disp = ordered[0][1][1]
                ev = tuple((SourceLocation(file_path=module.file_path, line=ln, symbol=f'{cls_sym}.{mn}') for mn, (ln, _) in ordered[:6]))
                losses = narrowing_loss_sites(ast.parse(disp, mode='eval').body, [methods_by_name[mn] for mn, _ in ordered if mn in methods_by_name])
                mnames = ', '.join((mn for mn, _ in ordered))
                findings.append(self.build_finding(f'`{cls_sym}` repeats Optional/type-narrowing guard `{disp}` across {len(ordered)} sibling methods ({mnames}); a `-> bool` helper would lose static narrowing for `{losses[0][2]}` — extract a helper that returns the narrowed value (or `None`) instead.' if losses else f'`{cls_sym}` repeats non-trivial predicate `{disp}` across {len(ordered)} sibling methods ({mnames}); extract one shared predicate helper (`nra codemod extract-predicate {module.file_path} {qn} {disp!r} <helper_name>`).', ev))
        for (root, key), cmap in sorted(family_hits.items()):
            if (root, key) in emitted or len(cmap) < 2: continue
            ordered = sorted(cmap.items(), key=lambda x: (x[1][0], x[0]))
            rsym = f'{module.module_name}.{root}'
            findings.append(self.build_finding(f"`{rsym}` family repeats non-trivial predicate `{ordered[0][1][2]}` across {len(ordered)} family classes ({', '.join((f'{c}.{m}' for c, (_, m, _) in ordered[:5]))}); hoist one shared predicate helper onto `{rsym}`.", tuple((SourceLocation(file_path=module.file_path, line=ln, symbol=f'{module.module_name}.{c}.{m}') for c, (ln, m, _) in ordered[:6]))))
        return findings

def _const_int_slice(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
        return -node.operand.value
    return None

def _has_side_effect_expr(expr: ast.AST) -> bool:
    return any(isinstance(sub, (ast.Call, ast.NamedExpr)) for sub in ast.walk(expr))

class TupleSubscriptSideEffectDetector(PerModuleIssueDetector):
    detector_id = 'tuple_subscript_side_effect'
    finding_spec = finding_spec_template(
        PatternId.TUPLE_SUBSCRIPT_SIDE_EFFECT,
        'Subscripted tuple literal sequences side effects inside an expression',
        (
            'Packing side-effecting calls or walrus assignments into a constant-indexed tuple literal '
            '(`(side_effect(), expr)[1]`) hides statement sequencing inside an expression (often to freeze '
            'line numbers); write separate statements cleanly.'
        ),
        'ordinary sequential statements instead of a subscripted tuple literal',
        'a constant-indexed tuple literal whose discarded element(s) contain a call or walrus assignment',
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
        (ObservationTag.NORMALIZED_AST,),
    )
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if is_test_module_path(module.file_path) or '[' not in module.source:
            return []
        findings: list[RefactorFinding] = []
        seen_lines: set[tuple[int, str]] = set()
        def _scan_scope(nodes: list[ast.AST], symbol: str) -> None:
            for node in nodes:
                if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Tuple) or len(node.value.elts) < 2:
                    continue
                if (raw_idx := _const_int_slice(node.slice)) is None:
                    continue
                n_elts = len(node.value.elts)
                selected = raw_idx if raw_idx >= 0 else n_elts + raw_idx
                if not (0 <= selected < n_elts):
                    continue
                discarded = [elt for i, elt in enumerate(node.value.elts) if i != selected and _has_side_effect_expr(elt)]
                if not discarded or (key := (node.lineno, symbol)) in seen_lines:
                    continue
                seen_lines.add(key)
                sample = ast.unparse(discarded[0])
                if len(sample) > 64: sample = sample[:61] + '...'
                findings.append(self.build_finding(
                    f'`{symbol}` sequences side-effecting expression `{sample}` inside a subscripted tuple literal '
                    f'`(...)[{raw_idx}]`; write separate statements instead of packing side effects into a tuple subscript.',
                    (SourceLocation(file_path=module.file_path, line=node.lineno, symbol=symbol),),
                ))
        for defn in scoped_definitions(module):
            _scan_scope(list(function_nodes(defn.node)), f'{module.module_name}.{defn.qualname}')
        return findings

_MAPPING_TYPE_NAMES = frozenset({'dict', 'Dict', 'Mapping', 'MutableMapping', 'defaultdict', 'OrderedDict'})
_ERASED_VALUE_TYPES = frozenset({'Any', 'object'})

def _non_optional_mapping_value_type(ann: ast.expr | None) -> str | None:
    if ann is None:
        return None
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try: ann = ast.parse(ann.value, mode='eval').body
        except SyntaxError: return None
    if not (isinstance(ann, ast.Subscript) and _terminal_name(ann.value) in _MAPPING_TYPE_NAMES):
        return None
    if not (isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) == 2):
        return None
    val_ann = ann.slice.elts[1]
    if optional_annotation(val_ann) or (_terminal_name(val_ann) or '') in _ERASED_VALUE_TYPES:
        return None
    return ast.unparse(val_ann)

def _is_none_cmp_for_name(node: ast.Compare, target_name: str) -> str | None:
    if len(node.ops) != 1 or len(node.comparators) != 1 or not isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        return None
    lhs, rhs = node.left, node.comparators[0]
    if isinstance(lhs, ast.Name) and lhs.id == target_name and _is_none_literal(rhs):
        return 'is None' if isinstance(node.ops[0], ast.Is) else 'is not None'
    if isinstance(rhs, ast.Name) and rhs.id == target_name and _is_none_literal(lhs):
        return 'is None' if isinstance(node.ops[0], ast.Is) else 'is not None'
    return None

def _is_none_cmp_for_self_attr(node: ast.Compare, attr_name: str) -> bool:
    if len(node.ops) != 1 or len(node.comparators) != 1 or not isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        return False
    lhs, rhs = node.left, node.comparators[0]
    if isinstance(lhs, ast.Attribute) and isinstance(lhs.value, ast.Name) and lhs.value.id == 'self' and lhs.attr == attr_name and _is_none_literal(rhs):
        return True
    if isinstance(rhs, ast.Attribute) and isinstance(rhs.value, ast.Name) and rhs.value.id == 'self' and rhs.attr == attr_name and _is_none_literal(lhs):
        return True
    return False

def _dict_get_receiver_key(call: ast.Call) -> tuple[str, str] | None:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == 'get'):
        return None
    if len(call.args) == 1 and not call.keywords:
        pass
    elif len(call.args) == 2 and not call.keywords and _is_none_literal(call.args[1]):
        pass
    elif len(call.args) == 1 and len(call.keywords) == 1 and call.keywords[0].arg == 'default' and _is_none_literal(call.keywords[0].value):
        pass
    else:
        return None
    recv = call.func.value
    if isinstance(recv, ast.Name):
        return ('local', recv.id)
    if isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name) and recv.value.id == 'self':
        return ('self', recv.attr)
    return None

def _is_frozen_or_protocol_class(cls_node: ast.ClassDef) -> bool:
    for base in cls_node.bases:
        if (_terminal_name(base) or '') == 'Protocol':
            return True
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Call) and _terminal_name(dec.func) == 'dataclass':
            for kw in dec.keywords:
                if kw.arg == 'frozen' and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    return True
    return False

class ManufacturedAbsenceDetector(PerModuleIssueDetector):
    detector_id = 'manufactured_absence'
    finding_spec = finding_spec_template(
        PatternId.MANUFACTURED_ABSENCE,
        'Manufactured `None` via non-optional mapping `.get()` or lazy nullable `self._x = None` field',
        (
            'Calling `.get(k)` on a non-optional `dict[K, V]` and probing `is None` manufactures a `V | None` '
            'sentinel instead of checking key membership, and initializing lazy nullable `self._x: T | None = None` '
            'fields probed across methods bypasses `threaded_absence` instead of using `@cached_property` or '
            'nominal state subtypes (IDEN-3 / IMPL-9).'
        ),
        'membership check (`if k in d:` / `try: ... except KeyError:`) for non-optional mappings, and `@cached_property` or nominal state subtypes for lazy nullable fields',
        (
            '`.get(k)` followed by `is [not] None` on a non-optional `dict[K, V]`/`Mapping[K, V]`, '
            'or a nullable `self._x: T | None = None` attribute probed and lazily populated or checked across methods'
        ),
        (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.ATTRIBUTE_PROBE, ObservationTag.BRANCH_DISPATCH),
    )
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if is_test_module_path(module.file_path) or ('None' not in module.source and 'has_' not in module.source):
            return []
        findings: list[RefactorFinding] = []
        class_map_attrs: dict[int, dict[str, str]] = {}
        for defn in scoped_definitions(module):
            owner = defn.owner
            if isinstance(owner, ast.ClassDef) and id(owner) not in class_map_attrs:
                attrs: dict[str, str] = {}
                for stmt in owner.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and (vtype := _non_optional_mapping_value_type(stmt.annotation)):
                        attrs[stmt.target.id] = vtype
                for stmt in owner.body:
                    if isinstance(stmt, ast.FunctionDef) and stmt.name == '__init__':
                        for node in function_nodes(stmt):
                            if (
                                isinstance(node, ast.AnnAssign)
                                and isinstance(node.target, ast.Attribute)
                                and isinstance(node.target.value, ast.Name)
                                and node.target.value.id == 'self'
                                and (vtype := _non_optional_mapping_value_type(node.annotation))
                            ):
                                attrs[node.target.attr] = vtype
                class_map_attrs[id(owner)] = attrs
            fn = defn.node
            local_maps: dict[str, str] = {}
            for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
                if (vtype := _non_optional_mapping_value_type(arg.annotation)):
                    local_maps[arg.arg] = vtype
            nodes = list(function_nodes(fn))
            for node in nodes:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and (vtype := _non_optional_mapping_value_type(node.annotation)):
                    local_maps[node.target.id] = vtype
            self_maps = class_map_attrs.get(id(owner), {}) if isinstance(owner, ast.ClassDef) else {}
            if not local_maps and not self_maps:
                continue
            get_bindings: dict[str, tuple[str, str, int]] = {}
            for node in nodes:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call):
                    if (rk := _dict_get_receiver_key(node.value)) is not None:
                        vtype = local_maps.get(rk[1]) if rk[0] == 'local' else self_maps.get(rk[1])
                        if vtype is not None:
                            recv_label = rk[1] if rk[0] == 'local' else f'self.{rk[1]}'
                            get_bindings[node.targets[0].id] = (recv_label, vtype, node.lineno)
                elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name) and isinstance(node.value, ast.Call):
                    if (rk := _dict_get_receiver_key(node.value)) is not None:
                        vtype = local_maps.get(rk[1]) if rk[0] == 'local' else self_maps.get(rk[1])
                        if vtype is not None:
                            recv_label = rk[1] if rk[0] == 'local' else f'self.{rk[1]}'
                            get_bindings[node.target.id] = (recv_label, vtype, node.lineno)
            if not get_bindings:
                continue
            sym = f'{module.module_name}.{defn.qualname}'
            reported_vars: set[str] = set()
            for node in nodes:
                if not isinstance(node, ast.Compare):
                    continue
                for var_name, (recv_label, vtype, bind_line) in get_bindings.items():
                    if var_name in reported_vars:
                        continue
                    if (op_text := _is_none_cmp_for_name(node, var_name)) is not None:
                        reported_vars.add(var_name)
                        findings.append(self.build_finding(
                            f'`{sym}` manufactures `None` via `{recv_label}.get(...)` on non-optional mapping '
                            f'(value type `{vtype}`) and probes `{var_name} {op_text}` (IDEN-3 / IMPL-9); '
                            f'use `if key in {recv_label}:` or `try: ... except KeyError:` instead.',
                            (
                                SourceLocation(file_path=module.file_path, line=bind_line, symbol=sym),
                                SourceLocation(file_path=module.file_path, line=node.lineno, symbol=sym),
                            ),
                        ))
        for cls_node in (n for n in ast.walk(module.module) if isinstance(n, ast.ClassDef)):
            if _is_frozen_or_protocol_class(cls_node):
                continue
            nullable_fields: dict[str, int] = {}
            for stmt in cls_node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None and _is_none_literal(stmt.value) and optional_annotation(stmt.annotation):
                    nullable_fields[stmt.target.id] = stmt.lineno
            methods = [s for s in cls_node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for m in methods:
                if m.name != '__init__':
                    continue
                for node in function_nodes(m):
                    if (
                        isinstance(node, ast.AnnAssign)
                        and isinstance(node.target, ast.Attribute)
                        and isinstance(node.target.value, ast.Name)
                        and node.target.value.id == 'self'
                        and node.value is not None
                        and _is_none_literal(node.value)
                        and optional_annotation(node.annotation)
                    ):
                        nullable_fields.setdefault(node.target.attr, node.lineno)
            if not nullable_fields:
                continue
            non_init = [m for m in methods if not _is_dunder(m.name)]
            if not non_init:
                continue
            for attr_name, decl_line in sorted(nullable_fields.items()):
                probing_methods: list[tuple[str, int]] = []
                lazy_populating_methods: list[tuple[str, int]] = []
                for m in non_init:
                    m_nodes = list(function_nodes(m))
                    probe_line = next((n.lineno for n in m_nodes if isinstance(n, ast.Compare) and _is_none_cmp_for_self_attr(n, attr_name)), None)
                    if probe_line is None:
                        continue
                    probing_methods.append((m.name, probe_line))
                    writes_attr = any(
                        (
                            isinstance(n, ast.Assign)
                            and any(
                                isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == 'self'
                                and t.attr == attr_name
                                for t in n.targets
                            )
                        )
                        or (
                            isinstance(n, ast.AnnAssign)
                            and isinstance(n.target, ast.Attribute)
                            and isinstance(n.target.value, ast.Name)
                            and n.target.value.id == 'self'
                            and n.target.attr == attr_name
                            and n.value is not None
                        )
                        for n in m_nodes
                    )
                    if writes_attr:
                        lazy_populating_methods.append((m.name, probe_line))
                if not lazy_populating_methods and len(probing_methods) < 2:
                    continue
                cls_sym = f'{module.module_name}.{cls_node.name}'
                ev = [SourceLocation(file_path=module.file_path, line=decl_line, symbol=f'{cls_sym}.{attr_name}')]
                ev.extend(SourceLocation(file_path=module.file_path, line=ln, symbol=f'{cls_sym}.{mn}') for mn, ln in probing_methods[:4])
                if lazy_populating_methods:
                    findings.append(self.build_finding(
                        f'`{cls_sym}.{attr_name}` is initialized to `None` and lazily populated behind `self.{attr_name} is None` '
                        f'in `{lazy_populating_methods[0][0]}` (IDEN-3 / IMPL-9); replace manual lazy nullable caching with `@cached_property` '
                        f'or initialize eagerly on construction.',
                        tuple(ev),
                    ))
                else:
                    findings.append(self.build_finding(
                        f'`{cls_sym}.{attr_name}` is declared `T | None = None` and probed with `is [not] None` across '
                        f'{len(probing_methods)} methods ({", ".join(mn for mn, _ in probing_methods[:4])}) (IDEN-3 / IMPL-9); '
                        f'split into nominal state subtypes or initialize the required collaborator up front.',
                        tuple(ev),
                    ))
        if 'has_' in module.source:
            for node_c in ast.walk(module.module):
                cls_c = as_ast(node_c, ast.ClassDef)
                if not cls_c:
                    continue
                sentinel_pairs = _paired_has_presence_sentinels(cls_c)
                if len(sentinel_pairs) < 2:
                    continue
                cls_sym_c = f'{module.module_name}.{cls_c.name}'
                pair_desc = ', '.join((f'`{fl}`/`{sl}`' for fl, sl, _ln in sentinel_pairs[:4]))
                ev_c = tuple((SourceLocation(file_path=module.file_path, line=ln, symbol=f'{cls_sym_c}.{fl}') for fl, _sl, ln in sentinel_pairs[:4]))
                findings.append(self.build_finding(
                    f'`{cls_sym_c}` encodes manufactured absence via {len(sentinel_pairs)} paired `has_*` boolean presence flags and dummy-default value slots ({pair_desc}) to dodge `None` (Paper1 Thm 4.6; IDEN-3): split into distinct nominal value subtypes instead of a multi-flag tagged-union carrier.',
                    ev_c,
                ))
        return findings
