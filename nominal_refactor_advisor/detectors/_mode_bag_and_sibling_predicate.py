from __future__ import annotations
import ast
from collections import defaultdict
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import DetectorConfig, PerModuleIssueDetector, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.extract_predicate import narrowing_loss_sites
from nominal_refactor_advisor.refactors.sibling_predicate import _ClassBodyCollector, _has_skipped_decorator, _is_bool_literal, _is_dunder, _is_none_literal, _iter_method_predicates, _name_only, _terminal_name
from nominal_refactor_advisor.relocation_observations import ScopedDefinition, function_nodes, optional_annotation, scoped_definitions
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_MIN_OPTIONAL_PARAMS = 2
_MIN_SIBLING_PREDICATE_METHODS = 3
_RECEIVER_NAMES = frozenset({'self', 'cls'})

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
        collector = _ClassBodyCollector()
        collector.visit(module.module)
        findings: list[RefactorFinding] = []
        class_names = {qn for qn, _ in collector.classes}
        emitted: set[tuple[str, str]] = set()
        family_hits: dict[tuple[str, str], dict[str, tuple[int, str, str]]] = defaultdict(dict)
        for qn, methods in collector.classes:
            by_key: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
            for m in methods:
                for ln, key, disp in _iter_method_predicates(m): by_key[key].setdefault(m.name, (ln, disp))
            cur, seen = (qn, set())
            while cur not in seen and (ps := [b for b in collector.class_bases.get(cur, ()) if b in class_names]):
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
