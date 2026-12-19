"""Structural detectors closing mode-bag inlining dodges (P160) and repeated sibling-method predicates (P161).

P160 (`ModeBagParametersDetector`): flags functions/methods taking a `bool` mode switch alongside
two or more `X | None` optional parameters (including `= None` defaults) when the body branches
on both the boolean and at least two optionals — or forwards that mode bag to a callee that does.
Inlining `is not None` checks at a defaulted leaf cannot dodge `threaded_absence` into leaving a
`(bool, X | None, Y | None)` mode bag behind instead of a polymorphic policy/mode family.

P161 (`RepeatedSiblingPredicateDetector`): flags three or more sibling methods (including
`@staticmethod` and `@classmethod`) on the same class duplicating the exact same non-trivial
boolean predicate (e.g. `all(kl == k_lens[0] for kl in k_lens)`).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    PerModuleIssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.extract_predicate import narrowing_loss_sites
from nominal_refactor_advisor.refactors.sibling_predicate import (
    _AstMatchProbe,
    _ClassBodyCollector,
    _IdentityOpProbe,
    _LiteralKindProbe,
    _NameOnlyProbe,
    _has_skipped_decorator,
    _is_dunder,
    _iter_method_predicates,
    _terminal_name,
)
from nominal_refactor_advisor.relocation_observations import (
    ScopedDefinition,
    function_nodes,
    optional_annotation,
    scoped_definitions,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MIN_OPTIONAL_PARAMS = 2
_MIN_SIBLING_PREDICATE_METHODS = 3
_RECEIVER_NAMES = frozenset({"self", "cls"})


class _ClassDefProbe(_AstMatchProbe):
    """True iff `node` is an `ast.ClassDef`."""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.matched = True


class _ReferencedNamesCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        self.names.add(node.id)

    @classmethod
    def collect(cls, expr: ast.AST) -> frozenset[str]:
        collector = cls()
        collector.visit(expr)
        return frozenset(collector.names)


def _is_bool_annotation(annotation: ast.expr | None = None) -> bool:
    if not annotation:
        return False
    return _terminal_name(annotation) == "bool"


def _has_bool_default(default_expr: ast.expr | None = None) -> bool:
    if not default_expr:
        return False
    return _LiteralKindProbe.is_bool_literal(default_expr)


def _parameter_defaults(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, ast.expr | None]:
    defaults: dict[str, ast.expr | None] = {}
    positional = [*fn.args.posonlyargs, *fn.args.args]
    pos_pad = len(positional) - len(fn.args.defaults)
    for index, arg in enumerate(positional):
        default_index = index - pos_pad
        defaults[arg.arg] = (
            fn.args.defaults[default_index] if default_index >= 0 else None
        )
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        defaults[arg.arg] = default
    return defaults


@dataclass(frozen=True, slots=True)
class _ModeBagSignature:
    """Extracted boolean-switch and optional-parameter sets for one function/method."""

    definition: ScopedDefinition
    bool_params: frozenset[str]
    optional_params: frozenset[str]

    @property
    def is_candidate(self) -> bool:
        return bool(self.bool_params) and len(self.optional_params) >= _MIN_OPTIONAL_PARAMS

    @classmethod
    def from_definition(cls, definition: ScopedDefinition) -> _ModeBagSignature:
        fn = definition.node
        defaults = _parameter_defaults(fn)
        is_method = _ClassDefProbe.matches_ast(definition.owner)
        all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
        bool_names: set[str] = set()
        optional_names: set[str] = set()
        for index, arg in enumerate(all_args):
            param_name = arg.arg
            if is_method and index == 0:
                if param_name in _RECEIVER_NAMES:
                    continue
            if optional_annotation(arg.annotation):
                optional_names.add(param_name)
                continue
            if _is_bool_annotation(arg.annotation) or _has_bool_default(
                defaults.get(param_name)
            ):
                bool_names.add(param_name)
        return cls(
            definition=definition,
            bool_params=frozenset(bool_names),
            optional_params=frozenset(optional_names),
        )


class _SingleParamIsNoneProbe(ShallowAstNodeProbe):
    """Return `param` if `expr` is `param is None`, else empty string."""

    def __init__(self) -> None:
        self.param = ""

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) != 1:
            return
        if not _IdentityOpProbe.is_exact_is(node.ops[0]):
            return
        if _LiteralKindProbe.is_none_literal(node.comparators[0]):
            self.param = _NameOnlyProbe.extract(node.left)

    @classmethod
    def matched_param(cls, expr: ast.expr) -> str:
        probe = cls()
        probe.visit(expr)
        return probe.param


class _SingleTargetAssignProbe(ShallowAstNodeProbe):
    """Return target variable name if `stmt` is `name = ...`, else empty string."""

    def __init__(self) -> None:
        self.target = ""

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self.target = _NameOnlyProbe.extract(node.targets[0])

    @classmethod
    def assigned_name(cls, stmt: ast.stmt) -> str:
        probe = cls()
        probe.visit(stmt)
        return probe.target


def _is_pure_default_fill_if(stmt: ast.If, param: str) -> bool:
    """Exclude single-arm `if x is None: x = default` normalization guards."""
    if stmt.orelse or len(stmt.body) != 1:
        return False
    if _SingleParamIsNoneProbe.matched_param(stmt.test) != param:
        return False
    return _SingleTargetAssignProbe.assigned_name(stmt.body[0]) == param


def _is_pure_default_fill_ifexp(expr: ast.IfExp, param: str) -> bool:
    """Exclude `x if x is not None else default` / `default if x is None else x`."""
    return (
        _NameOnlyProbe.extract(expr.body) == param
        or _NameOnlyProbe.extract(expr.orelse) == param
    )


class _ModeBagBranchProbe(ShallowAstNodeProbe):
    """Inspect a single AST node inside a function body for mode-bag branch usage."""

    def __init__(self, sig: _ModeBagSignature) -> None:
        self._sig = sig
        self.branched_bools: set[str] = set()
        self.branched_optionals: set[str] = set()
        self.branch_lines: set[int] = set()

    def visit_If(self, node: ast.If) -> None:
        test_names = _ReferencedNamesCollector.collect(node.test)
        hit_bools = test_names & self._sig.bool_params
        hit_opts = {
            opt
            for opt in (test_names & self._sig.optional_params)
            if not _is_pure_default_fill_if(node, opt)
        }
        if hit_bools or hit_opts:
            self.branched_bools.update(hit_bools)
            self.branched_optionals.update(hit_opts)
            self.branch_lines.add(node.lineno)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        test_names = _ReferencedNamesCollector.collect(node.test)
        hit_bools = test_names & self._sig.bool_params
        hit_opts = {
            opt
            for opt in (test_names & self._sig.optional_params)
            if not _is_pure_default_fill_ifexp(node, opt)
        }
        if hit_bools or hit_opts:
            self.branched_bools.update(hit_bools)
            self.branched_optionals.update(hit_opts)
            self.branch_lines.add(node.lineno)


def _branched_mode_bag_params(
    sig: _ModeBagSignature,
) -> tuple[frozenset[str], frozenset[str], tuple[int, ...]]:
    probe = _ModeBagBranchProbe(sig)
    for node in function_nodes(sig.definition.node):
        probe.visit(node)
    return (
        frozenset(probe.branched_bools),
        frozenset(probe.branched_optionals),
        tuple(sorted(probe.branch_lines)),
    )


class _ModeBagForwardCallProbe(ShallowAstNodeProbe):
    """Collect calls forwarding a mode bag to a confirmed leaf mode-bag callee."""

    def __init__(
        self, sig: _ModeBagSignature, leaf_mode_bag_names: frozenset[str]
    ) -> None:
        self._sig = sig
        self._leaf_names = leaf_mode_bag_names
        self.matches: list[tuple[int, str, frozenset[str], frozenset[str]]] = []

    def visit_Call(self, node: ast.Call) -> None:
        callee_name = _terminal_name(node.func)
        if callee_name not in self._leaf_names:
            return
        forwarded: set[str] = set()
        for arg in node.args:
            name = _NameOnlyProbe.extract(arg)
            if name:
                forwarded.add(name)
        for kw in node.keywords:
            name = _NameOnlyProbe.extract(kw.value)
            if name:
                forwarded.add(name)
        fwd_bools = frozenset(forwarded & self._sig.bool_params)
        fwd_opts = frozenset(forwarded & self._sig.optional_params)
        if fwd_bools and len(fwd_opts) >= _MIN_OPTIONAL_PARAMS:
            self.matches.append((node.lineno, callee_name, fwd_bools, fwd_opts))


def _forwarded_mode_bag_calls(
    sig: _ModeBagSignature,
    leaf_mode_bag_names: frozenset[str],
) -> list[tuple[int, str, frozenset[str], frozenset[str]]]:
    probe = _ModeBagForwardCallProbe(sig, leaf_mode_bag_names)
    for node in function_nodes(sig.definition.node):
        probe.visit(node)
    return probe.matches


class ModeBagParametersDetector(PerModuleIssueDetector):
    """P160: Flag `(bool, X | None, Y | None, ...)` mode bags branched at leaf or forwarded."""

    detector_id = "mode_bag_parameters"
    finding_spec = finding_spec_template(
        PatternId.MODE_BAG_PARAMETERS,
        "Boolean mode switch and multiple optional parameters form a mode bag",
        (
            "A function or method taking a `bool` mode switch alongside two or more `X | None` "
            "parameters that select execution branches (even when `is not None` checks are inlined "
            "at the leaf instead of passed to a helper) restates a polymorphic policy/mode family "
            "across its signature and callers (Paper1 Thm 4.6; IMPL-7, IMPL-9)."
        ),
        (
            "replace the `(bool, X | None, Y | None, ...)` parameter bag with a single "
            "polymorphic policy/mode family member"
        ),
        (
            "a non-dunder function or method with >= 1 `bool` parameter and >= 2 `X | None` "
            "parameters where the body branches on both, or a caller forwarding that mode bag "
            "into such a callee"
        ),
        (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.BRANCH_DISPATCH, ObservationTag.ATTRIBUTE_PROBE),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        if is_test_module_path(module.file_path) or "def " not in module.source:
            return []
        candidates: list[_ModeBagSignature] = []
        for definition in scoped_definitions(module):
            name = definition.node.name
            if _is_dunder(name) or _has_skipped_decorator(definition.node):
                continue
            sig = _ModeBagSignature.from_definition(definition)
            if sig.is_candidate:
                candidates.append(sig)
        if not candidates:
            return []

        findings: list[RefactorFinding] = []
        leaf_names: set[str] = set()
        leaf_sigs: set[int] = set()
        for sig in candidates:
            hit_bools, hit_opts, branch_lines = _branched_mode_bag_params(sig)
            if not hit_bools or len(hit_opts) < _MIN_OPTIONAL_PARAMS:
                continue
            leaf_names.add(sig.definition.node.name)
            leaf_sigs.add(id(sig.definition.node))
            symbol = f"{module.module_name}.{sig.definition.qualname}"
            bool_list = ", ".join(sorted(hit_bools))
            opt_list = ", ".join(sorted(hit_opts))
            evidence = (
                SourceLocation(
                    file_path=module.file_path,
                    line=sig.definition.node.lineno,
                    symbol=symbol,
                ),
                *(
                    SourceLocation(
                        file_path=module.file_path,
                        line=line,
                        symbol=symbol,
                    )
                    for line in branch_lines[:5]
                ),
            )
            summary = (
                f"`{symbol}` branches on a mode bag: bool switch ({bool_list}) plus "
                f"{len(hit_opts)} optional parameters ({opt_list}); replace the parameter bag "
                "with a polymorphic policy/mode family instead of inlining `is not None` branches."
            )
            findings.append(self.build_finding(summary, evidence))

        if not leaf_names:
            return findings

        frozen_leaf_names = frozenset(leaf_names)
        for sig in candidates:
            if id(sig.definition.node) in leaf_sigs:
                continue
            forwarded = _forwarded_mode_bag_calls(sig, frozen_leaf_names)
            if not forwarded:
                continue
            symbol = f"{module.module_name}.{sig.definition.qualname}"
            first_line, callee_name, fwd_bools, fwd_opts = forwarded[0]
            bool_list = ", ".join(sorted(fwd_bools))
            opt_list = ", ".join(sorted(fwd_opts))
            fwd_evidence = (
                SourceLocation(
                    file_path=module.file_path,
                    line=sig.definition.node.lineno,
                    symbol=symbol,
                ),
                SourceLocation(
                    file_path=module.file_path,
                    line=first_line,
                    symbol=symbol,
                ),
            )
            summary = (
                f"`{symbol}` forwards mode bag ({bool_list}; {opt_list}) to `{callee_name}`; "
                "pass a single polymorphic policy/mode family member across the call boundary."
            )
            findings.append(self.build_finding(summary, fwd_evidence))

        return findings


# ---------------------------------------------------------------------------
# P161: RepeatedSiblingPredicateDetector
# ---------------------------------------------------------------------------


class RepeatedSiblingPredicateDetector(PerModuleIssueDetector):
    """P161: Flag >= 3 sibling methods on one class repeating the same non-trivial predicate."""

    detector_id = "repeated_sibling_predicate"
    finding_spec = finding_spec_template(
        PatternId.REPEATED_SIBLING_PREDICATE,
        "Sibling methods on one class repeat the same non-trivial boolean predicate",
        (
            "Three or more sibling methods or staticmethods on the same class duplicate the "
            "same non-trivial boolean predicate (such as an `all(...)`/`any(...)` comprehension "
            "or compound comparison), restating a shared invariant at every sibling instead of "
            "declaring one predicate helper or shared policy method (Paper1 Thm 4.7; IMPL-12)."
        ),
        "extract the repeated predicate into one shared helper method on the class or policy base",
        (
            "three or more distinct non-dunder methods/staticmethods/classmethods on one class "
            "evaluating the exact same normalized non-trivial boolean predicate"
        ),
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.METHOD_ROLE, ObservationTag.BRANCH_DISPATCH),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        if is_test_module_path(module.file_path) or "class " not in module.source:
            return []
        collector = _ClassBodyCollector()
        collector.visit(module.module)
        findings: list[RefactorFinding] = []
        class_names = {qualname for qualname, _ in collector.classes}
        emitted_class_keys: set[tuple[str, str]] = set()
        family_hits: dict[tuple[str, str], dict[str, tuple[int, str, str]]] = defaultdict(dict)

        def _family_root(qualname: str) -> str:
            cur = qualname
            seen: set[str] = set()
            while cur not in seen:
                seen.add(cur)
                parents = [b for b in collector.class_bases.get(cur, ()) if b in class_names]
                if not parents:
                    return cur
                cur = parents[0]
            return cur

        for class_qualname, methods in collector.classes:
            by_key: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
            for method in methods:
                for lineno, key, display in _iter_method_predicates(method):
                    if method.name not in by_key[key]:
                        by_key[key][method.name] = (lineno, display)
            class_symbol = f"{module.module_name}.{class_qualname}"
            root = _family_root(class_qualname)
            for key in sorted(by_key):
                matched_methods = by_key[key]
                first_method, (first_line, first_disp) = min(
                    matched_methods.items(), key=lambda item: (item[1][0], item[0])
                )
                if class_qualname not in family_hits[(root, key)]:
                    family_hits[(root, key)][class_qualname] = (first_line, first_method, first_disp)
                if len(matched_methods) < _MIN_SIBLING_PREDICATE_METHODS:
                    continue
                emitted_class_keys.add((root, key))
                ordered = sorted(matched_methods.items(), key=lambda item: item[1][0])
                method_names = ", ".join(name for name, _ in ordered)
                display_expr = ordered[0][1][1]
                evidence = tuple(
                    SourceLocation(
                        file_path=module.file_path,
                        line=lineno,
                        symbol=f"{class_symbol}.{method_name}",
                    )
                    for method_name, (lineno, _disp) in ordered[:6]
                )
                methods_by_name = {m.name: m for m in methods}
                matched_method_nodes = [
                    methods_by_name[name] for name, _ in ordered if name in methods_by_name
                ]
                narrowing_losses = narrowing_loss_sites(
                    ast.parse(display_expr, mode="eval").body, matched_method_nodes
                )
                if narrowing_losses:
                    narrowed_expr = narrowing_losses[0][2]
                    summary = (
                        f"`{class_symbol}` repeats Optional/type-narrowing guard `{display_expr}` "
                        f"across {len(ordered)} sibling methods ({method_names}); a `-> bool` "
                        f"helper would lose static narrowing for `{narrowed_expr}` — extract a "
                        f"helper that returns the narrowed value (or `None`) instead."
                    )
                else:
                    summary = (
                        f"`{class_symbol}` repeats non-trivial predicate `{display_expr}` across "
                        f"{len(ordered)} sibling methods ({method_names}); extract one shared "
                        f"predicate helper (`nra codemod extract-predicate {module.file_path} "
                        f"{class_qualname} {display_expr!r} <helper_name>`)."
                    )
                findings.append(self.build_finding(summary, evidence))

        for (root, key), class_map in sorted(family_hits.items()):
            if (root, key) in emitted_class_keys or len(class_map) < 2:
                continue
            ordered_classes = sorted(class_map.items(), key=lambda item: (item[1][0], item[0]))
            display_expr = ordered_classes[0][1][2]
            root_symbol = f"{module.module_name}.{root}"
            sites_label = ", ".join(
                f"{cls_name}.{method_name}" for cls_name, (_ln, method_name, _d) in ordered_classes[:5]
            )
            evidence = tuple(
                SourceLocation(
                    file_path=module.file_path,
                    line=lineno,
                    symbol=f"{module.module_name}.{cls_name}.{method_name}",
                )
                for cls_name, (lineno, method_name, _disp) in ordered_classes[:6]
            )
            summary = (
                f"`{root_symbol}` family repeats non-trivial predicate `{display_expr}` across "
                f"{len(ordered_classes)} family classes ({sites_label}); hoist one shared "
                f"predicate helper onto `{root_symbol}`."
            )
            findings.append(self.build_finding(summary, evidence))
        return findings
