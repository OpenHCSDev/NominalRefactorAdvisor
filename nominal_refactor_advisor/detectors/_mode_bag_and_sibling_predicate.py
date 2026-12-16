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

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    PerModuleIssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import (
    ScopedDefinition,
    function_nodes,
    optional_annotation,
    scoped_definitions,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MIN_OPTIONAL_PARAMS = 2
_MIN_SIBLING_PREDICATE_METHODS = 3
_MIN_BOOLOP_EXPR_NODES = 8
_MIN_COMPARE_EXPR_NODES = 7
_QUANTIFIER_BUILTINS = frozenset({"all", "any"})
_SKIP_DECORATOR_NAMES = frozenset({"overload", "boundary_decoder"})
_RECEIVER_NAMES = frozenset({"self", "cls"})


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _terminal_name(expr: ast.expr) -> str:
    ref = ExpressionReference.decoded(expr)
    return ref.terminal_name or ""


class _AstMatchProbe(ShallowAstNodeProbe):
    """Base for single-node AST boolean probes owning `matched` and `matches_ast(node)`."""

    matched: bool = False

    @classmethod
    def matches_ast(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.matched


class _NameOnlyProbe(ShallowAstNodeProbe):
    """Extract identifier if `node` is an `ast.Name`, else empty string."""

    def __init__(self) -> None:
        self.name = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id

    @classmethod
    def extract(cls, node: ast.AST) -> str:
        probe = cls()
        probe.visit(node)
        return probe.name


class _LiteralKindProbe(ShallowAstNodeProbe):
    """Classify boolean and `None` literal constants in one `visit_Constant`."""

    def __init__(self) -> None:
        self.is_bool = False
        self.is_none = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_bool = node.value is True or node.value is False
        self.is_none = node.value is None

    @classmethod
    def is_bool_literal(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_bool

    @classmethod
    def is_none_literal(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_none


class _ClassDefProbe(_AstMatchProbe):
    """True iff `node` is an `ast.ClassDef`."""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.matched = True


class _DecoratorTargetProbe(ShallowAstNodeProbe):
    """Unwrap call decorators (`@dec(...)`) to their callable expression."""

    def __init__(self, expr: ast.expr) -> None:
        self.target = expr

    def visit_Call(self, node: ast.Call) -> None:
        self.target = node.func

    @classmethod
    def decorator_name(cls, decorator: ast.expr) -> str:
        probe = cls(decorator)
        probe.visit(decorator)
        return _terminal_name(probe.target)


class _IdentityOpProbe(ShallowAstNodeProbe):
    """Classify `is` and `is not` comparison operators without type switches."""

    def __init__(self) -> None:
        self.is_op = False
        self.is_identity = False

    def visit_Is(self, node: ast.Is) -> None:
        del node
        self.is_op = True
        self.is_identity = True

    def visit_IsNot(self, node: ast.IsNot) -> None:
        del node
        self.is_identity = True

    @classmethod
    def is_any_identity(cls, op: ast.cmpop) -> bool:
        probe = cls()
        probe.visit(op)
        return probe.is_identity

    @classmethod
    def is_exact_is(cls, op: ast.cmpop) -> bool:
        probe = cls()
        probe.visit(op)
        return probe.is_op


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


def _has_skipped_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        _DecoratorTargetProbe.decorator_name(decorator) in _SKIP_DECORATOR_NAMES
        for decorator in node.decorator_list
    )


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
        if is_test_module_path(module.file_path):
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


class _ExprNodeCounter(ast.NodeVisitor):
    """Count AST expression/operator nodes, excluding Load/Store/Del context markers."""

    def __init__(self) -> None:
        self.count = 0

    def visit_Load(self, node: ast.Load) -> None:
        del node

    def visit_Store(self, node: ast.Store) -> None:
        del node

    def visit_Del(self, node: ast.Del) -> None:
        del node

    def generic_visit(self, node: ast.AST) -> None:
        self.count += 1
        super().generic_visit(node)


def _expr_node_count(expr: ast.expr) -> int:
    counter = _ExprNodeCounter()
    counter.visit(expr)
    return counter.count


def _contains_none_identity_compare(expr: ast.Compare) -> bool:
    for op, comp in zip(expr.ops, expr.comparators, strict=True):
        if _IdentityOpProbe.is_any_identity(op) and _LiteralKindProbe.is_none_literal(comp):
            return True
    return False


class _TrivialGuardTermProbe(_AstMatchProbe):
    """True for bare names, attributes, `not <trivial>`, `x is None`, and `isinstance(...)`."""

    def visit_Name(self, node: ast.Name) -> None:
        del node
        self.matched = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        del node
        self.matched = True

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if _NotOpProbe.matches_ast(node.op):
            self.matched = self.matches_ast(node.operand)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.matched = _contains_none_identity_compare(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.matched = _NameOnlyProbe.extract(node.func) == "isinstance"


class _NotOpProbe(_AstMatchProbe):
    def visit_Not(self, node: ast.Not) -> None:
        del node
        self.matched = True


class _OuterNotStripper(ShallowAstNodeProbe):
    def __init__(self, expr: ast.expr) -> None:
        self.result = expr

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if _NotOpProbe.matches_ast(node.op):
            self.result = self.strip(node.operand)

    @classmethod
    def strip(cls, expr: ast.expr) -> ast.expr:
        probe = cls(expr)
        probe.visit(expr)
        return probe.result


class _ComprehensionProbe(_AstMatchProbe):
    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        del node
        self.matched = True

    def visit_ListComp(self, node: ast.ListComp) -> None:
        del node
        self.matched = True

    def visit_SetComp(self, node: ast.SetComp) -> None:
        del node
        self.matched = True


class _NontrivialPredicateProbe(_AstMatchProbe):
    """Classify non-trivial boolean predicates: quantifier comps, compound BoolOps, rich Compares."""

    def visit_Call(self, node: ast.Call) -> None:
        fn_name = _NameOnlyProbe.extract(node.func)
        if fn_name in _QUANTIFIER_BUILTINS and len(node.args) == 1:
            self.matched = _ComprehensionProbe.matches_ast(node.args[0])

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if len(node.values) < 2:
            return
        if _expr_node_count(node) < _MIN_BOOLOP_EXPR_NODES:
            return
        self.matched = any(
            not _TrivialGuardTermProbe.matches_ast(value) for value in node.values
        )

    def visit_Compare(self, node: ast.Compare) -> None:
        if _contains_none_identity_compare(node):
            return
        self.matched = (
            len(node.ops) >= 2 or _expr_node_count(node) >= _MIN_COMPARE_EXPR_NODES
        )


class _TargetBinder(ast.NodeTransformer):
    """Bind comprehension target identifiers to canonical `_v0`, `_v1`, ... names."""

    def __init__(self, normalizer: _AlphaNormalizer, mapping: dict[str, str]) -> None:
        self._normalizer = normalizer
        self._mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.AST:
        replacement = self._normalizer.next_placeholder()
        self._mapping[node.id] = replacement
        return ast.Name(id=replacement, ctx=node.ctx)

    def visit_Tuple(self, node: ast.Tuple) -> ast.AST:
        return ast.Tuple(
            elts=[self.visit(elt) for elt in node.elts],
            ctx=node.ctx,
        )


class _AlphaNormalizer(ast.NodeTransformer):
    """Alpha-normalize comprehension loop targets so `all(k == ...)` and `all(kl == ...)` match."""

    def __init__(self) -> None:
        self._scopes: list[dict[str, str]] = []
        self._counter = 0

    def next_placeholder(self) -> str:
        name = f"_v{self._counter}"
        self._counter += 1
        return name

    def _visit_comprehension_expr(
        self,
        generators: list[ast.comprehension],
        elt: ast.expr,
    ) -> tuple[list[ast.comprehension], ast.expr]:
        mapping: dict[str, str] = {}
        binder = _TargetBinder(self, mapping)
        new_gens: list[ast.comprehension] = []
        for gen in generators:
            iter_node = self.visit(gen.iter)
            self._scopes.append(mapping)
            new_target = binder.visit(gen.target)
            new_ifs = [self.visit(cond) for cond in gen.ifs]
            self._scopes.pop()
            new_gens.append(
                ast.comprehension(
                    target=new_target,
                    iter=iter_node,
                    ifs=new_ifs,
                    is_async=gen.is_async,
                )
            )
        self._scopes.append(mapping)
        visited_elt = self.visit(elt)
        self._scopes.pop()
        return new_gens, visited_elt

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        gens, elt = self._visit_comprehension_expr(node.generators, node.elt)
        return ast.GeneratorExp(elt=elt, generators=gens)

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        gens, elt = self._visit_comprehension_expr(node.generators, node.elt)
        return ast.ListComp(elt=elt, generators=gens)

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        gens, elt = self._visit_comprehension_expr(node.generators, node.elt)
        return ast.SetComp(elt=elt, generators=gens)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        for scope in reversed(self._scopes):
            if node.id in scope:
                return ast.Name(id=scope[node.id], ctx=node.ctx)
        return node


def _normalize_predicate_key(expr: ast.expr) -> str:
    copied = ast.parse(ast.unparse(expr), mode="eval").body
    normalized = _AlphaNormalizer().visit(copied)
    return ast.unparse(normalized)


class _PredicateTestProbe(ShallowAstNodeProbe):
    """Extract non-trivial boolean predicate from control-flow/assertion nodes."""

    def __init__(self) -> None:
        self.hits: list[tuple[int, str, str]] = []

    def _record(self, lineno: int, test: ast.expr) -> None:
        candidate = _OuterNotStripper.strip(test)
        if _NontrivialPredicateProbe.matches_ast(candidate):
            self.hits.append(
                (lineno, _normalize_predicate_key(candidate), ast.unparse(candidate))
            )

    def visit_If(self, node: ast.If) -> None:
        self._record(node.lineno, node.test)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._record(node.lineno, node.test)

    def visit_While(self, node: ast.While) -> None:
        self._record(node.lineno, node.test)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._record(node.lineno, node.test)


def _iter_method_predicates(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[tuple[int, str, str]]:
    probe = _PredicateTestProbe()
    for node in function_nodes(method):
        probe.visit(node)
    yield from probe.hits


class _ClassBodyCollector(ast.NodeVisitor):
    """Collect every class in a module along with its direct non-dunder methods."""

    def __init__(self) -> None:
        self._prefix: list[str] = []
        self.classes: list[tuple[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._prefix.append(node.name)
        qualname = ".".join(self._prefix)
        methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        method_collector = _DirectMethodCollector(methods)
        for stmt in node.body:
            method_collector.visit(stmt)
        self.classes.append((qualname, methods))
        for stmt in node.body:
            self.visit(stmt)
        self._prefix.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node


class _DirectMethodCollector(ShallowAstNodeProbe):
    def __init__(self, target: list[ast.FunctionDef | ast.AsyncFunctionDef]) -> None:
        self._target = target

    def _add(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not _is_dunder(node.name) and not _has_skipped_decorator(node):
            self._target.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._add(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._add(node)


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
        if is_test_module_path(module.file_path):
            return []
        collector = _ClassBodyCollector()
        collector.visit(module.module)
        findings: list[RefactorFinding] = []
        for class_qualname, methods in collector.classes:
            by_key: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
            for method in methods:
                for lineno, key, display in _iter_method_predicates(method):
                    if method.name not in by_key[key]:
                        by_key[key][method.name] = (lineno, display)
            class_symbol = f"{module.module_name}.{class_qualname}"
            for key in sorted(by_key):
                matched_methods = by_key[key]
                if len(matched_methods) < _MIN_SIBLING_PREDICATE_METHODS:
                    continue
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
                summary = (
                    f"`{class_symbol}` repeats non-trivial predicate `{display_expr}` across "
                    f"{len(ordered)} sibling methods ({method_names}); extract one shared "
                    "predicate helper or lift it onto a shared policy base."
                )
                findings.append(self.build_finding(summary, evidence))
        return findings
