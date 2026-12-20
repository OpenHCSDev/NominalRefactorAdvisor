"""Extract a repeated non-trivial boolean predicate across sibling methods onto one class helper (`P161`).

Paper1 Theorem 4.7 / IMPL-12: three or more sibling methods on one class evaluating the exact
same non-trivial boolean predicate restate one invariant at every sibling instead of declaring
it once on the owning class.

This module owns both the pure-AST sibling predicate classifier/normalizer (shared with
`RepeatedSiblingPredicateDetector`) and `ExtractSiblingPredicateHelperOperation`, keeping the
dependency direction strictly acyclic (`detectors -> refactors`).
"""

from __future__ import annotations

import ast
import builtins
import keyword
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import NonNestedScopeVisitor
from nominal_refactor_advisor.class_index import CompactModuleClassHeader
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.converter_chain import (
    MultilineAstSpanEdit,
    coalesce_multiline_span_edits,
)
from nominal_refactor_advisor.refactors.enum_switch_push import _LocalBindCollector
from nominal_refactor_advisor.refactors.sibling_override_block import (
    MethodBindingKind,
    _StaticMethodBinding,
    _method_binding_kind,
)
from nominal_refactor_advisor.relocation_observations import function_nodes
from nominal_refactor_advisor.source_geometry import SourceByteSpan

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_IDENT_WORDS_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9]*")
_MIN_BOOLOP_EXPR_NODES = 8
_MIN_COMPARE_EXPR_NODES = 7
_QUANTIFIER_BUILTINS = frozenset({"all", "any"})
_PREDICATE_NAME_STOPWORDS: frozenset[str] = (
    frozenset(kw.lower() for kw in keyword.kwlist)
    | frozenset({"self", "cls"})
    | _QUANTIFIER_BUILTINS
)
_SKIP_DECORATOR_NAMES = frozenset({"overload", "boundary_decoder"})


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


def _has_skipped_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        _DecoratorTargetProbe.decorator_name(decorator) in _SKIP_DECORATOR_NAMES
        for decorator in node.decorator_list
    )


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


class _NotOpProbe(_AstMatchProbe):
    def visit_Not(self, node: ast.Not) -> None:
        del node
        self.matched = True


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


class _ClassBodyCollector(ast.NodeVisitor):
    """Collect every class in a module along with its direct non-dunder methods."""

    def __init__(self) -> None:
        self._prefix: list[str] = []
        self.classes: list[tuple[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]] = []
        self.class_bases: dict[str, tuple[str, ...]] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._prefix.append(node.name)
        qualname = ".".join(self._prefix)
        self.class_bases[qualname] = tuple(
            ast.unparse(base).rsplit(".", 1)[-1] for base in node.bases
        )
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


class _UnsafeExprProbe(ast.NodeVisitor):
    """Detect side-effectful/control-flow expressions forbidden inside extracted predicates."""

    def __init__(self) -> None:
        self.unsafe_reason = ""

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        del node
        self.unsafe_reason = "contains walrus assignment (`:=`)"

    def visit_Yield(self, node: ast.Yield) -> None:
        del node
        self.unsafe_reason = "contains `yield`"

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        del node
        self.unsafe_reason = "contains `yield from`"

    def visit_Await(self, node: ast.Await) -> None:
        del node
        self.unsafe_reason = "contains `await`"

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node
        self.unsafe_reason = "contains nested `lambda`"

    @classmethod
    def check(cls, expr: ast.AST) -> str:
        probe = cls()
        probe.visit(expr)
        return probe.unsafe_reason


class _TargetNameCollector(ast.NodeVisitor):
    def __init__(self, target_set: set[str]) -> None:
        self._target_set = target_set

    def visit_Name(self, node: ast.Name) -> None:
        self._target_set.add(node.id)


class _FreeVarCollector(ast.NodeVisitor):
    """Collect names read by an expression that are not bound by comprehension targets."""

    def __init__(self) -> None:
        self._bound_scopes: list[set[str]] = []
        self.free_names: list[str] = []
        self._seen: set[str] = set()

    def _is_bound(self, name: str) -> bool:
        return any(name in scope for scope in self._bound_scopes)

    def _visit_comp(self, generators: list[ast.comprehension], *exprs: ast.AST) -> None:
        scope: set[str] = set()
        self._bound_scopes.append(scope)
        try:
            for gen in generators:
                self.visit(gen.iter)
                _TargetNameCollector(scope).visit(gen.target)
                for cond in gen.ifs:
                    self.visit(cond)
            for expr in exprs:
                self.visit(expr)
        finally:
            self._bound_scopes.pop()

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, node.elt)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, node.elt)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, node.key, node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if not self._is_bound(node.id) and node.id not in self._seen:
            self._seen.add(node.id)
            self.free_names.append(node.id)

    @classmethod
    def collect(cls, expr: ast.AST) -> tuple[str, ...]:
        collector = cls()
        collector.visit(expr)
        return tuple(collector.free_names)


class _PredicateOccurrenceCollector(NonNestedScopeVisitor):
    """Collect exact AST test expressions inside one method matching `target_key`."""

    def __init__(self, target_key: str) -> None:
        self._target_key = target_key
        self.matches: list[ast.expr] = []

    def _check_test(self, test: ast.expr) -> None:
        candidate = _OuterNotStripper.strip(test)
        if _NontrivialPredicateProbe.matches_ast(candidate):
            if _normalize_predicate_key(candidate) == self._target_key:
                self.matches.append(candidate)

    def visit_If(self, node: ast.If) -> None:
        self._check_test(node.test)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._check_test(node.test)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self._check_test(node.test)
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._check_test(node.test)
        self.generic_visit(node)


class _ClassNodeLocator(ast.NodeVisitor):
    def __init__(self, target_qualname: str) -> None:
        self._target = target_qualname
        self._stack: list[str] = []
        self.node: ast.ClassDef | None = None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        if ".".join(self._stack) == self._target:
            self.node = node
            return
        self.generic_visit(node)
        self._stack.pop()

    @classmethod
    def find(cls, module: ast.Module, target_qualname: str) -> ast.ClassDef | None:
        locator = cls(target_qualname)
        locator.visit(module)
        return locator.node


def _choose_helper_name(
    predicate_text: str,
    forbidden: frozenset[str],
    explicit: str | None,
) -> str:
    if explicit:
        if not explicit.isidentifier():
            raise NeedsInput(f"helper name `{explicit}` is not a valid identifier", NeededInput.OPERATION)
        if explicit in forbidden:
            raise NeedsInput(f"helper name `{explicit}` already exists on the class hierarchy", NeededInput.OPERATION)
        return explicit
    words = [
        w.lower()
        for w in _IDENT_WORDS_RE.findall(predicate_text)
        if w.lower() not in _PREDICATE_NAME_STOPWORDS
    ]
    stem = "_".join(words[:2]) if words else "shared"
    base = f"_matches_{stem}_predicate"
    if not base.isidentifier():
        base = "_matches_shared_predicate"
    candidate = base
    counter = 2
    while candidate in forbidden:
        candidate = f"{base}_{counter}"
        counter += 1
    return candidate


@dataclass(frozen=True, kw_only=True)
class ExtractSiblingPredicateHelperOperation(RepositorySourceReprovedOperation):
    """Extract a non-trivial boolean predicate repeated across >=3 sibling methods on one class."""

    predicate_key: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(),
        default="",
    )
    helper_name: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if not self.target.file_path:
            raise NeedsInput(
                "extract-sibling-predicate requires a target file path",
                NeededInput.OPERATION,
            )
        parsed = snapshot.parsed_module_for_source_path(self.target.file_path)
        class_qualname = self.target.qualname or ""
        if not class_qualname:
            raise NeedsInput("extract-sibling-predicate requires a class qualname", NeededInput.OPERATION)

        cls_node = _ClassNodeLocator.find(parsed.module, class_qualname)
        if cls_node is None:
            raise NeedsInput(
                f"class `{class_qualname}` not found in `{parsed.file_path}`",
                NeededInput.OPERATION,
            )

        collector = _ClassBodyCollector()
        collector.visit(parsed.module)
        methods = next(
            (m_list for qn, m_list in collector.classes if qn == class_qualname),
            (),
        )
        if len(methods) < 3:
            raise NeedsInput(
                f"class `{class_qualname}` has fewer than 3 direct non-dunder methods",
                NeededInput.PROOF,
            )

        target_key = self.predicate_key.strip()
        if not target_key:
            counts: dict[str, set[str]] = defaultdict(set)
            for method in methods:
                for _ln, key, _disp in _iter_method_predicates(method):
                    counts[key].add(method.name)
            viable = [(len(names), key) for key, names in counts.items() if len(names) >= 3]
            if not viable:
                raise NeedsInput(
                    f"no predicate is repeated across >=3 sibling methods on `{class_qualname}`",
                    NeededInput.PROOF,
                )
            viable.sort(key=lambda item: (-item[0], item[1]))
            target_key = viable[0][1]

        matched_by_method: list[
            tuple[ast.FunctionDef | ast.AsyncFunctionDef, MethodBindingKind, list[ast.expr]]
        ] = []
        for method in methods:
            occ = _PredicateOccurrenceCollector(target_key)
            for stmt in method.body:
                occ.visit(stmt)
            if occ.matches:
                matched_by_method.append((method, _method_binding_kind(method), occ.matches))

        if len(matched_by_method) < 3:
            raise NeedsInput(
                f"fewer than 3 sibling methods on `{class_qualname}` match the target predicate",
                NeededInput.PROOF,
            )

        mod_bindings = {name for name, _ in CompactModuleClassHeader.from_module(parsed).import_aliases}
        top_names = _LocalBindCollector()
        for top_stmt in parsed.module.body:
            top_names.visit(top_stmt)
        global_names = _BUILTIN_NAMES | mod_bindings | top_names.names

        canonical_expr: ast.expr | None = None
        canonical_free_locals: tuple[str, ...] | None = None
        uses_receiver = False
        receiver_param = ""
        receiver_binding: MethodBindingKind = MethodBindingKind()
        binding_types: set[type[MethodBindingKind]] = set()

        for method, binding, exprs in matched_by_method:
            binding_types.add(type(binding))
            pos_args = tuple(a.arg for a in (*method.args.posonlyargs, *method.args.args))
            first_param = binding.receiver_from_params(pos_args) if pos_args else ""
            for expr in exprs:
                unsafe = _UnsafeExprProbe.check(expr)
                if unsafe:
                    raise NeedsInput(
                        f"`{class_qualname}.{method.name}` predicate {unsafe}",
                        NeededInput.PROOF,
                    )
                free_vars = _FreeVarCollector.collect(expr)
                local_vars = tuple(v for v in free_vars if v not in global_names)
                if first_param and first_param in local_vars:
                    uses_receiver = True
                    receiver_param = first_param
                    receiver_binding = binding
                    non_recv = tuple(v for v in local_vars if v != first_param)
                else:
                    non_recv = local_vars
                if canonical_free_locals is None:
                    canonical_free_locals = non_recv
                    canonical_expr = expr
                elif non_recv != canonical_free_locals:
                    raise NeedsInput(
                        f"predicate free variables differ across sibling methods on `{class_qualname}` "
                        f"({canonical_free_locals} vs {non_recv})",
                        NeededInput.PROOF,
                    )

        assert canonical_expr is not None and canonical_free_locals is not None
        if uses_receiver and len(binding_types) > 1:
            kinds = sorted(cls.__name__ for cls in binding_types)
            raise NeedsInput(
                f"predicate uses receiver across mixed method kinds ({kinds}) on `{class_qualname}`",
                NeededInput.PROOF,
            )

        class_index = snapshot.compact_class_index
        cls_sym = f"{parsed.module_name}.{class_qualname}"
        forbidden: set[str] = set()
        for sym in (
            cls_sym,
            *class_index.ancestor_symbols(cls_sym),
            *class_index.descendant_symbols(cls_sym),
        ):
            rec = class_index.class_for(sym)
            if rec is not None:
                forbidden.update(rec.direct_declared_member_names)
        for stmt in cls_node.body:
            top_names_cls = _LocalBindCollector()
            top_names_cls.visit(stmt)
            forbidden.update(top_names_cls.names)

        expr_src = ast.get_source_segment(parsed.source, canonical_expr) or ast.unparse(canonical_expr)
        helper_name = _choose_helper_name(expr_src, frozenset(forbidden), self.helper_name)

        lines = parsed.source.splitlines(keepends=True)
        first_method = matched_by_method[0][0]
        first_method_line = first_method.lineno
        line_text = lines[first_method_line - 1]
        method_indent = line_text[: len(line_text) - len(line_text.lstrip(" \t"))]
        body_indent = method_indent + "    "
        params_list = list(canonical_free_locals)

        param_ann_by_name: dict[str, str] = {}
        for arg in (
            *first_method.args.posonlyargs,
            *first_method.args.args,
            *first_method.args.kwonlyargs,
        ):
            for ann_expr in declared_annotations(arg):
                ann_src = ast.get_source_segment(parsed.source, ann_expr) or ast.unparse(ann_expr)
                param_ann_by_name[arg.arg] = ann_src
        typed_params = tuple(
            f"{p}: {param_ann_by_name[p]}" if p in param_ann_by_name else f"{p}: object"
            for p in params_list
        )

        helper_binding: MethodBindingKind = (
            receiver_binding if uses_receiver else _StaticMethodBinding()
        )
        dec_prefix = "".join(f"{method_indent}{dec}\n" for dec in helper_binding.decorator_lines())
        sig_params = ", ".join(helper_binding.signature_params(receiver_param, typed_params))
        helper_block = (
            f"{dec_prefix}"
            f"{method_indent}def {helper_name}({sig_params}) -> bool:\n"
            f"{body_indent}return bool({expr_src})\n\n"
        )

        arg_call = ", ".join(params_list)
        span_edits: list[MultilineAstSpanEdit] = []
        for method, binding, exprs in matched_by_method:
            pos_args = tuple(a.arg for a in (*method.args.posonlyargs, *method.args.args))
            first_p = pos_args[0] if pos_args else cls_node.name
            call_owner = binding.call_prefix(first_p, cls_node.name)
            call_text = f"{call_owner}.{helper_name}({arg_call})"
            for expr in exprs:
                span = SourceByteSpan.from_node(expr)
                if span is None:
                    continue
                span_edits.append(MultilineAstSpanEdit(span=span, replacement=call_text))

        if not span_edits:
            raise NeedsInput(
                f"could not compute source spans for predicate occurrences on `{class_qualname}`",
                NeededInput.PROOF,
            )

        rationale = self.rationale_text(
            f"Extract predicate repeated across {len(matched_by_method)} sibling methods on "
            f"`{class_qualname}` into `{helper_name}`."
        )
        insert_line = (
            min(dec.lineno for dec in first_method.decorator_list)
            if first_method.decorator_list
            else first_method.lineno
        )
        insert_edit = SourceInsertion(
            file_path=parsed.file_path,
            insertion_line=insert_line,
            inserted_lines=tuple(helper_block.splitlines(keepends=True)),
            declared_member_names=(helper_name,),
            rationale=rationale,
        )
        rewrite_edits = coalesce_multiline_span_edits(
            parsed.file_path,
            parsed.source,
            tuple(span_edits),
            rationale,
        )
        return (insert_edit, *rewrite_edits)


__all__ = (
    "ExtractSiblingPredicateHelperOperation",
    "_AstMatchProbe",
    "_ClassBodyCollector",
    "_ClassNodeLocator",
    "_DecoratorTargetProbe",
    "_IdentityOpProbe",
    "_LiteralKindProbe",
    "_NameOnlyProbe",
    "_has_skipped_decorator",
    "_is_dunder",
    "_iter_method_predicates",
    "_terminal_name",
)
