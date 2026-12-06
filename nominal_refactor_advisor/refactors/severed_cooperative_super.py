"""Detect and repair subclass overrides that sever an inherited cooperative mixin `super()` chain.

In Python multiple inheritance (Paper1 §4.1, Theorem 4.6), a mixin `M` that defines a
concrete method `f` calling `super().f(...)` while none of `M`'s own ancestors declare `f`
is a pure cooperative MI wrapper relying on C3 MRO chaining. When a concrete subclass `C`
inherits `M` and overrides `f` without reaching `super().f(...)` (directly or through a
helper method on `C`) or calling `M.f(...)`, `C.f` silently severs `M.f` from the MRO and
turns the inherited capability into dead code.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceTargetEditor,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import SeveredCooperativeSuperConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeActionKey,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class SeveredCooperativeSuperSpec(CodemodPayloadRecord):
    """Exact location of a subclass method severing an inherited cooperative mixin."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    subclass_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    mixin_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec())


@dataclass(frozen=True)
class SeveredCooperativeSuperSite:
    """One MRO-proved subclass override severing an inherited cooperative mixin method."""

    spec: SeveredCooperativeSuperSpec
    mixin_file_path: str
    mixin_method_line: int


class _CooperativeHookKind(ABC):
    """Nominal classification of a cooperative mixin's combination protocol."""

    @abstractmethod
    def build_restore_edits(
        self,
        *,
        geometry: SourceTextGeometry,
        file_path: str,
        subclass_method: FunctionNode,
        mixin_method: FunctionNode,
        mixin_qualname: str,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        raise NotImplementedError


class _VoidCooperativeHook(_CooperativeHookKind):
    """Void lifecycle hook whose mixin executes `super().m(...)` as a statement."""

    def build_restore_edits(
        self,
        *,
        geometry: SourceTextGeometry,
        file_path: str,
        subclass_method: FunctionNode,
        mixin_method: FunctionNode,
        mixin_qualname: str,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        if not _has_void_only_returns(subclass_method):
            raise NeedsInput(
                f"override `{subclass_method.name}` returns a value and cannot mechanically prepend void cooperative `super()` from `{mixin_qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        call_src = _render_forwarded_super_call(subclass_method, mixin_method)
        if call_src is None:
            raise NeedsInput(
                f"override `{subclass_method.name}` signature does not cleanly match cooperative mixin `{mixin_qualname}.{mixin_method.name}`",
                NeededInput.SOURCE_CHANGE,
            )
        if any(isinstance(node, ast.Return) for node in _body_non_nested_nodes(subclass_method)):
            raise NeedsInput(
                f"override `{subclass_method.name}` has explicit return paths; add `{call_src}` in source",
                NeededInput.SOURCE_CHANGE,
            )
        body_stmts = _strip_leading_docstring(subclass_method.body)
        if not body_stmts:
            raise NeedsInput(
                f"override `{subclass_method.name}` has an empty body",
                NeededInput.SOURCE_CHANGE,
            )
        first_stmt = body_stmts[0]
        insert_line = first_stmt.lineno
        indent = geometry.line_indent(geometry.line_anchor_offset(insert_line))
        prefix = "await " if isinstance(subclass_method, ast.AsyncFunctionDef) else ""
        inserted_line = f"{indent}{prefix}{call_src}\n"
        return (
            SourceInsertion(
                file_path=file_path,
                insertion_line=insert_line,
                inserted_lines=SourceTargetEditor.source_lines(inserted_line),
                rationale=rationale,
            ),
        )


class _TupleExtendCooperativeHook(_CooperativeHookKind):
    """Additive tuple hook returning `(*super().m(...), ...)`."""

    def build_restore_edits(
        self,
        *,
        geometry: SourceTextGeometry,
        file_path: str,
        subclass_method: FunctionNode,
        mixin_method: FunctionNode,
        mixin_qualname: str,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        call_src = _render_forwarded_super_call(subclass_method, mixin_method)
        if call_src is None:
            raise NeedsInput(
                f"override `{subclass_method.name}` signature does not cleanly match cooperative mixin `{mixin_qualname}.{mixin_method.name}`",
                NeededInput.SOURCE_CHANGE,
            )
        body_stmts = _strip_leading_docstring(subclass_method.body)
        if len(body_stmts) != 1:
            raise NeedsInput(
                f"override `{subclass_method.name}` has multiple statements; splice `*{call_src}` in source",
                NeededInput.SOURCE_CHANGE,
            )
        match body_stmts[0]:
            case ast.Return(value=ast.Tuple(elts=elts) as tuple_node):
                start, end = geometry.required_node_offsets(tuple_node)
                prefix = "await " if isinstance(subclass_method, ast.AsyncFunctionDef) else ""
                star_item = f"*{prefix}{call_src}"
                if not elts:
                    replacement = f"({star_item},)"
                else:
                    elt_sources = [
                        geometry.source[
                            geometry.required_node_offsets(elt)[0] : geometry.required_node_offsets(elt)[1]
                        ]
                        for elt in elts
                    ]
                    replacement = f"({star_item}, {', '.join(elt_sources)})"
                ast.parse(replacement, mode="eval")
                return (
                    geometry.nominal_edit(
                        file_path=file_path,
                        replacements=(
                            SourceTextSpanReplacement.from_offsets(
                                start_offset=start,
                                end_offset=end,
                                replacement_source=replacement,
                            ),
                        ),
                        rationale=rationale,
                    ),
                )
        raise NeedsInput(
            f"override `{subclass_method.name}` does not return a literal tuple; compose with `{mixin_qualname}.{mixin_method.name}` in source",
            NeededInput.SOURCE_CHANGE,
        )


class _InterceptorCooperativeHook(_CooperativeHookKind):
    """Guard, wrapper, or combining mixin whose protocol requires explicit source refactoring."""

    def build_restore_edits(
        self,
        *,
        geometry: SourceTextGeometry,
        file_path: str,
        subclass_method: FunctionNode,
        mixin_method: FunctionNode,
        mixin_qualname: str,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        del geometry, file_path, mixin_method, rationale
        raise NeedsInput(
            f"cooperative mixin `{mixin_qualname}.{subclass_method.name}` wraps or guards `super().{subclass_method.name}`; "
            f"restore MRO chaining or move the subclass specialization to a hook in source",
            NeededInput.SOURCE_CHANGE,
        )


def _strip_leading_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if body:
        match body[0]:
            case ast.Expr(value=ast.Constant(value=str())):
                return tuple(body[1:])
    return tuple(body)


def _body_non_nested_nodes(func: FunctionNode) -> list[ast.AST]:
    """Walk statements/expressions inside `func` without descending into nested defs/classes."""

    found: list[ast.AST] = []

    def _visit(node: ast.AST) -> None:
        found.append(node)
        for child in ast.iter_child_nodes(node):
            match child:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    continue
                case _:
                    _visit(child)

    for stmt in func.body:
        _visit(stmt)
    return found


def _is_abstract_method(func: FunctionNode) -> bool:
    for dec in func.decorator_list:
        chain = ExpressionReference.decoded(dec).attribute_chain
        if chain and chain[-1] == "abstractmethod":
            return True
    return False


def _is_super_call_to(node: ast.AST, method_name: str) -> bool:
    match node:
        case ast.Call(
            func=ast.Attribute(
                value=ast.Call(func=ast.Name(id="super")),
                attr=attr_name,
            )
        ) if attr_name == method_name:
            return True
    return False


def _is_direct_mixin_call(node: ast.AST, mixin_names: frozenset[str], method_name: str) -> bool:
    match node:
        case ast.Call(
            func=ast.Attribute(value=ast.Name(id=owner_name), attr=attr_name)
        ) if owner_name in mixin_names and attr_name == method_name:
            return True
    return False


def _receiver_name(func: FunctionNode) -> str:
    all_pos = (*func.args.posonlyargs, *func.args.args)
    if not all_pos:
        return ""
    return all_pos[0].arg


def _called_own_helpers(func: FunctionNode) -> frozenset[str]:
    receiver = _receiver_name(func)
    if not receiver:
        return frozenset()
    called: set[str] = set()
    for node in _body_non_nested_nodes(func):
        match node:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=recv), attr=helper_name)
            ) if recv == receiver and helper_name != func.name:
                called.add(helper_name)
    return frozenset(called)


def _method_calls_super_or_mixin(
    methods: dict[str, FunctionNode],
    start_method: str,
    target_method_name: str,
    mixin_names: frozenset[str],
) -> bool:
    """Return True if `start_method` (or any transitive `self.` helper on the same class)
    invokes `super().<target_method_name>(...)` or `<Mixin>.<target_method_name>(...)`."""

    visited: set[str] = set()
    stack: list[str] = [start_method]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        func = methods.get(current)
        if func is None:
            continue
        for node in _body_non_nested_nodes(func):
            if _is_super_call_to(node, target_method_name) or _is_direct_mixin_call(
                node, mixin_names, target_method_name
            ):
                return True
        for helper in _called_own_helpers(func):
            if helper in methods and helper not in visited:
                stack.append(helper)
    return False


def _has_void_only_returns(func: FunctionNode) -> bool:
    for node in _body_non_nested_nodes(func):
        match node:
            case ast.Return(value=ast.expr()):
                return False
            case ast.Yield() | ast.YieldFrom():
                return False
    return True


def _is_annotated_none_return(func: FunctionNode) -> bool:
    match func.returns:
        case ast.Constant(value=None):
            return True
    return False


def _classify_cooperative_hook(mixin_method: FunctionNode) -> _CooperativeHookKind:
    method_name = mixin_method.name
    body_stmts = _strip_leading_docstring(mixin_method.body)
    if len(body_stmts) == 1:
        match body_stmts[0]:
            case ast.Return(value=ast.Tuple(elts=elts)) if elts and any(
                isinstance(elt, ast.Starred) and _is_super_call_to(elt.value, method_name)
                for elt in elts
            ):
                return _TupleExtendCooperativeHook()
    if _is_annotated_none_return(mixin_method) and _has_void_only_returns(mixin_method):
        has_stmt_super = any(
            isinstance(stmt, ast.Expr)
            and (
                _is_super_call_to(stmt.value, method_name)
                or (isinstance(stmt.value, ast.Await) and _is_super_call_to(stmt.value.value, method_name))
            )
            for stmt in body_stmts
        )
        if has_stmt_super:
            return _VoidCooperativeHook()
    return _InterceptorCooperativeHook()


def _render_forwarded_super_call(
    subclass_method: FunctionNode,
    mixin_method: FunctionNode,
) -> str | None:
    """Render `super().m(...)` forwarding all non-receiver parameters when signatures align."""

    if isinstance(subclass_method, ast.AsyncFunctionDef) != isinstance(
        mixin_method, ast.AsyncFunctionDef
    ):
        return None
    sub_pos = (*subclass_method.args.posonlyargs, *subclass_method.args.args)
    mix_pos = (*mixin_method.args.posonlyargs, *mixin_method.args.args)
    if not sub_pos or not mix_pos:
        return None
    if len(sub_pos) != len(mix_pos):
        return None
    sub_kwonly = [a.arg for a in subclass_method.args.kwonlyargs]
    mix_kwonly = [a.arg for a in mixin_method.args.kwonlyargs]
    if sub_kwonly != mix_kwonly:
        return None
    if bool(subclass_method.args.vararg) != bool(mixin_method.args.vararg):
        return None
    if bool(subclass_method.args.kwarg) != bool(mixin_method.args.kwarg):
        return None

    parts: list[str] = [a.arg for a in sub_pos[1:]]
    match subclass_method.args:
        case ast.arguments(vararg=ast.arg(arg=vararg_name)):
            parts.append(f"*{vararg_name}")
    for kw in sub_kwonly:
        parts.append(f"{kw}={kw}")
    match subclass_method.args:
        case ast.arguments(kwarg=ast.arg(arg=kwarg_name)):
            parts.append(f"**{kwarg_name}")
    return f"super().{subclass_method.name}({', '.join(parts)})"


def _collect_class_methods_by_symbol(
    modules: Sequence[ParsedModule],
    class_index: CompactClassFamilyIndex,
) -> tuple[dict[str, dict[str, FunctionNode]], dict[str, ast.ClassDef]]:
    """Map every scanned class symbol to its concrete method nodes and ClassDef AST."""

    methods_by_symbol: dict[str, dict[str, FunctionNode]] = {}
    class_nodes: dict[str, ast.ClassDef] = {}

    for module in modules:
        def _walk(stmts: Sequence[ast.stmt], prefix: tuple[str, ...]) -> None:
            for stmt in stmts:
                match stmt:
                    case ast.ClassDef(name=cls_name, body=body):
                        qual = ".".join((*prefix, cls_name))
                        sym = class_index.symbol_for(
                            file_path=module.file_path,
                            qualname=qual,
                        )
                        if sym is not None:
                            class_nodes[sym] = stmt
                            cls_methods: dict[str, FunctionNode] = {}
                            for item in body:
                                match item:
                                    case ast.FunctionDef() | ast.AsyncFunctionDef():
                                        cls_methods[item.name] = item
                            methods_by_symbol[sym] = cls_methods
                        _walk(body, (*prefix, cls_name))

        _walk(module.module.body, ())

    return methods_by_symbol, class_nodes


def find_severed_cooperative_supers(
    modules: Sequence[ParsedModule],
) -> tuple[SeveredCooperativeSuperSite, ...]:
    """Find every concrete subclass override that severs an inherited pure cooperative mixin."""

    class_index = CompactClassFamilyIndex.from_modules(modules)
    methods_by_symbol, class_nodes = _collect_class_methods_by_symbol(modules, class_index)

    # Cooperative mixin/layer method: M declares concrete non-dunder f calling super().f(...).
    # Pure cooperative mixins have no concrete ancestor declaring f; MI cooperative layers
    # (e.g. OnOwnBus(Check), WithSkillPack(Task), LinearProbeLrFloorCapability(ProvidesResolvedLrScale))
    # also chain via C3 MRO when mixed into a multi-parent subclass.
    cooperative_methods: dict[tuple[str, str], tuple[FunctionNode, bool]] = {}
    for sym, methods in methods_by_symbol.items():
        ancestors = class_index.ancestor_symbols(sym)
        for method_name, func in methods.items():
            if method_name.startswith("__") or _is_abstract_method(func):
                continue
            if not any(_is_super_call_to(node, method_name) for node in _body_non_nested_nodes(func)):
                continue
            is_pure_mixin = not any(
                method_name in (anc_methods := methods_by_symbol.get(anc, {}))
                and not _is_abstract_method(anc_methods[method_name])
                for anc in ancestors
            )
            cooperative_methods[(sym, method_name)] = (func, is_pure_mixin)

    sites: list[SeveredCooperativeSuperSite] = []
    for sym, methods in sorted(methods_by_symbol.items()):
        indexed_sub = class_index.class_for(sym)
        if indexed_sub is None:
            continue
        sub_node = class_nodes.get(sym)
        is_multi_parent = sub_node is not None and len(sub_node.bases) >= 2
        ancestors = class_index.ancestor_symbols(sym)
        ancestor_simple_names = frozenset(
            anc_cls.simple_name
            for anc_sym in ancestors
            if (anc_cls := class_index.class_for(anc_sym)) is not None
        )
        for method_name, func in sorted(methods.items()):
            if method_name.startswith("__") or _is_abstract_method(func):
                continue
            coop_ancestors: list[tuple[CompactIndexedClass, FunctionNode]] = []
            for anc_sym in ancestors:
                entry = cooperative_methods.get((anc_sym, method_name))
                if entry is None:
                    continue
                mixin_func, is_pure_mixin = entry
                if not is_pure_mixin and not is_multi_parent:
                    continue
                indexed_mixin = class_index.class_for(anc_sym)
                if indexed_mixin is not None:
                    coop_ancestors.append((indexed_mixin, mixin_func))
            if not coop_ancestors:
                continue
            if _method_calls_super_or_mixin(methods, method_name, method_name, ancestor_simple_names):
                continue
            primary_mixin, primary_mixin_func = coop_ancestors[0]
            sites.append(
                SeveredCooperativeSuperSite(
                    spec=SeveredCooperativeSuperSpec(
                        file_path=indexed_sub.file_path,
                        line=func.lineno,
                        subclass_qualname=indexed_sub.qualname,
                        method_name=method_name,
                        mixin_qualname=primary_mixin.qualname,
                    ),
                    mixin_file_path=primary_mixin.file_path,
                    mixin_method_line=primary_mixin_func.lineno,
                )
            )
    sites.sort(key=lambda s: (s.spec.file_path, s.spec.line, s.spec.method_name))
    return tuple(sites)


def _find_method_on_class(class_node: ast.ClassDef, method_name: str) -> FunctionNode | None:
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if name == method_name:
                return stmt
    return None


@dataclass(frozen=True, kw_only=True)
class RestoreCooperativeSuperOperation(RepositorySourceReprovedOperation):
    """Restore cooperative `super()` chaining in a subclass overriding a void or tuple-append mixin."""

    operation_key_value: ClassVar[str] = "restore_cooperative_super"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    site: SeveredCooperativeSuperSpec = codemod_payload_field(
        PayloadRecordValueCodec(SeveredCooperativeSuperSpec)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        mixin_target = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        subclass_target = ResolvedClassTarget.from_rewrite_target(
            snapshot,
            SourceRewriteTarget(
                file_path=self.site.file_path,
                qualname=self.site.subclass_qualname,
            ),
        )
        mixin_method = _find_method_on_class(mixin_target.node, self.site.method_name)
        subclass_method = _find_method_on_class(subclass_target.node, self.site.method_name)
        if mixin_method is None or subclass_method is None:
            raise NeedsInput(
                f"method `{self.site.method_name}` could not be resolved on `{self.site.subclass_qualname}` and `{self.site.mixin_qualname}`",
                NeededInput.PROOF,
            )
        class_index = snapshot.required_class_family_index
        sub_sym = class_index.symbol_for(
            file_path=subclass_target.file_path,
            qualname=subclass_target.qualname,
        )
        mixin_sym = class_index.symbol_for(
            file_path=mixin_target.file_path,
            qualname=mixin_target.qualname,
        )
        if sub_sym is None or mixin_sym is None:
            raise NeedsInput(
                f"class index could not resolve `{self.site.subclass_qualname}` or `{self.site.mixin_qualname}`",
                NeededInput.PROOF,
            )
        # Prove a terminal ancestor beyond the mixin declares the method so super().m(...) resolves.
        sub_ancestors = class_index.ancestor_symbols(sub_sym)
        if mixin_sym not in sub_ancestors:
            raise NeedsInput(
                f"`{self.site.subclass_qualname}` no longer inherits `{self.site.mixin_qualname}`",
                NeededInput.PROOF,
            )
        after_mixin = sub_ancestors[sub_ancestors.index(mixin_sym) + 1 :]
        has_terminal_base = any(
            (anc_cls := class_index.class_for(anc_sym)) is not None
            and _find_method_on_class(anc_cls.node, self.site.method_name) is not None
            for anc_sym in after_mixin
        )
        if not has_terminal_base:
            raise NeedsInput(
                f"no scanned base after `{self.site.mixin_qualname}` declares `{self.site.method_name}`; cannot prove `super().{self.site.method_name}()` terminates",
                NeededInput.PROOF,
            )

        hook_kind = _classify_cooperative_hook(mixin_method)
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[subclass_target.file_path])
        rationale = self.rationale_text(
            f"Restore cooperative `super().{self.site.method_name}()` in "
            f"`{self.site.subclass_qualname}` so `{self.site.mixin_qualname}` stays in C3 MRO."
        )
        return hook_kind.build_restore_edits(
            geometry=geometry,
            file_path=subclass_target.file_path,
            subclass_method=subclass_method,
            mixin_method=mixin_method,
            mixin_qualname=self.site.mixin_qualname,
            rationale=rationale,
        )


class SeveredCooperativeSuperFindingRecipeSynthesizer(
    FindingRecipeSynthesizer,
    SeveredCooperativeSuperConcept,
):
    """Synthesize `restore_cooperative_super` recipes for void and tuple-append severed overrides."""

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        primary = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((primary.file_path, f"{primary.symbol}@{primary.line}"),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "restoring cooperative super() requires subclass and mixin evidence locations",
                (NeededInput.PROOF,),
            )
        sub_loc = finding.evidence[0]
        mixin_loc = finding.evidence[1]
        if "." not in sub_loc.symbol or "." not in mixin_loc.symbol:
            return self.rejected_evaluation(
                "evidence symbols must name `Class.method` for subclass and mixin",
                (NeededInput.PROOF,),
            )
        subclass_qualname, method_name = sub_loc.symbol.rsplit(".", 1)
        mixin_qualname, _ = mixin_loc.symbol.rsplit(".", 1)
        snapshot = context.execution_snapshot()
        try:
            sub_resolved = context.resolve_source_paths((sub_loc.file_path,))
            mixin_resolved = context.resolve_source_paths((mixin_loc.file_path,))
        except ValueError:
            return self.rejected_evaluation(
                "source paths for subclass or mixin could not be resolved",
                (NeededInput.PROOF,),
            )
        if len(sub_resolved) != 1 or len(mixin_resolved) != 1:
            return self.rejected_evaluation(
                "source paths did not resolve uniquely",
                (NeededInput.PROOF,),
            )
        sub_path = next(iter(sub_resolved))
        mixin_path = next(iter(mixin_resolved))
        mixin_target = SourceRewriteTarget(file_path=mixin_path, qualname=mixin_qualname)
        site_spec = SeveredCooperativeSuperSpec(
            file_path=sub_path,
            line=sub_loc.line,
            subclass_qualname=subclass_qualname,
            method_name=method_name,
            mixin_qualname=mixin_qualname,
        )
        operation = RestoreCooperativeSuperOperation(target=mixin_target, site=site_spec)
        try:
            resolved_mixin = ResolvedClassTarget.from_rewrite_target(snapshot, mixin_target)
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Restore cooperative `super().{method_name}()` in `{subclass_qualname}` "
                        f"to preserve `{mixin_qualname}` in C3 MRO."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        resolved_mixin.target,
                        authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                    )
                )
                .with_proved_operation(operation, snapshot)
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "RestoreCooperativeSuperOperation",
    "SeveredCooperativeSuperFindingRecipeSynthesizer",
    "SeveredCooperativeSuperSite",
    "SeveredCooperativeSuperSpec",
    "find_severed_cooperative_supers",
)
