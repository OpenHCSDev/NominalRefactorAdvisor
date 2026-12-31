from __future__ import annotations
import ast
from dataclasses import replace
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.constant_subtype_answer import (
    ConstantAnswerFamily,
    ConstantSubtypeAnswerFindingRecipeSynthesizer,
    ConstantSubtypeAnswerMetrics,
)
from nominal_refactor_advisor.refactors.dispatch_polymorphism import LiteralDispatchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.owned_single_dispatch import OwnedSingleDispatchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.restated_fact_recipes import ForwarderInlineFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.subclass_lookup_family import SubclassLookupFamilyFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.type_test_dispatch import OwnTypeTestFindingRecipeSynthesizer
from nominal_refactor_advisor.semantic_match import constant_str, as_ast, iter_ast_nodes, name_id


class OwnedDispatchStandaloneSynthesizer(OwnedSingleDispatchFindingRecipeSynthesizer):
    target_detector_names = (
        "repeated_concrete_type_case_analysis",
        "residual_closed_axis_branching",
        "residual_closed_axis_indirection",
        "church_encoded_dispatch",
        "dispatch_trampoline_method",
        "predicate_selected_concrete_family",
    )


class TypeTestGuardStandaloneSynthesizer(OwnTypeTestFindingRecipeSynthesizer):
    target_detector_names = (
        "exact_type_guard_inheritance_retreat",
        "concrete_type_union_contract",
        "concrete_config_field_probe",
        "registered_union_surface",
    )


class LiteralAndTableDispatchStandaloneSynthesizer(LiteralDispatchFindingRecipeSynthesizer):
    target_detector_names = (
        "kind_keyed_handler_table",
        "enum_metadata_table",
        "parallel_keyed_axis_family",
        "parallel_keyed_table_and_family",
        "repeated_keyed_family",
    )


class RegistryAndLookupStandaloneSynthesizer(SubclassLookupFamilyFindingRecipeSynthesizer):
    target_detector_names = (
        "injective_type_registry",
        "non_injective_type_registry",
        "formal_boundary_external_string_registry_mirror",
        "registry_projection_policy_authority",
        "registry_projection_surface",
        "string_backed_reflective_nominal_lookup",
    )


class WrapperAndDelegatorInlineStandaloneSynthesizer(ForwarderInlineFindingRecipeSynthesizer):
    target_detector_names = (
        "guarded_delegator_spec",
        "derived_wrapper_spec_shadow",
        "scoped_shape_wrapper",
        "runtime_namespace_bridge",
        "iterated_absence_wrapper",
        "optional_field_trampoline",
    )


def _method_has_any_reference(snapshot: CodemodSourceSnapshot, method_name: str) -> bool:
    for parsed in snapshot.parsed_modules:
        if method_name not in parsed.source:
            continue
        node_idx = parsed.fact(ModuleNodeIndex)
        if node_idx.attributes_by_attr.get(method_name):
            return True
        tree = snapshot.module_nodes_by_file_path[parsed.file_path]
        for const in iter_ast_nodes(tree, ast.Constant):
            if const.value == method_name:
                return True
    return False


def _resolve_declared_name_family_root(
    snapshot: CodemodSourceSnapshot, loc: SourceLocation
) -> tuple[str | None, str | None]:
    tree = snapshot.module_nodes_by_file_path.get(loc.file_path)
    if not tree:
        return (None, None)
    enclosing_cls, enclosing_fn, consumer_qual = _enclosing_scope_nodes(tree, loc.line)
    if not enclosing_fn or not consumer_qual:
        return (None, None)
    subj_name: str | None = None
    compared_literals: set[str] = set()
    for cmp_node in iter_ast_nodes(enclosing_fn, ast.Compare):
        if not (cmp_node.lineno <= loc.line <= (cmp_node.end_lineno or cmp_node.lineno)):
            continue
        sides = [cmp_node.left, *cmp_node.comparators]
        for side in sides:
            if (attr := as_ast(side, ast.Attribute)) and attr.attr == "declared_name":
                subj_name = name_id(attr.value)
            elif (cmp_str := constant_str(side)) is not None:
                compared_literals.add(cmp_str)
    family_index = snapshot.required_class_family_index
    index = snapshot.overlap_class_index
    parsed = snapshot.parsed_module_for_source_path(loc.file_path)
    candidate_sym: str | None = None

    if subj_name in ("self", "cls") and enclosing_cls:
        cls_qual = consumer_qual.rpartition(".")[0]
        candidate_sym = index.symbol_for(file_path=loc.file_path, qualname=cls_qual)
    elif subj_name:
        param_ann = next(
            (
                a.annotation
                for a in (*enclosing_fn.args.posonlyargs, *enclosing_fn.args.args, *enclosing_fn.args.kwonlyargs)
                if a.arg == subj_name and a.annotation
            ),
            None,
        )
        if param_ann:
            sub = as_ast(param_ann, ast.Subscript)
            ann_target = sub.slice if sub and name_id(sub.value) == "type" else param_ann
            candidate_sym = ModuleNominalBindingAuthority(parsed).qualified_name_at(ann_target, line=ann_target.lineno)

    if candidate_sym and candidate_sym in family_index.classes_by_symbol:
        ancs = [
            a
            for a in (candidate_sym, *family_index.ancestor_symbols(candidate_sym))
            if a in family_index.classes_by_symbol and family_index.descendant_symbols(a)
        ]
        if ancs:
            root_sym = min(ancs, key=lambda a: len(family_index.ancestor_symbols(a)))
            return (root_sym, consumer_qual)
        return (candidate_sym, consumer_qual)

    if compared_literals:
        matching_roots: list[str] = []
        for sym, cls_rec in family_index.classes_by_symbol.items():
            if not family_index.descendant_symbols(sym):
                continue
            if any(anc in family_index.classes_by_symbol and family_index.descendant_symbols(anc) for anc in family_index.ancestor_symbols(sym)):
                continue
            try:
                fam = ConstantAnswerFamily.resolve(
                    snapshot,
                    SourceRewriteTarget(file_path=cls_rec.file_path, qualname=cls_rec.qualname),
                    "declared_name",
                )
            except NeedsInput:
                continue
            if compared_literals.issubset(set(fam.resolved_answers.values())):
                matching_roots.append(sym)
        if len(matching_roots) == 1:
            return (matching_roots[0], consumer_qual)

    return (None, consumer_qual)


class ConstantDiscriminantStandaloneSynthesizer(ConstantSubtypeAnswerFindingRecipeSynthesizer):
    target_detector_names = (
        "manual_fiber_tag",
        "base_classvar_discriminant_or_noop_optout",
        "boolean_capability_patch",
        "reflective_self_attribute_escape",
    )

    def evaluate_recipe_for_finding(
        self, finding: RefactorFinding, context: CodemodSelectorContext | None = None
    ) -> FindingRecipeEvaluation:
        initial = super().evaluate_recipe_for_finding(finding, context)
        if initial.candidate_recipes or not context:
            return initial
        if not finding.evidence:
            return initial
        if "needs source context and family metrics" not in initial.rejection_reason:
            return initial
        snapshot = context.execution_snapshot()
        if finding.detector_id == "base_classvar_discriminant_or_noop_optout":
            special = self._evaluate_discriminant_or_noop_shapes(finding, context, snapshot)
            if special:
                return special
        adapted = _adapt_constant_discriminant_finding(finding, snapshot)
        return initial if not adapted else super().evaluate_recipe_for_finding(adapted, context)

    def _evaluate_discriminant_or_noop_shapes(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
        snapshot: CodemodSourceSnapshot,
    ) -> FindingRecipeEvaluation | None:
        ev = finding.evidence
        family_index = snapshot.required_class_family_index
        index = snapshot.overlap_class_index

        # Shape 2: Single-location `.declared_name` string comparison
        if len(ev) == 1:
            loc = ev[0]
            root_sym, consumer_qual = _resolve_declared_name_family_root(snapshot, loc)
            if not consumer_qual:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"`.declared_name` branch at {loc.file_path}:{loc.line} is outside a pushable function scope.",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            if not root_sym or root_sym not in family_index.classes_by_symbol:
                return self.stopped_evaluation(
                    NeedsInput(
                        f" Receiver family for `.declared_name` branch at {loc.file_path}:{loc.line} is unannotated or open; annotate the `DeclaredFamily` receiver or dispatch polymorphically in source.",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            if not family_index.descendant_symbols(root_sym):
                cls_rec = family_index.classes_by_symbol[root_sym]
                return self.stopped_evaluation(
                    NeedsInput(
                        f"`{cls_rec.qualname}` has 0 nominal subclasses (flat `ValueFamily` / instance registry); split variants into nominal subclasses or eliminate the `.declared_name` branch in source.",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            consumer_loc = replace(loc, symbol=consumer_qual)
            adapted = replace(
                finding,
                metrics=ConstantSubtypeAnswerMetrics(
                    base_pick=None,
                    member_name="declared_name",
                    declaring_family=root_sym,
                    consumer_symbol=consumer_qual,
                    consumer_locations=(consumer_loc,),
                ),
            )
            return super().evaluate_recipe_for_finding(adapted, context)

        # Shape 3: 2-location `(Sub.method, Base.method)` silent no-op subclass override
        if len(ev) != 2:
            return None
        if "." not in ev[0].symbol or "." not in ev[1].symbol:
            return None
        sub_cls_part, sub_m = ev[0].symbol.rsplit(".", 1)
        base_cls_part, base_m = ev[1].symbol.rsplit(".", 1)
        if sub_m != base_m:
            return None
        sub_sym = index.symbol_for(file_path=ev[0].file_path, qualname=sub_cls_part)
        base_sym = index.symbol_for(file_path=ev[1].file_path, qualname=base_cls_part)
        if not sub_sym or not base_sym:
            return None
        if sub_sym not in family_index.classes_by_symbol or base_sym not in family_index.classes_by_symbol:
            return None
        if base_sym not in family_index.ancestor_symbols(sub_sym):
            return None
        base_rec = family_index.classes_by_symbol[base_sym]
        sub_rec = family_index.classes_by_symbol[sub_sym]
        compact_classes = snapshot.compact_class_index.classes_by_symbol
        if base_sym not in compact_classes or sub_sym not in compact_classes:
            return None
        base_compact = compact_classes[base_sym]
        sub_compact = compact_classes[sub_sym]
        if base_m not in base_compact.method_names or sub_m not in sub_compact.method_names:
            return None
        other_definers = [
            s for s, c in compact_classes.items() if s not in (base_sym, sub_sym) and base_m in c.method_names
        ]
        is_sole_non_dunder_hook = not other_definers and not base_m.startswith("__")
        if is_sole_non_dunder_hook and not _method_has_any_reference(snapshot, base_m):
            ops = (
                DeleteClassMemberOperation(
                    target=SourceRewriteTarget(file_path=sub_rec.file_path, qualname=sub_rec.qualname),
                    member_name=sub_m,
                    rationale=f"Delete unreferenced silent no-op override `{sub_rec.qualname}.{sub_m}`.",
                ),
                DeleteClassMemberOperation(
                    target=SourceRewriteTarget(file_path=base_rec.file_path, qualname=base_rec.qualname),
                    member_name=base_m,
                    rationale=f"Delete unreferenced base hook `{base_rec.qualname}.{base_m}`.",
                ),
            )
            proved = self.prove_operations_for_finding(
                finding,
                context,
                ops,
                f"Delete unreferenced hook `{base_rec.qualname}.{base_m}` and silent no-op override `{sub_rec.qualname}.{sub_m}`.",
                recipe_id=f"{finding.stable_id}-delete-unreferenced-noop-hook-pair",
            )
            if proved.candidate_recipes:
                return proved
        return self.stopped_evaluation(
            NeedsInput(
                f"`{sub_rec.qualname}.{sub_m}` overrides active base method `{base_rec.qualname}.{base_m}` with a silent no-op; split the base responsibility or collapse the opt-out in source.",
                NeededInput.SOURCE_CHANGE,
            )
        )


def _adapt_constant_discriminant_finding(
    finding: RefactorFinding, snapshot: CodemodSourceSnapshot
) -> RefactorFinding | None:
    index = snapshot.overlap_class_index
    family_index = snapshot.required_class_family_index
    declaring_syms: list[str] = []
    member_names: list[str] = []
    consumers: list[SourceLocation] = []
    for idx_loc, loc in enumerate(finding.evidence):
        is_last_consumer_candidate = idx_loc == len(finding.evidence) - 1 and len(declaring_syms) >= 2
        if "." in loc.symbol and not is_last_consumer_candidate:
            cls_part, member_part = loc.symbol.rsplit(".", 1)
            sym = index.symbol_for(file_path=loc.file_path, qualname=cls_part)
            if sym and sym in family_index.classes_by_symbol:
                compact_map = snapshot.compact_class_index.classes_by_symbol
                is_cls_method = sym in compact_map and member_part in compact_map[sym].method_names
                if not is_cls_method or not declaring_syms:
                    if sym not in declaring_syms:
                        declaring_syms.append(sym)
                    member_names.append(member_part)
                    continue
        enclosing = _enclosing_callable_qualname(snapshot, loc)
        consumers.append(replace(loc, symbol=enclosing) if enclosing else loc)
    if not declaring_syms or not member_names:
        return None
    if not consumers:
        return None
    anc_sets = [
        {a for a in set(family_index.ancestor_symbols(s)) | {s} if a in family_index.classes_by_symbol}
        for s in declaring_syms
    ]
    shared = set.intersection(*anc_sets) if anc_sets else set()
    return replace(
        finding,
        metrics=ConstantSubtypeAnswerMetrics(
            base_pick=None,
            member_name=member_names[0],
            declaring_family=max(shared, key=lambda a: len(family_index.ancestor_symbols(a)))
            if shared
            else declaring_syms[0],
            consumer_symbol=consumers[0].symbol,
            consumer_locations=tuple(consumers),
        ),
    )


def _enclosing_scope_nodes(
    tree: ast.Module, target_line: int
) -> tuple[ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None, str | None]:
    best: tuple[int, ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef, str] | None = None

    def _walk(stmts: list[ast.stmt], prefix: tuple[str, ...], cur_cls: ast.ClassDef | None) -> None:
        nonlocal best
        for node in stmts:
            if cls_node := as_ast(node, ast.ClassDef):
                end = cls_node.end_lineno or cls_node.lineno
                if cls_node.lineno <= target_line <= end:
                    _walk(cls_node.body, (*prefix, cls_node.name), cls_node)
            elif fn_node := (as_ast(node, ast.FunctionDef) or as_ast(node, ast.AsyncFunctionDef)):
                end = fn_node.end_lineno or fn_node.lineno
                if fn_node.lineno <= target_line <= end:
                    span = end - fn_node.lineno
                    if not best or span < best[0]:
                        best = (span, cur_cls, fn_node, ".".join((*prefix, fn_node.name)))
                    _walk(fn_node.body, (*prefix, fn_node.name), None)

    _walk(tree.body, (), None)
    return (best[1], best[2], best[3]) if best else (None, None, None)


def _enclosing_callable_qualname(snapshot: CodemodSourceSnapshot, loc: SourceLocation) -> str | None:
    tree = snapshot.module_nodes_by_file_path.get(loc.file_path)
    if not tree:
        return None
    return _enclosing_scope_nodes(tree, loc.line)[2]
