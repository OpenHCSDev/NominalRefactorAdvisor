"""Detect and drop bare-literal call-site overrides of owner class default constants.

When a class owns an `ALL_CAPS` scalar default constant (e.g.
`AnchorInjectionGate.DEFAULT_REENTRY_ALPHA_INIT = 0.0`) bound as the default for
an `__init__` or dataclass field parameter, passing a bare scalar literal for that
keyword argument at a consumer call site either:
- duplicates the owner's default (TIME-7), which `DropRedundantOwnerDefaultArgOperation`
  deletes directly so the caller inherits the owner constant, or
- silently overrides the owner's declared invariant with a competing magic number
  (TIME-7 / Paper1 Theorem 4.13), which surfaces as an explicit `SOURCE_CHANGE`
  naming the owner constant and colliding bare literal.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, TypeAlias

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
)
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeActionKey,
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
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import (
    OwnerDefaultLiteralOverrideConcept,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind

ScalarLiteralValue: TypeAlias = int | float | str | bool


@dataclass(frozen=True)
class OwnerDefaultConstant:
    """One owner-class `ALL_CAPS` constant bound as the default of a constructor parameter."""

    owner_symbol: str
    owner_qualname: str
    owner_file_path: str
    constant_line: int
    constant_name: str
    param_name: str
    literal_value: ScalarLiteralValue
    literal_repr: str


@dataclass(frozen=True)
class OwnerDefaultLiteralOverrideSite:
    """One call site passing a bare scalar literal for an owner-defaulted parameter."""

    call_file_path: str
    caller_symbol: str
    call_line: int
    call_col: int
    owner_default: OwnerDefaultConstant
    arg_value: ScalarLiteralValue
    arg_repr: str

    @property
    def matches_owner_default(self) -> bool:
        return _scalar_values_equal(self.arg_value, self.owner_default.literal_value)


def _is_test_path(file_path: str) -> bool:
    path = Path(file_path)
    parts = set(path.parts)
    if "tests" in parts or "test" in parts:
        return True
    name = path.name
    return name.startswith("test_") or name.endswith("_test.py")


def _is_all_caps_constant_name(name: str) -> bool:
    return (
        bool(name)
        and not name.startswith("_")
        and name == name.upper()
        and any(ch.isalpha() for ch in name)
    )


def _decode_scalar_literal(expr: ast.expr) -> tuple[ScalarLiteralValue, str] | None:
    """Decode a bare scalar literal (`int`, `float`, `str`, `bool`, or signed number)."""

    match expr:
        case ast.Constant(value=bool() as value):
            return value, repr(value)
        case ast.Constant(value=(int() | float() | str()) as value):
            return value, repr(value)
        case ast.UnaryOp(
            op=ast.USub(),
            operand=ast.Constant(value=(int() | float()) as value),
        ) if not isinstance(value, bool):
            negated = -value
            return negated, repr(negated)
        case ast.UnaryOp(
            op=ast.UAdd(),
            operand=ast.Constant(value=(int() | float()) as value),
        ) if not isinstance(value, bool):
            return value, repr(value)
    return None


def _scalar_values_equal(left: ScalarLiteralValue, right: ScalarLiteralValue) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, str) != isinstance(right, str):
        return False
    return left == right


def _class_scalar_constants(
    class_node: ast.ClassDef,
) -> dict[str, tuple[int, ScalarLiteralValue, str]]:
    constants: dict[str, tuple[int, ScalarLiteralValue, str]] = {}
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if (
                _is_all_caps_constant_name(name)
            ):
                decoded = _decode_scalar_literal(val)
                if decoded is not None:
                    constants[name] = (stmt.lineno, decoded[0], decoded[1])
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as val) if (
                _is_all_caps_constant_name(name)
            ):
                decoded = _decode_scalar_literal(val)
                if decoded is not None:
                    constants[name] = (stmt.lineno, decoded[0], decoded[1])
    return constants


def _constant_ref_name(
    expr: ast.expr,
    class_name: str,
    self_name: str,
    constants: dict[str, tuple[int, ScalarLiteralValue, str]],
) -> str | None:
    match expr:
        case ast.Name(id=name) if name in constants:
            return name
        case ast.Attribute(value=ast.Name(id=owner), attr=attr) if (
            owner in (self_name, class_name) and attr in constants
        ):
            return attr
    return None


def _is_param_none_check(test: ast.expr, param_name: str) -> bool | None:
    """Return `True` for `param is None`, `False` for `param is not None`, else `None`."""

    match test:
        case ast.Compare(
            left=ast.Name(id=name),
            ops=[ast.Is()],
            comparators=[ast.Constant(value=None)],
        ) if name == param_name:
            return True
        case ast.Compare(
            left=ast.Name(id=name),
            ops=[ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ) if name == param_name:
            return False
    return None


def _init_body_constant_for_none_param(
    init_node: ast.FunctionDef,
    class_name: str,
    param_name: str,
    constants: dict[str, tuple[int, ScalarLiteralValue, str]],
) -> str | None:
    self_name = init_node.args.args[0].arg if init_node.args.args else "self"
    matched: set[str] = set()
    for node in ast.walk(init_node):
        match node:
            case ast.IfExp(test=test, body=body_expr, orelse=else_expr):
                check = _is_param_none_check(test, param_name)
                if check is True:
                    found = _constant_ref_name(body_expr, class_name, self_name, constants)
                    if found is not None:
                        matched.add(found)
                elif check is False:
                    found = _constant_ref_name(else_expr, class_name, self_name, constants)
                    if found is not None:
                        matched.add(found)
            case ast.If(test=test, body=body_stmts, orelse=else_stmts):
                check = _is_param_none_check(test, param_name)
                target_branch = (
                    body_stmts if check is True else else_stmts if check is False else ()
                )
                for branch_stmt in target_branch:
                    match branch_stmt:
                        case ast.Assign(value=val) | ast.AnnAssign(value=ast.expr() as val):
                            found = _constant_ref_name(val, class_name, self_name, constants)
                            if found is not None:
                                matched.add(found)
    if len(matched) == 1:
        return next(iter(matched))
    return None


def _extract_class_owner_defaults(
    class_node: ast.ClassDef,
    owner_symbol: str,
    owner_qualname: str,
    owner_file_path: str,
) -> dict[str, OwnerDefaultConstant]:
    constants = _class_scalar_constants(class_node)
    if not constants:
        return {}

    bound: dict[str, OwnerDefaultConstant] = {}
    init_node: ast.FunctionDef | None = None
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef(name="__init__"):
                init_node = stmt
            case ast.AnnAssign(target=ast.Name(id=field_name), value=ast.expr() as val) if (
                not field_name.startswith("_") and not _is_all_caps_constant_name(field_name)
            ):
                direct_const = _constant_ref_name(val, class_node.name, "self", constants)
                if direct_const is not None:
                    const_line, const_val, const_repr = constants[direct_const]
                    bound[field_name] = OwnerDefaultConstant(
                        owner_symbol=owner_symbol,
                        owner_qualname=owner_qualname,
                        owner_file_path=owner_file_path,
                        constant_line=const_line,
                        constant_name=direct_const,
                        param_name=field_name,
                        literal_value=const_val,
                        literal_repr=const_repr,
                    )

    if init_node is None:
        return bound

    pos_params = list(init_node.args.args[1:])
    pos_defaults = list(init_node.args.defaults)
    pos_offset = len(pos_params) - len(pos_defaults)
    param_defaults: list[tuple[str, ast.expr]] = []
    for index, default_expr in enumerate(pos_defaults):
        param_defaults.append((pos_params[pos_offset + index].arg, default_expr))
    for kw_arg, kw_default in zip(
        init_node.args.kwonlyargs, init_node.args.kw_defaults, strict=True
    ):
        if kw_default is not None:
            param_defaults.append((kw_arg.arg, kw_default))

    for param_name, default_expr in param_defaults:
        if param_name.startswith("_"):
            continue
        matched_const = _constant_ref_name(default_expr, class_node.name, "self", constants)
        if matched_const is None:
            match default_expr:
                case ast.Constant(value=None):
                    matched_const = _init_body_constant_for_none_param(
                        init_node, class_node.name, param_name, constants
                    )
        if matched_const is None:
            conventional_name = f"DEFAULT_{param_name.upper()}"
            if conventional_name in constants:
                matched_const = conventional_name
        if matched_const is None:
            continue
        const_line, const_val, const_repr = constants[matched_const]
        bound[param_name] = OwnerDefaultConstant(
            owner_symbol=owner_symbol,
            owner_qualname=owner_qualname,
            owner_file_path=owner_file_path,
            constant_line=const_line,
            constant_name=matched_const,
            param_name=param_name,
            literal_value=const_val,
            literal_repr=const_repr,
        )
    return bound


def _reference_parts(expr: ast.expr) -> tuple[str, ...] | None:
    chain = ExpressionReference.decoded(expr).attribute_chain
    return chain if chain else None


def find_owner_default_literal_overrides(
    modules: Sequence[ParsedModule],
) -> tuple[OwnerDefaultLiteralOverrideSite, ...]:
    """Find consumer constructor calls overriding an owner class default constant with a bare literal."""

    parsed_tuple = tuple(modules)
    headers = CompactModuleClassHeader.from_modules(parsed_tuple)
    class_index = CompactClassFamilyIndex.from_modules(parsed_tuple)
    class_resolver = CompactClassReferenceResolver.from_index(headers, class_index)

    defaults_by_symbol: dict[str, dict[str, OwnerDefaultConstant]] = {}
    for module in parsed_tuple:
        if _is_test_path(module.file_path):
            continue

        def _collect_classes(stmts: Sequence[ast.stmt], prefix: str) -> None:
            for stmt in stmts:
                match stmt:
                    case ast.ClassDef(name=cls_name, body=body):
                        qualname = f"{prefix}.{cls_name}" if prefix else cls_name
                        symbol = f"{module.module_name}.{qualname}"
                        owner_defaults = _extract_class_owner_defaults(
                            stmt,
                            owner_symbol=symbol,
                            owner_qualname=qualname,
                            owner_file_path=module.file_path,
                        )
                        if owner_defaults:
                            defaults_by_symbol[symbol] = owner_defaults
                        _collect_classes(body, qualname)

        _collect_classes(module.module.body, "")

    if not defaults_by_symbol:
        return ()

    sites: list[OwnerDefaultLiteralOverrideSite] = []
    for module in parsed_tuple:
        if _is_test_path(module.file_path):
            continue

        def _walk_scope(
            node: ast.AST,
            enclosing_classes: frozenset[str],
            scope_label: str,
        ) -> None:
            match node:
                case ast.ClassDef(name=cls_name, body=body):
                    next_label = f"{scope_label}.{cls_name}" if scope_label else cls_name
                    cls_symbol = f"{module.module_name}.{next_label}"
                    next_classes = enclosing_classes | {cls_symbol}
                    for child in body:
                        _walk_scope(child, next_classes, next_label)
                    return
                case ast.FunctionDef(name=fn_name, body=body) | ast.AsyncFunctionDef(
                    name=fn_name, body=body
                ):
                    next_label = f"{scope_label}.{fn_name}" if scope_label else fn_name
                    for child in body:
                        _walk_scope(child, enclosing_classes, next_label)
                    return
                case ast.Call(func=func_expr, keywords=keywords):
                    parts = _reference_parts(func_expr)
                    if parts is not None and keywords:
                        resolved = class_resolver.symbol_for(
                            module_name=module.module_name,
                            reference_parts=parts,
                        )
                        if resolved is not None and resolved not in enclosing_classes:
                            owner_defaults = defaults_by_symbol.get(resolved)
                            if owner_defaults is not None:
                                for kw in keywords:
                                    match kw:
                                        case ast.keyword(arg=str() as kw_arg, value=kw_val) if (
                                            kw_arg in owner_defaults
                                        ):
                                            decoded_arg = _decode_scalar_literal(kw_val)
                                            if decoded_arg is None:
                                                continue
                                            sites.append(
                                                OwnerDefaultLiteralOverrideSite(
                                                    call_file_path=module.file_path,
                                                    caller_symbol=scope_label or "<module>",
                                                    call_line=node.lineno,
                                                    call_col=node.col_offset,
                                                    owner_default=owner_defaults[kw_arg],
                                                    arg_value=decoded_arg[0],
                                                    arg_repr=decoded_arg[1],
                                                )
                                            )
            for child in ast.iter_child_nodes(node):
                _walk_scope(child, enclosing_classes, scope_label)

        for stmt in module.module.body:
            _walk_scope(stmt, frozenset(), "")

    return tuple(sites)


def _locate_call_with_keyword(
    module_node: ast.Module,
    call_line: int,
    param_name: str,
) -> tuple[ast.Call, ast.keyword]:
    matched: list[tuple[ast.Call, ast.keyword]] = []
    for node in ast.walk(module_node):
        match node:
            case ast.Call(lineno=lineno, keywords=keywords) if lineno == call_line:
                for kw in keywords:
                    if kw.arg == param_name:
                        matched.append((node, kw))
    if len(matched) != 1:
        raise NeedsInput(
            f"call at line {call_line} with keyword `{param_name}` did not resolve uniquely",
            NeededInput.PROOF,
        )
    return matched[0]


def _remove_keyword_arg_source(
    source_text: str,
    geometry: SourceTextGeometry,
    call_node: ast.Call,
    target_kw: ast.keyword,
) -> tuple[int, int, str]:
    """Compute `(start, end, replacement)` deleting `target_kw` from `call_node` cleanly."""

    call_start, call_end = geometry.required_node_offsets(call_node)
    kw_start, kw_end = geometry.required_node_offsets(target_kw)
    call_src = source_text[call_start:call_end]
    rel_start = kw_start - call_start
    rel_end = kw_end - call_start

    # Check if there is a trailing comma right after target_kw inside the call.
    after = call_src[rel_end:]
    after_stripped = after.lstrip(" \t")
    if after_stripped.startswith(","):
        comma_offset = rel_end + (len(after) - len(after_stripped)) + 1
        # Consume spaces/tabs (or single newline+indent when multiline) after the comma.
        rest = call_src[comma_offset:]
        if rest.startswith(" "):
            comma_offset += 1
        elif rest.startswith("\n"):
            # Keep line structure clean on multiline calls.
            line_start = call_src.rfind("\n", 0, rel_start)
            if line_start != -1 and call_src[line_start + 1 : rel_start].strip() == "":
                return call_start + line_start, call_start + comma_offset, ""
        return call_start + rel_start, call_start + comma_offset, ""

    # Otherwise remove a preceding comma before target_kw (last argument in call).
    before = call_src[:rel_start]
    before_rstripped = before.rstrip(" \t\r\n")
    if before_rstripped.endswith(","):
        cut_start = len(before_rstripped) - 1
        return call_start + cut_start, call_start + rel_end, ""

    # Sole argument in call.
    return kw_start, kw_end, ""


@dataclass(frozen=True)
class OwnerDefaultCallSiteSpec(CodemodPayloadRecord):
    """One constructor call site passing a bare scalar literal for an owner-defaulted kwarg."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    param_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    constant_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())


@dataclass(frozen=True, kw_only=True)
class DropRedundantOwnerDefaultArgOperation(RepositorySourceReprovedOperation):
    """Drop a redundant bare-literal kwarg matching its owner class's declared default constant."""

    operation_key_value: ClassVar[str] = "drop_redundant_owner_default_arg"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    site: OwnerDefaultCallSiteSpec = codemod_payload_field(
        PayloadRecordValueCodec(OwnerDefaultCallSiteSpec)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        owner = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        owner_defaults = _extract_class_owner_defaults(
            owner.node,
            owner_symbol=owner.qualname,
            owner_qualname=owner.qualname,
            owner_file_path=owner.file_path,
        )
        owner_default = owner_defaults.get(self.site.param_name)
        if owner_default is None or owner_default.constant_name != self.site.constant_name:
            raise NeedsInput(
                f"owner `{owner.qualname}` no longer binds `{self.site.param_name}` to `{self.site.constant_name}`",
                NeededInput.PROOF,
            )

        call_module = snapshot.module_nodes_by_file_path.get(self.site.file_path)
        call_source = snapshot.sources_by_file_path.get(self.site.file_path)
        if call_module is None or call_source is None:
            raise NeedsInput(
                f"call source `{self.site.file_path}` is unavailable",
                NeededInput.PROOF,
            )
        call_node, target_kw = _locate_call_with_keyword(
            call_module, self.site.line, self.site.param_name
        )
        decoded_arg = _decode_scalar_literal(target_kw.value)
        if decoded_arg is None:
            raise NeedsInput(
                f"keyword `{self.site.param_name}` at {self.site.file_path}:{self.site.line} is not a bare scalar literal",
                NeededInput.PROOF,
            )
        arg_value, arg_repr = decoded_arg
        if not _scalar_values_equal(arg_value, owner_default.literal_value):
            raise NeedsInput(
                f"call at {self.site.file_path}:{self.site.line} passes bare literal "
                f"`{arg_repr}` for `{self.site.param_name}`, overriding `{owner.qualname}."
                f"{owner_default.constant_name} = {owner_default.literal_repr}` "
                f"({owner.file_path}:{owner_default.constant_line}, TIME-7); remove the "
                f"override to inherit the owner default or declare a named constant/policy on `{owner.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )

        geometry = SourceTextGeometry(call_source)
        start_offset, end_offset, replacement = _remove_keyword_arg_source(
            call_source, geometry, call_node, target_kw
        )
        call_start, call_end = geometry.required_node_offsets(call_node)
        rewritten_call = (
            call_source[call_start:start_offset]
            + replacement
            + call_source[end_offset:call_end]
        )
        ast.parse(rewritten_call, mode="eval")

        rationale = self.rationale_text(
            f"Drop redundant `{self.site.param_name}={arg_repr}` matching `{owner.qualname}.{self.site.constant_name}`."
        )
        return (
            geometry.nominal_edit(
                file_path=self.site.file_path,
                replacements=(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start_offset,
                        end_offset=end_offset,
                        replacement_source=replacement,
                    ),
                ),
                rationale=rationale,
            ),
        )


class OwnerDefaultLiteralOverrideFindingRecipeSynthesizer(
    FindingRecipeSynthesizer,
    OwnerDefaultLiteralOverrideConcept,
):
    """Synthesize `drop_redundant_owner_default_arg` recipes or crisp `SOURCE_CHANGE` diagnostics."""

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        if not finding.evidence:
            return ()
        call_loc = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((call_loc.file_path, f"{call_loc.symbol}@{call_loc.line}"),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "owner default override synthesis requires call-site and owner-constant evidence",
                (NeededInput.PROOF,),
            )
        call_loc = finding.evidence[0]
        owner_loc = finding.evidence[1]
        if ":" not in call_loc.symbol or "." not in owner_loc.symbol:
            return self.rejected_evaluation(
                "owner default override evidence must name `caller:param` and `Owner.CONSTANT`",
                (NeededInput.PROOF,),
            )
        _, param_name = call_loc.symbol.rsplit(":", 1)
        owner_qualname, constant_name = owner_loc.symbol.rsplit(".", 1)

        snapshot = context.execution_snapshot()
        try:
            call_paths = context.resolve_source_paths((call_loc.file_path,))
            owner_paths = context.resolve_source_paths((owner_loc.file_path,))
        except ValueError:
            return self.rejected_evaluation(
                "call-site or owner source path could not be resolved",
                (NeededInput.PROOF,),
            )
        if len(call_paths) != 1 or len(owner_paths) != 1:
            return self.rejected_evaluation(
                "call-site or owner source path did not resolve uniquely",
                (NeededInput.PROOF,),
            )

        owner_target = SourceRewriteTarget(
            file_path=next(iter(owner_paths)),
            qualname=owner_qualname,
        )
        operation = DropRedundantOwnerDefaultArgOperation(
            target=owner_target,
            site=OwnerDefaultCallSiteSpec(
                file_path=next(iter(call_paths)),
                line=call_loc.line,
                param_name=param_name,
                constant_name=constant_name,
            ),
        )
        try:
            resolved_owner = ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Drop redundant `{param_name}` literal duplicating "
                        f"`{owner_qualname}.{constant_name}`."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        resolved_owner.target,
                        authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                    )
                )
                .with_proved_operation(operation, snapshot)
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DropRedundantOwnerDefaultArgOperation",
    "OwnerDefaultCallSiteSpec",
    "OwnerDefaultConstant",
    "OwnerDefaultLiteralOverrideFindingRecipeSynthesizer",
    "OwnerDefaultLiteralOverrideSite",
    "find_owner_default_literal_overrides",
)
