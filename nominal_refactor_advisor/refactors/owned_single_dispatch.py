"""Push a module-level `@singledispatch` over scanned classes onto family methods.

When a module-level `@singledispatch` function dispatches on a scanned base class
and registers overrides for scanned subclasses of that base, moving the default body
onto the base class and each registered body onto its owning subclass deletes the
external dispatch table and replaces every direct call `fn(x, ...)` with
`x.<method>(...)`.
"""

from __future__ import annotations

import ast
import copy
import keyword as keyword_module
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_imports import (
    ModuleImportMutation,
    RequestedImportStatement,
)
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceLineSpan,
    SourceSpanDeletion,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import TypeTestDispatchConcept
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod
from nominal_refactor_advisor.refactors.class_overlap import obsolete_import_edits
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    SharedAncestorBaseSelection,
)


@dataclass(frozen=True)
class RegisteredSingleDispatchArm:
    """One `@fn.register(Sub)` override bound to a scanned subclass."""

    function: ast.FunctionDef | ast.AsyncFunctionDef
    target_class: CompactIndexedClass


@dataclass(frozen=True)
class DirectSingleDispatchCall:
    """One direct call `fn(receiver, ...)` rewritten to `receiver.<method>(...)`."""

    file_path: str
    call_node: ast.Call


@dataclass(frozen=True)
class RequiredSingleDispatchImport:
    """One cross-module import needed when moving an arm onto a class in another module."""

    file_path: str
    module_name: str
    imported_name: str
    local_name: str


def _decorator_leaf_name(decorator: ast.expr) -> str | None:
    match decorator:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=name):
            return name
    return None


def _rename_first_parameter(
    statements: Sequence[ast.stmt],
    param_name: str,
) -> tuple[ast.stmt, ...]:
    """Rename free references to `param_name` to `self` inside a moved arm body."""

    if param_name == "self":
        return tuple(copy.deepcopy(stmt) for stmt in statements)

    class _ParamRenamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == param_name:
                return ast.copy_location(
                    ast.Name(id="self", ctx=node.ctx),
                    node,
                )
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            return node

    renamer = _ParamRenamer()
    return tuple(
        cast(ast.stmt, renamer.visit(copy.deepcopy(stmt))) for stmt in statements
    )


def _method_lines_from_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    method_name: str,
    indent: str,
) -> tuple[str, ...]:
    """Render a module-level single-dispatch arm as method lines on its owning class."""

    positional = (*fn.args.posonlyargs, *fn.args.args)
    first_param = positional[0].arg
    bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(fn.body)
    if first_param != "self" and "self" in bound:
        raise NeedsInput(
            f"`{fn.name}` already binds local name `self`",
            NeededInput.SOURCE_CHANGE,
        )
    new_posonly = list(fn.args.posonlyargs)
    new_args = list(fn.args.args)
    if new_posonly:
        new_posonly[0] = ast.arg(arg="self", annotation=None)
    else:
        new_args[0] = ast.arg(arg="self", annotation=None)
    new_arguments = ast.arguments(
        posonlyargs=new_posonly,
        args=new_args,
        vararg=fn.args.vararg,
        kwonlyargs=list(fn.args.kwonlyargs),
        kw_defaults=list(fn.args.kw_defaults),
        kwarg=fn.args.kwarg,
        defaults=list(fn.args.defaults),
    )
    new_body = list(_rename_first_parameter(fn.body, first_param))
    method_cls = (
        ast.AsyncFunctionDef
        if isinstance(fn, ast.AsyncFunctionDef)
        else ast.FunctionDef
    )
    method_node = method_cls(
        name=method_name,
        args=new_arguments,
        body=new_body,
        decorator_list=[],
        returns=copy.deepcopy(fn.returns),
        type_params=list(fn.type_params),
    )
    ast.fix_missing_locations(method_node)
    rendered = textwrap.indent(ast.unparse(method_node), indent)
    return tuple(f"{line}\n" for line in ("", *rendered.splitlines()))


def _free_loaded_names_of_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> frozenset[str]:
    """Names loaded in `fn`'s body, defaults, or kept annotations (excluding decorators and first param annotation)."""

    all_params = (
        *fn.args.posonlyargs,
        *fn.args.args,
        *fn.args.kwonlyargs,
        *(item for item in (fn.args.vararg, fn.args.kwarg) if item is not None),
    )
    params = frozenset(arg.arg for arg in all_params)
    bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(fn.body)
    masked = params | bound
    roots: list[ast.AST] = [*fn.body]
    match fn:
        case ast.FunctionDef(returns=ast.expr() as ret) | ast.AsyncFunctionDef(returns=ast.expr() as ret):
            roots.append(ret)
    roots.extend(fn.args.defaults)
    roots.extend(item for item in fn.args.kw_defaults if item is not None)
    for idx, arg in enumerate(all_params):
        if idx == 0:
            continue
        match arg:
            case ast.arg(annotation=ast.expr() as ann):
                roots.append(ann)
    loaded: set[str] = set()
    for root in roots:
        for node in ast.walk(root):
            match node:
                case ast.Name(id=name, ctx=ast.Load()) if name not in masked:
                    loaded.add(name)
    return frozenset(loaded)


def _class_body_insert_line(
    source: str,
    class_node: ast.ClassDef,
) -> tuple[int, str]:
    """Return `(1-based insertion_line, method_indent)` at the end of `class_node`."""

    lines = source.splitlines()
    header_line = lines[class_node.lineno - 1]
    class_indent = header_line[: len(header_line) - len(header_line.lstrip(" \t"))]
    method_indent = class_indent + "    "
    end_line = class_node.end_lineno or class_node.lineno
    return end_line + 1, method_indent


def _class_node_in_module(
    parsed: ParsedModule,
    qualname: str,
) -> ast.ClassDef | None:
    parts = qualname.split(".")
    body: Sequence[ast.stmt] = parsed.module.body
    found: ast.ClassDef | None = None
    for part in parts:
        found = next(
            (
                stmt
                for stmt in body
                if isinstance(stmt, ast.ClassDef) and stmt.name == part
            ),
            None,
        )
        if found is None:
            return None
        body = found.body
    return found


@dataclass(frozen=True)
class OwnedSingleDispatchProof:
    """Proof that a module-level `@singledispatch` over scanned classes can push onto methods."""

    source_path: str
    dispatcher: ast.FunctionDef | ast.AsyncFunctionDef
    base_class: CompactIndexedClass
    arms: tuple[RegisteredSingleDispatchArm, ...]
    method_name: str
    calls: tuple[DirectSingleDispatchCall, ...]
    required_imports: tuple[RequiredSingleDispatchImport, ...]

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        method_name: str | None = None,
    ) -> OwnedSingleDispatchProof:
        parsed = snapshot.parsed_module_for_source_path(target.file_path)
        dispatcher_name = target.qualname
        if "." in dispatcher_name:
            raise NeedsInput(
                f"`{dispatcher_name}` is a nested or class-scoped dispatcher; push it manually",
                NeededInput.SOURCE_CHANGE,
            )
        dispatcher: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        for stmt in parsed.module.body:
            match stmt:
                case (
                    ast.FunctionDef(name=fn_name, decorator_list=[only_dec])
                    | ast.AsyncFunctionDef(name=fn_name, decorator_list=[only_dec])
                ) if (
                    fn_name == dispatcher_name
                    and _decorator_leaf_name(only_dec) == "singledispatch"
                ):
                    dispatcher = stmt
                    break
        if dispatcher is None:
            raise NeedsInput(
                f"`{dispatcher_name}` in `{target.file_path}` is not a plain module-level `@singledispatch` function",
                NeededInput.SOURCE_CHANGE,
            )
        positional = (*dispatcher.args.posonlyargs, *dispatcher.args.args)
        first_ann: ast.expr | None = None
        if positional:
            match positional[0]:
                case ast.arg(annotation=ast.expr() as ann):
                    first_ann = ann
        if first_ann is None:
            raise NeedsInput(
                f"`{dispatcher_name}` has no type annotation on its dispatched first parameter",
                NeededInput.SOURCE_CHANGE,
            )
        index = snapshot.required_class_family_index
        classes_by_symbol = index.classes_by_symbol
        parents = parsed.fact(ModuleNodeIndex).parents
        resolver = AnsweredMethod(
            snapshot, SharedAncestorBaseSelection().resolver_class(snapshot), dispatcher
        )
        base_symbol = resolver.class_symbol(
            target.file_path,
            first_ann,
            cast(dict[ast.AST, ast.AST], parents),
        )
        if base_symbol is None or base_symbol not in classes_by_symbol:
            raise NeedsInput(
                f"`{dispatcher_name}` dispatches on `{ast.unparse(first_ann)}`, "
                "which is outside the scanned class families",
                NeededInput.SOURCE_CHANGE,
            )
        base_class = classes_by_symbol[base_symbol]
        arms: list[RegisteredSingleDispatchArm] = []
        seen_targets: set[str] = set()
        for stmt in parsed.module.body:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef() if stmt is not dispatcher:
                    pass
                case _:
                    continue
            reg_types: list[ast.expr] = []
            for dec in stmt.decorator_list:
                match dec:
                    case ast.Call(
                        func=ast.Attribute(value=ast.Name(id=fn_id), attr="register"),
                        args=[type_expr],
                        keywords=[],
                    ) if fn_id == dispatcher_name:
                        reg_types.append(type_expr)
                    case ast.Attribute(
                        value=ast.Name(id=fn_id), attr="register"
                    ) if fn_id == dispatcher_name:
                        arm_pos = (*stmt.args.posonlyargs, *stmt.args.args)
                        arm_ann: ast.expr | None = None
                        if arm_pos:
                            match arm_pos[0]:
                                case ast.arg(annotation=ast.expr() as ann):
                                    arm_ann = ann
                        if arm_ann is not None:
                            reg_types.append(arm_ann)
                        else:
                            raise NeedsInput(
                                f"registration `{stmt.name}` lacks a target class annotation",
                                NeededInput.SOURCE_CHANGE,
                            )
            if not reg_types:
                continue
            if len(stmt.decorator_list) != 1 or len(reg_types) != 1:
                raise NeedsInput(
                    f"registration `{stmt.name}` combines multiple decorators or target types",
                    NeededInput.SOURCE_CHANGE,
                )
            arm_symbol = resolver.class_symbol(
                target.file_path,
                reg_types[0],
                cast(dict[ast.AST, ast.AST], parents),
            )
            if arm_symbol is None or arm_symbol not in classes_by_symbol:
                raise NeedsInput(
                    f"registration `{stmt.name}` targets `{ast.unparse(reg_types[0])}` outside the scan",
                    NeededInput.SOURCE_CHANGE,
                )
            if arm_symbol == base_symbol or base_symbol not in index.ancestor_symbols(arm_symbol):
                raise NeedsInput(
                    f"registered class `{arm_symbol}` does not inherit from `{base_symbol}`",
                    NeededInput.SOURCE_CHANGE,
                )
            if arm_symbol in seen_targets:
                raise NeedsInput(
                    f"`{dispatcher_name}` registers `{arm_symbol}` more than once",
                    NeededInput.SOURCE_CHANGE,
                )
            seen_targets.add(arm_symbol)
            arms.append(RegisteredSingleDispatchArm(stmt, classes_by_symbol[arm_symbol]))
        if not arms:
            raise NeedsInput(
                f"`{dispatcher_name}` has no scanned `.register(...)` overrides to push",
                NeededInput.SOURCE_CHANGE,
            )
        chosen_method = method_name or dispatcher_name.lstrip("_")
        if not chosen_method or not chosen_method.isidentifier() or keyword_module.iskeyword(chosen_method):
            raise NeedsInput(
                f"derived method name `{chosen_method}` is not a valid Python identifier",
                NeededInput.SOURCE_CHANGE,
            )
        family_symbols = (base_symbol, *index.descendant_symbols(base_symbol))
        for sym in family_symbols:
            member_cls = classes_by_symbol.get(sym)
            if member_cls is not None and chosen_method in member_cls.member_binding_names:
                raise NeedsInput(
                    f"`{member_cls.qualname}` already binds `{chosen_method}`",
                    NeededInput.SOURCE_CHANGE,
                )
        calls: list[DirectSingleDispatchCall] = []
        reg_fn_nodes = {arm.function for arm in arms}
        dispatcher_qualified = f"{parsed.module_name}.{dispatcher_name}"
        bindings = snapshot.module_binding_proof
        for mod in snapshot.parsed_modules:
            if mod.file_path != target.file_path and dispatcher_name not in mod.source:
                continue
            mod_parents = mod.fact(ModuleNodeIndex).parents
            for node in ast.walk(mod.module):
                if isinstance(node, ast.ImportFrom) and node.module == parsed.module_name:
                    if any(alias.name == dispatcher_name for alias in node.names):
                        raise NeedsInput(
                            f"`{dispatcher_name}` is imported in `{mod.file_path}`; migrate cross-module callers first",
                            NeededInput.SOURCE_CHANGE,
                        )
                if not (isinstance(node, ast.Name) and node.id == dispatcher_name and isinstance(node.ctx, ast.Load)):
                    continue
                if mod.file_path != target.file_path:
                    witness = bindings.reference_or_builtin_witness_at(mod, node, line=node.lineno)
                    if witness is None or witness.qualified_name != dispatcher_qualified:
                        continue
                    raise NeedsInput(
                        f"`{dispatcher_name}` is referenced outside its defining module at `{mod.file_path}:{node.lineno}`",
                        NeededInput.SOURCE_CHANGE,
                    )
                parent = mod_parents.get(node)
                if (
                    isinstance(parent, ast.Attribute)
                    and parent.attr == "register"
                    and parent.value is node
                ):
                    grandparent = mod_parents.get(parent)
                    if grandparent in reg_fn_nodes or (
                        isinstance(grandparent, ast.Call)
                        and mod_parents.get(grandparent) in reg_fn_nodes
                    ):
                        continue
                match parent:
                    case ast.Call(func=call_func, args=[first_arg, *_]) if (
                        call_func is node and not isinstance(first_arg, ast.Starred)
                    ):
                        calls.append(DirectSingleDispatchCall(mod.file_path, parent))
                        continue
                raise NeedsInput(
                    f"`{dispatcher_name}` is used outside a direct call at `{mod.file_path}:{node.lineno}`",
                    NeededInput.SOURCE_CHANGE,
                )
        required_imports: list[RequiredSingleDispatchImport] = []
        seen_import_keys: set[tuple[str, str, str]] = set()
        graph = snapshot.module_import_graph
        for fn_node, owner_cls in ((dispatcher, base_class), *((arm.function, arm.target_class) for arm in arms)):
            if owner_cls.file_path == target.file_path:
                continue
            dest_parsed = snapshot.parsed_module_for_source_path(owner_cls.file_path)
            dest_class_node = _class_node_in_module(dest_parsed, owner_cls.qualname)
            if dest_class_node is None:
                raise NeedsInput(
                    f"could not locate `{owner_cls.qualname}` in `{owner_cls.file_path}`",
                    NeededInput.PROOF,
                )
            for name in sorted(_free_loaded_names_of_function(fn_node)):
                ref = ast.Name(id=name, ctx=ast.Load())
                expected = bindings.reference_or_builtin_witness_at(parsed, ref, line=fn_node.lineno)
                if expected is None or expected.qualified_name.startswith("builtins."):
                    continue
                actual = bindings.reference_or_builtin_witness_at(
                    dest_parsed, ref, line=dest_class_node.lineno
                )
                if actual is not None:
                    if actual.qualified_name == expected.qualified_name:
                        continue
                    raise NeedsInput(
                        f"`{owner_cls.file_path}` binds `{name}` to `{actual.qualified_name}` instead of `{expected.qualified_name}`",
                        NeededInput.SOURCE_CHANGE,
                    )
                origin_mod, _, origin_leaf = expected.qualified_name.rpartition(".")
                if not origin_mod or not origin_leaf:
                    raise NeedsInput(
                        f"cannot import `{expected.qualified_name}` into `{owner_cls.file_path}`",
                        NeededInput.SOURCE_CHANGE,
                    )
                origin_file = graph.unique_source_file_for_module_name(origin_mod)
                if origin_file is not None and origin_file.file_path == owner_cls.file_path:
                    continue
                if origin_file is not None and graph.import_would_create_cycle(
                    importing_file_path=owner_cls.file_path,
                    imported_file_path=origin_file.file_path,
                ):
                    raise NeedsInput(
                        f"importing `{origin_leaf}` from `{origin_mod}` into `{owner_cls.file_path}` would create an import cycle",
                        NeededInput.SOURCE_CHANGE,
                    )
                import_key = (owner_cls.file_path, origin_mod, origin_leaf)
                if import_key not in seen_import_keys:
                    seen_import_keys.add(import_key)
                    required_imports.append(
                        RequiredSingleDispatchImport(
                            file_path=owner_cls.file_path,
                            module_name=origin_mod,
                            imported_name=origin_leaf,
                            local_name=name,
                        )
                    )
        return cls(
            source_path=target.file_path,
            dispatcher=dispatcher,
            base_class=base_class,
            arms=tuple(arms),
            method_name=chosen_method,
            calls=tuple(calls),
            required_imports=tuple(required_imports),
        )

    def rationale(self) -> str:
        return (
            f"Push `@singledispatch` `{self.dispatcher.name}` onto "
            f"`{self.base_class.qualname}.{self.method_name}` and its "
            f"{len(self.arms)} registered subclass override(s)."
        )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        edits: list[NominalSourceEdit] = []
        imports_by_file: dict[str, list[RequestedImportStatement]] = {}
        for req in self.required_imports:
            asname = None if req.local_name == req.imported_name else req.local_name
            stmt = ast.ImportFrom(
                module=req.module_name,
                names=[ast.alias(name=req.imported_name, asname=asname)],
                level=0,
            )
            imports_by_file.setdefault(req.file_path, []).append(
                RequestedImportStatement(stmt)
            )
        for dest_file, additions in imports_by_file.items():
            edits.append(
                ModuleImportMutation(
                    file_path=dest_file,
                    additions=tuple(additions),
                    rationale=rationale,
                )
            )
        for fn_node, owner_cls in (
            (self.dispatcher, self.base_class),
            *((arm.function, arm.target_class) for arm in self.arms),
        ):
            dest_parsed = snapshot.parsed_module_for_source_path(owner_cls.file_path)
            dest_source = snapshot.sources_by_file_path[owner_cls.file_path]
            class_node = _class_node_in_module(dest_parsed, owner_cls.qualname)
            if class_node is None:
                raise NeedsInput(
                    f"could not locate `{owner_cls.qualname}` in `{owner_cls.file_path}`",
                    NeededInput.PROOF,
                )
            insert_line, indent = _class_body_insert_line(dest_source, class_node)
            method_lines = _method_lines_from_function(fn_node, self.method_name, indent)
            edits.append(
                SourceInsertion(
                    file_path=owner_cls.file_path,
                    insertion_line=insert_line,
                    inserted_lines=method_lines,
                    rationale=rationale,
                    declared_member_names=(self.method_name,),
                )
            )
        source = snapshot.sources_by_file_path[self.source_path]
        geometry = SourceTextGeometry(source)
        replacements: list[SourceTextSpanReplacement] = []
        for call in self.calls:
            c_start, c_end = geometry.required_node_offsets(call.call_node)
            recv_src = ast.unparse(call.call_node.args[0])
            if not isinstance(call.call_node.args[0], (ast.Name, ast.Attribute, ast.Call, ast.Subscript)):
                recv_src = f"({recv_src})"
            rest_parts = [ast.unparse(arg) for arg in call.call_node.args[1:]]
            rest_parts.extend(ast.unparse(kw) for kw in call.call_node.keywords)
            replacement = f"{recv_src}.{self.method_name}({', '.join(rest_parts)})"
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=c_start,
                    end_offset=c_end,
                    replacement_source=replacement,
                )
            )
        obsolete_nodes: tuple[ast.AST, ...] = (
            self.dispatcher,
            *(arm.function for arm in self.arms),
        )
        if replacements:
            edits.append(
                geometry.nominal_edit(
                    file_path=self.source_path,
                    replacements=tuple(replacements),
                    rationale=rationale,
                )
            )
        for fn_node in (self.dispatcher, *(arm.function for arm in self.arms)):
            start_line = (
                min(dec.lineno for dec in fn_node.decorator_list)
                if fn_node.decorator_list
                else fn_node.lineno
            )
            end_line = fn_node.end_lineno or fn_node.lineno
            edits.append(
                SourceSpanDeletion(
                    file_path=self.source_path,
                    span=SourceLineSpan(start_line=start_line, end_line=end_line),
                    rationale=rationale,
                )
            )
        edits.extend(
            obsolete_import_edits(
                snapshot,
                self.source_path,
                obsolete_nodes,
                rationale,
            )
        )
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class PushOwnedSingleDispatchOperation(RepositorySourceReprovedOperation):
    """Push a module-level `@singledispatch` over scanned classes onto methods."""

    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        if not self.method_name.isidentifier() or keyword_module.iskeyword(
            self.method_name
        ):
            raise ValueError("method_name must be a Python identifier")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = OwnedSingleDispatchProof.require(
            snapshot,
            self.target,
            method_name=self.method_name,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class OwnedSingleDispatchFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    TypeTestDispatchConcept,
):
    """Push an `OWNED_SINGLEDISPATCH` dispatcher onto its scanned class family when proved safe."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "pushing an owned `@singledispatch` onto its class family needs source context and evidence",
                (NeededInput.SOURCE_CHANGE,),
            )
        snapshot = context.execution_snapshot()
        primary = finding.evidence[0]
        target = SourceRewriteTarget(
            file_path=primary.file_path, qualname=primary.symbol
        )
        try:
            proof = OwnedSingleDispatchProof.require(snapshot, target)
        except ValueError as error:
            return self.stopped_evaluation(error)
        operation = PushOwnedSingleDispatchOperation(
            target=target,
            method_name=proof.method_name,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "OwnedSingleDispatchFindingRecipeSynthesizer",
    "OwnedSingleDispatchProof",
    "PushOwnedSingleDispatchOperation",
)
