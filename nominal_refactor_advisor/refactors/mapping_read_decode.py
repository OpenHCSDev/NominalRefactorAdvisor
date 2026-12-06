"""Boundary decoding for raw mapping reads (`unmodeled_record_shape` and `MAPPING_READ` mirrors).

Two sibling codemod operations share one source-reproved AST proof (`MappingReadSiteProof`):
- `ExtractUnmodeledRecordOperation`: declares one `@dataclass(frozen=True)` with pure fields
  for an unmodeled 3+-key raw mapping shape, decodes the mapping once at the first safe
  statement before all reads, and replaces every key subscript/get with typed attribute access.
- `DecodeMappingReadOperation` + `MappingReadDecodeRecipeBuilder`: decodes a raw mapping read
  that mirrors an already-declared concrete `@dataclass` (no `__post_init__`, no custom
  `__init__`, cycle-free import) directly into that authority at the boundary so NRA's
  semantic-descent graph marks the site `DERIVED`.
"""

from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_families.parsed_index import (
    ClassFamilyIndex,
    IndexedClass,
)
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadRecordArrayValueCodec,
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
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import (
    MappingReadDecodeConcept,
    UnmodeledRecordShapeConcept,
)
from nominal_refactor_advisor.refactors.dataclass_projection import (
    DataclassPayloadAuthorityTarget,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.semantic_mirror import (
    MappingSemanticMirrorRecipeBuilder,
    SemanticMirrorImportBoundary,
    SemanticMirrorOperationTargets,
    SemanticMirrorRecipeSeedLocations,
)
from nominal_refactor_advisor.semantic_descent import PresentationProjectionKind

_MUTATING_MAPPING_METHODS = frozenset(
    {"clear", "pop", "popitem", "setdefault", "update"}
)
_BUILTIN_IGNORED_BASES = frozenset({"ABC", "Generic", "Protocol", "object"})
_FIELD_DEFAULT_KWARGS = frozenset({"default", "default_factory"})
_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9]+")


@dataclass(frozen=True)
class MappingReadSiteSpec(CodemodPayloadRecord):
    """One proved mapping-read site targeted for boundary decoding."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    function_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    subject_expr: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    @classmethod
    def from_source_location(
        cls,
        location: SourceLocation,
        resolved_file_path: str,
    ) -> MappingReadSiteSpec | None:
        func_name, sep, subject = location.symbol.partition(":")
        if not sep or not func_name or not subject:
            return None
        return cls(
            file_path=resolved_file_path,
            line=location.line,
            function_name=func_name,
            subject_expr=subject,
        )


@dataclass(frozen=True)
class _KeyDecodeSpec:
    """Unified decode specification for one literal key of a mapping subject."""

    key: str
    is_get: bool
    default_repr: str
    mutable_empty_default: bool

    def decode_value_expr(self, subject_expr: str) -> str:
        if not self.is_get:
            return f"{subject_expr}[{self.key!r}]"
        if self.default_repr == "None":
            return f"{subject_expr}.get({self.key!r})"
        return f"{subject_expr}.get({self.key!r}, {self.default_repr})"

    def has_immutable_field_default(self) -> bool:
        return self.is_get and not self.mutable_empty_default


@dataclass(frozen=True)
class _ReadOccurrence(_KeyDecodeSpec):
    """One literal-key subscript or `.get` read of the target mapping subject."""

    node: ast.Subscript | ast.Call
    stmt_chain: tuple[tuple[ast.AST, tuple[ast.stmt, ...], int], ...]


@dataclass(frozen=True)
class _MappingReadSiteProof:
    """Source-reproved boundary-decoding proof for one function/subject mapping read."""

    spec: MappingReadSiteSpec
    function_node: ast.FunctionDef | ast.AsyncFunctionDef
    top_level_stmt: ast.stmt
    insert_stmt: ast.stmt
    key_specs: tuple[_KeyDecodeSpec, ...]
    occurrences: tuple[_ReadOccurrence, ...]
    decoded_var: str
    local_names: frozenset[str]


@dataclass(frozen=True)
class _DataclassAuthoritySchema:
    """Verified concrete `@dataclass` init-field schema across its scanned MRO."""

    required_fields: frozenset[str]
    all_init_fields: frozenset[str]
    ordered_fields: tuple[str, ...]


def _stmt_start_line(geometry: SourceTextGeometry, stmt: ast.stmt) -> int:
    if isinstance(stmt, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        return geometry.decorated_node_start_line(stmt)
    return stmt.lineno


def _is_valid_field_key(key: str) -> bool:
    if not key.isidentifier() or keyword.iskeyword(key):
        return False
    return not (key.startswith("__") and key.endswith("__"))


def _subject_expr_parts(expr: ast.expr) -> tuple[str, tuple[str, ...]] | None:
    """Decode a pure Name / Attribute / constant-Subscript expression into `(root, step_texts)`."""

    steps: list[str] = []
    current: ast.expr = expr
    while True:
        match current:
            case ast.Name(id=name):
                root = name
                break
            case ast.Attribute(value=inner, attr=attr):
                steps.append(f".{attr}")
                current = inner
            case ast.Subscript(value=inner, slice=ast.Constant(value=str() | int() as key)) if not isinstance(
                key, bool
            ):
                steps.append(f"[{key!r}]")
                current = inner
            case _:
                return None
    steps.reverse()
    return root, tuple(steps)


def _subject_expr_text(expr: ast.expr) -> str | None:
    parts = _subject_expr_parts(expr)
    if parts is None:
        return None
    root, steps = parts
    return root + "".join(steps)


def _immutable_constant_repr(expr: ast.expr) -> str | None:
    """Return canonical Python source for a pure immutable constant default."""

    if isinstance(expr, ast.Constant):
        if isinstance(expr.value, type(None) | bool | int | float | str | bytes):
            return repr(expr.value)
        return None
    match expr:
        case ast.UnaryOp(
            op=ast.UAdd() | ast.USub() as op,
            operand=ast.Constant(value=int() | float() as num),
        ) if not isinstance(num, bool):
            value = num if isinstance(op, ast.UAdd) else -num
            return repr(value)
        case ast.Tuple(elts=elts):
            parts: list[str] = []
            for elt in elts:
                elt_repr = _immutable_constant_repr(elt)
                if elt_repr is None:
                    return None
                parts.append(elt_repr)
            if len(parts) == 1:
                return f"({parts[0]},)"
            return f"({', '.join(parts)})"
    return None


def _safe_get_default(expr: ast.expr) -> tuple[str, bool] | None:
    """Return `(default_repr, is_mutable_empty)` for an immutable constant or empty `[]`/`{}`."""

    imm = _immutable_constant_repr(expr)
    if imm is not None:
        return imm, False
    match expr:
        case ast.List(elts=[]):
            return "[]", True
        case ast.Dict(keys=[], values=[]):
            return "{}", True
    return None


def _subject_root_and_prefixes(subject_expr: str) -> tuple[str, str, frozenset[str]] | None:
    """Parse `subject_expr` and return `(root, canonical_text, ancestor_prefixes)`."""

    try:
        parsed = ast.parse(subject_expr, mode="eval").body
    except SyntaxError:
        return None
    parts = _subject_expr_parts(parsed)
    if parts is None:
        return None
    root, steps = parts
    acc = root
    prefixes = [acc]
    for step in steps:
        acc = acc + step
        prefixes.append(acc)
    return root, acc, frozenset(prefixes)


def _find_function_and_top_level(
    module_node: ast.Module,
    func_name: str,
    fn_line: int,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.stmt] | None:
    matches: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.stmt]] = []
    for top_stmt in module_node.body:
        for node in ast.walk(top_stmt):
            if (
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                and node.name == func_name
                and node.lineno == fn_line
            ):
                matches.append((node, top_stmt))
    if len(matches) != 1:
        return None
    return matches[0]


def _bound_target_names(target: ast.AST) -> frozenset[str]:
    return frozenset(
        node.id
        for node in ast.walk(target)
        if isinstance(node, ast.Name)
    )


def _alias_bound_name(alias: ast.alias) -> str:
    return alias.asname or alias.name.split(".")[0]


def _child_statement_lists(stmt: ast.stmt) -> tuple[tuple[ast.AST, list[ast.stmt]], ...]:
    """Return every direct nested statement-list owned by `stmt`."""

    match stmt:
        case ast.If(body=body, orelse=orelse):
            return ((stmt, body), (stmt, orelse))
        case ast.For(body=body, orelse=orelse) | ast.AsyncFor(body=body, orelse=orelse):
            return ((stmt, body), (stmt, orelse))
        case ast.While(body=body, orelse=orelse):
            return ((stmt, body), (stmt, orelse))
        case ast.With(body=body) | ast.AsyncWith(body=body):
            return ((stmt, body),)
        case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(
            body=body, handlers=handlers, orelse=orelse, finalbody=finalbody
        ):
            lists: list[tuple[ast.AST, list[ast.stmt]]] = [(stmt, body)]
            for handler in handlers:
                lists.append((handler, handler.body))
            lists.append((stmt, orelse))
            lists.append((stmt, finalbody))
            return tuple(lists)
        case ast.Match(cases=cases):
            return tuple((case, case.body) for case in cases)
        case _:
            return ()


def _statement_header_nodes(stmt: ast.stmt) -> tuple[ast.AST, ...]:
    """Return expression/header children of `stmt` outside its nested statement lists."""

    match stmt:
        case ast.If(test=test) | ast.While(test=test):
            return (test,)
        case ast.For(target=target, iter=iter_expr) | ast.AsyncFor(target=target, iter=iter_expr):
            return (target, iter_expr)
        case ast.With(items=items) | ast.AsyncWith(items=items):
            return tuple(items)
        case ast.Match(subject=subject, cases=cases):
            headers: list[ast.AST] = [subject]
            for case in cases:
                headers.append(case.pattern)
                match case:
                    case ast.match_case(guard=ast.expr() as guard):
                        headers.append(guard)
            return tuple(headers)
        case ast.Try() | ast.TryStar():
            return ()
        case _:
            return (stmt,)


def _decode_mapping_read_node(
    node: ast.AST,
    canonical_subject: str,
) -> tuple[ast.Subscript | ast.Call, str, bool, ast.expr | None] | None:
    """Match a literal-key subscript or `.get` call on `canonical_subject`."""

    match node:
        case ast.Subscript(
            value=value,
            slice=ast.Constant(value=str() as key),
            ctx=ast.Load(),
        ) if _subject_expr_text(value) == canonical_subject:
            return (node, key, False, None)
        case ast.Call(
            func=ast.Attribute(value=value, attr="get"),
            args=[ast.Constant(value=str() as key)],
            keywords=[],
        ) if _subject_expr_text(value) == canonical_subject:
            return (node, key, True, None)
        case ast.Call(
            func=ast.Attribute(value=value, attr="get"),
            args=[ast.Constant(value=str() as key), default_expr],
            keywords=[],
        ) if _subject_expr_text(value) == canonical_subject:
            return (node, key, True, default_expr)
    return None


def _collect_mapping_reads(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    canonical_subject: str,
    root_name: str,
) -> tuple[tuple[_ReadOccurrence, ...], str | None]:
    """Walk `function_node` lexically and collect every read of `canonical_subject` with statement chains."""

    occurrences: list[_ReadOccurrence] = []
    failure: list[str] = []

    def _visit_expr(
        node: ast.AST,
        chain: tuple[tuple[ast.AST, tuple[ast.stmt, ...], int], ...],
        comp_bound: frozenset[str],
    ) -> None:
        if failure:
            return
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            return
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            scoped = comp_bound
            for gen in node.generators:
                _visit_expr(gen.iter, chain, scoped)
                scoped = scoped | _bound_target_names(gen.target)
                for if_expr in gen.ifs:
                    _visit_expr(if_expr, chain, scoped)
            if isinstance(node, ast.DictComp):
                _visit_expr(node.key, chain, scoped)
                _visit_expr(node.value, chain, scoped)
            else:
                _visit_expr(node.elt, chain, scoped)
            return

        decoded = _decode_mapping_read_node(node, canonical_subject)
        if decoded is not None:
            read_node, key, is_get, default_expr = decoded
            if root_name in comp_bound:
                failure.append(
                    f"mapping subject `{canonical_subject}` is bound inside a comprehension expression"
                )
                return
            if not _is_valid_field_key(key):
                failure.append(f"mapping key {key!r} is not a valid dataclass field name")
                return
            if not is_get:
                default_repr = ""
                mutable_empty = False
            elif default_expr is None:
                default_repr = "None"
                mutable_empty = False
            else:
                maybe_default = _safe_get_default(default_expr)
                if maybe_default is None:
                    failure.append(
                        f"`{canonical_subject}.get({key!r}, ...)` default is not a pure immutable constant or empty `[]`/`{{}}`"
                    )
                    return
                default_repr, mutable_empty = maybe_default
            occurrences.append(
                _ReadOccurrence(
                    key=key,
                    is_get=is_get,
                    default_repr=default_repr,
                    mutable_empty_default=mutable_empty,
                    node=read_node,
                    stmt_chain=chain,
                )
            )

        for child in ast.iter_child_nodes(node):
            _visit_expr(child, chain, comp_bound)

    def _visit_stmts(
        parent: ast.AST,
        stmts: list[ast.stmt],
        prefix: tuple[tuple[ast.AST, tuple[ast.stmt, ...], int], ...],
    ) -> None:
        stmts_tuple = tuple(stmts)
        for idx, stmt in enumerate(stmts):
            if failure:
                return
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            stmt_chain = (*prefix, (parent, stmts_tuple, idx))
            nested_lists = _child_statement_lists(stmt)
            if nested_lists:
                for header_node in _statement_header_nodes(stmt):
                    _visit_expr(header_node, stmt_chain, frozenset())
                for child_parent, child_body in nested_lists:
                    _visit_stmts(child_parent, child_body, stmt_chain)
            else:
                _visit_expr(stmt, stmt_chain, frozenset())

    _visit_stmts(function_node, function_node.body, ())
    return tuple(occurrences), (failure[0] if failure else None)


def _unconditional_node_ids_in_expr(expr: ast.AST, out: set[int]) -> None:
    """Collect AST node ids guaranteed to evaluate whenever `expr` begins evaluating."""

    out.add(id(expr))
    if isinstance(expr, ast.Lambda | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return
    if isinstance(expr, ast.BoolOp):
        if expr.values:
            _unconditional_node_ids_in_expr(expr.values[0], out)
        return
    if isinstance(expr, ast.IfExp):
        _unconditional_node_ids_in_expr(expr.test, out)
        return
    if isinstance(expr, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
        if expr.generators:
            _unconditional_node_ids_in_expr(expr.generators[0].iter, out)
        return
    for child in ast.iter_child_nodes(expr):
        _unconditional_node_ids_in_expr(child, out)


def _unconditional_node_ids_for_stmt(stmt: ast.stmt, out: set[int]) -> bool:
    """Add unconditionally evaluated node ids in `stmt`; return True if fallthrough is straight-line."""

    if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return True
    match stmt:
        case ast.If(test=test) | ast.While(test=test):
            _unconditional_node_ids_in_expr(test, out)
            return False
        case ast.For(iter=iter_expr) | ast.AsyncFor(iter=iter_expr):
            _unconditional_node_ids_in_expr(iter_expr, out)
            return False
        case ast.With(items=items) | ast.AsyncWith(items=items):
            if items:
                _unconditional_node_ids_in_expr(items[0].context_expr, out)
            return False
        case ast.Match(subject=subject):
            _unconditional_node_ids_in_expr(subject, out)
            return False
        case ast.Try() | ast.TryStar():
            return False
        case ast.Return(value=ast.expr() as value):
            _unconditional_node_ids_in_expr(value, out)
            return False
        case ast.Return():
            return False
        case ast.Raise(exc=exc, cause=cause):
            if isinstance(exc, ast.expr):
                _unconditional_node_ids_in_expr(exc, out)
            if isinstance(cause, ast.expr):
                _unconditional_node_ids_in_expr(cause, out)
            return False
        case ast.Break() | ast.Continue():
            return False
        case ast.Assert(test=test):
            _unconditional_node_ids_in_expr(test, out)
            return False
        case _:
            _unconditional_node_ids_in_expr(stmt, out)
            return not any(
                isinstance(sub, ast.Yield | ast.YieldFrom)
                for sub in ast.walk(stmt)
            )


def _is_mutating_mapping_call(node: ast.AST, prefixes: frozenset[str]) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=value, attr=attr)) if attr in _MUTATING_MAPPING_METHODS:
            chain_text = _subject_expr_text(value)
            return chain_text in prefixes if chain_text is not None else False
    return False


def _node_mutates_subject(
    node: ast.AST,
    prefixes: frozenset[str],
    root_name: str,
) -> bool:
    match node:
        case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == root_name:
            return True
        case ast.Subscript(value=value, ctx=ast.Store() | ast.Del()):
            chain_text = _subject_expr_text(value)
            return chain_text in prefixes if chain_text is not None else False
        case ast.Attribute(ctx=ast.Store() | ast.Del()):
            chain_text = _subject_expr_text(node)
            return chain_text in prefixes if chain_text is not None else False
    return _is_mutating_mapping_call(node, prefixes)


def _has_subject_mutation_in_stmts(
    stmts: Sequence[ast.stmt],
    prefixes: frozenset[str],
    root_name: str,
) -> bool:
    """Return True if any statement in `stmts` (including nested scopes) rebinds or mutates the subject."""

    return any(
        _node_mutates_subject(node, prefixes, root_name)
        for stmt in stmts
        for node in ast.walk(stmt)
    )


def _has_nested_subject_mutation(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    prefixes: frozenset[str],
    root_name: str,
) -> bool:
    for node in ast.walk(function_node):
        if node is function_node:
            continue
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if _has_subject_mutation_in_stmts(node.body, prefixes, root_name):
                return True
            for inner in ast.walk(node):
                if isinstance(inner, ast.Global | ast.Nonlocal) and root_name in inner.names:
                    return True
        elif isinstance(node, ast.Lambda):
            if any(_is_mutating_mapping_call(inner, prefixes) for inner in ast.walk(node.body)):
                return True
    return False


def _function_names_and_locals(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(all_used_names, locally_bound_names)` within `function_node`."""

    all_names: set[str] = set()
    local_names: set[str] = set()
    args = function_node.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        all_names.add(arg.arg)
        local_names.add(arg.arg)
    match args:
        case ast.arguments(vararg=ast.arg(arg=vararg_name)):
            all_names.add(vararg_name)
            local_names.add(vararg_name)
    match args:
        case ast.arguments(kwarg=ast.arg(arg=kwarg_name)):
            all_names.add(kwarg_name)
            local_names.add(kwarg_name)

    for node in ast.walk(function_node):
        match node:
            case ast.Name(id=name, ctx=ctx):
                all_names.add(name)
                if isinstance(ctx, ast.Store):
                    local_names.add(name)
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(
                name=name
            ) if node is not function_node:
                all_names.add(name)
                local_names.add(name)
            case ast.ExceptHandler(name=str() as exc_name):
                all_names.add(exc_name)
                local_names.add(exc_name)
            case ast.alias() as alias:
                bound = _alias_bound_name(alias)
                all_names.add(bound)
                local_names.add(bound)
    return frozenset(all_names), frozenset(local_names)


def _module_top_level_names(module_node: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in module_node.body:
        match stmt:
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                names.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    names.update(_bound_target_names(target))
            case ast.AnnAssign(target=target):
                names.update(_bound_target_names(target))
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    names.add(_alias_bound_name(alias))
    return frozenset(names)


def _slug_identifier(raw: str) -> str:
    parts = [part.lower() for part in _NON_IDENT_RE.split(raw) if part]
    slug = "_".join(parts)
    if not slug or not slug[0].isalpha():
        return "record"
    return slug


def _fresh_decoded_var(used_names: frozenset[str], subject_expr: str) -> str:
    slug = _slug_identifier(subject_expr)
    preferred = f"_decoded_{slug}"
    if preferred not in used_names:
        return preferred
    suffix = 2
    while f"{preferred}_{suffix}" in used_names:
        suffix += 1
    return f"{preferred}_{suffix}"


def _prove_mapping_read_site(
    snapshot: CodemodSourceSnapshot,
    spec: MappingReadSiteSpec,
) -> _MappingReadSiteProof:
    module_node = snapshot.module_nodes_by_file_path.get(spec.file_path)
    if module_node is None or spec.file_path not in snapshot.sources_by_file_path:
        raise NeedsInput(f"source for {spec.file_path} is unavailable", NeededInput.PROOF)
    found = _find_function_and_top_level(module_node, spec.function_name, spec.line)
    if found is None:
        raise NeedsInput(
            f"no unique function `{spec.function_name}` at {spec.file_path}:{spec.line}",
            NeededInput.PROOF,
        )
    function_node, top_level_stmt = found
    parsed_subject = _subject_root_and_prefixes(spec.subject_expr)
    if parsed_subject is None:
        raise NeedsInput(
            f"mapping subject `{spec.subject_expr}` is not a pure name, attribute, or constant-subscript chain",
            NeededInput.SOURCE_CHANGE,
        )
    root_name, canonical_subject, prefixes = parsed_subject

    for node in ast.walk(function_node):
        if isinstance(node, ast.Global | ast.Nonlocal) and root_name in node.names:
            raise NeedsInput(
                f"mapping subject root `{root_name}` is declared global/nonlocal in `{spec.function_name}`",
                NeededInput.SOURCE_CHANGE,
            )

    if _has_nested_subject_mutation(function_node, prefixes, root_name):
        raise NeedsInput(
            f"mapping subject `{spec.subject_expr}` is mutated inside a nested scope in `{spec.function_name}`",
            NeededInput.SOURCE_CHANGE,
        )

    occurrences, collect_failure = _collect_mapping_reads(
        function_node,
        canonical_subject,
        root_name,
    )
    if collect_failure is not None:
        raise NeedsInput(collect_failure, NeededInput.SOURCE_CHANGE)
    if len(occurrences) < 2:
        raise NeedsInput(
            f"fewer than 2 literal-key reads of `{spec.subject_expr}` found in `{spec.function_name}`",
            NeededInput.PROOF,
        )

    key_spec_map: dict[str, _KeyDecodeSpec] = {}
    key_counts: dict[str, int] = {}
    ordered_keys: list[str] = []
    for occ in occurrences:
        key_counts[occ.key] = key_counts.get(occ.key, 0) + 1
        existing = key_spec_map.get(occ.key)
        if existing is None:
            key_spec_map[occ.key] = _KeyDecodeSpec(
                key=occ.key,
                is_get=occ.is_get,
                default_repr=occ.default_repr,
                mutable_empty_default=occ.mutable_empty_default,
            )
            ordered_keys.append(occ.key)
        elif (
            existing.is_get != occ.is_get
            or existing.default_repr != occ.default_repr
            or existing.mutable_empty_default != occ.mutable_empty_default
        ):
            raise NeedsInput(
                f"key {occ.key!r} on `{spec.subject_expr}` mixes subscript/get or conflicting defaults",
                NeededInput.SOURCE_CHANGE,
            )

    for key, ks in key_spec_map.items():
        if ks.mutable_empty_default and key_counts[key] > 1:
            raise NeedsInput(
                f"key {key!r} on `{spec.subject_expr}` uses mutable default `{ks.default_repr}` at multiple reads",
                NeededInput.SOURCE_CHANGE,
            )

    common_len = min(len(occ.stmt_chain) for occ in occurrences)
    lca_depth = 0
    while lca_depth < common_len:
        first_parent, first_body, _ = occurrences[0].stmt_chain[lca_depth]
        if all(
            occ.stmt_chain[lca_depth][0] is first_parent
            and occ.stmt_chain[lca_depth][1] == first_body
            for occ in occurrences[1:]
        ):
            lca_depth += 1
        else:
            break
    if lca_depth == 0:
        raise NeedsInput(
            f"reads of `{spec.subject_expr}` share no common statement block in `{spec.function_name}`",
            NeededInput.PROOF,
        )
    container_parent, container_body, _ = occurrences[0].stmt_chain[lca_depth - 1]
    indices = [occ.stmt_chain[lca_depth - 1][2] for occ in occurrences]
    first_idx = min(indices)
    last_idx = max(indices)
    insert_stmt = container_body[first_idx]

    if isinstance(container_parent, ast.stmt) and insert_stmt.lineno == container_parent.lineno:
        raise NeedsInput(
            f"cannot insert boundary decode into single-line block at {spec.file_path}:{insert_stmt.lineno}",
            NeededInput.SOURCE_CHANGE,
        )
    if first_idx > 0 and container_body[first_idx - 1].end_lineno == insert_stmt.lineno:
        raise NeedsInput(
            f"cannot insert boundary decode before semicolon-joined statement at {spec.file_path}:{insert_stmt.lineno}",
            NeededInput.SOURCE_CHANGE,
        )

    live_span = container_body[first_idx : last_idx + 1]
    if _has_subject_mutation_in_stmts(live_span, prefixes, root_name):
        raise NeedsInput(
            f"mapping subject `{spec.subject_expr}` is reassigned or mutated across its read span",
            NeededInput.SOURCE_CHANGE,
        )

    first_stmt_uncond: set[int] = set()
    first_fallthrough = _unconditional_node_ids_for_stmt(insert_stmt, first_stmt_uncond)
    if not any(id(occ.node) in first_stmt_uncond for occ in occurrences):
        raise NeedsInput(
            f"first statement using `{spec.subject_expr}` gates its read behind a conditional or short-circuit",
            NeededInput.SOURCE_CHANGE,
        )

    straight_line_uncond = set(first_stmt_uncond)
    if first_fallthrough:
        for stmt in container_body[first_idx + 1 : last_idx + 1]:
            if not _unconditional_node_ids_for_stmt(stmt, straight_line_uncond):
                break
    for key in ordered_keys:
        ks = key_spec_map[key]
        if not ks.is_get and not any(
            occ.key == key and not occ.is_get and id(occ.node) in straight_line_uncond
            for occ in occurrences
        ):
            raise NeedsInput(
                f"subscript `{spec.subject_expr}[{key!r}]` is conditional; hoisting could raise KeyError",
                NeededInput.SOURCE_CHANGE,
            )

    all_used_names, local_names = _function_names_and_locals(function_node)
    top_names = _module_top_level_names(module_node)
    decoded_var = _fresh_decoded_var(all_used_names | top_names, canonical_subject)

    return _MappingReadSiteProof(
        spec=MappingReadSiteSpec(
            file_path=spec.file_path,
            line=spec.line,
            function_name=spec.function_name,
            subject_expr=canonical_subject,
        ),
        function_node=function_node,
        top_level_stmt=top_level_stmt,
        insert_stmt=insert_stmt,
        key_specs=tuple(key_spec_map[k] for k in ordered_keys),
        occurrences=occurrences,
        decoded_var=decoded_var,
        local_names=local_names,
    )


def _pascal_words(raw: str) -> str:
    parts = [part for part in _NON_IDENT_RE.split(raw.strip("_")) if part]
    return "".join(part[0].upper() + part[1:] for part in parts if part)


def _pick_record_name(
    snapshot: CodemodSourceSnapshot,
    declaring_file_path: str,
    site_proofs: Sequence[_MappingReadSiteProof],
) -> str:
    first = site_proofs[0].spec
    func_stem = _pascal_words(first.function_name)
    subj_stem = _pascal_words(first.subject_expr)
    if subj_stem and not func_stem.lower().endswith(subj_stem.lower()):
        base = f"_{func_stem}{subj_stem}Record"
    elif func_stem:
        base = f"_{func_stem}Record"
    else:
        base = "_DecodedMappingRecord"

    taken: set[str] = set(_module_top_level_names(snapshot.module_nodes_by_file_path[declaring_file_path]))
    for sp in site_proofs:
        taken.update(sp.local_names)
        taken.update(_module_top_level_names(snapshot.module_nodes_by_file_path[sp.spec.file_path]))
    for qualname in snapshot.source_index.targets_by_qualname:
        taken.add(qualname.rsplit(".", 1)[-1])

    if base not in taken:
        return base
    suffix = 2
    while f"{base}{suffix}" in taken:
        suffix += 1
    return f"{base}{suffix}"


def _dataclass_decorator_and_import(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    rationale: str,
) -> tuple[str, NominalSourceEdit | None]:
    module_node = snapshot.module_nodes_by_file_path[file_path]
    has_dataclass = False
    has_dataclasses_mod = False
    top_defined: set[str] = set()
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(module="dataclasses", names=aliases):
                if any(
                    isinstance(alias, ast.alias) and not alias.asname and alias.name == "dataclass"
                    for alias in aliases
                ):
                    has_dataclass = True
            case ast.Import(names=aliases):
                if any(
                    isinstance(alias, ast.alias) and not alias.asname and alias.name == "dataclasses"
                    for alias in aliases
                ):
                    has_dataclasses_mod = True
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                top_defined.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    top_defined.update(_bound_target_names(target))
            case ast.AnnAssign(target=target):
                top_defined.update(_bound_target_names(target))

    dataclass_shadowed = "dataclass" in top_defined
    dataclasses_shadowed = "dataclasses" in top_defined

    if has_dataclass and not dataclass_shadowed:
        return "@dataclass(frozen=True)", None
    if has_dataclasses_mod and not dataclasses_shadowed:
        return "@dataclasses.dataclass(frozen=True)", None
    if not dataclass_shadowed:
        return (
            "@dataclass(frozen=True)",
            ModuleImportMutation.from_source(
                file_path=file_path,
                import_source="from dataclasses import dataclass",
                rationale=rationale,
            ),
        )
    if not dataclasses_shadowed:
        return (
            "@dataclasses.dataclass(frozen=True)",
            ModuleImportMutation.from_source(
                file_path=file_path,
                import_source="import dataclasses",
                rationale=rationale,
            ),
        )
    raise NeedsInput(
        f"both `dataclass` and `dataclasses` are shadowed in `{file_path}`",
        NeededInput.SOURCE_CHANGE,
    )


def _build_site_edits(
    geometry: SourceTextGeometry,
    proof: _MappingReadSiteProof,
    class_name: str,
    ordered_decode_specs: Sequence[_KeyDecodeSpec],
    rationale: str,
) -> tuple[SourceInsertion, tuple[SourceTextSpanReplacement, ...]]:
    insert_line = _stmt_start_line(geometry, proof.insert_stmt)
    insert_offset = geometry.line_anchor_offset(insert_line)
    indent = geometry.line_indent(insert_offset)
    inner_indent = f"{indent}    "
    arg_lines = "\n".join(
        f"{inner_indent}{ks.key}={ks.decode_value_expr(proof.spec.subject_expr)},"
        for ks in ordered_decode_specs
    )
    decode_stmt = f"{indent}{proof.decoded_var} = {class_name}(\n{arg_lines}\n{indent})\n"
    insertion = SourceInsertion(
        file_path=proof.spec.file_path,
        insertion_line=insert_line,
        inserted_lines=SourceTargetEditor.source_lines(decode_stmt),
        declared_member_names=(proof.decoded_var,),
        rationale=rationale,
    )
    replacements: list[SourceTextSpanReplacement] = []
    for occ in proof.occurrences:
        start, end = geometry.required_node_offsets(occ.node)
        replacements.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=f"{proof.decoded_var}.{occ.key}",
            )
        )
    return insertion, tuple(replacements)


def _annotation_is_classvar_or_initvar(annotation: ast.expr) -> tuple[bool, bool]:
    """Return `(is_classvar, is_initvar)` for an `AnnAssign.annotation`."""

    root = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    chain = ExpressionReference.decoded(root).attribute_chain
    if not chain:
        return False, False
    leaf = chain[-1]
    return leaf == "ClassVar", leaf == "InitVar"


def _dataclass_decorator_disables_init(class_node: ast.ClassDef) -> bool:
    for decorator in class_node.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        chain = ExpressionReference.decoded(decorator.func).attribute_chain
        if chain and chain[-1] == "dataclass":
            for kw in decorator.keywords:
                if (
                    kw.arg == "init"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                ):
                    return True
    return False


def _ann_assign_field_properties(stmt: ast.AnnAssign) -> tuple[bool, bool]:
    """Return `(has_default, init_enabled)` for a dataclass `AnnAssign` field."""

    match stmt:
        case ast.AnnAssign(value=ast.Call(func=func, keywords=keywords)):
            chain = ExpressionReference.decoded(func).attribute_chain
            if chain and chain[-1] == "field":
                kw_map = {kw.arg: kw.value for kw in keywords if kw.arg}
                has_default = bool(_FIELD_DEFAULT_KWARGS & kw_map.keys())
                init_val = kw_map.get("init")
                init_enabled = not (
                    isinstance(init_val, ast.Constant) and init_val.value is False
                )
                return has_default, init_enabled
            return True, True
        case ast.AnnAssign(value=ast.expr()):
            return True, True
    return False, True


def _resolve_dataclass_authority_schema(
    snapshot: CodemodSourceSnapshot,
    authority: ResolvedClassTarget,
) -> _DataclassAuthoritySchema:
    if "." in authority.qualname:
        raise NeedsInput(
            f"authority `{authority.qualname}` is not a top-level class",
            NeededInput.SOURCE_CHANGE,
        )
    if not DataclassPayloadAuthorityTarget.node_is_dataclass(authority.node):
        raise NeedsInput(
            f"authority `{authority.qualname}` is not a `@dataclass`",
            NeededInput.SOURCE_CHANGE,
        )
    if _dataclass_decorator_disables_init(authority.node):
        raise NeedsInput(
            f"authority `{authority.qualname}` disables dataclass `__init__`",
            NeededInput.SOURCE_CHANGE,
        )

    class_index: ClassFamilyIndex = snapshot.required_class_family_index
    authority_symbol = class_index.symbol_for(
        file_path=authority.file_path,
        qualname=authority.qualname,
    )
    if authority_symbol is None:
        raise NeedsInput(
            f"authority `{authority.qualname}` is missing from the class index",
            NeededInput.PROOF,
        )
    authority_indexed = class_index.class_for(authority_symbol)
    if authority_indexed is None:
        raise NeedsInput(
            f"authority `{authority.qualname}` could not be resolved in the class index",
            NeededInput.PROOF,
        )

    ancestor_syms = list(reversed(class_index.ancestor_symbols(authority_symbol)))
    mro_classes: list[tuple[IndexedClass, ast.ClassDef]] = []
    for sym in (*ancestor_syms, authority_symbol):
        indexed = class_index.class_for(sym)
        if indexed is None:
            raise NeedsInput(
                f"ancestor `{sym}` of `{authority.qualname}` is unresolved in this scan",
                NeededInput.PROOF,
            )
        mro_classes.append((indexed, indexed.node))

    resolved_base_names = {idx.simple_name for idx, _ in mro_classes} | _BUILTIN_IGNORED_BASES
    for _indexed, cls_node in mro_classes:
        for base in cls_node.bases:
            base_chain = ExpressionReference.decoded(
                base.value if isinstance(base, ast.Subscript) else base
            ).attribute_chain
            if not base_chain or base_chain[-1] not in resolved_base_names:
                raise NeedsInput(
                    f"authority `{authority.qualname}` inherits unresolved base `{ast.unparse(base)}`",
                    NeededInput.PROOF,
                )

    fields_required: dict[str, bool] = {}
    ordered_fields: list[str] = []
    for indexed, cls_node in mro_classes:
        for stmt in cls_node.body:
            match stmt:
                case ast.FunctionDef(name="__post_init__" | "__init__" as method_name) | ast.AsyncFunctionDef(
                    name="__post_init__" | "__init__" as method_name
                ):
                    raise NeedsInput(
                        f"authority `{authority.qualname}` defines `{method_name}` on `{indexed.qualname}`",
                        NeededInput.SOURCE_CHANGE,
                    )
                case ast.FunctionDef(name=method_name, decorator_list=decorators) | ast.AsyncFunctionDef(
                    name=method_name, decorator_list=decorators
                ):
                    for dec in decorators:
                        dec_chain = ExpressionReference.decoded(dec).attribute_chain
                        if dec_chain and dec_chain[-1] == "abstractmethod":
                            raise NeedsInput(
                                f"authority `{authority.qualname}` declares abstract method `{method_name}`",
                                NeededInput.SOURCE_CHANGE,
                            )
        if not DataclassPayloadAuthorityTarget.node_is_dataclass(cls_node):
            continue
        for stmt in cls_node.body:
            if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                continue
            is_classvar, is_initvar = _annotation_is_classvar_or_initvar(stmt.annotation)
            if is_classvar:
                continue
            if is_initvar:
                raise NeedsInput(
                    f"authority `{authority.qualname}` declares InitVar `{stmt.target.id}`",
                    NeededInput.SOURCE_CHANGE,
                )
            has_default, init_enabled = _ann_assign_field_properties(stmt)
            name = stmt.target.id
            if not init_enabled:
                fields_required.pop(name, None)
                continue
            if name not in fields_required:
                ordered_fields.append(name)
            fields_required[name] = not has_default

    if not fields_required:
        raise NeedsInput(
            f"authority `{authority.qualname}` has no init dataclass fields",
            NeededInput.SOURCE_CHANGE,
        )
    return _DataclassAuthoritySchema(
        required_fields=frozenset(k for k, req in fields_required.items() if req),
        all_init_fields=frozenset(fields_required),
        ordered_fields=tuple(k for k in ordered_fields if k in fields_required),
    )


def _import_edit_for_class(
    snapshot: CodemodSourceSnapshot,
    consumer_file_path: str,
    authority_file_path: str,
    authority_name: str,
    rationale: str,
) -> NominalSourceEdit | None:
    if authority_file_path == consumer_file_path:
        return None
    if snapshot.module_import_graph.import_would_create_cycle(
        importing_file_path=consumer_file_path,
        imported_file_path=authority_file_path,
    ):
        raise NeedsInput(
            f"importing `{authority_name}` into `{consumer_file_path}` would create a module cycle",
            NeededInput.SOURCE_CHANGE,
        )
    consumer_module = snapshot.module_nodes_by_file_path[consumer_file_path]
    authority_module = snapshot.module_import_graph.module_name_for_file_path(authority_file_path)
    for stmt in consumer_module.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == authority_module:
            if any(alias.name == authority_name and not alias.asname for alias in stmt.names):
                return None
    import_source = snapshot.module_import_graph.required_import_source(
        importing_file_path=consumer_file_path,
        imported_file_path=authority_file_path,
        imported_name=authority_name,
        bound_name=authority_name,
    )
    return ModuleImportMutation.from_source(
        file_path=consumer_file_path,
        import_source=import_source,
        rationale=rationale,
    )


def _name_conflicts_in_module(
    snapshot: CodemodSourceSnapshot,
    consumer_file_path: str,
    authority_file_path: str,
    authority_name: str,
) -> bool:
    if consumer_file_path == authority_file_path:
        return False
    module_node = snapshot.module_nodes_by_file_path[consumer_file_path]
    authority_module = snapshot.module_import_graph.module_name_for_file_path(authority_file_path)
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(module=mod, names=aliases):
                for alias in aliases:
                    bound = _alias_bound_name(alias)
                    if bound == authority_name:
                        if mod != authority_module or alias.name != authority_name or bool(alias.asname):
                            return True
            case ast.Import(names=aliases):
                for alias in aliases:
                    if _alias_bound_name(alias) == authority_name:
                        return True
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                if name == authority_name:
                    return True
            case ast.Assign(targets=targets):
                for target in targets:
                    if authority_name in _bound_target_names(target):
                        return True
            case ast.AnnAssign(target=target):
                if authority_name in _bound_target_names(target):
                    return True
    return False


def _unify_multi_site_schema(
    site_proofs: Sequence[_MappingReadSiteProof],
) -> tuple[_KeyDecodeSpec, ...]:
    """Unify field specs across 1..N sites reading the same unmodeled key set."""

    first_keys = frozenset(ks.key for ks in site_proofs[0].key_specs)
    for proof in site_proofs[1:]:
        if frozenset(ks.key for ks in proof.key_specs) != first_keys:
            raise NeedsInput(
                "unmodeled record sites do not read identical key sets",
                NeededInput.PROOF,
            )

    no_default_specs: list[_KeyDecodeSpec] = []
    defaulted_specs: list[_KeyDecodeSpec] = []
    for ks in site_proofs[0].key_specs:
        key = ks.key
        per_site = [
            next(item for item in proof.key_specs if item.key == key)
            for proof in site_proofs
        ]
        if any(not item.has_immutable_field_default() for item in per_site):
            no_default_specs.append(
                _KeyDecodeSpec(
                    key=key,
                    is_get=False,
                    default_repr="",
                    mutable_empty_default=False,
                )
            )
        else:
            get_defaults = {item.default_repr for item in per_site}
            if len(get_defaults) != 1:
                raise NeedsInput(
                    f"key {key!r} has conflicting `.get` defaults across sites",
                    NeededInput.SOURCE_CHANGE,
                )
            defaulted_specs.append(
                _KeyDecodeSpec(
                    key=key,
                    is_get=True,
                    default_repr=next(iter(get_defaults)),
                    mutable_empty_default=False,
                )
            )
    return (*no_default_specs, *defaulted_specs)


def _render_dataclass_declaration(
    decorator_line: str,
    record_name: str,
    schema_specs: Sequence[_KeyDecodeSpec],
) -> str:
    field_lines = [
        f"    {ks.key}: object = {ks.default_repr}"
        if ks.has_immutable_field_default()
        else f"    {ks.key}: object"
        for ks in schema_specs
    ]
    return "\n".join(
        (
            decorator_line,
            f"class {record_name}:",
            *field_lines,
        )
    )


def _coalesce_replacements(
    replacements: Sequence[SourceTextSpanReplacement],
) -> tuple[SourceTextSpanReplacement, ...]:
    ordered = sorted(replacements, key=lambda r: (r.start_offset, r.end_offset))
    merged: list[SourceTextSpanReplacement] = []
    for rep in ordered:
        if merged and merged[-1].end_offset > rep.start_offset:
            raise NeedsInput(
                f"overlapping mapping-read replacement spans at offsets "
                f"{merged[-1].start_offset}:{merged[-1].end_offset} and {rep.start_offset}:{rep.end_offset}",
                NeededInput.PROOF,
            )
        merged.append(rep)
    return tuple(merged)


@dataclass(frozen=True, kw_only=True)
class ExtractUnmodeledRecordOperation(RepositorySourceReprovedOperation):
    """Declare a frozen dataclass for an unmodeled raw mapping shape and decode at each proved site."""

    operation_key_value: ClassVar[str] = "extract_unmodeled_record"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    record_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    sites: tuple[MappingReadSiteSpec, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(MappingReadSiteSpec)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if not self.sites:
            raise NeedsInput("extract_unmodeled_record requires at least one site", NeededInput.PROOF)
        declaring_file = self.target.file_path
        if declaring_file is None or declaring_file not in snapshot.sources_by_file_path:
            raise NeedsInput(
                f"declaring module `{declaring_file}` is unavailable",
                NeededInput.PROOF,
            )

        site_proofs = tuple(_prove_mapping_read_site(snapshot, site) for site in self.sites)
        schema_specs = _unify_multi_site_schema(site_proofs)
        schema_order = tuple(ks.key for ks in schema_specs)

        if self.record_name in _module_top_level_names(snapshot.module_nodes_by_file_path[declaring_file]):
            raise NeedsInput(
                f"record name `{self.record_name}` already exists in `{declaring_file}`",
                NeededInput.PROOF,
            )
        for sp in site_proofs:
            if self.record_name in sp.local_names:
                raise NeedsInput(
                    f"record name `{self.record_name}` is shadowed locally in `{sp.spec.function_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            if _name_conflicts_in_module(snapshot, sp.spec.file_path, declaring_file, self.record_name):
                raise NeedsInput(
                    f"record name `{self.record_name}` conflicts with an existing binding in `{sp.spec.file_path}`",
                    NeededInput.SOURCE_CHANGE,
                )

        rationale = self.rationale_text(
            f"Declare frozen dataclass `{self.record_name}` for raw keys "
            f"{', '.join(schema_order)} and decode at the boundary."
        )
        decorator_line, dc_import_edit = _dataclass_decorator_and_import(
            snapshot,
            declaring_file,
            rationale,
        )
        class_source = _render_dataclass_declaration(
            decorator_line,
            self.record_name,
            schema_specs,
        )

        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        insertions: list[NominalSourceEdit] = []
        import_edits: list[NominalSourceEdit] = []
        if dc_import_edit is not None:
            import_edits.append(dc_import_edit)
        imported_files: set[str] = {declaring_file}

        declaring_sites = [sp for sp in site_proofs if sp.spec.file_path == declaring_file]
        if not declaring_sites:
            raise NeedsInput(
                f"declaring module `{declaring_file}` must own at least one site",
                NeededInput.PROOF,
            )
        declaring_geometry = SourceTextGeometry(snapshot.sources_by_file_path[declaring_file])
        earliest_top_stmt = min(
            (sp.top_level_stmt for sp in declaring_sites),
            key=lambda stmt: _stmt_start_line(declaring_geometry, stmt),
        )
        top_line = _stmt_start_line(declaring_geometry, earliest_top_stmt)
        insertions.append(
            SourceInsertion(
                file_path=declaring_file,
                insertion_line=top_line,
                inserted_lines=SourceTargetEditor.source_lines(f"{class_source}\n\n\n"),
                declared_member_names=(self.record_name,),
                rationale=rationale,
            )
        )

        for sp in site_proofs:
            site_file = sp.spec.file_path
            if site_file not in imported_files:
                imp_edit = _import_edit_for_class(
                    snapshot,
                    site_file,
                    declaring_file,
                    self.record_name,
                    rationale,
                )
                if imp_edit is not None:
                    import_edits.append(imp_edit)
                imported_files.add(site_file)
            site_geometry = SourceTextGeometry(snapshot.sources_by_file_path[site_file])
            spec_by_key = {ks.key: ks for ks in sp.key_specs}
            ordered_site_specs = tuple(spec_by_key[k] for k in schema_order)
            site_insertion, site_reps = _build_site_edits(
                site_geometry,
                sp,
                self.record_name,
                ordered_site_specs,
                rationale,
            )
            insertions.append(site_insertion)
            replacements_by_file.setdefault(site_file, []).extend(site_reps)

        edits: list[NominalSourceEdit] = []
        for file_path in sorted(replacements_by_file):
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            edits.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=_coalesce_replacements(replacements_by_file[file_path]),
                    rationale=rationale,
                )
            )
        edits.extend(insertions)
        edits.extend(import_edits)
        return tuple(edits)


class UnmodeledRecordShapeFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    UnmodeledRecordShapeConcept,
):
    """Synthesize `extract_unmodeled_record` recipes for closed read-only unmodeled mapping shapes."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "extracting an unmodeled record needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        specs: list[MappingReadSiteSpec] = []
        for loc in finding.evidence:
            try:
                resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError:
                return self.rejected_evaluation(
                    f"source path `{loc.file_path}` could not be resolved",
                    (NeededInput.PROOF,),
                )
            if len(resolved) != 1:
                return self.rejected_evaluation(
                    f"source path `{loc.file_path}` did not resolve uniquely",
                    (NeededInput.PROOF,),
                )
            spec = MappingReadSiteSpec.from_source_location(loc, next(iter(resolved)))
            if spec is None:
                return self.rejected_evaluation(
                    f"evidence symbol `{loc.symbol}` is not a function:subject mapping read",
                    (NeededInput.PROOF,),
                )
            specs.append(spec)

        unique_specs = tuple(dict.fromkeys(specs))
        try:
            site_proofs = tuple(_prove_mapping_read_site(snapshot, spec) for spec in unique_specs)
            _unify_multi_site_schema(site_proofs)
            declaring_file = unique_specs[0].file_path
            record_name = _pick_record_name(snapshot, declaring_file, site_proofs)
            operation = ExtractUnmodeledRecordOperation(
                target=SourceRewriteTarget(file_path=declaring_file),
                record_name=record_name,
                sites=unique_specs,
            )
            keys_label = ", ".join(ks.key for ks in site_proofs[0].key_specs)
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Declare frozen dataclass `{record_name}` for unmodeled keys "
                    f"({keys_label}) and decode raw mapping reads at the boundary."
                ),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


@dataclass(frozen=True, kw_only=True)
class DecodeMappingReadOperation(RepositorySourceReprovedOperation):
    """Decode raw mapping reads into an already-declared `@dataclass` authority at the boundary."""

    operation_key_value: ClassVar[str] = "decode_mapping_read"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    site: MappingReadSiteSpec = codemod_payload_field(
        PayloadRecordValueCodec(MappingReadSiteSpec)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        authority = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        schema = _resolve_dataclass_authority_schema(snapshot, authority)
        site_proof = _prove_mapping_read_site(snapshot, self.site)

        read_keys = frozenset(ks.key for ks in site_proof.key_specs)
        extra_keys = read_keys - schema.all_init_fields
        if extra_keys:
            raise NeedsInput(
                f"mapping reads keys {sorted(extra_keys)} not declared on `{authority.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        missing_required = schema.required_fields - read_keys
        if missing_required:
            raise NeedsInput(
                f"mapping read does not supply required `{authority.qualname}` field(s) {sorted(missing_required)}",
                NeededInput.SOURCE_CHANGE,
            )

        if authority.file_path != self.site.file_path and authority.name.startswith("_"):
            raise NeedsInput(
                f"authority `{authority.qualname}` is module-private to `{authority.file_path}`",
                NeededInput.SOURCE_CHANGE,
            )
        if authority.name in site_proof.local_names:
            raise NeedsInput(
                f"authority name `{authority.name}` is shadowed locally in `{self.site.function_name}`",
                NeededInput.SOURCE_CHANGE,
            )
        if _name_conflicts_in_module(
            snapshot,
            self.site.file_path,
            authority.file_path,
            authority.name,
        ):
            raise NeedsInput(
                f"authority name `{authority.name}` conflicts with an existing binding in `{self.site.file_path}`",
                NeededInput.SOURCE_CHANGE,
            )

        rationale = self.rationale_text(
            f"Decode `{self.site.subject_expr}` into `{authority.qualname}` at the boundary "
            f"in `{self.site.function_name}`."
        )
        import_edit = _import_edit_for_class(
            snapshot,
            self.site.file_path,
            authority.file_path,
            authority.name,
            rationale,
        )
        spec_by_key = {ks.key: ks for ks in site_proof.key_specs}
        ordered_specs = tuple(spec_by_key[k] for k in schema.ordered_fields if k in spec_by_key)
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.site.file_path])
        site_insertion, replacements = _build_site_edits(
            geometry,
            site_proof,
            authority.name,
            ordered_specs,
            rationale,
        )
        body_edit = geometry.nominal_edit(
            file_path=self.site.file_path,
            replacements=_coalesce_replacements(replacements),
            rationale=rationale,
        )
        if import_edit is not None:
            return (body_edit, site_insertion, import_edit)
        return (body_edit, site_insertion)


@dataclass(frozen=True)
class _MappingReadBuilderOutcome:
    recipe: RefactorRecipe | None
    rejection_reason: str
    rejection_needs: tuple[NeededInput, ...]


@dataclass(frozen=True, kw_only=True)
class MappingReadDecodeRecipeBuilder(
    MappingSemanticMirrorRecipeBuilder,
    MappingReadDecodeConcept,
):
    """Auto-discovered builder for `semantic_mirror_without_descent` `MAPPING_READ` findings."""

    finding: RefactorFinding

    def is_applicable(self) -> bool:
        return self.finding.relation_context.startswith(
            f"{PresentationProjectionKind.MAPPING_READ.value} "
        )

    @cached_property
    def _outcome(self) -> _MappingReadBuilderOutcome:
        if not self.is_applicable():
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason="mapping read decode applies only to MAPPING_READ mirror findings",
                rejection_needs=(NeededInput.PROOF,),
            )
        seed = SemanticMirrorRecipeSeedLocations.from_finding(self.finding)
        if seed is None:
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason="mapping read decode requires projection and authority locations",
                rejection_needs=(NeededInput.PROOF,),
            )
        import_boundary = SemanticMirrorImportBoundary.from_seed(seed, self)
        if import_boundary is None:
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason="mapping read decode requires source-index-resolved files",
                rejection_needs=(NeededInput.PROOF,),
            )
        if import_boundary.import_would_create_cycle(self):
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason=(
                    "importing the semantic authority for boundary decoding would create a module cycle"
                ),
                rejection_needs=(NeededInput.SOURCE_CHANGE,),
            )
        targets = SemanticMirrorOperationTargets.from_finding(self, self.finding)
        if targets is None:
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason="mapping read authority class could not be resolved in the source index",
                rejection_needs=(NeededInput.PROOF,),
            )
        site_spec = MappingReadSiteSpec.from_source_location(
            seed.projection,
            targets.projection_path,
        )
        if site_spec is None:
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason=(
                    f"projection location `{seed.projection.symbol}` is not a function:subject mapping read"
                ),
                rejection_needs=(NeededInput.PROOF,),
            )
        authority_target = SourceRewriteTarget(
            file_path=targets.authority.file_path,
            qualname=targets.authority.qualname,
        )
        operation = DecodeMappingReadOperation(
            target=authority_target,
            site=site_spec,
        )
        try:
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{self.finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Decode raw mapping `{site_spec.subject_expr}` into "
                        f"`{targets.authority.qualname}` at the boundary in "
                        f"`{site_spec.function_name}`."
                    ),
                )
                .with_proved_operation(operation, self)
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(targets.authority.target)
                )
            )
        except ValueError as error:
            return _MappingReadBuilderOutcome(
                recipe=None,
                rejection_reason=str(error),
                rejection_needs=NeedsInput.needs_of(error) or (NeededInput.PROOF,),
            )
        return _MappingReadBuilderOutcome(
            recipe=recipe,
            rejection_reason="mapping read decode has an executable boundary-decode recipe",
            rejection_needs=(),
        )

    def recipe(self) -> RefactorRecipe | None:
        return self._outcome.recipe

    def rejection_reason(self) -> str:
        return self._outcome.rejection_reason

    def rejection_needs(self) -> tuple[NeededInput, ...]:
        return self._outcome.rejection_needs


__all__ = (
    "DecodeMappingReadOperation",
    "ExtractUnmodeledRecordOperation",
    "MappingReadDecodeRecipeBuilder",
    "MappingReadSiteSpec",
    "UnmodeledRecordShapeFindingRecipeSynthesizer",
)
