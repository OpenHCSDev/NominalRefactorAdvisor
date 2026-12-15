"""Derive or hoist repeated string literal rosters into one declaration (MEMB-1 / MEMB-3).

When `RepeatedLiteralRosterLeadDetector` finds two or more identical string literal
containers within a module:
1. If a `Set` literal matches a unique top-level scanned `DeclaredFamily` (with all
   concrete descendants declared in the base's module for closed-load soundness) or
   `@dataclass` (with no inherited dataclass fields), derive it directly via
   `set(Family.names())` or `{field.name for field in dataclasses.fields(Record)}`.
2. Otherwise:
   - Immutable `Tuple` (in `Load` context) or `Set` whose every occurrence is an
     immediate operand of a read-only comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`,
     `in`, `not in`): reuse a unique top-level constant holding that literal or hoist
     one module constant (`tuple[str, ...]` or `frozenset[str]`) and replace every
     occurrence directly with it.
   - Mutable `List` (in `Load` context): reuse an existing unique top-level immutable
     `Tuple` constant with the exact same elements or hoist one `tuple[str, ...]`
     constant (folding any matching single `Tuple` literal in `Load` context into it
     so no duplicate tuple remains) and replace each `List` occurrence with
     `list(CONST)` so every call site receives a fresh mutable list.
   - Mutable `Set` outside read-only comparisons: hoist one `frozenset[str]` constant
     and replace non-comparison occurrences with `set(CONST)` (and any read-only
     comparison occurrences with `CONST`).
3. When a builtin (`list`, `set`, `frozenset`) is shadowed or a non-reusable collision
   prevents hoisting, report a typed `NeedsInput(..., NeededInput.SOURCE_CHANGE)`.
"""

from __future__ import annotations

import ast
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
import hashlib
import json
import re
import weakref
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry.core import AutoRegisterMeta

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    REGISTERED_TYPE_LINEAGE,
    SharedRegistryRootBase,
)
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_imports import ModuleImportInsertionPoint
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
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
    SourceInsertionLayer,
    SourceTargetEditor,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.codemod_spacing import (
    DestinationInsertionSpacing,
    SourceInsertionBoundary,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import RepeatedLiteralRosterConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.exact_key_set import (
    import_dataclasses_edit,
    import_edit_for_symbol,
    matching_dataclass_authorities,
    matching_declared_family_authorities,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)

_TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")
_ROSTER_CONTAINER_AST_TYPES = (ast.Tuple, ast.Set, ast.List)
_READ_ONLY_SET_COMPARE_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


def _canonical_literal_container(
    node: ast.AST,
) -> tuple[str, tuple[str, ...]] | None:
    """Return `(kind, canonical_literals)` for a string literal container of 3+ elements and 2+ distinct strings."""

    if not isinstance(node, _ROSTER_CONTAINER_AST_TYPES):
        return None
    if len(node.elts) < 3:
        return None
    values: list[str] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            values.append(elt.value)
        else:
            return None
    literals = tuple(values)
    distinct = set(literals)
    if len(distinct) < 2:
        return None
    if isinstance(node, ast.Set):
        if len(distinct) != len(literals):
            return None
        literals = tuple(sorted(literals))
    return type(node).__name__, literals


class _LiteralSubscriptSliceProbe(ShallowAstNodeProbe):
    """Whether `parent` is `Literal[node]` (or `typing.Literal[node]`) whose slice is `target`."""

    is_literal_slice: bool = False

    def __init__(self, target: ast.AST) -> None:
        self._target = target

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.is_literal_slice = (
            node.slice is self._target
            and ExpressionReference.decoded(node.value).terminal_name == "Literal"
        )


def _is_literal_type_subscript_slice(
    node: ast.AST,
    parents: dict[int, ast.AST],
) -> bool:
    parent = parents.get(id(node))
    if parent is None:
        return False
    probe = _LiteralSubscriptSliceProbe(node)
    probe.visit(parent)
    return probe.is_literal_slice


def _grouped_literal_containers(
    module_node: ast.Module,
) -> dict[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]]:
    parents = _parent_map(module_node)
    groups: dict[
        tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]
    ] = defaultdict(list)
    for node in ast.walk(module_node):
        if not isinstance(node, _ROSTER_CONTAINER_AST_TYPES):
            continue
        if _is_literal_type_subscript_slice(node, parents):
            continue
        canonical = _canonical_literal_container(node)
        if canonical is not None:
            groups[canonical].append(node)
    for nodes in groups.values():
        nodes.sort(key=lambda item: (item.lineno, item.col_offset))
    return groups


def _parent_map(root: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(root):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _enclosing_top_level_stmt(
    node: ast.AST,
    parents: dict[int, ast.AST],
    module_node: ast.Module,
) -> ast.stmt | None:
    top_ids = {id(stmt) for stmt in module_node.body}
    current: ast.AST | None = node
    while current is not None:
        if id(current) in top_ids and isinstance(current, ast.stmt):
            return current
        current = parents.get(id(current))
    return None


def _all_module_identifiers(module_node: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(module_node):
        match node:
            case ast.Name(id=name):
                names.add(name)
            case ast.arg(arg=name):
                names.add(name)
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                names.add(name)
            case ast.alias(name=name, asname=asname):
                names.add(asname or name.split(".")[0])
            case ast.Global(names=global_names) | ast.Nonlocal(names=global_names):
                names.update(global_names)
    return names


def _enclosing_scope_bound_names(
    node: ast.AST,
    parents: dict[int, ast.AST],
) -> set[str]:
    """Return names bound inside any function/class/comprehension scope enclosing `node`."""

    bound: set[str] = set()
    current = parents.get(id(node))
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = current.args
            for arg in (
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                *(a for a in (args.vararg, args.kwarg) if a is not None),
            ):
                bound.add(arg.arg)
            for child in ast.walk(current):
                match child:
                    case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                        bound.add(name)
                    case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) if child is not current:
                        bound.add(name)
                    case ast.alias(name=name, asname=asname):
                        bound.add(asname or name.split(".")[0])
                    case ast.ExceptHandler(name=name) if name is not None:
                        bound.add(name)
        elif isinstance(current, ast.ClassDef):
            for stmt in current.body:
                match stmt:
                    case ast.Assign(targets=targets):
                        for target in targets:
                            for sub in ast.walk(target):
                                if isinstance(sub, ast.Name):
                                    bound.add(sub.id)
                    case ast.AnnAssign(target=ast.Name(id=name)):
                        bound.add(name)
                    case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                        bound.add(name)
        elif isinstance(current, ast.Lambda):
            args = current.args
            for arg in (
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                *(a for a in (args.vararg, args.kwarg) if a is not None),
            ):
                bound.add(arg.arg)
        elif isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in current.generators:
                for sub in ast.walk(gen.target):
                    if isinstance(sub, ast.Name):
                        bound.add(sub.id)
        current = parents.get(id(current))
    return bound


_TOP_LEVEL_BINDING_COUNTS_CACHE: weakref.WeakKeyDictionary[
    ast.Module, dict[str, int]
] = weakref.WeakKeyDictionary()


def _top_level_binding_counts(module_node: ast.Module) -> Mapping[str, int]:
    cached = _TOP_LEVEL_BINDING_COUNTS_CACHE.get(module_node)
    if cached is not None:
        return cached
    counts: Counter[str] = Counter()
    for stmt in module_node.body:
        match stmt:
            case ast.Assign(targets=targets):
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name):
                            counts[sub.id] += 1
            case ast.AnnAssign(target=ast.Name(id=target_name)):
                counts[target_name] += 1
            case ast.AugAssign(target=ast.Name(id=target_name)):
                counts[target_name] += 1
            case ast.Delete(targets=targets):
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name):
                            counts[sub.id] += 1
            case ast.FunctionDef(name=def_name) | ast.AsyncFunctionDef(name=def_name) | ast.ClassDef(name=def_name):
                counts[def_name] += 1
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    counts[alias.asname or alias.name.split(".")[0]] += 1
    for node in ast.walk(module_node):
        if isinstance(node, ast.Global):
            for name in node.names:
                counts[name] += 1
    result = dict(counts)
    _TOP_LEVEL_BINDING_COUNTS_CACHE[module_node] = result
    return result


def _top_level_binding_count(module_node: ast.Module, name: str) -> int:
    return _top_level_binding_counts(module_node).get(name, 0)


def _existing_top_level_constant_owner(
    module_node: ast.Module,
    owner_candidates: Sequence[ast.Tuple | ast.Set | ast.List],
    parents: dict[int, ast.AST],
    consumer_occurrences: Sequence[ast.AST] | None = None,
) -> tuple[str, ast.stmt, ast.Tuple | ast.Set | ast.List] | None:
    """If a unique top-level module constant defines one of `owner_candidates` and is visible at every consumer, return `(name, stmt, node)`."""

    occ_by_id = {id(occ): occ for occ in owner_candidates}
    candidates: list[tuple[str, ast.stmt, ast.Tuple | ast.Set | ast.List]] = []
    for stmt in module_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if id(val) in occ_by_id:
                candidates.append((name, stmt, occ_by_id[id(val)]))
            case ast.AnnAssign(target=ast.Name(id=name), value=val) if val is not None and id(val) in occ_by_id:
                candidates.append((name, stmt, occ_by_id[id(val)]))
    if len(candidates) != 1:
        return None
    name, owner_stmt, owner_node = candidates[0]
    if _top_level_binding_count(module_node, name) != 1:
        return None
    owner_stmt_index = module_node.body.index(owner_stmt)
    consumers: Sequence[ast.AST] = (
        owner_candidates if consumer_occurrences is None else consumer_occurrences
    )
    for occ in consumers:
        if occ is owner_node:
            continue
        if name in _enclosing_scope_bound_names(occ, parents):
            return None
        enclosing = _enclosing_top_level_stmt(occ, parents, module_node)
        if enclosing is None:
            return None
        # Top-level statements evaluated before owner_stmt cannot read `name` yet;
        # occurrences inside def/async def/class bodies are evaluated after module top-level bindings.
        inside_deferred_scope = False
        cur = parents.get(id(occ))
        while cur is not None and cur is not module_node:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside_deferred_scope = True
                break
            cur = parents.get(id(cur))
        if not inside_deferred_scope and module_node.body.index(enclosing) <= owner_stmt_index:
            return None
    return name, owner_stmt, owner_node


def _builtin_name_is_shadowed(
    module_node: ast.Module,
    occurrences: Sequence[ast.AST],
    parents: dict[int, ast.AST],
    builtin_name: str,
) -> bool:
    if _top_level_binding_count(module_node, builtin_name) > 0:
        return True
    return any(
        builtin_name in _enclosing_scope_bound_names(occ, parents)
        for occ in occurrences
    )


def _is_read_only_set_compare_operand(
    occ: ast.Set,
    parents: dict[int, ast.AST],
) -> bool:
    parent = parents.get(id(occ))
    if not isinstance(parent, ast.Compare):
        return False
    if not all(isinstance(op, _READ_ONLY_SET_COMPARE_OPS) for op in parent.ops):
        return False
    return parent.left is occ or any(comp is occ for comp in parent.comparators)


def _base_roster_constant_name(
    container_kind: str,
    literals: tuple[str, ...],
) -> tuple[str, str]:
    """Return `(preferred_name, disambiguated_name)` for hoisting a repeated literal roster."""

    digest = hashlib.sha256(
        json.dumps([container_kind, list(literals)]).encode("utf-8")
    ).hexdigest()[:6].upper()
    tokens: list[str] = []
    for item in dict.fromkeys(literals):
        parts = [part.upper() for part in _TOKEN_SPLIT_RE.split(item) if part]
        if parts:
            tokens.append("_".join(parts))
    joined = "_".join(tokens)
    if joined and len(joined) <= 36:
        preferred = f"_{joined}_ROSTER"
        disambiguated = f"_{joined[:26].rstrip('_')}_{digest}_ROSTER"
    elif joined:
        prefix = joined[:26].rstrip("_")
        preferred = f"_{prefix}_{digest}_ROSTER"
        disambiguated = preferred
    else:
        preferred = f"_LITERAL_ROSTER_{digest}"
        disambiguated = preferred
    return preferred, disambiguated


def _choose_roster_constant_name(
    module_node: ast.Module,
    container_kind: str,
    literals: tuple[str, ...],
) -> str:
    used_names = _all_module_identifiers(module_node)
    groups = _grouped_literal_containers(module_node)
    preferred_counts: dict[str, int] = defaultdict(int)
    for (other_kind, other_literals), other_nodes in groups.items():
        if len(other_nodes) < 2 or _LiteralRosterContainerKind.for_name(other_kind) is None:
            continue
        pref, _ = _base_roster_constant_name(other_kind, other_literals)
        preferred_counts[pref] += 1

    preferred, disambiguated = _base_roster_constant_name(container_kind, literals)
    preferred_first = preferred if preferred_counts[preferred] <= 1 else disambiguated
    alternatives = (disambiguated,) if preferred_first == preferred else ()
    return require_fresh_declaration_name(
        preferred_first,
        used_names,
        kind="shared constant",
        alternatives=alternatives,
    )


def _module_preamble_end_line(module_node: ast.Module) -> int:
    """Last line of any module docstring or `from __future__ import ...` statements."""

    end_line = 0
    for index, stmt in enumerate(module_node.body):
        if (
            index == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            end_line = max(end_line, stmt.end_lineno or stmt.lineno)
            continue
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            end_line = max(end_line, stmt.end_lineno or stmt.lineno)
            continue
        break
    return end_line


def _parse_literals_json(literals_json: str) -> tuple[str, ...]:
    try:
        loaded = json.loads(literals_json)
    except ValueError as error:
        raise NeedsInput(
            f"invalid repeated-literal-roster payload {literals_json!r}",
            NeededInput.PROOF,
        ) from error
    if not isinstance(loaded, list) or len(loaded) < 3 or not all(
        isinstance(item, str) for item in loaded
    ):
        raise NeedsInput(
            "repeated literal roster requires at least 3 string literals",
            NeededInput.PROOF,
        )
    literals = tuple(loaded)
    if len(set(literals)) < 2:
        raise NeedsInput(
            "repeated literal roster requires at least 2 distinct string literals",
            NeededInput.PROOF,
        )
    return literals


def _resolve_finding_roster(
    finding: RefactorFinding,
    module_node: ast.Module,
) -> tuple[str, tuple[str, ...], list[ast.Tuple | ast.Set | ast.List]] | None:
    evidence_lines = sorted(loc.line for loc in finding.evidence)
    groups = _grouped_literal_containers(module_node)
    matches = [
        (kind, literals, nodes)
        for (kind, literals), nodes in groups.items()
        if len(nodes) >= 2 and sorted(node.lineno for node in nodes) == evidence_lines
    ]
    if len(matches) == 1:
        return matches[0]
    for kind, literals, nodes in matches:
        if f"repeats {kind} literals {literals!r}" in finding.summary:
            return kind, literals, nodes
    return None


@dataclass(frozen=True)
class DeriveRepeatedLiteralRosterProof:
    """Source-reproved replacement of a repeated `Set` literal by its owning authority."""

    file_path: str
    occurrences: tuple[ast.Set, ...]
    owner: CompactIndexedClass
    replacement_expr: str
    import_edits: tuple[NominalSourceEdit, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        site_file_path: str,
        literals: tuple[str, ...],
        owner_target: SourceRewriteTarget,
    ) -> DeriveRepeatedLiteralRosterProof:
        module_node = snapshot.module_nodes_by_file_path.get(site_file_path)
        if module_node is None or site_file_path not in snapshot.sources_by_file_path:
            raise NeedsInput(
                f"source for {site_file_path} is unavailable",
                NeededInput.PROOF,
            )
        canonical_key = ("Set", tuple(sorted(set(literals))))
        groups = _grouped_literal_containers(module_node)
        raw_nodes = groups.get(canonical_key, [])
        occurrences = tuple(node for node in raw_nodes if isinstance(node, ast.Set))
        if len(occurrences) < 2:
            raise NeedsInput(
                f"repeated Set literal {canonical_key[1]!r} no longer appears 2+ times in {site_file_path}",
                NeededInput.PROOF,
            )
        resolved_owner = ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)
        class_index = snapshot.overlap_class_index
        owner_symbol = class_index.symbol_for(
            file_path=resolved_owner.file_path,
            qualname=resolved_owner.qualname,
        )
        owner_indexed = (
            class_index.class_for(owner_symbol) if owner_symbol is not None else None
        )
        if owner_indexed is None or "." in owner_indexed.qualname:
            raise NeedsInput(
                f"authority `{resolved_owner.qualname}` is not a top-level scanned class",
                NeededInput.SOURCE_CHANGE,
            )
        parents = _parent_map(module_node)
        for occ in occurrences:
            if owner_indexed.simple_name in _enclosing_scope_bound_names(occ, parents):
                raise NeedsInput(
                    f"name `{owner_indexed.simple_name}` is shadowed locally in {site_file_path}:{occ.lineno}",
                    NeededInput.SOURCE_CHANGE,
                )
        key_set = frozenset(canonical_key[1])
        df_matches = matching_declared_family_authorities(snapshot, class_index, key_set)
        dc_matches = matching_dataclass_authorities(class_index, key_set)
        if owner_indexed in df_matches:
            replacement_expr = f"set({owner_indexed.simple_name}.names())"
            rationale = (
                f"Derive repeated literal roster from `DeclaredFamily` "
                f"`{owner_indexed.qualname}` via `{replacement_expr}`."
            )
            import_edits = import_edit_for_symbol(
                snapshot, site_file_path, owner_indexed, rationale
            )
        elif owner_indexed in dc_matches:
            replacement_expr = (
                f"{{field.name for field in dataclasses.fields({owner_indexed.simple_name})}}"
            )
            rationale = (
                f"Derive repeated literal roster from dataclass "
                f"`{owner_indexed.qualname}` via `{replacement_expr}`."
            )
            import_edits = (
                *import_dataclasses_edit(snapshot, site_file_path, rationale),
                *import_edit_for_symbol(
                    snapshot, site_file_path, owner_indexed, rationale
                ),
            )
        else:
            raise NeedsInput(
                f"authority `{owner_indexed.qualname}` no longer owns roster {sorted(key_set)}",
                NeededInput.PROOF,
            )
        return cls(
            file_path=site_file_path,
            occurrences=occurrences,
            owner=owner_indexed,
            replacement_expr=replacement_expr,
            import_edits=import_edits,
        )

    def rationale(self) -> str:
        return (
            f"Derive repeated literal set roster from `{self.owner.qualname}` "
            f"via `{self.replacement_expr}`."
        )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.file_path])
        replacements = tuple(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=self.replacement_expr,
            )
            for start, end in (
                geometry.required_node_offsets(occ) for occ in self.occurrences
            )
        )
        value_edit = geometry.nominal_edit(
            file_path=self.file_path,
            replacements=replacements,
            rationale=rationale,
        )
        return (value_edit, *self.import_edits)


class _LiteralRosterContainerKind(
    SharedRegistryRootBase, ABC, metaclass=AutoRegisterMeta
):
    """Nominal extraction policy for repeated Tuple, List, and Set string-literal rosters."""

    __registry__: ClassVar[dict[str, type[_LiteralRosterContainerKind]]] = {}
    _registry_root = True

    @classmethod
    @abstractmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]:
        raise NotImplementedError

    @classmethod
    def for_name(cls, container_kind: str) -> type[_LiteralRosterContainerKind] | None:
        for member in REGISTERED_TYPE_LINEAGE.direct_registered_types(
            cls, registry_base=_LiteralRosterContainerKind
        ):
            if member.ast_node_type().__name__ == container_kind:
                return member
        return None

    @classmethod
    def require(cls, container_kind: str) -> type[_LiteralRosterContainerKind]:
        resolved = cls.for_name(container_kind)
        if resolved is None:
            raise NeedsInput(
                f"unsupported literal roster container kind {container_kind!r}",
                NeededInput.SOURCE_CHANGE,
            )
        return resolved

    @classmethod
    def canonicalize(cls, literals: tuple[str, ...]) -> tuple[str, ...]:
        return literals

    @classmethod
    def declaration_source(
        cls, constant_name: str, canonical_literals: tuple[str, ...]
    ) -> str:
        return f"{constant_name}: tuple[str, ...] = {canonical_literals!r}"

    @classmethod
    @abstractmethod
    def existing_constant_name(
        cls,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        literals: tuple[str, ...],
    ) -> str | None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def prepare_extraction(
        cls,
        site_file_path: str,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]],
        canonical_literals: tuple[str, ...],
        constant_name: str,
    ) -> tuple[
        tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None,
        list[ast.Tuple],
    ]:
        """Validate safety and return `(reuse_replacements, folded_tuples)`."""

        raise NotImplementedError

    @classmethod
    @abstractmethod
    def hoisted_replacements(
        cls,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        folded_tuples: Sequence[ast.Tuple],
        parents: dict[int, ast.AST],
        constant_name: str,
    ) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]:
        raise NotImplementedError


class _TupleLiteralRosterKind(_LiteralRosterContainerKind):
    @classmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]:
        return ast.Tuple

    @classmethod
    def existing_constant_name(
        cls,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        literals: tuple[str, ...],
    ) -> str | None:
        del literals
        existing = _existing_top_level_constant_owner(module_node, occurrences, parents)
        return existing[0] if existing is not None else None

    @classmethod
    def prepare_extraction(
        cls,
        site_file_path: str,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]],
        canonical_literals: tuple[str, ...],
        constant_name: str,
    ) -> tuple[
        tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None,
        list[ast.Tuple],
    ]:
        del groups, canonical_literals
        for occ in occurrences:
            if not isinstance(occ, ast.Tuple) or not isinstance(occ.ctx, ast.Load):
                raise NeedsInput(
                    f"tuple occurrence at {site_file_path}:{occ.lineno} is not in Load context",
                    NeededInput.SOURCE_CHANGE,
                )
        existing = _existing_top_level_constant_owner(module_node, occurrences, parents)
        if existing is not None:
            existing_name, _owner_stmt, owner_node = existing
            if existing_name != constant_name:
                raise NeedsInput(
                    f"existing top-level constant is `{existing_name}`, not `{constant_name}`",
                    NeededInput.PROOF,
                )
            return (
                tuple(
                    (occ, existing_name) for occ in occurrences if occ is not owner_node
                ),
                [],
            )
        return None, []

    @classmethod
    def hoisted_replacements(
        cls,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        folded_tuples: Sequence[ast.Tuple],
        parents: dict[int, ast.AST],
        constant_name: str,
    ) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]:
        del folded_tuples, parents
        return [(occ, constant_name) for occ in occurrences]


class _ListLiteralRosterKind(_LiteralRosterContainerKind):
    @classmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]:
        return ast.List

    @classmethod
    def existing_constant_name(
        cls,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        literals: tuple[str, ...],
    ) -> str | None:
        matching_tuples = [
            node
            for node in _grouped_literal_containers(module_node).get(
                (ast.Tuple.__name__, literals), []
            )
            if isinstance(node, ast.Tuple)
        ]
        existing_tuple = _existing_top_level_constant_owner(
            module_node, matching_tuples, parents, consumer_occurrences=occurrences
        )
        return existing_tuple[0] if existing_tuple is not None else None

    @classmethod
    def prepare_extraction(
        cls,
        site_file_path: str,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]],
        canonical_literals: tuple[str, ...],
        constant_name: str,
    ) -> tuple[
        tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None,
        list[ast.Tuple],
    ]:
        for occ in occurrences:
            if not isinstance(occ, ast.List) or not isinstance(occ.ctx, ast.Load):
                raise NeedsInput(
                    f"list occurrence at {site_file_path}:{occ.lineno} is not in Load context",
                    NeededInput.SOURCE_CHANGE,
                )
        if _builtin_name_is_shadowed(module_node, occurrences, parents, "list"):
            raise NeedsInput(
                f"builtin `list` is shadowed in {site_file_path}; cannot safely construct fresh lists from a shared tuple constant",
                NeededInput.SOURCE_CHANGE,
            )
        matching_tuples = [
            node
            for node in groups.get((ast.Tuple.__name__, canonical_literals), [])
            if isinstance(node, ast.Tuple)
        ]
        existing_tuple = _existing_top_level_constant_owner(
            module_node, matching_tuples, parents, consumer_occurrences=occurrences
        )
        if existing_tuple is not None:
            existing_name, _owner_stmt, _owner_node = existing_tuple
            if existing_name != constant_name:
                raise NeedsInput(
                    f"existing top-level tuple constant is `{existing_name}`, not `{constant_name}`",
                    NeededInput.PROOF,
                )
            return tuple((occ, f"list({existing_name})") for occ in occurrences), []
        if len(matching_tuples) >= 2:
            raise NeedsInput(
                f"repeated Tuple literal {canonical_literals!r} in {site_file_path} should be "
                "extracted first so repeated List literals can reuse the single tuple constant",
                NeededInput.SOURCE_CHANGE,
            )
        folded: list[ast.Tuple] = []
        if len(matching_tuples) == 1:
            single_tuple = matching_tuples[0]
            if not isinstance(single_tuple.ctx, ast.Load):
                raise NeedsInput(
                    f"matching Tuple literal at {site_file_path}:{single_tuple.lineno} is not in Load context",
                    NeededInput.SOURCE_CHANGE,
                )
            folded.append(single_tuple)
        return None, folded

    @classmethod
    def hoisted_replacements(
        cls,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        folded_tuples: Sequence[ast.Tuple],
        parents: dict[int, ast.AST],
        constant_name: str,
    ) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]:
        del parents
        return [
            *((occ, f"list({constant_name})") for occ in occurrences),
            *((tup, constant_name) for tup in folded_tuples),
        ]


class _SetLiteralRosterKind(_LiteralRosterContainerKind):
    @classmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]:
        return ast.Set

    @classmethod
    def canonicalize(cls, literals: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(set(literals)))

    @classmethod
    def declaration_source(
        cls, constant_name: str, canonical_literals: tuple[str, ...]
    ) -> str:
        return f"{constant_name}: frozenset[str] = frozenset({canonical_literals!r})"

    @classmethod
    def existing_constant_name(
        cls,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        literals: tuple[str, ...],
    ) -> str | None:
        del literals
        if not all(
            isinstance(occ, ast.Set) and _is_read_only_set_compare_operand(occ, parents)
            for occ in occurrences
        ):
            return None
        existing = _existing_top_level_constant_owner(module_node, occurrences, parents)
        return existing[0] if existing is not None else None

    @classmethod
    def prepare_extraction(
        cls,
        site_file_path: str,
        module_node: ast.Module,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        parents: dict[int, ast.AST],
        groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]],
        canonical_literals: tuple[str, ...],
        constant_name: str,
    ) -> tuple[
        tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None,
        list[ast.Tuple],
    ]:
        del groups, canonical_literals
        all_read_only_compare = all(
            isinstance(occ, ast.Set) and _is_read_only_set_compare_operand(occ, parents)
            for occ in occurrences
        )
        if all_read_only_compare:
            existing = _existing_top_level_constant_owner(
                module_node, occurrences, parents
            )
            if existing is not None:
                existing_name, _owner_stmt, owner_node = existing
                if existing_name != constant_name:
                    raise NeedsInput(
                        f"existing top-level constant is `{existing_name}`, not `{constant_name}`",
                        NeededInput.PROOF,
                    )
                return (
                    tuple(
                        (occ, existing_name)
                        for occ in occurrences
                        if occ is not owner_node
                    ),
                    [],
                )
        else:
            non_compare_occs = [
                occ
                for occ in occurrences
                if not (
                    isinstance(occ, ast.Set)
                    and _is_read_only_set_compare_operand(occ, parents)
                )
            ]
            if _builtin_name_is_shadowed(
                module_node, non_compare_occs, parents, "set"
            ):
                raise NeedsInput(
                    f"builtin `set` is shadowed in {site_file_path}; cannot safely construct fresh sets from a shared frozenset constant",
                    NeededInput.SOURCE_CHANGE,
                )
        if _top_level_binding_count(module_node, "frozenset") > 0:
            raise NeedsInput(
                f"builtin `frozenset` is shadowed at module level in {site_file_path}",
                NeededInput.SOURCE_CHANGE,
            )
        return None, []

    @classmethod
    def hoisted_replacements(
        cls,
        occurrences: Sequence[ast.Tuple | ast.Set | ast.List],
        folded_tuples: Sequence[ast.Tuple],
        parents: dict[int, ast.AST],
        constant_name: str,
    ) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]:
        del folded_tuples
        return [
            (
                occ,
                constant_name
                if isinstance(occ, ast.Set)
                and _is_read_only_set_compare_operand(occ, parents)
                else f"set({constant_name})",
            )
            for occ in occurrences
        ]


@dataclass(frozen=True)
class ExtractRepeatedLiteralRosterProof:
    """Source-reproved hoist or reuse of a module-level constant for a repeated string roster."""

    file_path: str
    container_kind: str
    literals: tuple[str, ...]
    constant_name: str
    node_replacements: tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...]
    insertion_line: int | None
    declaration_source: str | None

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        site_file_path: str,
        container_kind: str,
        literals: tuple[str, ...],
        constant_name: str,
    ) -> ExtractRepeatedLiteralRosterProof:
        kind = _LiteralRosterContainerKind.require(container_kind)
        module_node = snapshot.module_nodes_by_file_path.get(site_file_path)
        source = snapshot.sources_by_file_path.get(site_file_path)
        if module_node is None or source is None:
            raise NeedsInput(
                f"source for {site_file_path} is unavailable",
                NeededInput.PROOF,
            )
        canonical_literals = kind.canonicalize(literals)
        groups = _grouped_literal_containers(module_node)
        raw_nodes = groups.get((container_kind, canonical_literals), [])
        occurrences: list[ast.Tuple | ast.Set | ast.List] = [
            node
            for node in raw_nodes
            if isinstance(node, _ROSTER_CONTAINER_AST_TYPES)
            and type(node).__name__ == container_kind
        ]
        if len(occurrences) < 2:
            raise NeedsInput(
                f"repeated {container_kind} literal {canonical_literals!r} no longer appears "
                f"2+ times in {site_file_path}",
                NeededInput.PROOF,
            )
        parents = _parent_map(module_node)
        reuse_replacements, folded_tuples = kind.prepare_extraction(
            site_file_path,
            module_node,
            occurrences,
            parents,
            groups,
            canonical_literals,
            constant_name,
        )
        if reuse_replacements is not None:
            return cls(
                file_path=site_file_path,
                container_kind=container_kind,
                literals=canonical_literals,
                constant_name=constant_name,
                node_replacements=reuse_replacements,
                insertion_line=None,
                declaration_source=None,
            )

        if not constant_name.isidentifier():
            raise NeedsInput(
                f"invalid constant name {constant_name!r}",
                NeededInput.PROOF,
            )
        if constant_name in _all_module_identifiers(module_node):
            raise NeedsInput(
                f"constant name `{constant_name}` is already present in {site_file_path}",
                NeededInput.SOURCE_CHANGE,
            )

        all_replaced_nodes: list[ast.Tuple | ast.Set | ast.List] = [
            *occurrences,
            *folded_tuples,
        ]
        import_insertion_line = ModuleImportInsertionPoint(
            source, site_file_path, module_node
        ).line_number
        earliest_stmt_line = min(
            statement_start_line(stmt)
            for occ in all_replaced_nodes
            if (stmt := _enclosing_top_level_stmt(occ, parents, module_node))
            is not None
        )
        insertion_line = min(import_insertion_line, earliest_stmt_line)
        preamble_end = _module_preamble_end_line(module_node)
        if insertion_line <= preamble_end:
            raise NeedsInput(
                f"cannot hoist `{constant_name}` before module docstring / __future__ imports in {site_file_path}",
                NeededInput.SOURCE_CHANGE,
            )

        declaration_source = kind.declaration_source(constant_name, canonical_literals)
        replacement_pairs = kind.hoisted_replacements(
            occurrences, folded_tuples, parents, constant_name
        )
        replacement_pairs.sort(key=lambda pair: (pair[0].lineno, pair[0].col_offset))

        return cls(
            file_path=site_file_path,
            container_kind=container_kind,
            literals=canonical_literals,
            constant_name=constant_name,
            node_replacements=tuple(replacement_pairs),
            insertion_line=insertion_line,
            declaration_source=declaration_source,
        )

    def rationale(self) -> str:
        if self.insertion_line is None:
            return (
                f"Reuse existing module constant `{self.constant_name}` in place of "
                f"repeated {self.container_kind} literal {self.literals!r}."
            )
        return (
            f"Hoist repeated {self.container_kind} literal {self.literals!r} "
            f"into immutable module constant `{self.constant_name}`."
        )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        source = snapshot.sources_by_file_path[self.file_path]
        geometry = SourceTextGeometry(source)
        replacements = tuple(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=replacement_expr,
            )
            for (occ, replacement_expr), (start, end) in (
                (pair, geometry.required_node_offsets(pair[0]))
                for pair in self.node_replacements
            )
        )
        value_edit = geometry.nominal_edit(
            file_path=self.file_path,
            replacements=replacements,
            rationale=rationale,
        )
        if self.insertion_line is None or self.declaration_source is None:
            return (value_edit,)
        spacing = DestinationInsertionSpacing.from_source(
            source,
            self.insertion_line,
            inserted_source_is_import_block=False,
            boundary=SourceInsertionBoundary.ONE_BLANK_LINE,
        )
        insertion_edit = SourceInsertion(
            file_path=self.file_path,
            insertion_line=self.insertion_line,
            inserted_lines=SourceTargetEditor.source_lines(
                f"{spacing.leading_separator}{self.declaration_source}"
                f"{spacing.trailing_separator}"
            ),
            leading_boundary=SourceInsertionBoundary.ONE_BLANK_LINE,
            layer=SourceInsertionLayer.MODULE_CONSTANT,
            declared_member_names=(self.constant_name,),
            rationale=rationale,
        )
        return (insertion_edit, value_edit)


@dataclass(frozen=True, kw_only=True)
class DeriveRepeatedLiteralRosterOperation(RepositorySourceReprovedOperation):
    """Replace repeated literal set rosters with their owning `DeclaredFamily` or dataclass derivation."""

    operation_key_value: ClassVar[str] = "derive_repeated_literal_roster"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    site_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    literals_json: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        literals = _parse_literals_json(self.literals_json)
        proof = DeriveRepeatedLiteralRosterProof.proved(
            snapshot,
            self.site_file_path,
            literals,
            self.target,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


@dataclass(frozen=True, kw_only=True)
class ExtractRepeatedLiteralRosterOperation(RepositorySourceReprovedOperation):
    """Hoist or reuse a module-level constant for an immutable repeated string literal roster."""

    operation_key_value: ClassVar[str] = "extract_repeated_literal_roster"
    site_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    container_kind: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    literals_json: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    constant_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        literals = _parse_literals_json(self.literals_json)
        proof = ExtractRepeatedLiteralRosterProof.proved(
            snapshot,
            self.site_file_path,
            self.container_kind,
            literals,
            self.constant_name,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


def _covered_class_family_for_roster(
    class_index: CompactClassFamilyIndex,
    literals: tuple[str, ...],
) -> str | None:
    """Return a parent qualname if `literals` enumerates its concrete subclass names."""
    literal_set = frozenset(literals)
    if len(literal_set) < 2:
        return None
    classes = class_index.classes_by_symbol
    children_by_parent: dict[str, set[str]] = {}
    for sym, cls_info in classes.items():
        if cls_info.is_abstract:
            continue
        for base_sym in cls_info.resolved_base_symbols:
            if base_sym in classes:
                children_by_parent.setdefault(base_sym, set()).add(cls_info.simple_name)
    for parent_sym, concrete_names in children_by_parent.items():
        if len(concrete_names) < 2:
            continue
        overlap = literal_set & concrete_names
        if len(overlap) >= 2 and (len(overlap) / len(concrete_names)) >= 0.5:
            return classes[parent_sym].qualname
    return None


class RepeatedLiteralRosterFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RepeatedLiteralRosterConcept,
):
    """Synthesize derivation or immutable module-constant extraction for repeated string literal rosters."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "resolving a repeated literal roster needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        site_file_path = finding.evidence[0].file_path
        snapshot = context.execution_snapshot()
        module_node = snapshot.module_nodes_by_file_path.get(site_file_path)
        if module_node is None:
            return self.rejected_evaluation(
                f"source for {site_file_path} is unavailable",
                (NeededInput.PROOF,),
            )
        resolved = _resolve_finding_roster(finding, module_node)
        if resolved is None:
            return self.rejected_evaluation(
                f"repeated literal roster at {site_file_path} could not be matched uniquely in AST",
                (NeededInput.SOURCE_CHANGE,),
            )
        container_kind, literals, occurrences = resolved

        literals_json = json.dumps(list(literals))
        if container_kind == "Set":
            key_set = frozenset(literals)
            class_index = snapshot.overlap_class_index
            df_matches = matching_declared_family_authorities(
                snapshot, class_index, key_set
            )
            dc_matches = matching_dataclass_authorities(class_index, key_set)
            candidates = (
                df_matches
                if len(df_matches) == 1
                else (dc_matches if len(dc_matches) == 1 and not df_matches else ())
            )
            if candidates:
                owner = candidates[0]
                owner_target = source_rewrite_target(owner)
                try:
                    derive_proof = DeriveRepeatedLiteralRosterProof.proved(
                        snapshot,
                        site_file_path,
                        literals,
                        owner_target,
                    )
                    derive_op = DeriveRepeatedLiteralRosterOperation(
                        target=owner_target,
                        site_file_path=site_file_path,
                        literals_json=literals_json,
                    )
                    recipe = RefactorRecipe(
                        recipe_id=f"{finding.stable_id}-{derive_op.operation_key()}",
                        reason=derive_proof.rationale(),
                    ).with_proved_operation(derive_op, snapshot)
                except ValueError as error:
                    return self.stopped_evaluation(error)
                return self.executable_evaluation(recipe)

        parents = _parent_map(module_node)
        kind = _LiteralRosterContainerKind.require(container_kind)
        existing_name = kind.existing_constant_name(
            module_node, occurrences, parents, literals
        )
        if existing_name is None:
            covered_family = _covered_class_family_for_roster(
                snapshot.overlap_class_index, literals
            )
            if covered_family is not None:
                return self.rejected_evaluation(
                    f"hoisting {literals!r} into a module constant would immediately "
                    f"violate `latent_implementation_roster` for `{covered_family}`; "
                    "derive the roster from the class family registry instead",
                    (NeededInput.OWNER_PICK,),
                )
        constant_name = (
            existing_name
            if existing_name is not None
            else _choose_roster_constant_name(module_node, container_kind, literals)
        )
        try:
            proof = ExtractRepeatedLiteralRosterProof.proved(
                snapshot,
                site_file_path,
                container_kind,
                literals,
                constant_name,
            )
            operation = ExtractRepeatedLiteralRosterOperation(
                site_file_path=site_file_path,
                container_kind=container_kind,
                literals_json=literals_json,
                constant_name=constant_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DeriveRepeatedLiteralRosterOperation",
    "DeriveRepeatedLiteralRosterProof",
    "ExtractRepeatedLiteralRosterOperation",
    "ExtractRepeatedLiteralRosterProof",
    "RepeatedLiteralRosterFindingRecipeSynthesizer",
)
