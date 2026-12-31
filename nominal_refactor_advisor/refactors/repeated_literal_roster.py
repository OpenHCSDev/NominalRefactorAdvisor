from __future__ import annotations
import ast
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
import hashlib
import re
import weakref
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar
from metaclass_registry.core import AutoRegisterMeta
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import REGISTERED_TYPE_LINEAGE, SharedRegistryRootBase
from nominal_refactor_advisor.codemod_imports import ModuleImportInsertionPoint
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceInsertionLayer, SourceTargetEditor, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_spacing import DestinationInsertionSpacing, SourceInsertionBoundary
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.exact_key_set import (
    import_dataclasses_edit,
    import_edit_for_symbol,
    matching_dataclass_authorities,
    matching_declared_family_authorities,
)
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.semantic_match import as_ast
from nominal_refactor_advisor.class_index import CompactIndexedClass
_TOKEN_SPLIT_RE = re.compile('[^A-Za-z0-9]+')
_ROSTER_CONTAINER_AST_TYPES = (ast.Tuple, ast.Set, ast.List)

def _canonical_literal_container(node: ast.AST) -> tuple[str, tuple[str, ...]] | None:
    if not isinstance(node, _ROSTER_CONTAINER_AST_TYPES) or len(node.elts) < 3: return None
    values: list[str] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str): values.append(elt.value)
        else: return None
    if len((distinct := set((literals := tuple(values))))) < 2: return None
    if isinstance(node, ast.Set):
        if len(distinct) != len(literals): return None
        literals = tuple(sorted(literals))
    return (type(node).__name__, literals)

def _literal_subscript_slice_probe(node: ast.AST, target: ast.AST) -> bool: return False if (node := as_ast(node, ast.Subscript)) is None else node.slice is target and ExpressionReference.decoded(node.value).terminal_name == 'Literal'

_DYNAMIC_CLASS_FACTORY_CALLEES: frozenset[str] = frozenset({
    'declare_family',
    'declare_member',
    'declare_members',
    'declare_dataclass_member',
    'declare_dataclass_members',
    'declare_record',
    'declare_records',
    'declare_markers',
    'register_member',
    'register_dataclass_member',
    'register_record',
    'make_dataclass',
    'new_class',
})

def is_inside_dynamic_class_factory_call(node: ast.AST, parent_of) -> bool:
    cur: ast.AST | None = parent_of(node)
    while cur:
        if (call_node := as_ast(cur, ast.Call)) and ExpressionReference.decoded(call_node.func).terminal_name in _DYNAMIC_CLASS_FACTORY_CALLEES:
            return True
        cur = parent_of(cur)
    return False

def _is_literal_type_subscript_slice(node: ast.AST, parents: dict[int, ast.AST]) -> bool: return False if not (parent := parents.get(id(node))) else _literal_subscript_slice_probe(parent, node)

def _grouped_literal_containers(module_node: ast.Module) -> dict[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]]:
    parents = _parent_map(module_node)
    parent_of = parents.get
    groups: dict[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]] = defaultdict(list)
    for node in ast.walk(module_node):
        if not isinstance(node, _ROSTER_CONTAINER_AST_TYPES):
            continue
        if _is_literal_type_subscript_slice(node, parents) or is_inside_dynamic_class_factory_call(node, lambda n: parent_of(id(n))):
            continue
        if canonical := _canonical_literal_container(node):
            groups[canonical].append(node)
    for nodes in groups.values(): nodes.sort(key=lambda item: (item.lineno, item.col_offset))
    return groups

def _parent_map(root: ast.AST) -> dict[int, ast.AST]: return {id(child): parent for parent in ast.walk(root) for child in ast.iter_child_nodes(parent)}

def _enclosing_top_level_stmt(node: ast.AST, parents: dict[int, ast.AST], module_node: ast.Module) -> ast.stmt | None:
    top_ids = {id(stmt) for stmt in module_node.body}
    current: ast.AST = node
    while True:
        if id(current) in top_ids and isinstance(current, ast.stmt): return current
        if id(current) not in parents:
            break
        current = parents[id(current)]
    return None

def _all_module_identifiers(module_node: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(module_node):
        match node:
            case ast.Name(id=name): names.add(name)
            case ast.arg(arg=name): names.add(name)
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name): names.add(name)
            case ast.alias(name=name, asname=asname): names.add(asname or name.split('.')[0])
            case ast.Global(names=global_names) | ast.Nonlocal(names=global_names): names.update(global_names)
    return names

def _enclosing_scope_bound_names(node: ast.AST, parents: dict[int, ast.AST]) -> set[str]:
    bound: set[str] = set()
    if id(node) in parents:
        current = parents[id(node)]
        while True:
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = current.args
                bound.update((arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, *(a for a in (args.vararg, args.kwarg) if a is not None))))
                for child in ast.walk(current):
                    match child:
                        case ast.Name(id=name, ctx=ast.Store() | ast.Del()): bound.add(name)
                        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) if child is not current: bound.add(name)
                        case ast.alias(name=name, asname=asname): bound.add(asname or name.split('.')[0])
                        case ast.ExceptHandler(name=name) if name is not None: bound.add(name)
            elif isinstance(current, ast.ClassDef):
                for stmt in current.body:
                    match stmt:
                        case ast.Assign(targets=targets):
                            for target in targets: bound.update((sub.id for sub in ast.walk(target) if isinstance(sub, ast.Name)))
                        case ast.AnnAssign(target=ast.Name(id=name)): bound.add(name)
                        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name): bound.add(name)
            elif isinstance(current, ast.Lambda):
                args = current.args
                bound.update((arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, *(a for a in (args.vararg, args.kwarg) if a is not None))))
            elif isinstance(current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for gen in current.generators: bound.update((sub.id for sub in ast.walk(gen.target) if isinstance(sub, ast.Name)))
            if id(current) not in parents:
                break
            current = parents[id(current)]
    return bound
_TOP_LEVEL_BINDING_COUNTS_CACHE: weakref.WeakKeyDictionary[ast.Module, dict[str, int]] = weakref.WeakKeyDictionary()

def _top_level_binding_counts(module_node: ast.Module) -> Mapping[str, int]:
    if (cached := _TOP_LEVEL_BINDING_COUNTS_CACHE.get(module_node)) is not None: return cached
    counts: Counter[str] = Counter()
    for stmt in module_node.body:
        match stmt:
            case ast.Assign(targets=targets):
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name): counts[sub.id] += 1
            case ast.AnnAssign(target=ast.Name(id=target_name)): counts[target_name] += 1
            case ast.AugAssign(target=ast.Name(id=target_name)): counts[target_name] += 1
            case ast.Delete(targets=targets):
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name): counts[sub.id] += 1
            case ast.FunctionDef(name=def_name) | ast.AsyncFunctionDef(name=def_name) | ast.ClassDef(name=def_name): counts[def_name] += 1
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases: counts[alias.asname or alias.name.split('.')[0]] += 1
    for node in ast.walk(module_node):
        if isinstance(node, ast.Global):
            for name in node.names: counts[name] += 1
    result = dict(counts)
    _TOP_LEVEL_BINDING_COUNTS_CACHE[module_node] = result
    return result

def _top_level_binding_count(module_node: ast.Module, name: str) -> int: return _top_level_binding_counts(module_node).get(name, 0)

_READ_ONLY_SET_COMPARE_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)

def _existing_top_level_constant_owner(module_node: ast.Module, owner_candidates: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], consumer_occurrences: Sequence[ast.AST] | None=None) -> tuple[str, ast.stmt, ast.Tuple | ast.Set | ast.List] | None:
    occ_by_id = {id(occ): occ for occ in owner_candidates}
    candidates: list[tuple[str, ast.stmt, ast.Tuple | ast.Set | ast.List]] = []
    for stmt in module_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if id(val) in occ_by_id: candidates.append((name, stmt, occ_by_id[id(val)]))
            case ast.AnnAssign(target=ast.Name(id=name), value=val) if val is not None and id(val) in occ_by_id: candidates.append((name, stmt, occ_by_id[id(val)]))
    if len(candidates) != 1: return None
    name, owner_stmt, owner_node = candidates[0]
    if _top_level_binding_count(module_node, name) != 1: return None
    owner_stmt_index = module_node.body.index(owner_stmt)
    for occ in owner_candidates if consumer_occurrences is None else consumer_occurrences:
        if occ is owner_node: continue
        if name in _enclosing_scope_bound_names(occ, parents) or (enclosing := _enclosing_top_level_stmt(occ, parents, module_node)) is None: return None
        inside_deferred_scope = False
        if id(occ) in parents:
            cur = parents[id(occ)]
            while cur is not module_node:
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    inside_deferred_scope = True
                    break
                if id(cur) not in parents:
                    break
                cur = parents[id(cur)]
        if not inside_deferred_scope and module_node.body.index(enclosing) <= owner_stmt_index: return None
    return (name, owner_stmt, owner_node)

def _builtin_name_is_shadowed(module_node: ast.Module, occurrences: Sequence[ast.AST], parents: dict[int, ast.AST], builtin_name: str) -> bool: return True if _top_level_binding_count(module_node, builtin_name) > 0 else any((builtin_name in _enclosing_scope_bound_names(occ, parents) for occ in occurrences))

def _is_read_only_set_compare_operand(occ: ast.Set, parents: dict[int, ast.AST]) -> bool: return False if not isinstance((parent := parents.get(id(occ))), ast.Compare) or not all((isinstance(op, _READ_ONLY_SET_COMPARE_OPS) for op in parent.ops)) else parent.left is occ or any((comp is occ for comp in parent.comparators))

def _base_roster_constant_name(container_kind: str, literals: tuple[str, ...]) -> tuple[str, str]:
    digest = hashlib.sha256(repr((container_kind, tuple(literals))).encode('utf-8')).hexdigest()[:6].upper()
    tokens: list[str] = ['_'.join(parts) for item in dict.fromkeys(literals) if (parts := [part.upper() for part in _TOKEN_SPLIT_RE.split(item) if part])]
    if (joined := '_'.join(tokens)) and len(joined) <= 36:
        preferred = f'_{joined}_ROSTER'
        disambiguated = f"_{joined[:26].rstrip('_')}_{digest}_ROSTER"
    elif joined:
        preferred = f"_{joined[:26].rstrip('_')}_{digest}_ROSTER"
        disambiguated = preferred
    else:
        preferred = f'_LITERAL_ROSTER_{digest}'
        disambiguated = preferred
    return (preferred, disambiguated)

def _choose_roster_constant_name(module_node: ast.Module, container_kind: str, literals: tuple[str, ...]) -> str:
    used_names = _all_module_identifiers(module_node)
    groups = _grouped_literal_containers(module_node)
    preferred_counts: dict[str, int] = defaultdict(int)
    for (other_kind, other_literals), other_nodes in groups.items():
        if len(other_nodes) < 2 or _LiteralRosterContainerKind.for_name(other_kind) is None: continue
        pref, _ = _base_roster_constant_name(other_kind, other_literals)
        preferred_counts[pref] += 1
    preferred, disambiguated = _base_roster_constant_name(container_kind, literals)
    return require_fresh_declaration_name((preferred_first := (preferred if preferred_counts[preferred] <= 1 else disambiguated)), used_names, kind='shared constant', alternatives=(disambiguated,) if preferred_first == preferred else ())

def _module_preamble_end_line(module_node: ast.Module) -> int:
    end_line = 0
    for index, stmt in enumerate(module_node.body):
        if index == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            end_line = max(end_line, stmt.end_lineno or stmt.lineno)
            continue
        if isinstance(stmt, ast.ImportFrom) and stmt.module == '__future__':
            end_line = max(end_line, stmt.end_lineno or stmt.lineno)
            continue
        break
    return end_line

def _parse_literals_json(literals_json: str) -> tuple[str, ...]:
    try: loaded = ast.literal_eval(literals_json)
    except ValueError as error: raise NeedsInput(f'invalid repeated-literal-roster payload {literals_json!r}', NeededInput.PROOF) from error
    NeedsInput.fail_if(not isinstance(loaded, list) or len(loaded) < 3 or (not all((isinstance(item, str) for item in loaded))), 'repeated literal roster requires at least 3 string literals', NeededInput.PROOF)
    NeedsInput.fail_if(len(set((literals := tuple(loaded)))) < 2, 'repeated literal roster requires at least 2 distinct string literals', NeededInput.PROOF)
    return literals

def _resolve_finding_roster(finding: RefactorFinding, module_node: ast.Module) -> tuple[str, tuple[str, ...], list[ast.Tuple | ast.Set | ast.List]] | None:
    evidence_lines = sorted((loc.line for loc in finding.evidence))
    matches = [(kind, literals, nodes) for (kind, literals), nodes in _grouped_literal_containers(module_node).items() if len(nodes) >= 2 and sorted((node.lineno for node in nodes)) == evidence_lines]
    return matches[0] if len(matches) == 1 else next(((kind, literals, nodes) for kind, literals, nodes in matches if f'repeats {kind} literals {literals!r}' in finding.summary), None)

@dataclass(frozen=True, kw_only=True)
class DeriveRepeatedLiteralRosterProof:
    file_path: str
    owner: CompactIndexedClass
    replacement_expr: str
    import_edits: tuple[NominalSourceEdit, ...]
    occurrences: tuple[ast.Set, ...]
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, site_file_path: str, literals: tuple[str, ...], owner_target: SourceRewriteTarget) -> DeriveRepeatedLiteralRosterProof:
        NeedsInput.fail_if((module_node := snapshot.module_nodes_by_file_path.get(site_file_path)) is None or site_file_path not in snapshot.sources_by_file_path, f'source for {site_file_path} is unavailable', NeededInput.PROOF)
        canonical_key = ('Set', tuple(sorted(set(literals))))
        if len((occurrences := tuple((node for node in _grouped_literal_containers(module_node).get(canonical_key, []) if isinstance(node, ast.Set))))) < 2:
            raise NeedsInput(f'repeated Set literal {canonical_key[1]!r} no longer appears 2+ times in {site_file_path}', NeededInput.PROOF)
        resolved_owner = ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)
        class_index = snapshot.overlap_class_index
        if (owner_indexed := (class_index.class_for(owner_symbol) if (owner_symbol := class_index.symbol_for(file_path=resolved_owner.file_path, qualname=resolved_owner.qualname)) is not None else None)) is None or '.' in owner_indexed.qualname:
            raise NeedsInput(f'authority `{resolved_owner.qualname}` is not a top-level scanned class', NeededInput.SOURCE_CHANGE)
        parents = _parent_map(module_node)
        for occ in occurrences:
            if owner_indexed.simple_name in _enclosing_scope_bound_names(occ, parents):
                raise NeedsInput(f'name `{owner_indexed.simple_name}` is shadowed locally in {site_file_path}:{occ.lineno}', NeededInput.SOURCE_CHANGE)
        key_set = frozenset(canonical_key[1])
        df_matches = matching_declared_family_authorities(snapshot, class_index, key_set)
        dc_matches = matching_dataclass_authorities(class_index, key_set)
        if owner_indexed in df_matches:
            replacement_expr = f'set({owner_indexed.simple_name}.names())'
            rationale = f'Derive repeated literal roster from `DeclaredFamily` `{owner_indexed.qualname}` via `{replacement_expr}`.'
            import_edits = import_edit_for_symbol(snapshot, site_file_path, owner_indexed, rationale)
        elif owner_indexed in dc_matches:
            replacement_expr = f'{{field.name for field in dataclasses.fields({owner_indexed.simple_name})}}'
            rationale = f'Derive repeated literal roster from dataclass `{owner_indexed.qualname}` via `{replacement_expr}`.'
            import_edits = (*import_dataclasses_edit(snapshot, site_file_path, rationale), *import_edit_for_symbol(snapshot, site_file_path, owner_indexed, rationale))
        else: raise NeedsInput(f'authority `{owner_indexed.qualname}` no longer owns roster {sorted(key_set)}', NeededInput.PROOF)
        return cls(file_path=site_file_path, occurrences=occurrences, owner=owner_indexed, replacement_expr=replacement_expr, import_edits=import_edits)
    def rationale(self) -> str: return f'Derive repeated literal set roster from `{self.owner.qualname}` via `{self.replacement_expr}`.'
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.file_path])
        return (geometry.nominal_edit(file_path=self.file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=self.replacement_expr) for start, end in (geometry.required_node_offsets(occ) for occ in self.occurrences))), rationale=rationale), *self.import_edits)

class _LiteralRosterContainerKind(SharedRegistryRootBase, ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_LiteralRosterContainerKind]]] = {}
    _registry_root = True
    @classmethod
    @abstractmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]: raise NotImplementedError
    @classmethod
    def for_name(cls, container_kind: str) -> type[_LiteralRosterContainerKind] | None: return next((member for member in REGISTERED_TYPE_LINEAGE.direct_registered_types(cls, registry_base=_LiteralRosterContainerKind) if member.ast_node_type().__name__ == container_kind), None)
    @classmethod
    def require(cls, container_kind: str) -> type[_LiteralRosterContainerKind]: return NeedsInput.require_some(cls.for_name(container_kind), f'unsupported literal roster container kind {container_kind!r}', NeededInput.SOURCE_CHANGE)
    @classmethod
    def canonicalize(cls, literals: tuple[str, ...]) -> tuple[str, ...]: return literals
    @classmethod
    def declaration_source(cls, constant_name: str, canonical_literals: tuple[str, ...]) -> str: return f'{constant_name}: tuple[str, ...] = {canonical_literals!r}'
    @classmethod
    @abstractmethod
    def existing_constant_name(cls, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], literals: tuple[str, ...]) -> str | None: raise NotImplementedError
    @classmethod
    @abstractmethod
    def prepare_extraction(cls, site_file_path: str, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]], canonical_literals: tuple[str, ...], constant_name: str) -> tuple[tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None, list[ast.Tuple]]:
        raise NotImplementedError
    @classmethod
    @abstractmethod
    def hoisted_replacements(cls, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], folded_tuples: Sequence[ast.Tuple], parents: dict[int, ast.AST], constant_name: str) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]: raise NotImplementedError

class _TupleLiteralRosterKind(_LiteralRosterContainerKind):
    @classmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]: return ast.Tuple
    @classmethod
    def existing_constant_name(cls, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], literals: tuple[str, ...]) -> str | None: return existing[0] if (existing := _existing_top_level_constant_owner(module_node, occurrences, parents)) is not None else None
    @classmethod
    def prepare_extraction(cls, site_file_path: str, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]], canonical_literals: tuple[str, ...], constant_name: str) -> tuple[tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None, list[ast.Tuple]]:
        for occ in occurrences:
            if not isinstance(occ, ast.Tuple) or not isinstance(occ.ctx, ast.Load): raise NeedsInput(f'tuple occurrence at {site_file_path}:{occ.lineno} is not in Load context', NeededInput.SOURCE_CHANGE)
        if (existing := _existing_top_level_constant_owner(module_node, occurrences, parents)) is not None:
            existing_name, _owner_stmt, owner_node = existing
            NeedsInput.fail_if(existing_name != constant_name, f'existing top-level constant is `{existing_name}`, not `{constant_name}`', NeededInput.PROOF)
            return (tuple(((occ, existing_name) for occ in occurrences if occ is not owner_node)), [])
        return (None, [])
    @classmethod
    def hoisted_replacements(cls, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], folded_tuples: Sequence[ast.Tuple], parents: dict[int, ast.AST], constant_name: str) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]: return [(occ, constant_name) for occ in occurrences]

class _ListLiteralRosterKind(_LiteralRosterContainerKind):
    @classmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]: return ast.List
    @classmethod
    def existing_constant_name(cls, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], literals: tuple[str, ...]) -> str | None:
        existing_tuple = _existing_top_level_constant_owner(module_node, [node for node in _grouped_literal_containers(module_node).get((ast.Tuple.__name__, literals), []) if isinstance(node, ast.Tuple)], parents, consumer_occurrences=occurrences)
        return existing_tuple[0] if existing_tuple is not None else None
    @classmethod
    def prepare_extraction(cls, site_file_path: str, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]], canonical_literals: tuple[str, ...], constant_name: str) -> tuple[tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None, list[ast.Tuple]]:
        for occ in occurrences:
            if not isinstance(occ, ast.List) or not isinstance(occ.ctx, ast.Load): raise NeedsInput(f'list occurrence at {site_file_path}:{occ.lineno} is not in Load context', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(_builtin_name_is_shadowed(module_node, occurrences, parents, 'list'), f'builtin `list` is shadowed in {site_file_path}; cannot safely construct fresh lists from a shared tuple constant', NeededInput.SOURCE_CHANGE)
        if (existing_tuple := _existing_top_level_constant_owner(module_node, (matching_tuples := [node for node in groups.get((ast.Tuple.__name__, canonical_literals), []) if isinstance(node, ast.Tuple)]), parents, consumer_occurrences=occurrences)) is not None:
            existing_name, _owner_stmt, _owner_node = existing_tuple
            NeedsInput.fail_if(existing_name != constant_name, f'existing top-level tuple constant is `{existing_name}`, not `{constant_name}`', NeededInput.PROOF)
            return (tuple(((occ, f'list({existing_name})') for occ in occurrences)), [])
        NeedsInput.fail_if(len(matching_tuples) >= 2, f'repeated Tuple literal {canonical_literals!r} in {site_file_path} should be extracted first so repeated List literals can reuse the single tuple constant', NeededInput.SOURCE_CHANGE)
        folded: list[ast.Tuple] = []
        if len(matching_tuples) == 1:
            if not isinstance((single_tuple := matching_tuples[0]).ctx, ast.Load): raise NeedsInput(f'matching Tuple literal at {site_file_path}:{single_tuple.lineno} is not in Load context', NeededInput.SOURCE_CHANGE)
            folded.append(single_tuple)
        return (None, folded)
    @classmethod
    def hoisted_replacements(cls, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], folded_tuples: Sequence[ast.Tuple], parents: dict[int, ast.AST], constant_name: str) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]:
        return [*((occ, f'list({constant_name})') for occ in occurrences), *((tup, constant_name) for tup in folded_tuples)]

class _SetLiteralRosterKind(_LiteralRosterContainerKind):
    @classmethod
    def ast_node_type(cls) -> type[ast.Tuple | ast.List | ast.Set]: return ast.Set
    @classmethod
    def canonicalize(cls, literals: tuple[str, ...]) -> tuple[str, ...]: return tuple(sorted(set(literals)))
    @classmethod
    def declaration_source(cls, constant_name: str, canonical_literals: tuple[str, ...]) -> str: return f'{constant_name}: frozenset[str] = frozenset({canonical_literals!r})'
    @classmethod
    def existing_constant_name(cls, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], literals: tuple[str, ...]) -> str | None:
        return None if not all((isinstance(occ, ast.Set) and _is_read_only_set_compare_operand(occ, parents) for occ in occurrences)) else existing[0] if (existing := _existing_top_level_constant_owner(module_node, occurrences, parents)) is not None else None
    @classmethod
    def prepare_extraction(cls, site_file_path: str, module_node: ast.Module, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], parents: dict[int, ast.AST], groups: Mapping[tuple[str, tuple[str, ...]], list[ast.Tuple | ast.Set | ast.List]], canonical_literals: tuple[str, ...], constant_name: str) -> tuple[tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...] | None, list[ast.Tuple]]:
        if all((isinstance(occ, ast.Set) and _is_read_only_set_compare_operand(occ, parents) for occ in occurrences)):
            if (existing := _existing_top_level_constant_owner(module_node, occurrences, parents)) is not None:
                existing_name, _owner_stmt, owner_node = existing
                NeedsInput.fail_if(existing_name != constant_name, f'existing top-level constant is `{existing_name}`, not `{constant_name}`', NeededInput.PROOF)
                return (tuple(((occ, existing_name) for occ in occurrences if occ is not owner_node)), [])
        else:
            NeedsInput.fail_if(_builtin_name_is_shadowed(module_node, [occ for occ in occurrences if not (isinstance(occ, ast.Set) and _is_read_only_set_compare_operand(occ, parents))], parents, 'set'), f'builtin `set` is shadowed in {site_file_path}; cannot safely construct fresh sets from a shared frozenset constant', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(_top_level_binding_count(module_node, 'frozenset') > 0, f'builtin `frozenset` is shadowed at module level in {site_file_path}', NeededInput.SOURCE_CHANGE)
        return (None, [])
    @classmethod
    def hoisted_replacements(cls, occurrences: Sequence[ast.Tuple | ast.Set | ast.List], folded_tuples: Sequence[ast.Tuple], parents: dict[int, ast.AST], constant_name: str) -> list[tuple[ast.Tuple | ast.Set | ast.List, str]]:
        return [(occ, constant_name if isinstance(occ, ast.Set) and _is_read_only_set_compare_operand(occ, parents) else f'set({constant_name})') for occ in occurrences]

@dataclass(frozen=True)
class ExtractRepeatedLiteralRosterProof:
    file_path: str
    container_kind: str
    literals: tuple[str, ...]
    constant_name: str
    node_replacements: tuple[tuple[ast.Tuple | ast.Set | ast.List, str], ...]
    insertion_line: int | None
    declaration_source: str | None
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, site_file_path: str, container_kind: str, literals: tuple[str, ...], constant_name: str) -> ExtractRepeatedLiteralRosterProof:
        kind = _LiteralRosterContainerKind.require(container_kind)
        NeedsInput.fail_if((module_node := snapshot.module_nodes_by_file_path.get(site_file_path)) is None or (source := snapshot.sources_by_file_path.get(site_file_path)) is None, f'source for {site_file_path} is unavailable', NeededInput.PROOF)
        canonical_literals = kind.canonicalize(literals)
        groups = _grouped_literal_containers(module_node)
        NeedsInput.fail_if(len((occurrences := [node for node in groups.get((container_kind, canonical_literals), []) if isinstance(node, _ROSTER_CONTAINER_AST_TYPES) and type(node).__name__ == container_kind])) < 2, f'repeated {container_kind} literal {canonical_literals!r} no longer appears 2+ times in {site_file_path}', NeededInput.PROOF)
        parents = _parent_map(module_node)
        reuse_replacements, folded_tuples = kind.prepare_extraction(site_file_path, module_node, occurrences, parents, groups, canonical_literals, constant_name)
        if reuse_replacements is not None:
            return cls(file_path=site_file_path, container_kind=container_kind, literals=canonical_literals, constant_name=constant_name, node_replacements=reuse_replacements, insertion_line=None, declaration_source=None)
        NeedsInput.fail_if(not constant_name.isidentifier(), f'invalid constant name {constant_name!r}', NeededInput.PROOF)
        NeedsInput.fail_if(constant_name in _all_module_identifiers(module_node), f'constant name `{constant_name}` is already present in {site_file_path}', NeededInput.SOURCE_CHANGE)
        import_insertion_line = ModuleImportInsertionPoint(source, site_file_path, module_node).line_number
        earliest_stmt_line = min((statement_start_line(stmt) for occ in [*occurrences, *folded_tuples] if (stmt := _enclosing_top_level_stmt(occ, parents, module_node)) is not None))
        NeedsInput.fail_if((insertion_line := min(import_insertion_line, earliest_stmt_line)) <= _module_preamble_end_line(module_node), f'cannot hoist `{constant_name}` before module docstring / __future__ imports in {site_file_path}', NeededInput.SOURCE_CHANGE)
        declaration_source = kind.declaration_source(constant_name, canonical_literals)
        replacement_pairs = kind.hoisted_replacements(occurrences, folded_tuples, parents, constant_name)
        replacement_pairs.sort(key=lambda pair: (pair[0].lineno, pair[0].col_offset))
        return cls(file_path=site_file_path, container_kind=container_kind, literals=canonical_literals, constant_name=constant_name, node_replacements=tuple(replacement_pairs), insertion_line=insertion_line, declaration_source=declaration_source)
    def rationale(self) -> str: return f'Reuse existing module constant `{self.constant_name}` in place of repeated {self.container_kind} literal {self.literals!r}.' if self.insertion_line is None else f'Hoist repeated {self.container_kind} literal {self.literals!r} into immutable module constant `{self.constant_name}`.'
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        source = snapshot.sources_by_file_path[self.file_path]
        geometry = SourceTextGeometry(source)
        value_edit = geometry.nominal_edit(file_path=self.file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement_expr) for (occ, replacement_expr), (start, end) in ((pair, geometry.required_node_offsets(pair[0])) for pair in self.node_replacements))), rationale=rationale)
        if self.insertion_line is None or self.declaration_source is None: return (value_edit,)
        spacing = DestinationInsertionSpacing.from_source(source, self.insertion_line, inserted_source_is_import_block=False, boundary=SourceInsertionBoundary.ONE_BLANK_LINE)
        return (SourceInsertion(file_path=self.file_path, insertion_line=self.insertion_line, inserted_lines=SourceTargetEditor.source_lines(f'{spacing.leading_separator}{self.declaration_source}{spacing.trailing_separator}'), leading_boundary=SourceInsertionBoundary.ONE_BLANK_LINE, layer=SourceInsertionLayer.MODULE_CONSTANT, declared_member_names=(self.constant_name,), rationale=rationale), value_edit)
@dataclass(frozen=True, kw_only=True)
class DeriveRepeatedLiteralRosterOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'derive_repeated_literal_roster'
    target: SourceRewriteTarget
    site_file_path: str
    literals_json: str
    def source_edits_from_snapshot(self, snapshot): return (proof := DeriveRepeatedLiteralRosterProof.proved(snapshot, self.site_file_path, _parse_literals_json(self.literals_json), self.target)).edits(snapshot, self.rationale_text(proof.rationale()))
@dataclass(frozen=True, kw_only=True)
class ExtractRepeatedLiteralRosterOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'extract_repeated_literal_roster'
    site_file_path: str
    container_kind: str
    literals_json: str
    constant_name: str
    def source_edits_from_snapshot(self, snapshot): return (proof := ExtractRepeatedLiteralRosterProof.proved(snapshot, self.site_file_path, self.container_kind, _parse_literals_json(self.literals_json), self.constant_name)).edits(snapshot, self.rationale_text(proof.rationale()))

def _covered_class_family_for_roster(class_index: CompactClassFamilyIndex, literals: tuple[str, ...]) -> str | None:
    if len((literal_set := frozenset(literals))) < 2: return None
    classes = class_index.classes_by_symbol
    children_by_parent: dict[str, set[str]] = {}
    for sym, cls_info in classes.items():
        if not cls_info.is_abstract:
            for base_sym in cls_info.resolved_base_symbols:
                if base_sym in classes: children_by_parent.setdefault(base_sym, set()).add(cls_info.simple_name)
    for parent_sym, concrete_names in children_by_parent.items():
        if not len(concrete_names) < 2 and len((overlap := (literal_set & concrete_names))) >= 2 and (len(overlap) / len(concrete_names) >= 0.5): return classes[parent_sym].qualname
    return None

class RepeatedLiteralRosterFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept):
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (module_node := (snapshot := context.execution_snapshot()).module_nodes_by_file_path.get((site_file_path := finding.evidence[0].file_path))) is None:
            return self.rejected_evaluation(f'source for {site_file_path} is unavailable', (NeededInput.PROOF,))
        if (resolved := _resolve_finding_roster(finding, module_node)) is None:
            return self.rejected_evaluation(f'repeated literal roster at {site_file_path} could not be matched uniquely in AST', (NeededInput.SOURCE_CHANGE,))
        container_kind, literals, occurrences = resolved
        literals_json = repr(list(literals))
        if container_kind == 'Set':
            key_set = frozenset(literals)
            class_index = snapshot.overlap_class_index
            df_matches = matching_declared_family_authorities(snapshot, class_index, key_set)
            dc_matches = matching_dataclass_authorities(class_index, key_set)
            if (candidates := (df_matches if len(df_matches) == 1 else dc_matches if len(dc_matches) == 1 and (not df_matches) else ())):
                owner_target = source_rewrite_target(candidates[0])
                derive_proof = DeriveRepeatedLiteralRosterProof.proved(snapshot, site_file_path, literals, owner_target)
                derive_op = DeriveRepeatedLiteralRosterOperation(target=owner_target, site_file_path=site_file_path, literals_json=literals_json)
                recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{derive_op.operation_key()}', reason=derive_proof.rationale()).with_proved_operation(derive_op, snapshot)
                return self.executable_evaluation(recipe)
        if (existing_name := _LiteralRosterContainerKind.require(container_kind).existing_constant_name(module_node, occurrences, _parent_map(module_node), literals)) is None and (covered_family := _covered_class_family_for_roster(snapshot.overlap_class_index, literals)) is not None:
            return self.rejected_evaluation(f'hoisting {literals!r} into a module constant would immediately violate `latent_implementation_roster` for `{covered_family}`; derive the roster from the class family registry instead', (NeededInput.OWNER_PICK,))
        constant_name = existing_name if existing_name is not None else _choose_roster_constant_name(module_node, container_kind, literals)
        proof = ExtractRepeatedLiteralRosterProof.proved(snapshot, site_file_path, container_kind, literals, constant_name)
        operation = ExtractRepeatedLiteralRosterOperation(site_file_path=site_file_path, container_kind=container_kind, literals_json=literals_json, constant_name=constant_name)
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=proof.rationale()).with_proved_operation(operation, snapshot)
        return self.executable_evaluation(recipe)
__all__ = ('DeriveRepeatedLiteralRosterOperation', 'DeriveRepeatedLiteralRosterProof', 'ExtractRepeatedLiteralRosterOperation', 'ExtractRepeatedLiteralRosterProof', 'RepeatedLiteralRosterFindingRecipeSynthesizer')
