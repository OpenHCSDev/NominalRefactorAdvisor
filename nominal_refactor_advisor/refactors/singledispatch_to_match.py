from __future__ import annotations

import ast
import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_tools import ParsedModule, rewrite_ast
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
import re
from collections import defaultdict

_PASCAL_DEF_SHIM_RE = re.compile(r'^\s*def\s+[A-Z][A-Za-z0-9_]*\s*\(')

_FORBIDDEN_LAUNDERING_TOKENS: tuple[str, ...] = (
    '_fn_',
    'lambda ',
    'lambda:',
    'partial(',
    'declare_record(',
    'declare_member(',
    'register_member(',
)

_TYPE_CALL_RE = re.compile(r'\btype\s*\([^)]*,')

def _simulate_file_after_edits(source: str, edits: Sequence[PhysicalSourceEdit]) -> str:
    lines = source.splitlines(keepends=True)
    for edit in sorted(edits, key=lambda e: (e.start_line, e.end_line), reverse=True):
        lines[edit.start_line - 1 : edit.end_line] = list(edit.replacement_lines)
    return ''.join(lines)

def _check_zero_laundering_and_compression(
    sources_by_path: Mapping[str, str],
    edits: Sequence[PhysicalSourceEdit],
    base_qualname: str,
    leaf_count: int,
) -> None:
    edits_by_file: dict[str, list[PhysicalSourceEdit]] = defaultdict(list)
    for edit in edits:
        edits_by_file[edit.file_path].append(edit)
    total_before_lines = 0
    total_after_lines = 0
    total_before_chars = 0
    total_after_chars = 0
    all_old_chunks_parts: list[str] = []
    for fp, file_edits in edits_by_file.items():
        b_lines = sources_by_path[fp].splitlines()
        for ed in file_edits:
            if ed.start_line <= ed.end_line:
                all_old_chunks_parts.append('\n'.join(b_lines[ed.start_line - 1 : ed.end_line]))
    all_old_chunks = '\n'.join(all_old_chunks_parts)
    for fp, file_edits in edits_by_file.items():
        before = sources_by_path[fp]
        after = _simulate_file_after_edits(before, file_edits)
        total_before_lines += len(before.splitlines())
        total_after_lines += len(after.splitlines())
        total_before_chars += len(before)
        total_after_chars += len(after)
        before_lines = before.splitlines()
        for edit in file_edits:
            old_chunk = '\n'.join(before_lines[edit.start_line - 1 : edit.end_line]) if edit.start_line <= edit.end_line else ''
            prior_text = f'{old_chunk}\n{all_old_chunks}'
            has_prior_type_call = bool(_TYPE_CALL_RE.search(prior_text))
            for added in edit.replacement_lines:
                stripped = added.strip()
                if not stripped:
                    continue
                if _PASCAL_DEF_SHIM_RE.match(added):
                    def_head = f"def {stripped.split('(', 1)[0].split()[-1]}("
                    if def_head not in prior_text:
                        raise NeedsInput(f'Zero-shim gate refused PascalCase forwarding shim `{stripped[:60]}` while collapsing `{base_qualname}`.', NeededInput.PROOF)
                for bad in _FORBIDDEN_LAUNDERING_TOKENS:
                    if bad in stripped and bad not in prior_text:
                        raise NeedsInput(f'Zero-laundering gate refused `{bad}` in generated line `{stripped[:60]}` for `{base_qualname}`.', NeededInput.PROOF)
                if not has_prior_type_call and _TYPE_CALL_RE.search(stripped):
                    raise NeedsInput(f'Zero-laundering gate refused dynamic `type(...)` in generated line `{stripped[:60]}` for `{base_qualname}`.', NeededInput.PROOF)
                if '| None = None' in stripped and '| None = None' not in prior_text:
                    raise NeedsInput(f'Zero-laundering gate refused manufactured optional suitcase field `{stripped[:60]}` for `{base_qualname}`.', NeededInput.PROOF)
    net_loc = total_after_lines - total_before_lines
    net_chars = total_after_chars - total_before_chars
    max_allowed_net_loc = 4 if leaf_count >= 3 else (2 if (leaf_count == 2 and net_chars < 0) else 0)
    if net_loc > max_allowed_net_loc or (net_loc == 0 and net_chars >= 0):
        raise NeedsInput(
            f'Collapsing {leaf_count} member(s) of `{base_qualname}` is non-compressing ({net_loc:+d} net LOC, {net_chars:+d} net chars).',
            NeededInput.PROOF,
        )

def _prune_dropped_import_edits(
    file_path: str,
    source: str,
    tree: ast.Module,
    dropped_names: frozenset[str],
    rationale: str,
) -> tuple[list[SourceSpanEdit], set[int]]:
    edits: list[SourceSpanEdit] = []
    touched_lines: set[int] = set()
    lines = source.splitlines(keepends=True)
    for st in tree.body:
        if not isinstance(st, ast.ImportFrom) or not st.module:
            continue
        kept = [a for a in st.names if (a.asname or a.name) not in dropped_names]
        if len(kept) == len(st.names):
            continue
        end_ln = st.end_lineno or st.lineno
        touched_lines.update(range(st.lineno, end_ln + 1))
        if not kept:
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=st.lineno, end_line=end_ln, replacement_lines=(), rationale=rationale))
        else:
            indent = lines[st.lineno - 1][: len(lines[st.lineno - 1]) - len(lines[st.lineno - 1].lstrip(' \t'))]
            dots = '.' * st.level
            names_src = ', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in kept)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=st.lineno, end_line=end_ln, replacement_lines=(f'{indent}from {dots}{st.module} import {names_src}\n',), rationale=rationale))
    return (edits, touched_lines)
from nominal_refactor_advisor.semantic_match import name_id, statements_after_docstring

# Builtin / stdlib ABC subtype edges: (subtype_leaf, supertype_leaf)
_KNOWN_SUBTYPE_EDGES: frozenset[tuple[str, str]] = frozenset({
    ('bool', 'int'),
    ('int', 'float'),
    ('int', 'complex'),
    ('float', 'complex'),
    ('bool', 'Number'),
    ('int', 'Number'),
    ('float', 'Number'),
    ('dict', 'Mapping'),
    ('dict', 'MutableMapping'),
    ('MutableMapping', 'Mapping'),
    ('OrderedDict', 'dict'),
    ('defaultdict', 'dict'),
    ('Counter', 'dict'),
    ('list', 'MutableSequence'),
    ('list', 'Sequence'),
    ('MutableSequence', 'Sequence'),
    ('tuple', 'Sequence'),
    ('str', 'Sequence'),
    ('bytes', 'Sequence'),
    ('bytearray', 'MutableSequence'),
    ('bytearray', 'Sequence'),
    ('set', 'MutableSet'),
    ('set', 'Set'),
    ('MutableSet', 'Set'),
    ('frozenset', 'Set'),
    ('Sequence', 'Collection'),
    ('Mapping', 'Collection'),
    ('Set', 'Collection'),
    ('Collection', 'Iterable'),
    ('Sequence', 'Iterable'),
    ('Mapping', 'Iterable'),
    ('Set', 'Iterable'),
    ('list', 'Iterable'),
    ('tuple', 'Iterable'),
    ('dict', 'Iterable'),
    ('set', 'Iterable'),
    ('frozenset', 'Iterable'),
    ('str', 'Iterable'),
    ('bytes', 'Iterable'),
    ('bytearray', 'Iterable'),
    ('PosixPath', 'Path'),
    ('WindowsPath', 'Path'),
    ('Path', 'PurePath'),
    ('PurePosixPath', 'PurePath'),
    ('PureWindowsPath', 'PurePath'),
})


def _decorator_leaf(dec: ast.expr) -> str:
    match dec:
        case ast.Name(id=nm):
            return nm
        case ast.Attribute(attr=nm):
            return nm
    return ''


def _is_valid_match_class_pattern(expr: ast.expr) -> str | None:
    match expr:
        case ast.Name(id=nm) if nm != 'object':
            return nm
        case ast.Attribute(value=val, attr=attr):
            prefix = _is_valid_match_class_pattern(val)
            return f'{prefix}.{attr}' if prefix else None
    return None


def _extract_union_class_patterns(expr: ast.expr) -> list[str] | None:
    match expr:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            l_pats = _extract_union_class_patterns(left)
            r_pats = _extract_union_class_patterns(right)
            return [*l_pats, *r_pats] if (l_pats is not None and r_pats is not None) else None
        case _:
            pat = _is_valid_match_class_pattern(expr)
            return [pat] if pat is not None else None


def _has_nested_yield(fn: ast.FunctionDef) -> bool:
    found = False

    def _walk(node: ast.AST) -> None:
        nonlocal found
        if found:
            return
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            found = True
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        for ch in ast.iter_child_nodes(node):
            _walk(ch)

    for st in fn.body:
        _walk(st)
    return found


def _is_empty_iterator_return(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Return(value=None):
            return True
        case ast.Return(value=ast.Call(func=ast.Name(id='iter'), args=[ast.Tuple(elts=[]) | ast.List(elts=[])], keywords=[])):
            return True
        case ast.Return(value=ast.Tuple(elts=[]) | ast.List(elts=[])):
            return True
        case ast.Pass():
            return True
    return False


def _rename_param_in_stmts(stmts: Sequence[ast.stmt], old_name: str, new_name: str) -> list[ast.stmt]:
    if old_name == new_name:
        return [copy.deepcopy(s) for s in stmts]

    def _rep(node: ast.AST) -> ast.AST | None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return node
        if isinstance(node, ast.Name) and node.id == old_name:
            return ast.copy_location(ast.Name(id=new_name, ctx=node.ctx), node)
        return None

    out: list[ast.stmt] = []
    for s in stmts:
        rw = rewrite_ast(copy.deepcopy(s), _rep, preorder=True)
        if isinstance(rw, ast.stmt):
            out.append(rw)
    return out


def _param_tail_signature_key(fn: ast.FunctionDef) -> tuple[str, ...]:
    pos = [*fn.args.posonlyargs, *fn.args.args][1:]
    return (
        *(a.arg for a in pos),
        '/',
        *(a.arg for a in fn.args.kwonlyargs),
        f'*{fn.args.vararg.arg}' if fn.args.vararg else '',
        f'**{fn.args.kwarg.arg}' if fn.args.kwarg else '',
        *(ast.dump(d) for d in fn.args.defaults),
        *(ast.dump(d) if d is not None else 'NONE' for d in fn.args.kw_defaults),
    )


def _known_is_subtype(sub_pat: str, sup_pat: str, repo_ancestors: Mapping[str, frozenset[str]]) -> bool:
    if sub_pat == sup_pat:
        return False
    sub_leaf = sub_pat.rsplit('.', 1)[-1]
    sup_leaf = sup_pat.rsplit('.', 1)[-1]
    if (sub_leaf, sup_leaf) in _KNOWN_SUBTYPE_EDGES:
        return True
    # Transitive closure over _KNOWN_SUBTYPE_EDGES (tiny graph)
    frontier = {sub_leaf}
    seen = {sub_leaf}
    while frontier:
        cur = frontier.pop()
        for a, b in _KNOWN_SUBTYPE_EDGES:
            if a == cur and b not in seen:
                if b == sup_leaf:
                    return True
                seen.add(b)
                frontier.add(b)
    if sup_leaf in repo_ancestors.get(sub_leaf, ()):
        return True
    return False


@dataclass(frozen=True, slots=True)
class SingleDispatchToMatchCandidate:
    """Strictly typed leverage candidate handed from discovery to CLI chain emission."""

    location: str
    estimated_net_loc: int
    net_classes: int
    file_path: str
    dispatcher_name: str
    arm_count: int
    command: str
    step: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SingleDispatchArmPlan:
    fn_node: ast.FunctionDef
    type_patterns: tuple[str, ...]
    first_param_name: str
    is_generator: bool


@dataclass(frozen=True, slots=True)
class SingleDispatchToMatchPlan:
    """Canonical IR shared by proof/validation and source-edit emission for collapse-singledispatch-to-match."""

    file_path: str
    parsed: ParsedModule
    dispatcher: ast.FunctionDef
    dispatcher_name: str
    subject_param_name: str
    arms: tuple[SingleDispatchArmPlan, ...]
    is_generator: bool
    prune_singledispatch_import: bool


def _collect_singledispatch_family_in_tree(
    tree: ast.Module,
    dispatcher_name: str,
) -> tuple[ast.FunctionDef, list[SingleDispatchArmPlan]] | None:
    dispatcher: ast.FunctionDef | None = None
    for st in tree.body:
        if (
            isinstance(st, ast.FunctionDef)
            and st.name == dispatcher_name
            and len(st.decorator_list) == 1
            and _decorator_leaf(st.decorator_list[0]) == 'singledispatch'
        ):
            dispatcher = st
            break
    if dispatcher is None:
        return None
    disp_pos = [*dispatcher.args.posonlyargs, *dispatcher.args.args]
    if not disp_pos:
        return None
    disp_tail = _param_tail_signature_key(dispatcher)

    arms: list[SingleDispatchArmPlan] = []
    seen_pats: set[str] = set()
    for st in tree.body:
        if not isinstance(st, ast.FunctionDef) or st is dispatcher or not st.decorator_list:
            continue
        pats: list[str] = []
        matched_reg = False
        for dec in st.decorator_list:
            match dec:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=fn_id), attr='register'), args=[type_arg], keywords=[]) if fn_id == dispatcher_name:
                    matched_reg = True
                    extracted = _extract_union_class_patterns(type_arg)
                    if extracted is None:
                        return None
                    pats.extend(extracted)
                case ast.Attribute(value=ast.Name(id=fn_id), attr='register') if fn_id == dispatcher_name:
                    matched_reg = True
                    arm_pos = [*st.args.posonlyargs, *st.args.args]
                    if not arm_pos or arm_pos[0].annotation is None:
                        return None
                    extracted = _extract_union_class_patterns(arm_pos[0].annotation)
                    if extracted is None:
                        return None
                    pats.extend(extracted)
        if not matched_reg:
            continue
        if len(st.decorator_list) != len([
            d for d in st.decorator_list
            if (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and name_id(d.func.value) == dispatcher_name and d.func.attr == 'register')
            or (isinstance(d, ast.Attribute) and name_id(d.value) == dispatcher_name and d.attr == 'register')
        ]):
            return None
        arm_pos = [*st.args.posonlyargs, *st.args.args]
        if not arm_pos or _param_tail_signature_key(st) != disp_tail:
            return None
        if any(p in seen_pats for p in pats):
            return None
        seen_pats.update(pats)
        arms.append(SingleDispatchArmPlan(
            fn_node=st,
            type_patterns=tuple(pats),
            first_param_name=arm_pos[0].arg,
            is_generator=_has_nested_yield(st),
        ))
    if not arms:
        return None
    return (dispatcher, arms)


def _sort_arms_most_specific_first(
    arms: Sequence[SingleDispatchArmPlan],
    repo_ancestors: Mapping[str, frozenset[str]],
) -> tuple[SingleDispatchArmPlan, ...] | None:
    n = len(arms)
    # Edge i -> j means arm i MUST come before arm j
    before_edges: dict[int, set[int]] = {i: set() for i in range(n)}
    in_deg: dict[int, int] = {i: 0 for i in range(n)}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            i_sub_j = any(_known_is_subtype(pi, pj, repo_ancestors) for pi in arms[i].type_patterns for pj in arms[j].type_patterns)
            j_sub_i = any(_known_is_subtype(pj, pi, repo_ancestors) for pi in arms[i].type_patterns for pj in arms[j].type_patterns)
            if i_sub_j and j_sub_i:
                return None
            if i_sub_j and j not in before_edges[i]:
                before_edges[i].add(j)
                in_deg[j] += 1
    # Stable Kahn's topological sort preserving original order when incomparable
    ready = [i for i in range(n) if in_deg[i] == 0]
    order: list[int] = []
    while ready:
        ready.sort()
        cur = ready.pop(0)
        order.append(cur)
        for nxt in before_edges[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
    if len(order) != n:
        return None
    return tuple(arms[i] for i in order)


def is_singledispatch_to_match_compatible(tree: ast.Module, dispatcher_name: str) -> tuple[int, int] | None:
    """Fast AST pre-screen returning (arm_count, removable_loc_est) or None."""
    found = _collect_singledispatch_family_in_tree(tree, dispatcher_name)
    if found is None:
        return None
    dispatcher, arms = found
    arm_names = {a.fn_node.name for a in arms if a.fn_node.name != '_'}
    arm_nodes = {id(a.fn_node) for a in arms}
    # Check dispatcher isn't probed for .registry/.dispatch or arm names called directly
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and name_id(node.value) == dispatcher_name and node.attr in ('registry', 'dispatch'):
            return None
        if isinstance(node, ast.Name) and node.id in arm_names:
            return None
        if isinstance(node, ast.Attribute) and name_id(node.value) == dispatcher_name and node.attr == 'register':
            # Allow only on arm decorators
            if not any(
                any(node is d or (isinstance(d, ast.Call) and d.func is node) for d in a.fn_node.decorator_list)
                for a in arms
            ):
                return None
    disp_is_gen = _has_nested_yield(dispatcher)
    any_gen = disp_is_gen or any(a.is_generator for a in arms)
    if any_gen:
        disp_body = list(statements_after_docstring(dispatcher.body))
        if not disp_is_gen and not (len(disp_body) == 1 and _is_empty_iterator_return(disp_body[0])):
            return None
        for a in arms:
            if not a.is_generator:
                abody = list(statements_after_docstring(a.fn_node.body))
                if not (len(abody) == 1 and isinstance(abody[0], (ast.Return, ast.Pass))):
                    return None
    # Rough compression estimate: each arm saves its decorator + def header + blank lines (~3 lines)
    est_saved = max(2, 3 * len(arms))
    del arm_nodes
    return (len(arms), est_saved)


def plan_singledispatch_to_match(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
) -> SingleDispatchToMatchPlan:
    """Build and validate the single canonical SingleDispatchToMatchPlan IR for collapse-singledispatch-to-match."""
    NeedsInput.fail_if(target.qualname is None or target.file_path is None or '.' in target.qualname, 'collapse-singledispatch-to-match requires a top-level @singledispatch function name.', NeededInput.OPERATION)
    assert target.qualname is not None and target.file_path is not None
    parsed = snapshot.parsed_module_for_source_path(target.file_path)
    tree = parsed.syntax_index.module
    dispatcher_name = target.qualname

    found = _collect_singledispatch_family_in_tree(tree, dispatcher_name)
    NeedsInput.fail_if(found is None, f'`{dispatcher_name}` in `{target.file_path}` is not a collapsible module-level `@singledispatch` family.', NeededInput.PROOF)
    assert found is not None
    dispatcher, raw_arms = found

    arm_names = frozenset(a.fn_node.name for a in raw_arms if a.fn_node.name != '_')
    # Repo-wide safety check: no external `.register`, `.dispatch`, `.registry`, or direct call to an arm helper name
    for mod in snapshot.parsed_modules:
        if mod.file_path != target.file_path and dispatcher_name not in mod.source and not any(an in mod.source for an in arm_names):
            continue
        mod_tree = mod.syntax_index.module
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Attribute) and name_id(node.value) == dispatcher_name:
                if node.attr in ('registry', 'dispatch'):
                    raise NeedsInput(f'`{mod.file_path}:{node.lineno}` accesses `{dispatcher_name}.{node.attr}`.', NeededInput.PROOF)
                if node.attr == 'register':
                    if mod.file_path != target.file_path:
                        raise NeedsInput(f'`{mod.file_path}:{node.lineno}` registers external handler on `{dispatcher_name}`.', NeededInput.PROOF)
                    if not any(
                        any(node is d or (isinstance(d, ast.Call) and d.func is node) for d in a.fn_node.decorator_list)
                        for a in raw_arms
                    ):
                        raise NeedsInput(f'`{mod.file_path}:{node.lineno}` calls `{dispatcher_name}.register(...)` dynamically.', NeededInput.PROOF)
            if isinstance(node, ast.Name) and node.id in arm_names:
                raise NeedsInput(f'`{mod.file_path}:{node.lineno}` references registered arm `{node.id}` directly.', NeededInput.PROOF)
            if isinstance(node, ast.ImportFrom) and any(a.name in arm_names for a in node.names):
                raise NeedsInput(f'`{mod.file_path}:{node.lineno}` imports registered arm directly.', NeededInput.PROOF)

    # Build repo-indexed ancestor map (by simple name) for accurate MRO-respecting match ordering
    index = snapshot.overlap_class_index
    repo_ancestors: dict[str, set[str]] = {}
    for sym, facts in index.classes_by_symbol.items():
        anc_names = {a.rsplit('.', 1)[-1] for a in index.ancestor_symbols(sym)}
        if anc_names:
            repo_ancestors.setdefault(facts.simple_name, set()).update(anc_names)
    frozen_anc = {k: frozenset(v) for k, v in repo_ancestors.items()}

    sorted_arms = _sort_arms_most_specific_first(raw_arms, frozen_anc)
    NeedsInput.fail_if(sorted_arms is None, f'Cannot prove unique MRO dispatch order for `{dispatcher_name}` arms.', NeededInput.PROOF)
    assert sorted_arms is not None

    disp_is_gen = _has_nested_yield(dispatcher)
    any_gen = disp_is_gen or any(a.is_generator for a in sorted_arms)
    if any_gen:
        disp_body = list(statements_after_docstring(dispatcher.body))
        if not disp_is_gen and not (len(disp_body) == 1 and _is_empty_iterator_return(disp_body[0])):
            raise NeedsInput(f'`{dispatcher_name}` mixes generator arms with non-trivial default return.', NeededInput.PROOF)
        for a in sorted_arms:
            if not a.is_generator:
                abody = list(statements_after_docstring(a.fn_node.body))
                if not (len(abody) == 1 and isinstance(abody[0], (ast.Return, ast.Pass))):
                    raise NeedsInput(f'Arm `{a.fn_node.name}` mixes generator and non-generator returns.', NeededInput.PROOF)

    disp_pos = [*dispatcher.args.posonlyargs, *dispatcher.args.args]
    subject_name = disp_pos[0].arg

    # Check if any other @singledispatch remains in this module
    other_sd = any(
        isinstance(st, ast.FunctionDef)
        and st is not dispatcher
        and any(_decorator_leaf(d) == 'singledispatch' for d in st.decorator_list)
        for st in tree.body
    )
    other_sd_name = any(
        isinstance(n, ast.Name) and n.id == 'singledispatch'
        and not any(n is d for d in dispatcher.decorator_list)
        for st in tree.body
        if not isinstance(st, (ast.Import, ast.ImportFrom))
        for n in ast.walk(st)
    )
    prune_sd_imp = (not other_sd) and (not other_sd_name)

    return SingleDispatchToMatchPlan(
        file_path=target.file_path,
        parsed=parsed,
        dispatcher=dispatcher,
        dispatcher_name=dispatcher_name,
        subject_param_name=subject_name,
        arms=sorted_arms,
        is_generator=any_gen,
        prune_singledispatch_import=prune_sd_imp,
    )


def _render_arm_body_lines(
    stmts: Sequence[ast.stmt],
    *,
    old_param: str,
    subject_param: str,
    is_generator_fn: bool,
    arm_is_generator: bool,
) -> list[str]:
    renamed = _rename_param_in_stmts(stmts, old_param, subject_param)
    lines: list[str] = []
    if is_generator_fn and not arm_is_generator:
        if len(renamed) == 1 and _is_empty_iterator_return(renamed[0]):
            return ['return']
        if len(renamed) == 1 and isinstance(renamed[0], ast.Return) and renamed[0].value is not None:
            return [f'yield from {ast.unparse(renamed[0].value)}']
    for st in renamed:
        ast.fix_missing_locations(st)
        lines.extend(ast.unparse(st).splitlines())
    return lines or ['pass']


def _render_collapsed_dispatcher(plan: SingleDispatchToMatchPlan) -> str:
    disp = plan.dispatcher
    new_args = copy.deepcopy(disp.args)
    if new_args.posonlyargs:
        new_args.posonlyargs[0].arg = plan.subject_param_name
    else:
        new_args.args[0].arg = plan.subject_param_name
    args_src = ast.unparse(new_args)
    ret_src = f' -> {ast.unparse(disp.returns)}' if disp.returns is not None else ''
    lines = [f'def {plan.dispatcher_name}({args_src}){ret_src}:']
    # Preserve docstring if dispatcher had one
    if disp.body and isinstance(disp.body[0], ast.Expr) and isinstance(disp.body[0].value, ast.Constant) and isinstance(disp.body[0].value.value, str):
        lines.append(f'    {ast.unparse(disp.body[0])}')
    lines.append(f'    match {plan.subject_param_name}:')
    compound_prefixes = ('if ', 'for ', 'while ', 'with ', 'try:', 'match ', 'def ', 'async ', 'class ', '@')

    def _append_case_arm(pattern_src: str, body_lines: Sequence[str]) -> None:
        if len(body_lines) == 1 and not body_lines[0].startswith(compound_prefixes):
            one_line = f'        case {pattern_src}: {body_lines[0]}'
            if len(one_line) <= 118:
                lines.append(one_line)
                return
        lines.append(f'        case {pattern_src}:')
        for bl in body_lines:
            lines.append(f'            {bl}')

    for arm in plan.arms:
        pat = ' | '.join(f'{tp}()' for tp in arm.type_patterns)
        abody = list(statements_after_docstring(arm.fn_node.body))
        arm_body_lines = _render_arm_body_lines(
            abody,
            old_param=arm.first_param_name,
            subject_param=plan.subject_param_name,
            is_generator_fn=plan.is_generator,
            arm_is_generator=arm.is_generator,
        )
        _append_case_arm(pat, arm_body_lines)
    disp_pos0 = (*disp.args.posonlyargs, *disp.args.args)[0].arg
    disp_body = list(statements_after_docstring(disp.body))
    default_lines = _render_arm_body_lines(
        disp_body,
        old_param=disp_pos0,
        subject_param=plan.subject_param_name,
        is_generator_fn=plan.is_generator,
        arm_is_generator=_has_nested_yield(disp),
    )
    if not (plan.is_generator and default_lines == ['return']):
        _append_case_arm('_', default_lines)
    return '\n'.join(lines)


def render_singledispatch_to_match_edits(
    snapshot: CodemodSourceSnapshot,
    plan: SingleDispatchToMatchPlan,
    *,
    rationale: str = '',
) -> tuple[NominalSourceEdit, ...]:
    """Emit source edits directly from the validated SingleDispatchToMatchPlan IR and enforce zero-laundering + compression."""
    source = plan.parsed.source
    src_lines = source.splitlines(keepends=True)
    rendered_fn = _render_collapsed_dispatcher(plan)
    use_rationale = rationale or f'Collapse `@singledispatch` family `{plan.dispatcher_name}` ({len(plan.arms)} handler(s)) into one native `match` function.'

    span_edits: list[SourceSpanEdit] = []
    disp_start = statement_start_line(plan.dispatcher)
    disp_end = plan.dispatcher.end_lineno or plan.dispatcher.lineno
    span_edits.append(SourceSpanEdit.from_replacement_lines(
        file_path=plan.file_path,
        start_line=disp_start,
        end_line=disp_end,
        replacement_lines=tuple(f'{ln}\n' for ln in rendered_fn.splitlines()),
        rationale=use_rationale,
    ))
    for arm in plan.arms:
        a_start = statement_start_line(arm.fn_node)
        a_end = arm.fn_node.end_lineno or arm.fn_node.lineno
        # Also consume trailing blank lines right after deleted handler
        while a_end < len(src_lines) and not src_lines[a_end].strip():
            a_end += 1
        span_edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=plan.file_path,
            start_line=a_start,
            end_line=a_end,
            replacement_lines=(),
            rationale=use_rationale,
        ))
    if plan.prune_singledispatch_import:
        pruned, _ = _prune_dropped_import_edits(
            plan.file_path,
            source,
            plan.parsed.syntax_index.module,
            frozenset({'singledispatch'}),
            use_rationale,
        )
        span_edits.extend(pruned)

    _check_zero_laundering_and_compression(
        {plan.file_path: source},
        span_edits,
        plan.dispatcher_name,
        0,
    )

    # Apply to verify clean AST and emit fine-grained span edits so multiple dispatchers in one file compose
    lines_mut = list(src_lines)
    for ed in sorted(span_edits, key=lambda e: (e.start_line, e.end_line), reverse=True):
        lines_mut[ed.start_line - 1 : ed.end_line] = list(ed.replacement_lines)
    updated = ''.join(lines_mut)
    ast.parse(updated)
    return tuple(span_edits)


@dataclass(frozen=True, kw_only=True)
class CollapseSingleDispatchToMatchOperation(RepositorySourceReprovedOperation):
    """Fold a module-level `@singledispatch` + `@fn.register(T)` family into one native `match x: case T():` function."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        plan = plan_singledispatch_to_match(snapshot, self.target)
        return render_singledispatch_to_match_edits(
            snapshot,
            plan,
            rationale=self.rationale_text(f'Collapse `@singledispatch` family `{plan.dispatcher_name}` ({len(plan.arms)} handler(s)) into one native `match` function.'),
        )


def collapse_singledispatch_to_match_operation(file_path: str, function_name: str) -> CollapseSingleDispatchToMatchOperation:
    return CollapseSingleDispatchToMatchOperation(target=SourceRewriteTarget(file_path=file_path, qualname=function_name))


__all__ = (
    'CollapseSingleDispatchToMatchOperation',
    'SingleDispatchArmPlan',
    'SingleDispatchToMatchCandidate',
    'SingleDispatchToMatchPlan',
    'collapse_singledispatch_to_match_operation',
    'is_singledispatch_to_match_compatible',
    'plan_singledispatch_to_match',
    'render_singledispatch_to_match_edits',
)
