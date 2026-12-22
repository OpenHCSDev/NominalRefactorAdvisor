from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
import re
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import ModuleBuiltSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
Literal = bool | int | float | str | None
_COERCIONS: dict[str, type] = {'bool': bool, 'int': int, 'float': float, 'str': str}
_MISSING = object()

def _class_leaf(annotation: ast.expr | None) -> str:
    match annotation:
        case ast.Subscript(value=ast.Name(id='type') | ast.Attribute(attr='type'), slice=inner): return _class_leaf(inner)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right): return _class_leaf(left) or _class_leaf(right)
        case ast.Constant(value=None): return ''
        case ast.Constant(value=str(text)):
            try: return _class_leaf(ast.parse(text, mode='eval').body)
            except SyntaxError: return ''
        case ast.Name(id=name): return name
        case ast.Attribute(attr=attr): return attr
    return ''

def _scalar(node: ast.expr | None) -> object:
    match node:
        case ast.Constant(value=bool() | int() | float() | str() | None as value): return value
    return _MISSING

def _union_names(node: ast.expr) -> Iterator[str]:
    match node:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            yield from _union_names(left)
            yield from _union_names(right)
        case ast.Name(id=name): yield name

def _classvar_kinds(annotation: ast.expr) -> tuple[str, ...]:
    match annotation:
        case ast.Subscript(value=ast.Name(id='ClassVar') | ast.Attribute(attr='ClassVar'), slice=inner): return tuple(sorted({k for k in _union_names(inner) if k in _COERCIONS}))
    return ()

FamilyAttributeSite = declare_record('FamilyAttributeSite', [('class_symbol', 'str')], _bases=(DetailNamedSite, RestatingSite))
FamilyLiteralSite = declare_record('FamilyLiteralSite', [('value', 'Literal')], _bases=(FamilyAttributeSite,))
FamilyKindsSite = declare_record('FamilyKindsSite', [('kinds', 'tuple[str, ...]')], _bases=(FamilyAttributeSite,))
TypedFieldSite = declare_record('TypedFieldSite', [('class_leaf', 'str')], _bases=(DetailNamedSite, RestatingSite))
CoercionSite = declare_record('CoercionSite', [('builtin', 'str'), ('attr', 'str'), ('receiver_class', 'str'), ('receiver_field', 'str')], _bases=(RestatingSite,))
FlatteningModule = declare_record('FlatteningModule', [('sites', 'tuple[FamilyLiteralSite, ...]'), ('kinds', 'tuple[FamilyKindsSite, ...]'), ('fields', 'tuple[TypedFieldSite, ...]'), ('coercions', 'tuple[CoercionSite, ...]')], _bases=(RestatingSiteModule,))

def _build_flattening_module(parsed_module: ParsedModule) -> FlatteningModule:
    literals: list[FamilyLiteralSite] = []
    kinds: list[FamilyKindsSite] = []
    fields: list[TypedFieldSite] = []
    coercions: list[CoercionSite] = []
    file_path, mod_name = (parsed_module.file_path, parsed_module.module_name)
    def _walk(body: Sequence[ast.stmt], qualname: tuple[str, ...]) -> None:
        for stmt in body:
            match stmt:
                case ast.ClassDef(name=name, body=class_body):
                    nxt = (*qualname, name)
                    cls_sym = f"{mod_name}.{'.'.join(nxt)}"
                    for cstmt in class_body:
                        match cstmt:
                            case ast.Assign(targets=[ast.Name(id=aname)], value=value) if (val := _scalar(value)) is not _MISSING:
                                literals.append(FamilyLiteralSite(file_path, cstmt.lineno, f'{cls_sym}.{aname}', cls_sym, (aname,), cls_sym, val))
                            case ast.AnnAssign(target=ast.Name(id=aname), annotation=ann, value=value):
                                loc = (file_path, cstmt.lineno, f'{cls_sym}.{aname}', cls_sym, (aname,))
                                val, cv_kinds = (_scalar(value), _classvar_kinds(ann))
                                if val is _MISSING and not cv_kinds:
                                    if (leaf := _class_leaf(ann)): fields.append(TypedFieldSite(*loc, leaf))
                                else:
                                    if val is not _MISSING: literals.append(FamilyLiteralSite(*loc, cls_sym, val))
                                    if cv_kinds: kinds.append(FamilyKindsSite(*loc, cls_sym, cv_kinds))
                    _walk(class_body, nxt)
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    sym = f"{mod_name}.{'.'.join((*qualname, name))}"
                    args = stmt.args
                    params = {a.arg: leaf for a in (*args.posonlyargs, *args.args, *args.kwonlyargs) if (leaf := _class_leaf(a.annotation))}
                    reads: dict[str, str] = {}
                    for node in ast.walk(stmt):
                        match node:
                            case ast.Assign(targets=[ast.Name(id=vname)], value=ast.Attribute(attr=field)): reads[vname] = field
                            case ast.AnnAssign(target=ast.Name(id=vname), annotation=ann) if (leaf := _class_leaf(ann)): params[vname] = leaf
                    def _coerced(builtin: str, expr: ast.expr) -> None:
                        if not isinstance(expr, ast.Attribute): return
                        match expr.value:
                            case ast.Name(id=vname) if vname in params: resolved: tuple[str, str] | None = (params[vname], '')
                            case ast.Name(id=vname) if vname in reads: resolved = ('', reads[vname])
                            case ast.Attribute(attr=field): resolved = ('', field)
                            case _: resolved = None
                        if resolved is not None: coercions.append(CoercionSite(file_path, expr.lineno, sym, sym, (builtin, expr.attr), builtin, expr.attr, *resolved))
                    for node in ast.walk(stmt):
                        match node:
                            case ast.Call(func=ast.Name(id=builtin), args=[arg]) if builtin in _COERCIONS: _coerced(builtin, arg)
                            case ast.If(test=t) | ast.While(test=t) | ast.IfExp(test=t) | ast.Assert(test=t): _coerced('bool', t)
                            case ast.UnaryOp(op=ast.Not(), operand=op): _coerced('bool', op)
                            case ast.BoolOp(values=ops):
                                for op in ops: _coerced('bool', op)
    _walk(parsed_module.module.body, ())
    return FlatteningModule(module_name=mod_name, sites=tuple(literals), kinds=tuple(kinds), fields=tuple(fields), coercions=tuple(coercions))

FlatteningProjectionFamily = declare_member('FlatteningProjectionFamily', (ModuleBuiltSiteFamily[FlatteningModule],), item_type=FlatteningModule, focused_report_local_only=False, build_module=classmethod(lambda cls, parsed_module, sites: _build_flattening_module(parsed_module)))

def _has_coercion_collision(sites: Sequence[FamilyLiteralSite]) -> bool:
    if len({type(s.value) for s in sites}) <= 1: return False
    for fn in _COERCIONS.values():
        buckets: dict[tuple[type, Literal], set[type]] = defaultdict(set)
        for m in sites:
            try: res = fn(m.value)
            except (TypeError, ValueError): continue
            buckets[type(res), res].add(type(m.value))
        if any((len(types) > 1 for types in buckets.values())): return True
    return False

def _member_values(class_index: CompactClassFamilyIndex, literals: dict[tuple[str, str], FamilyLiteralSite], root: str, attr: str) -> Iterator[FamilyLiteralSite]:
    candidates = [site for member in (root, *class_index.descendant_symbols(root)) if (site := literals.get((member, attr))) is not None]
    if not _has_coercion_collision(candidates): return
    authority = class_index.declared_mro_authority
    for site in candidates:
        for owner in authority.lookup_prefix(site.class_symbol):
            if (owner_site := literals.get((owner.symbol, attr))) is not None:
                if owner.symbol == site.class_symbol: yield owner_site
                break

def _collapses(class_index: CompactClassFamilyIndex, modules: Sequence[FlatteningModule]) -> Iterator[tuple[CoercionSite, str, Literal, tuple[FamilyLiteralSite, ...]]]:
    if not (active_attrs := frozenset((c.attr for m in modules for c in m.coercions))): return
    literals_by_attr: dict[str, list[FamilyLiteralSite]] = defaultdict(list)
    for m in modules:
        for s in m.sites:
            if s.name in active_attrs: literals_by_attr[s.name].append(s)
    if not (colliding := frozenset((a for a, sites in literals_by_attr.items() if _has_coercion_collision(sites)))): return
    literals = {(s.class_symbol, s.name): s for a in colliding for s in literals_by_attr[a]}
    declared_by_attr: dict[str, set[str]] = defaultdict(set)
    for cls_sym, attr in literals: declared_by_attr[attr].add(cls_sym)
    for m in modules:
        for ks in m.kinds:
            if ks.name in colliding: declared_by_attr[ks.name].add(ks.class_symbol)
    authority = class_index.declared_mro_authority
    roots: dict[str, list[str]] = defaultdict(list)
    for attr in sorted(colliding):
        attr_syms = declared_by_attr[attr]
        for cls_sym in sorted(attr_syms):
            if cls_sym in class_index.classes_by_symbol and not ((ancs := class_index.ancestor_symbols(cls_sym)) and any((a in attr_syms for a in ancs)) and any((a.symbol in attr_syms for a in authority.lookup_prefix(cls_sym)[1:]))):
                roots[attr].append(cls_sym)
    symbols_by_leaf: dict[str, set[str]] = defaultdict(set)
    for sym in class_index.classes_by_symbol: symbols_by_leaf[sym.rpartition('.')[2]].add(sym)
    active_fields = frozenset((c.receiver_field for m in modules for c in m.coercions if not c.receiver_class and c.receiver_field))
    field_classes: dict[str, set[str]] = defaultdict(set)
    if active_fields:
        for m in modules:
            for f in m.fields:
                if f.name in active_fields: field_classes[f.name] |= symbols_by_leaf.get(f.class_leaf, set())
    family_by_root: dict[str, frozenset[str]] = {}
    member_cache: dict[tuple[str, str], tuple[FamilyLiteralSite, ...]] = {}
    for m in modules:
        for coercion in m.coercions:
            receivers = symbols_by_leaf.get(coercion.receiver_class, set()) if coercion.receiver_class else field_classes.get(coercion.receiver_field, set())
            for root in roots.get(coercion.attr, ()):
                if (family := family_by_root.get(root)) is None:
                    family = family_by_root[root] = frozenset((root, *class_index.descendant_symbols(root)))
                if not receivers & family: continue
                if (cached := member_cache.get((ckey := (root, coercion.attr)))) is None:
                    resolved = tuple(_member_values(class_index, literals, root, coercion.attr))
                    cached = member_cache[ckey] = resolved if len({type(x.value) for x in resolved}) > 1 else ()
                if not cached: continue
                buckets: dict[tuple[type, Literal], list[FamilyLiteralSite]] = defaultdict(list)
                for member in cached:
                    try: res = _COERCIONS[coercion.builtin](member.value)
                    except (TypeError, ValueError): continue
                    buckets[type(res), res].append(member)
                for (_, res), members in sorted(buckets.items(), key=lambda item: repr(item[0])):
                    if len({type(x.value) for x in members}) > 1: yield (coercion, root, res, tuple(members))

class FamilyMemberFlattenedToBuiltinDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = 'family_member_flattened_to_builtin'
    supports_focused_report_scope = True
    module_projection_families = (FlatteningProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.FAMILY_MEMBER_FLATTENED_TO_BUILTIN, 'Family members merged by a builtin coercion of their value (BOUND-8)', 'Members of one family bind an attribute to values of different kinds, and a consumer passes it through `bool()`, `int()`, `str()`, `float()` or a truth test that maps two of them to one result, so the consumer runs the same path for members the family declares distinct.', 'ask the member what the consumer needs, as a property or method each member answers, instead of coercing its value; the value stays the wire spelling', 'consumer reading a family attribute through a builtin coercion that merges members', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.CLASS_FAMILY,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_mods_items = tuple((i for i in scope_context.target_items_by_family.get(FlatteningProjectionFamily, ()) if isinstance(i, FlatteningModule)))
        target_coercions = tuple((c for m in target_mods_items for c in m.coercions))
        target_literals = tuple((s for m in target_mods_items for s in m.sites))
        if not target_coercions and not target_literals: return {}
        class_index, target_mods, sources_by_mod = (scope_context.class_index, scope_context.target_module_names, scope_context.sources_by_mod)
        classes = class_index.classes_by_symbol
        req_mods: set[str] = set(target_mods)
        has_candidate = bool(target_coercions)
        needed_tokens: set[str] = {c.attr for c in target_coercions} | {c.receiver_field for c in target_coercions if not c.receiver_class and c.receiver_field}
        field_leaves: set[str] = set()
        if target_literals:
            lit_map = {(lit.class_symbol, lit.name): lit for lit in target_literals}
            live_lits, live_syms = ([], set())
            for lit in target_literals:
                if lit.class_symbol not in classes or (not (ancs := [a for a in class_index.ancestor_symbols(lit.class_symbol) if a in classes]) and not class_index.descendant_symbols(lit.class_symbol)): continue
                lit_roots = {lit.class_symbol, *ancs}
                lit_family = set(lit_roots)
                for r in lit_roots: lit_family.update(class_index.descendant_symbols(r))
                if scope_context.module_names_for_symbols(lit_family) <= target_mods and not any((_has_coercion_collision(tuple(_member_values(class_index, lit_map, r, lit.name))) for r in lit_roots)): continue
                live_lits.append(lit)
                live_syms.update(lit_family)
            if live_lits:
                dot_tokens = tuple((f'.{a}' for a in {lit.name for lit in live_lits}))
                if (coercion_mods := {m for m, src in sources_by_mod.items() if m not in target_mods and any((tok in src for tok in dot_tokens))}):
                    has_candidate = True
                    req_mods.update(coercion_mods, scope_context.module_names_for_symbols(live_syms))
                    field_leaves.update((sym.rpartition('.')[2] for sym in live_syms))
        if not has_candidate: return {}
        if needed_tokens:
            attr_pat = re.compile('(?:(?<=[ \\t])|class\\b[^\\n]*:\\s*)(?:' + '|'.join((re.escape(t) for t in sorted(needed_tokens))) + ')\\s*[:=]')
            ident_needed = [t for t in needed_tokens if t.isidentifier()]
            for m in scope_context.modules_mentioning_identifiers(ident_needed) if len(ident_needed) == len(needed_tokens) else sources_by_mod:
                if m not in req_mods and 'class ' in (src := sources_by_mod[m]) and attr_pat.search(src) is not None: req_mods.add(m)
        if field_leaves:
            if len((ident_leaves := [t for t in field_leaves if t.isidentifier()])) == len(field_leaves):
                for m in scope_context.modules_mentioning_identifiers(ident_leaves):
                    if m not in req_mods and 'class ' in (src := sources_by_mod[m]) and ':' in src: req_mods.add(m)
            else:
                leaf_pat = re.compile('\\b(?:' + '|'.join((re.escape(t) for t in sorted(field_leaves))) + ')\\b')
                for m, src in sources_by_mod.items():
                    if m not in req_mods and 'class ' in src and ':' in src and leaf_pat.search(src) is not None: req_mods.add(m)
        return {FlatteningProjectionFamily: frozenset(req_mods)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for site, root, result, members in _collapses(CompactClassFamilyIndex.require(context), FlatteningProjectionFamily.modules_in(projections_by_family)):
            spelled = ', '.join((f"`{m.class_symbol.rpartition('.')[2]}` ({m.value!r})" for m in members))
            findings.append(self.build_finding(f'`{site.builtin}(….{site.attr})` in `{site.symbol}` maps {spelled} to {result!r}: the consumer cannot tell apart members that `{root}` declares distinct.', (site.location, *(m.location for m in members))))
        return findings
