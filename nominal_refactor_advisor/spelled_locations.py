from __future__ import annotations
import ast
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.string_identity import TextSite, TextSiteFinding

ENVIRONMENT_MAPPINGS = frozenset({'os.environ', 'environ'})
'The process environment as a mapping.'
ENVIRONMENT_READS = frozenset({'os.getenv', 'getenv', 'os.environ.get', 'environ.get'})
ENVIRONMENT_WRITES = frozenset({'os.putenv', 'putenv', 'os.environ.setdefault', 'environ.setdefault', 'os.environ.pop', 'environ.pop'})
ENVIRONMENT_NAME = re.compile('^[A-Z][A-Z0-9_]*$')
"How an environment variable's name is spelled: `TORCHINDUCTOR_CACHE_DIR`."
ENVIRONMENT_SCOPE = re.compile('env', re.IGNORECASE)
'A function or keyword named for an environment: `runtime_env_exports`, `env=`.'
EXPORT_LINE = re.compile('\\bexport\\s+([A-Z][A-Z0-9_]*)=')
'A shell line that sets a variable for every later process: `export K=...`.'
LOCATION_SEGMENTS = 2
'How many leading string segments name a location: `~/.cache/personal-model`.'
Location = declare_record('Location', [('base', 'str'), ('segments', 'tuple[str, ...]')], namespace={'__str__': lambda self: ' / '.join((f'{self.base}()', *(f'"{segment}"' for segment in self.segments)))})
EnvironmentUse = declare_record('EnvironmentUse', [('site', 'TextSite'), ('key', 'str'), ('writes', 'bool')])


def _path_chain(node: ast.BinOp) -> Location | None:
    segments: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
        segments.append(_constant_str_values(cur.right)[0] if _constant_str_values(cur.right) else '')
        cur = cur.left
    base = (ExpressionReference.decoded(cur.func).qualified_name or '') if isinstance(cur, ast.Call) and not cur.args and not cur.keywords else ''
    segments.reverse()
    leading = tuple(segments[:LOCATION_SEGMENTS])
    return Location(base, leading) if base and len(leading) == LOCATION_SEGMENTS and all(leading) else None


def _collect_spelled_sites(path: str, module: ParsedModule) -> tuple[dict[tuple[Location, int], TextSite], list[EnvironmentUse]]:
    lines = module.source.splitlines()
    locations: dict[tuple[Location, int], TextSite] = {}
    environment: list[EnvironmentUse] = []
    def site(node: ast.expr) -> TextSite:
        return TextSite(path, node.lineno, lines[node.lineno - 1].strip())
    def scan(node: ast.AST, env_scope: int) -> None:
        match node:
            case ast.BinOp():
                if (loc := _path_chain(node)) is not None:
                    locations.setdefault((loc, node.lineno), site(node))
            case ast.Call():
                callee = ExpressionReference.decoded(node.func).qualified_name or ''
                keys = _constant_str_values(node.args[0]) if node.args else ()
                if callee in ENVIRONMENT_READS:
                    environment.extend(EnvironmentUse(site(node), key, False) for key in keys)
                if callee in ENVIRONMENT_WRITES:
                    environment.extend(EnvironmentUse(site(node), key, True) for key in keys)
            case ast.Subscript():
                if (ExpressionReference.decoded(node.value).qualified_name or '') in ENVIRONMENT_MAPPINGS:
                    writes = isinstance(node.ctx, (ast.Store, ast.Del))
                    environment.extend(EnvironmentUse(site(node), key, writes) for key in _constant_str_values(node.slice))
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                env_scope += bool(ENVIRONMENT_SCOPE.search(node.name))
            case ast.keyword():
                env_scope += bool(ENVIRONMENT_SCOPE.search(node.arg or ''))
            case ast.Dict():
                unpacked = {ExpressionReference.decoded(value).qualified_name or '' for key, value in zip(node.keys, node.values, strict=True) if key is None}
                named = [(key, _constant_str_values(key)) for key in node.keys if key is not None]
                if unpacked & ENVIRONMENT_MAPPINGS or (env_scope and named and all(ENVIRONMENT_NAME.match(name) for _, names in named for name in (names or ('',)))):
                    for key, names in named:
                        environment.extend(EnvironmentUse(site(key), name, True) for name in names)
            case ast.Expr():
                if _constant_str_values(node.value):
                    return
            case ast.Constant():
                for text in _constant_str_values(node):
                    environment.extend(EnvironmentUse(site(node), key, True) for key in EXPORT_LINE.findall(text))
                return
        for child in ast.iter_child_nodes(node):
            scan(child, env_scope)
    scan(module.module, 0)
    return (locations, environment)


LocationSpelledTwice = declare_record('LocationSpelledTwice', [('site', 'TextSite'), ('location', 'Location'), ('others', 'tuple[str, ...]')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.LOCATION_SPELLED_TWICE, 'detector_id': 'location_spelled_twice', 'title': 'Diff spells a location another site already spells', 'why': 'One directory built from the same base and segments at several sites has no owner: moving it means finding every spelling, and a missed one silently writes elsewhere (Paper1 Thm 4.7).', 'capability_gap': 'name the location once and have every site ask that owner', 'summary': property(lambda self: f"`{self.site.text}` builds `{self.location}`, which is also built at {', '.join((f'`{other}`' for other in self.others[:3]))}. Name it once.")})
EnvironmentFactSpelledTwice = declare_record('EnvironmentFactSpelledTwice', [('site', 'TextSite'), ('key', 'str'), ('others', 'tuple[str, ...]')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.ENVIRONMENT_FACT_SPELLED_TWICE, 'detector_id': 'environment_fact_spelled_twice', 'title': 'Diff spells an environment key another module also sets or reads', 'why': 'An environment variable set in one module and read or set in another is one fact with several owners: a launcher that forgets the export runs without it, and nothing fails (Paper1 Thm 4.7).', 'capability_gap': 'own the key in one class that sets and reads it, and export through it', 'summary': property(lambda self: f"`{self.site.text}` spells `{self.key}`, also spelled at {', '.join((f'`{other}`' for other in self.others[:3]))}. Own it in one place.")})
EnvironmentReadWithoutWriter = declare_record('EnvironmentReadWithoutWriter', [('site', 'TextSite'), ('key', 'str')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.ENVIRONMENT_READ_WITHOUT_WRITER, 'detector_id': 'environment_read_without_writer', 'title': "Diff reads a repository's environment key that nothing sets", 'why': 'A key named for this repository is set by nothing outside it, and nothing inside sets it either: the read always takes its default, and the override it promises is dead.', 'capability_gap': 'delete the dead override, or set the key where its owner decides it', 'summary': property(lambda self: f'`{self.site.text}` reads `{self.key}`, which no code in the scan sets. The override is dead: delete it or set it where it is decided.')})


def spelled_locations_written(modules: Iterable[tuple[str, ParsedModule]], changed: frozenset[str], base_sources: Mapping[str, str], repository_name: str, *, base_changed_modules: Iterable[tuple[str, ParsedModule]] = ()) -> tuple[DiffGateFinding, ...]:
    if not changed:
        return ()
    all_modules = list(modules)
    base_lines = {path: frozenset(line.strip() for line in source.splitlines()) for path, source in base_sources.items()}
    def written(site: TextSite) -> bool:
        return site.path in changed and site.text not in base_lines.get(site.path, frozenset())
    changed_sites = [_collect_spelled_sites(path, module) for path, module in all_modules if path in changed]
    written_locations = frozenset(loc for locs, _ in changed_sites for (loc, _), site in locs.items() if written(site))
    written_env_keys = frozenset(use.key for _, envs in changed_sites for use in envs if written(use.site))
    if not written_locations and not written_env_keys:
        return ()
    base_changed_list = list(base_changed_modules)
    has_base_conservation = bool(base_changed_list)
    def _matches_any(source: str) -> bool:
        return (bool(written_env_keys) and any(k in source for k in written_env_keys)) or (bool(written_locations) and any(all(seg in source for seg in loc.segments) for loc in written_locations))
    def _count_sites(records: Iterable[tuple[dict[tuple[Location, int], TextSite], list[EnvironmentUse]]]) -> tuple[Counter[Location], Counter[str], Counter[str], Counter[str]]:
        lc: Counter[Location] = Counter()
        eu: Counter[str] = Counter()
        er: Counter[str] = Counter()
        ew: Counter[str] = Counter()
        for locs, envs in records:
            for loc, _ in locs:
                if loc in written_locations:
                    lc[loc] += 1
            for use in envs:
                if use.key in written_env_keys:
                    eu[use.key] += 1
                    (ew if use.writes else er)[use.key] += 1
        return (lc, eu, er, ew)
    base_records = [_collect_spelled_sites(path, mod) for path, mod in base_changed_list if _matches_any(mod.source)] if has_base_conservation else []
    base_loc_counts, base_env_use_counts, base_env_read_counts, base_env_write_counts = _count_sites(base_records)
    head_loc_counts, head_env_use_counts, head_env_read_counts, head_env_write_counts = _count_sites(changed_sites)
    sites = [*changed_sites, *(_collect_spelled_sites(path, mod) for path, mod in all_modules if path not in changed and _matches_any(mod.source))]
    located: defaultdict[Location, list[TextSite]] = defaultdict(list)
    keyed: defaultdict[str, list[EnvironmentUse]] = defaultdict(list)
    for locs, envs in sites:
        for (loc, _), site in locs.items():
            if loc in written_locations:
                located[loc].append(site)
        for use in envs:
            if use.key in written_env_keys:
                keyed[use.key].append(use)
    owned_prefix = repository_name.upper().replace('-', '_') + '_' if repository_name else '\x00'
    findings: list[DiffGateFinding] = []
    for location, spelled in located.items():
        loc_budget = max(0, head_loc_counts[location] - base_loc_counts[location]) if has_base_conservation else len(spelled)
        loc_emitted = 0
        for site in spelled:
            if loc_emitted >= loc_budget:
                break
            if written(site) and (others := tuple(f'{o.path}:{o.line}' for o in spelled if o is not site)):
                findings.append(LocationSpelledTwice(site, location, others))
                loc_emitted += 1
    for key, uses in keyed.items():
        modules_spelling = {use.site.path for use in uses}
        writer_modules = {use.site.path for use in uses if use.writes}
        set_somewhere = bool(writer_modules)
        is_owned_key = key.startswith(owned_prefix)
        competing_env_fact = set_somewhere and len(modules_spelling) >= 2 if is_owned_key else len(writer_modules) >= 2
        spelled_budget = max(0, (head_env_use_counts[key] if is_owned_key else head_env_write_counts[key]) - (base_env_use_counts[key] if is_owned_key else base_env_write_counts[key])) if has_base_conservation else len(uses)
        read_budget = max(0, head_env_read_counts[key] - base_env_read_counts[key]) if has_base_conservation else len(uses)
        spelled_emitted = read_emitted = 0
        for use in uses:
            if not written(use.site):
                continue
            if competing_env_fact and (is_owned_key or use.writes):
                if spelled_emitted < spelled_budget:
                    others = tuple(f'{o.site.path}:{o.site.line}' for o in uses if o is not use and (is_owned_key or o.writes))
                    findings.append(EnvironmentFactSpelledTwice(use.site, key, others))
                    spelled_emitted += 1
            elif not set_somewhere and is_owned_key and read_emitted < read_budget:
                findings.append(EnvironmentReadWithoutWriter(use.site, key))
                read_emitted += 1
    return tuple(findings)
