from __future__ import annotations
import ast
import re
from collections.abc import Iterable, Mapping
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _ConstantValueAdapter
from nominal_refactor_advisor.string_identity import TextSite, TextSiteFinding

REVISION_NAME = re.compile('^_?([A-Z0-9_]*_)?(VERSION|REVISION)$')
'A constant or ClassVar named for the revision of something: `FORMAT_VERSION`, `REVISION`,\n`_QUERY_CACHE_SCHEMA_VERSION`, which this rule retired.'
KEY_CALL = re.compile('key|digest|encode|hash|fingerprint', re.IGNORECASE)
'Calls whose arguments become a key: `CacheKeyEncoder(...).encode(...)`, `digest_json(...)`.'
DIAGNOSTIC_CALL = re.compile('^(print|pprint|pformat|dumps?|format|write|writelines|log|debug|info|warning|warn|error|exception|critical)$', re.IGNORECASE)
'Calls that serialize or emit diagnostic/provenance output rather than keys.'

HandBumpedRevision = declare_record('HandBumpedRevision', [('site', 'TextSite'), ('name', 'str')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.HAND_BUMPED_REVISION, 'detector_id': 'hand_bumped_revision', 'title': 'Diff writes a revision someone must remember to bump', 'why': 'A revision typed beside the code it describes changes only when someone remembers: the code changes, the number does not, and every entry it keys is served stale (Paper1 Cor 4.10).', 'capability_gap': "derive the revision from what it describes: the producer's source digest", 'summary': property(lambda self: f'`{self.site.text}`: `{self.name}` is a number someone bumps by hand when the code it describes changes. Key by a digest of that code instead.')})
LibraryVersionInKey = declare_record('LibraryVersionInKey', [('site', 'TextSite'), ('library', 'str')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.LIBRARY_VERSION_IN_KEY, 'detector_id': 'library_version_in_key', 'title': "Diff writes a library's version into a value", 'why': 'The lock file owns which version of each library is installed; a key that lists `torch.__version__` restates one of them and forgets the rest (Paper1 Thm 4.7).', 'capability_gap': "key by the lock file's digest, which covers every dependency", 'summary': property(lambda self: f'`{self.site.text}` writes `{self.library}.__version__` into a value. The lock file owns installed versions; key by its digest instead of listing libraries.')})


def _collect_remembered_fact_sites(path: str, module: ParsedModule) -> tuple[list[tuple[TextSite, str]], list[tuple[TextSite, str]]]:
    lines = module.source.splitlines()
    imported = {alias.asname or alias.name.partition('.')[0] for node in ast.walk(module.module) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    revisions: list[tuple[TextSite, str]] = []
    versions: list[tuple[TextSite, str]] = []
    depth = storing = reading = in_diag = 0
    local_target = ''
    scope_versions: list[list[tuple[TextSite, str, str]]] = []
    scope_diag_reads: list[set[str]] = []
    scope_other_reads: list[set[str]] = []

    def site(node: ast.stmt | ast.expr) -> TextSite:
        return TextSite(path, node.lineno, lines[node.lineno - 1].strip())

    def visit_children(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            scan(child)

    def scan_stored(node: ast.AST) -> None:
        nonlocal storing
        storing += 1
        scan(node)
        storing -= 1

    def scan_read(node: ast.AST) -> None:
        nonlocal storing, reading
        saved, storing = storing, 0
        reading += 1
        visit_children(node)
        reading -= 1
        storing = saved

    def scan_revision(target: ast.expr, value: ast.expr, node: ast.stmt) -> None:
        nonlocal local_target
        name = ExpressionReference.decoded(target).identifier or ''
        if not depth and REVISION_NAME.match(name) and isinstance(value, ast.Constant) and _ConstantValueAdapter.decode(value.value).is_revision_literal():
            revisions.append((site(node), name))
        prev = local_target
        local_target = name if depth else ''
        scan_stored(value)
        local_target = prev

    def scan(node: ast.AST) -> None:
        nonlocal depth, storing, in_diag, local_target
        match node:
            case ast.Assign():
                for target in node.targets:
                    scan_revision(target, node.value, node)
            case ast.AnnAssign():
                if node.value is not None:
                    scan_revision(node.target, node.value, node)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                depth += 1
                scope_versions.append([])
                scope_diag_reads.append(set())
                scope_other_reads.append(set())
                visit_children(node)
                pending = scope_versions.pop()
                diag_only = scope_diag_reads.pop() - scope_other_reads.pop()
                depth -= 1
                versions.extend((s, lib) for s, lib, tgt in pending if tgt not in diag_only)
            case ast.Tuple() | ast.List() | ast.Set() | ast.Dict():
                if reading:
                    visit_children(node)
                else:
                    storing += 1
                    visit_children(node)
                    storing -= 1
            case ast.JoinedStr() | ast.Compare():
                scan_read(node)
            case ast.Call():
                callee = ExpressionReference.decoded(node.func).terminal_name or ''
                if KEY_CALL.search(callee):
                    scan(node.func)
                    prev = local_target
                    local_target = ''
                    for arg in (*node.args, *(kw.value for kw in node.keywords)):
                        scan_stored(arg)
                    local_target = prev
                elif DIAGNOSTIC_CALL.search(callee):
                    in_diag += 1
                    scan_read(node)
                    in_diag -= 1
                else:
                    scan_read(node)
            case ast.Name():
                if scope_diag_reads and isinstance(node.ctx, ast.Load):
                    (scope_diag_reads[-1] if in_diag else scope_other_reads[-1]).add(node.id)
            case ast.Attribute():
                if node.attr == '__version__' and storing and (owner := (ExpressionReference.decoded(node.value).identifier or '')) in imported:
                    if scope_versions:
                        scope_versions[-1].append((site(node), owner, local_target))
                    else:
                        versions.append((site(node), owner))
                visit_children(node)
            case _:
                visit_children(node)

    scan(module.module)
    return (revisions, versions)


def remembered_facts_written(modules: Iterable[tuple[str, ParsedModule]], changed: frozenset[str], base_sources: Mapping[str, str]) -> tuple[DiffGateFinding, ...]:
    base_lines = {path: frozenset(line.strip() for line in source.splitlines()) for path, source in base_sources.items()}
    def written(site: TextSite) -> bool:
        return site.path in changed and site.text not in base_lines.get(site.path, frozenset())
    findings: list[DiffGateFinding] = []
    for path, module in modules:
        if path not in changed:
            continue
        revisions, versions = _collect_remembered_fact_sites(path, module)
        findings.extend(HandBumpedRevision(site, name) for site, name in revisions if written(site))
        findings.extend(LibraryVersionInKey(site, library) for site, library in versions if written(site))
    return tuple(findings)
