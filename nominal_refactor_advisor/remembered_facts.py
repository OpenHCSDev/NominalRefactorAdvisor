from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import re
from collections.abc import Iterable, Mapping
from nominal_refactor_advisor.ast_projection import ExpressionReference, LoadContextProbe, FunctionDefVisitorMixin
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _ConstantValueAdapter
from nominal_refactor_advisor.string_identity import TextSite, TextSiteFinding
from nominal_refactor_advisor.semantic_match import as_ast
REVISION_NAME = re.compile('^_?([A-Z0-9_]*_)?(VERSION|REVISION)$')
'A constant or ClassVar named for the revision of something: `FORMAT_VERSION`, `REVISION`,\n`_QUERY_CACHE_SCHEMA_VERSION`, which this rule retired.'
KEY_CALL = re.compile('key|digest|encode|hash|fingerprint', re.IGNORECASE)
'Calls whose arguments become a key: `CacheKeyEncoder(...).encode(...)`, `digest_json(...)`.'
DIAGNOSTIC_CALL = re.compile('^(print|pprint|pformat|dumps?|format|write|writelines|log|debug|info|warning|warn|error|exception|critical)$', re.IGNORECASE)
'Calls that serialize or emit diagnostic/provenance output rather than keys.'

def _literal_value_probe(node: ast.AST): return False if (node := as_ast(node, ast.Constant)) is None else _ConstantValueAdapter.decode(node.value).is_revision_literal()

class RememberedFactSites(FunctionDefVisitorMixin, ast.NodeVisitor):
    def __init__(self, path: str, module: ParsedModule) -> None:
        self.path = path
        self.lines = module.source.splitlines()
        self.imported = {alias.asname or alias.name.partition('.')[0] for node in ast.walk(module.module) for alias in _import_aliases_probe(node)}
        self.revisions: list[tuple[TextSite, str]] = []
        self.versions: list[tuple[TextSite, str]] = []
        self._depth = 0
        self._storing = 0
        self._reading = 0
        self._in_diagnostic_call = 0
        self._local_target = ''
        self._scope_versions: list[list[tuple[TextSite, str, str]]] = []
        self._scope_diag_reads: list[set[str]] = []
        self._scope_other_reads: list[set[str]] = []
    @classmethod
    def of(cls, path: str, module: ParsedModule) -> RememberedFactSites:
        sites = cls(path, module)
        sites.visit(module.module)
        return sites
    def site(self, node: ast.stmt | ast.expr) -> TextSite: return TextSite(self.path, node.lineno, self.lines[node.lineno - 1].strip())
    def _revision(self, target: ast.expr, value: ast.expr, node: ast.stmt) -> None:
        name = ExpressionReference.decoded(target).identifier or ''
        if not self._depth and (bool(REVISION_NAME.match(name)) and _literal_value_probe(value)): self.revisions.append((self.site(node), name))
        prev_target = self._local_target
        self._local_target = name if self._depth else ''
        self._stored(value)
        self._local_target = prev_target
    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets: self._revision(target, node.value, node)
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        for value in optional_values(node): self._revision(node.target, value, node)
    def _scope(self, node: ast.AST) -> None:
        self._depth += 1
        self._scope_versions.append([])
        self._scope_diag_reads.append(set())
        self._scope_other_reads.append(set())
        self.generic_visit(node)
        pending = self._scope_versions.pop()
        diag_reads = self._scope_diag_reads.pop()
        other_reads = self._scope_other_reads.pop()
        self._depth -= 1
        diagnostic_only = diag_reads - other_reads
        self.versions.extend(((site, library) for site, library, target in pending if target not in diagnostic_only))
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None: self._scope(node)
    def _stored(self, node: ast.AST) -> None:
        self._storing += 1
        self.visit(node)
        self._storing -= 1
    def _read(self, node: ast.AST) -> None:
        saved, self._storing = (self._storing, 0)
        self._reading += 1
        self.generic_visit(node)
        self._reading -= 1
        self._storing = saved
    def _collected(self, node: ast.AST) -> None:
        if self._reading:
            self.generic_visit(node)
            return
        self._storing += 1
        self.generic_visit(node)
        self._storing -= 1
    def visit_Tuple(self, node: ast.Tuple) -> None: self._collected(node)
    def visit_List(self, node: ast.List) -> None: self._collected(node)
    def visit_Set(self, node: ast.Set) -> None: self._collected(node)
    def visit_Dict(self, node: ast.Dict) -> None: self._collected(node)
    def visit_JoinedStr(self, node: ast.JoinedStr) -> None: self._read(node)
    def visit_Compare(self, node: ast.Compare) -> None: self._read(node)
    def visit_Call(self, node: ast.Call) -> None:
        if KEY_CALL.search((callee := (ExpressionReference.decoded(node.func).terminal_name or ''))):
            self.visit(node.func)
            prev_target = self._local_target
            self._local_target = ''
            for argument in (*node.args, *(keyword.value for keyword in node.keywords)): self._stored(argument)
            self._local_target = prev_target
        elif DIAGNOSTIC_CALL.search(callee):
            self._in_diagnostic_call += 1
            self._read(node)
            self._in_diagnostic_call -= 1
        else: self._read(node)
    def visit_Name(self, node: ast.Name) -> None:
        if self._scope_diag_reads and LoadContextProbe.is_load_context(node.ctx):
            if self._in_diagnostic_call: self._scope_diag_reads[-1].add(node.id)
            else: self._scope_other_reads[-1].add(node.id)
        self.generic_visit(node)
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (library := self._library_version(node)) and self._storing:
            if self._scope_versions: self._scope_versions[-1].append((self.site(node), library, self._local_target))
            else: self.versions.append((self.site(node), library))
        self.generic_visit(node)
    def _library_version(self, node: ast.Attribute) -> str:
        owner = ExpressionReference.decoded(node.value).identifier or ''
        return owner if node.attr == '__version__' and owner in self.imported else ''

def _import_aliases_probe(node: ast.AST) -> list[ast.alias]:
    match node:
        case ast.Import():
            _result: list[ast.alias] = []
            _result.extend(node.names)
            return _result
        case ast.ImportFrom():
            _result: list[ast.alias] = []
            _result.extend(node.names)
            return _result
        case _: return []
HandBumpedRevision = declare_record('HandBumpedRevision', [('site', 'TextSite'), ('name', 'str')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.HAND_BUMPED_REVISION, 'detector_id': 'hand_bumped_revision', 'title': 'Diff writes a revision someone must remember to bump', 'why': 'A revision typed beside the code it describes changes only when someone remembers: the code changes, the number does not, and every entry it keys is served stale (Paper1 Cor 4.10).', 'capability_gap': "derive the revision from what it describes: the producer's source digest", 'summary': property(lambda self: f'`{self.site.text}`: `{self.name}` is a number someone bumps by hand when the code it describes changes. Key by a digest of that code instead.')})
LibraryVersionInKey = declare_record('LibraryVersionInKey', [('site', 'TextSite'), ('library', 'str')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.LIBRARY_VERSION_IN_KEY, 'detector_id': 'library_version_in_key', 'title': "Diff writes a library's version into a value", 'why': 'The lock file owns which version of each library is installed; a key that lists `torch.__version__` restates one of them and forgets the rest (Paper1 Thm 4.7).', 'capability_gap': "key by the lock file's digest, which covers every dependency", 'summary': property(lambda self: f'`{self.site.text}` writes `{self.library}.__version__` into a value. The lock file owns installed versions; key by its digest instead of listing libraries.')})

def remembered_facts_written(modules: Iterable[tuple[str, ParsedModule]], changed: frozenset[str], base_sources: Mapping[str, str]) -> tuple[DiffGateFinding, ...]:
    base_lines = {path: frozenset((line.strip() for line in source.splitlines())) for path, source in base_sources.items()}
    def written(site: TextSite) -> bool: return site.path in changed and site.text not in base_lines.get(site.path, frozenset())
    findings: list[DiffGateFinding] = []
    for path, module in modules:
        if path not in changed: continue
        sites = RememberedFactSites.of(path, module)
        findings.extend((HandBumpedRevision(site, name) for site, name in sites.revisions if written(site)))
        findings.extend((LibraryVersionInKey(site, library) for site, library in sites.versions if written(site)))
    return tuple(findings)
