"""Locations and environment keys a diff spells while another site already spells them.

pm-trainer-b-chat 30727, from personal-model's cache incidents on 2026-12-09: a 294 s compile
because a launcher forgot to export `TORCHINDUCTOR_CACHE_DIR`, and a 53 s sweep rebuild because a
probe cache lived under the run directory. Each fact was written once per site, so no duplication
rule saw it, and each site had to remember the others.

- **A location spelled twice.** `Path.home() / ".cache" / "personal-model"` built at
  `codecs/cpu_kernel_base.py:113`, `kernels/littlebit_cpu.py:36` and
  `tools/live_training_vm.py:1482`: one directory, and nothing names it. Two path expressions
  are the same location when they start from the same argument-free call (`Path.home()`,
  `Path.cwd()`) and their first two string segments agree.
- **An environment key spelled in several modules.** `TORCHINDUCTOR_CACHE_DIR` set at
  `runtime/cuda_accel.py:1254-1276` and exported into `/etc/profile.d` at
  `tools/live_training_vm.py:1670`: the variable is one fact with two writers. A key counts when
  some module in the scan writes it (`os.environ[K] = …`, `setdefault`, `putenv`, a
  `{**os.environ, K: …}` child environment, or an `export K=` line).
- **An environment key read and never written.** `PERSONAL_MODEL_CPU_CACHE` read at
  `cpu_kernel_base.py:201`: the key is named for the repository, so nothing outside it sets it,
  and nothing inside does. The override is dead.

A site counts as this diff's when its line's text is absent from the base copy of its file, as
the string-identity rules count theirs.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from nominal_refactor_advisor.ast_projection import ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.string_identity import TextSite, TextSiteFinding

ENVIRONMENT_MAPPINGS = frozenset({"os.environ", "environ"})
"""The process environment as a mapping."""

ENVIRONMENT_READS = frozenset({"os.getenv", "getenv", "os.environ.get", "environ.get"})
ENVIRONMENT_WRITES = frozenset(
    {
        "os.putenv",
        "putenv",
        "os.environ.setdefault",
        "environ.setdefault",
        "os.environ.pop",
        "environ.pop",
    }
)

ENVIRONMENT_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
"""How an environment variable's name is spelled: `TORCHINDUCTOR_CACHE_DIR`."""

ENVIRONMENT_SCOPE = re.compile(r"env", re.IGNORECASE)
"""A function or keyword named for an environment: `runtime_env_exports`, `env=`."""

EXPORT_LINE = re.compile(r"\bexport\s+([A-Z][A-Z0-9_]*)=")
"""A shell line that sets a variable for every later process: `export K=...`."""

LOCATION_SEGMENTS = 2
"""How many leading string segments name a location: `~/.cache/personal-model`."""


@dataclass(frozen=True)
class Location:
    """Where a path expression points: its base call and its leading string segments."""

    base: str
    segments: tuple[str, ...]

    def __str__(self) -> str:
        return " / ".join((f"{self.base}()", *(f'"{segment}"' for segment in self.segments)))


class _PathChain(ShallowAstNodeProbe):
    """The base and string segments of `base() / "a" / "b" / ...`, left to right."""

    def __init__(self) -> None:
        self.base = ""
        self.segments: list[str] = []

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if _DivideOperator.of(node.op):
            self.visit(node.left)
            self.segments.extend(_constant_str_values(node.right)[:1] or ("",))

    def visit_Call(self, node: ast.Call) -> None:
        if not node.args and not node.keywords:
            self.base = ExpressionReference.decoded(node.func).qualified_name or ""

    @classmethod
    def location(cls, node: ast.BinOp) -> Location | None:
        chain = cls()
        chain.visit(node)
        leading = tuple(chain.segments[:LOCATION_SEGMENTS])
        named = len(leading) == LOCATION_SEGMENTS and all(leading)
        return Location(chain.base, leading) if chain.base and named else None


class _DivideOperator(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.divides = False

    def visit_Div(self, node: ast.Div) -> None:
        self.divides = True

    @classmethod
    def of(cls, node: ast.operator) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.divides


class _StoredContext(ShallowAstNodeProbe):
    """Whether a subscript's context stores or deletes rather than loads."""

    def __init__(self) -> None:
        self.writes = False

    def visit_Store(self, node: ast.Store) -> None:
        self.writes = True

    def visit_Del(self, node: ast.Del) -> None:
        self.writes = True

    @classmethod
    def of(cls, node: ast.expr_context) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.writes


@dataclass(frozen=True)
class EnvironmentUse:
    """One spelling of an environment key, and whether it sets the key."""

    site: TextSite
    key: str
    writes: bool


class SpelledLocationSites(ast.NodeVisitor):
    """Path locations and environment keys one module spells."""

    def __init__(self, path: str, module: ParsedModule) -> None:
        self.path = path
        self.lines = module.source.splitlines()
        self.locations: dict[tuple[Location, int], TextSite] = {}
        self.environment: list[EnvironmentUse] = []
        self._environment_scope = 0

    @classmethod
    def of(cls, path: str, module: ParsedModule) -> SpelledLocationSites:
        sites = cls(path, module)
        sites.visit(module.module)
        return sites

    def site(self, node: ast.expr) -> TextSite:
        return TextSite(self.path, node.lineno, self.lines[node.lineno - 1].strip())

    def _use(self, node: ast.expr, keys: Iterable[str], writes: bool) -> None:
        self.environment.extend(EnvironmentUse(self.site(node), key, writes) for key in keys)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        location = _PathChain.location(node)
        if location is not None:
            self.locations.setdefault((location, node.lineno), self.site(node))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = ExpressionReference.decoded(node.func).qualified_name or ""
        keys = _constant_str_values(node.args[0]) if node.args else ()
        if callee in ENVIRONMENT_READS:
            self._use(node, keys, writes=False)
        if callee in ENVIRONMENT_WRITES:
            self._use(node, keys, writes=True)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        mapping = ExpressionReference.decoded(node.value).qualified_name or ""
        if mapping in ENVIRONMENT_MAPPINGS:
            self._use(node, _constant_str_values(node.slice), _StoredContext.of(node.ctx))
        self.generic_visit(node)

    def _named_scope(self, name: str, node: ast.AST) -> None:
        named = bool(ENVIRONMENT_SCOPE.search(name))
        self._environment_scope += named
        self.generic_visit(node)
        self._environment_scope -= named

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._named_scope(node.name, node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._named_scope(node.name, node)

    def visit_keyword(self, node: ast.keyword) -> None:
        self._named_scope(node.arg or "", node)

    def visit_Dict(self, node: ast.Dict) -> None:
        """A dict that sets environment keys: `{**os.environ, "K": value}`, or a dict of
        environment-named keys built for an environment (`def runtime_env_exports`, `env=`)."""
        unpacked = {
            ExpressionReference.decoded(value).qualified_name or ""
            for key, value in zip(node.keys, node.values, strict=True)
            if key is None
        }
        named = [
            (key, _constant_str_values(key)) for key in node.keys if key is not None
        ]
        environment_named = bool(named) and all(
            ENVIRONMENT_NAME.match(name) for _key, names in named for name in names or ("",)
        )
        if unpacked & ENVIRONMENT_MAPPINGS or (self._environment_scope and environment_named):
            for key, names in named:
                self._use(key, names, writes=True)
        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        """A bare string statement is documentation: its `export K=` lines set nothing."""
        if not _constant_str_values(node.value):
            self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        for text in _constant_str_values(node):
            self._use(node, EXPORT_LINE.findall(text), writes=True)


@dataclass(frozen=True)
class LocationSpelledTwice(TextSiteFinding):
    site: TextSite
    location: Location
    others: tuple[str, ...]

    pattern_id = PatternId.LOCATION_SPELLED_TWICE
    detector_id = "location_spelled_twice"
    title = "Diff spells a location another site already spells"
    why = (
        "One directory built from the same base and segments at several sites has no owner: "
        "moving it means finding every spelling, and a missed one silently writes elsewhere "
        "(Paper1 Thm 4.7)."
    )
    capability_gap = "name the location once and have every site ask that owner"

    @property
    def summary(self) -> str:
        return (
            f"`{self.site.text}` builds `{self.location}`, which is also built at "
            f"{', '.join(f'`{other}`' for other in self.others[:3])}. Name it once."
        )


@dataclass(frozen=True)
class EnvironmentFactSpelledTwice(TextSiteFinding):
    site: TextSite
    key: str
    others: tuple[str, ...]

    pattern_id = PatternId.ENVIRONMENT_FACT_SPELLED_TWICE
    detector_id = "environment_fact_spelled_twice"
    title = "Diff spells an environment key another module also sets or reads"
    why = (
        "An environment variable set in one module and read or set in another is one fact with "
        "several owners: a launcher that forgets the export runs without it, and nothing fails "
        "(Paper1 Thm 4.7)."
    )
    capability_gap = "own the key in one class that sets and reads it, and export through it"

    @property
    def summary(self) -> str:
        return (
            f"`{self.site.text}` spells `{self.key}`, also spelled at "
            f"{', '.join(f'`{other}`' for other in self.others[:3])}. Own it in one place."
        )


@dataclass(frozen=True)
class EnvironmentReadWithoutWriter(TextSiteFinding):
    site: TextSite
    key: str

    pattern_id = PatternId.ENVIRONMENT_READ_WITHOUT_WRITER
    detector_id = "environment_read_without_writer"
    title = "Diff reads a repository's environment key that nothing sets"
    why = (
        "A key named for this repository is set by nothing outside it, and nothing inside sets it "
        "either: the read always takes its default, and the override it promises is dead."
    )
    capability_gap = "delete the dead override, or set the key where its owner decides it"

    @property
    def summary(self) -> str:
        return (
            f"`{self.site.text}` reads `{self.key}`, which no code in the scan sets. "
            "The override is dead: delete it or set it where it is decided."
        )


def spelled_locations_written(
    modules: Iterable[tuple[str, ParsedModule]],
    changed: frozenset[str],
    base_sources: Mapping[str, str],
    repository_name: str,
    *,
    base_changed_modules: Iterable[tuple[str, ParsedModule]] = (),
) -> tuple[DiffGateFinding, ...]:
    """The three rules over `modules` (repository-relative path, parse); a site counts when its
    file is in `changed` and its line's text is absent from that file's base copy, excluding
    locations and environment uses conserved across moved/inlined `base_changed_modules`. Keys
    named for the repository start with `repository_name` upper-cased, `-` as `_`."""

    if not changed:
        return ()
    all_modules = list(modules)
    base_lines = {
        path: frozenset(line.strip() for line in source.splitlines())
        for path, source in base_sources.items()
    }

    def written(site: TextSite) -> bool:
        return site.path in changed and site.text not in base_lines.get(site.path, frozenset())

    changed_sites = [
        SpelledLocationSites.of(path, module)
        for path, module in all_modules
        if path in changed
    ]
    written_locations = frozenset(
        location
        for module in changed_sites
        for (location, _line), site in module.locations.items()
        if written(site)
    )
    written_env_keys = frozenset(
        use.key
        for module in changed_sites
        for use in module.environment
        if written(use.site)
    )
    if not written_locations and not written_env_keys:
        return ()

    base_changed_list = list(base_changed_modules)
    has_base_conservation = bool(base_changed_list)
    base_loc_counts: Counter[Location] = Counter()
    base_env_use_counts: Counter[str] = Counter()
    base_env_read_counts: Counter[str] = Counter()
    base_env_write_counts: Counter[str] = Counter()
    if has_base_conservation:
        for path, module in base_changed_list:
            source = module.source
            matches_env = bool(written_env_keys) and any(
                key in source for key in written_env_keys
            )
            matches_loc = bool(written_locations) and any(
                all(segment in source for segment in location.segments)
                for location in written_locations
            )
            if not matches_env and not matches_loc:
                continue
            base_record = SpelledLocationSites.of(path, module)
            for location, _line in base_record.locations:
                if location in written_locations:
                    base_loc_counts[location] += 1
            for use in base_record.environment:
                if use.key in written_env_keys:
                    base_env_use_counts[use.key] += 1
                    if use.writes:
                        base_env_write_counts[use.key] += 1
                    else:
                        base_env_read_counts[use.key] += 1

    head_loc_counts: Counter[Location] = Counter()
    head_env_use_counts: Counter[str] = Counter()
    head_env_read_counts: Counter[str] = Counter()
    head_env_write_counts: Counter[str] = Counter()
    for changed_record in changed_sites:
        for location, _line in changed_record.locations:
            if location in written_locations:
                head_loc_counts[location] += 1
        for use in changed_record.environment:
            if use.key in written_env_keys:
                head_env_use_counts[use.key] += 1
                if use.writes:
                    head_env_write_counts[use.key] += 1
                else:
                    head_env_read_counts[use.key] += 1

    sites = list(changed_sites)
    for path, module in all_modules:
        if path in changed:
            continue
        source = module.source
        matches_env = bool(written_env_keys) and any(key in source for key in written_env_keys)
        matches_loc = bool(written_locations) and any(
            all(segment in source for segment in location.segments)
            for location in written_locations
        )
        if matches_env or matches_loc:
            sites.append(SpelledLocationSites.of(path, module))

    located: defaultdict[Location, list[TextSite]] = defaultdict(list)
    keyed: defaultdict[str, list[EnvironmentUse]] = defaultdict(list)
    for site_record in sites:
        for (location, _line), site in site_record.locations.items():
            if location in written_locations:
                located[location].append(site)
        for use in site_record.environment:
            if use.key in written_env_keys:
                keyed[use.key].append(use)
    owned_prefix = repository_name.upper().replace("-", "_") + "_" if repository_name else "\0"
    findings: list[DiffGateFinding] = []
    for location, spelled in located.items():
        loc_budget = (
            max(0, head_loc_counts[location] - base_loc_counts[location])
            if has_base_conservation
            else len(spelled)
        )
        loc_emitted = 0
        for site in spelled:
            if loc_emitted >= loc_budget:
                break
            if not written(site):
                continue
            others = tuple(f"{o.path}:{o.line}" for o in spelled if o is not site)
            if others:
                findings.append(LocationSpelledTwice(site, location, others))
                loc_emitted += 1
    for key, uses in keyed.items():
        modules_spelling = {use.site.path for use in uses}
        writer_modules = {use.site.path for use in uses if use.writes}
        set_somewhere = bool(writer_modules)
        is_owned_key = key.startswith(owned_prefix)
        competing_env_fact = (
            set_somewhere and len(modules_spelling) >= 2
            if is_owned_key
            else len(writer_modules) >= 2
        )
        head_spelled = head_env_use_counts[key] if is_owned_key else head_env_write_counts[key]
        base_spelled = base_env_use_counts[key] if is_owned_key else base_env_write_counts[key]
        spelled_budget = (
            max(0, head_spelled - base_spelled)
            if has_base_conservation
            else len(uses)
        )
        read_budget = (
            max(0, head_env_read_counts[key] - base_env_read_counts[key])
            if has_base_conservation
            else len(uses)
        )
        spelled_emitted = 0
        read_emitted = 0
        for use in uses:
            if not written(use.site):
                continue
            if competing_env_fact and (is_owned_key or use.writes):
                if spelled_emitted >= spelled_budget:
                    continue
                others = tuple(
                    f"{o.site.path}:{o.site.line}"
                    for o in uses
                    if o is not use and (is_owned_key or o.writes)
                )
                findings.append(EnvironmentFactSpelledTwice(use.site, key, others))
                spelled_emitted += 1
            elif not set_somewhere and is_owned_key:
                if read_emitted >= read_budget:
                    continue
                findings.append(EnvironmentReadWithoutWriter(use.site, key))
                read_emitted += 1
    return tuple(findings)
