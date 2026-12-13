"""Strings standing in for types: three shapes a diff writes that restate a declaration as text.

pm-nra-zero 29819, personal-model #3011, which `--diff-base` reported as NEW 0:

- **A declared member flattened into composite text.** `"source": f"cognitive_hf:{cls.declared_name}"`
  writes a class's identity into a string every consumer must split again to recover the class
  (BOUND-8 inside our own code, not only at an export). Counted where a string serves as an
  identity: a dict-literal key or value, a subscript key, or a comparison operand; an error
  message or a file name built the same way is not a key.
- **A family spelled as dict keys across modules.** `companions["val_kl_text"] = HeldOutSample.of(...)`
  in `held_out_stop.py`, `probe_sinks.py` and `integrated_vision_stage.py`: one kind of value
  stored under literal keys in several modules is a family nobody declared (MEMB-4).
- **A comparison against a key another function hands out.** `if name != "primary"` in
  `HeldOutSample.with_companions`, where `"primary"` is the key `metric_samples()` returns in
  `(("primary", self), *self.companions)`: the member's identity restated as a string (IDEN-3).

Each site counts as this diff's when its line's text is absent from the base copy of its file.
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
)
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.product_flow_authority import SourceProductFlowRepository
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

DECLARED_NAME_ATTRIBUTES = frozenset({"declared_name", "family_name"})
"""Attributes that answer a declaration's own identity name."""

_BUILTIN_NAMES = frozenset(dir(builtins))


def _call_root_name(expr: ast.expr) -> str | None:
    current: ast.expr = expr
    while isinstance(current, ast.Attribute):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    return None


def _module_import_bindings(
    module: ParsedModule,
) -> tuple[frozenset[str], dict[str, set[str]], frozenset[str]]:
    """Return `(defined_top_level_names, alias_to_imported_modules, all_imported_aliases)`."""
    defined: set[str] = set()
    by_alias: dict[str, set[str]] = defaultdict(set)
    pkg_parts = module.module_name.split(".")
    is_pkg_init = module.file_path.endswith("__init__.py")
    base_parts = pkg_parts if is_pkg_init else pkg_parts[:-1]

    for node in ast.walk(module.module):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                by_alias[bound].add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                prefix = base_parts[: len(base_parts) - up] if up <= len(base_parts) else []
                mod_target = ".".join((*prefix, node.module)) if node.module else ".".join(prefix)
            else:
                mod_target = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                if mod_target:
                    by_alias[bound].add(mod_target)
                    by_alias[bound].add(f"{mod_target}.{alias.name}")
    return frozenset(defined), by_alias, frozenset(by_alias)


@dataclass(frozen=True)
class TextSite:
    """One source line a rule points at, with the line's text."""

    path: str
    line: int
    text: str

    def location(self, symbol: str) -> SourceLocation:
        return SourceLocation(self.path, self.line, symbol)


class _ReturnedKeys(ast.NodeVisitor):
    """String keys a return value hands out: `("key", value)` pairs whose value is not itself a
    string, and dict-literal keys."""

    def __init__(self) -> None:
        self.keys: set[str] = set()

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if len(node.elts) == 2 and not _constant_str_values(node.elts[1]):
            self.keys.update(_constant_str_values(node.elts[0]))
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key in node.keys:
            if key is not None:
                self.keys.update(_constant_str_values(key))
        self.generic_visit(node)


class _FlattenedName(ast.NodeVisitor):
    """Whether an f-string interpolates a declared identity name beside literal text."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.literal_text = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.literal_text = self.literal_text or any(_constant_str_values(node))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in DECLARED_NAME_ATTRIBUTES:
            self.names.append(ast.unparse(node))
        self.generic_visit(node)

    @property
    def joins_declared_name(self) -> bool:
        """A declared name beside literal text: a composite key, not the name alone."""
        return bool(self.names) and self.literal_text


@dataclass(frozen=True)
class KeyedValueSite:
    """A literal-key write, retaining its RHS location without guessing its type."""

    key: str
    site: TextSite
    span: SourceByteSpan
    call_root: str | None = None


@dataclass(frozen=True)
class NominalKeyedValue:
    """A keyed write whose selected call declares a nominal instance result."""

    value: KeyedValueSite
    value_class: str


@dataclass
class StringIdentitySites(ast.NodeVisitor):
    """One module's sites for the three rules, and the keys its functions return."""

    path: str
    lines: list[str]
    keyed: list[KeyedValueSite]
    compared: list[tuple[str, TextSite]]
    flattened: dict[TextSite, str]
    returned_keys: set[str]

    @classmethod
    def of(cls, path: str, module: ParsedModule) -> StringIdentitySites:
        sites = cls(path, module.source.splitlines(), [], [], {}, set())
        sites.visit(module.module)
        return sites

    def site(self, node: ast.stmt | ast.expr) -> TextSite:
        return TextSite(self.path, node.lineno, self.lines[node.lineno - 1].strip())

    def visit_Return(self, node: ast.Return) -> None:
        keys = _ReturnedKeys()
        keys.visit(node)
        self.returned_keys |= keys.keys
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Call):
            root = _call_root_name(node.value.func)
            for target in node.targets:
                for key in _SubscriptKey.of(target):
                    self.keyed.append(
                        KeyedValueSite(
                            key,
                            self.site(node),
                            SourceByteSpan.require_node(node.value),
                            root,
                        )
                    )
        self.generic_visit(node)

    def nominal_keyed_values(
        self,
        module: ParsedModule,
        repository: SourceProductFlowRepository,
        keyed_sites: Iterable[KeyedValueSite] | None = None,
    ) -> Iterator[NominalKeyedValue]:
        """Join exact RHS calls to the existing lexical callee/return authority.

        Unresolved targets and returns supply no nominal-instance proof; they
        never become a family merely because their spelling starts uppercase.
        """
        selected = self.keyed if keyed_sites is None else list(keyed_sites)
        if not selected:
            return
        by_span: dict[SourceByteSpan, list[KeyedValueSite]] = defaultdict(list)
        for value in selected:
            by_span[value.span].append(value)
        for context in repository.source_projection(module).compact.flow_contexts:
            for call in context.flow.calls:
                values = by_span.get(call.source_span)
                if values is None:
                    continue
                target = call.target_use.resolve(repository, context)
                value_class = target.declared_result_class_symbol(repository, context, call)
                if value_class is not None:
                    yield from (NominalKeyedValue(value, value_class) for value in values)

    def visit_Compare(self, node: ast.Compare) -> None:
        if _EqualityOperator.any_of(node.ops):
            for operand in (node.left, *node.comparators):
                for literal in _constant_str_values(operand):
                    self.compared.append((literal, self.site(node)))
            self.flattened_into(node.left, *node.comparators)
        self.generic_visit(node)

    def flattened_into(self, *slots: ast.expr) -> None:
        """Record each slot that is an f-string joining a declared name with other text: a
        dict-literal key or value, a subscript key, or a comparison operand, the places a string
        serves as an identity. Messages and paths built the same way are not keys."""
        for slot in slots:
            for joined in _JoinedString.of(slot):
                probe = _FlattenedName()
                probe.visit(joined)
                if probe.joins_declared_name:
                    self.flattened.setdefault(self.site(joined), probe.names[0])

    def visit_Dict(self, node: ast.Dict) -> None:
        self.flattened_into(*filter(None, node.keys), *node.values)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.flattened_into(node.slice)
        self.generic_visit(node)


class _JoinedString(ShallowAstNodeProbe):
    """The f-string an expression is, if it is one."""

    def __init__(self) -> None:
        self.joined: tuple[ast.JoinedStr, ...] = ()

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.joined = (node,)

    @classmethod
    def of(cls, node: ast.expr) -> tuple[ast.JoinedStr, ...]:
        probe = cls()
        probe.visit(node)
        return probe.joined


class _SubscriptKey(ShallowAstNodeProbe):
    """The literal key of a `target["key"]` assignment target."""

    def __init__(self) -> None:
        self.keys: tuple[str, ...] = ()

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.keys = _constant_str_values(node.slice)

    @classmethod
    def of(cls, target: ast.expr) -> tuple[str, ...]:
        probe = cls()
        probe.visit(target)
        return probe.keys


class _EqualityOperator(ShallowAstNodeProbe):
    """Whether a comparison operator tests equality."""

    def __init__(self) -> None:
        self.equality = False

    def visit_Eq(self, node: ast.Eq) -> None:
        self.equality = True

    def visit_NotEq(self, node: ast.NotEq) -> None:
        self.equality = True

    @classmethod
    def any_of(cls, operators: Iterable[ast.cmpop]) -> bool:
        probe = cls()
        for operator in operators:
            probe.visit(operator)
        return probe.equality


class TextSiteFinding(DiffGateFinding):
    """A finding at one source line, carrying the line's text."""

    detector_id: ClassVar[str]
    capability_tags = (CapabilityTag.FAIL_LOUD_CONTRACTS,)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    site: TextSite

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (self.site.location(self.detector_id),)


@dataclass(frozen=True)
class DeclaredNameFlattenedToText(TextSiteFinding):
    site: TextSite
    name: str

    pattern_id = PatternId.DECLARED_NAME_FLATTENED_TO_TEXT
    detector_id = "declared_name_flattened_to_text"
    title = "Diff writes a declared member's identity into composite text"
    why = (
        "A class's own name joined with other text is a key every consumer must split to "
        "recover the class (BOUND-8; Paper1 Thm 3.2)."
    )
    capability_gap = "carry the member itself (or a record holding it) instead of its name in a string"

    @property
    def summary(self) -> str:
        return (
            f"`{self.name}` is written into a string with other text: `{self.site.text}`. Every "
            "reader recovers the member by parsing the string; carry the member or a typed record."
        )


@dataclass(frozen=True)
class LiteralKeyedFamily(TextSiteFinding):
    site: TextSite
    value_class: str
    key: str
    keys: tuple[str, ...]
    modules: tuple[str, ...]

    pattern_id = PatternId.LITERAL_KEYED_FAMILY
    detector_id = "literal_keyed_family"
    title = "Diff adds a literal key to a family spelled as dict keys across modules"
    why = (
        "One kind of value stored under literal keys in several modules is a family no class "
        "declares: each module spells its members, and nothing lists them (MEMB-4; Paper1 Thm 3.2)."
    )
    capability_gap = "declare the family (one class per key) and let each member build its value"

    @property
    def summary(self) -> str:
        return (
            f"`[\"{self.key}\"]` holds declared `{self.value_class}` instances: "
            f"{len(self.keys)} literal keys in {len(self.modules)} modules "
            f"({', '.join(f'`{key}`' for key in self.keys[:6])}). Declare the family."
        )


@dataclass(frozen=True)
class ComparesReturnedKey(TextSiteFinding):
    site: TextSite
    literal: str
    returners: tuple[str, ...]

    pattern_id = PatternId.COMPARES_RETURNED_KEY
    detector_id = "compares_returned_key"
    title = "Diff compares against a key another function returns"
    why = (
        "A string a function hands out as a key, tested with `==` elsewhere, is a member's "
        "identity restated as text: rename the key and the test silently stops matching (IDEN-3)."
    )
    capability_gap = "give the member a type and ask it, instead of comparing its key"

    @property
    def summary(self) -> str:
        return (
            f"`{self.site.text}` tests `\"{self.literal}\"`, a key returned by "
            f"{', '.join(self.returners[:3])}. Ask the member instead of comparing its key."
        )


@dataclass(frozen=True)
class StringIdentityModuleFacts:
    """Disk-cached per-module keyed call writes and returned string keys."""

    keyed: tuple[KeyedValueSite, ...]
    returned_keys: frozenset[str]


class StringIdentityModuleFamily(CollectedFamily[StringIdentityModuleFacts]):
    """Disk-cached per-module string-identity facts (0 AST wakes on unchanged modules)."""

    item_type = StringIdentityModuleFacts

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[StringIdentityModuleFacts]:
        sites = StringIdentitySites.of(parsed_module.module_name, parsed_module)
        return [
            StringIdentityModuleFacts(
                keyed=tuple(sites.keyed),
                returned_keys=frozenset(sites.returned_keys),
            )
        ]


def _cached_module_facts(
    modules: Iterable[ParsedModule],
) -> dict[ParsedModule, StringIdentityModuleFacts]:
    module_list = list(modules)
    if not module_list:
        return {}
    CollectedFamilyCacheContext.preload_family_batches(
        module_list, StringIdentityModuleFamily
    )
    return {
        module: module.family_batch(StringIdentityModuleFamily).items[0]
        for module in module_list
    }


def _rebased_keyed(path: str, keyed: tuple[KeyedValueSite, ...]) -> tuple[KeyedValueSite, ...]:
    return tuple(
        KeyedValueSite(
            item.key,
            TextSite(path, item.site.line, item.site.text),
            item.span,
            item.call_root,
        )
        for item in keyed
    )


def _filter_resolvable_keyed(
    module: ParsedModule,
    keyed_sites: Iterable[KeyedValueSite],
    scanned_by_name: Mapping[str, ParsedModule],
) -> tuple[list[KeyedValueSite], set[ParsedModule]]:
    """Drop keyed calls whose root is provably a builtin or external library import,
    and return the minimal scanned module subset needed to resolve the remaining calls."""
    sites_list = list(keyed_sites)
    if not sites_list:
        return [], set()
    defined, by_alias, all_aliases = _module_import_bindings(module)
    kept: list[KeyedValueSite] = []
    needed_mods: set[ParsedModule] = {module}
    for item in sites_list:
        root = item.call_root
        if root is None:
            kept.append(item)
            continue
        if root in defined:
            kept.append(item)
            continue
        if root in all_aliases:
            matched_scanned = [
                scanned_by_name[target]
                for target in by_alias[root]
                if target in scanned_by_name
            ]
            if matched_scanned:
                kept.append(item)
                needed_mods.update(matched_scanned)
            continue
        if root in _BUILTIN_NAMES:
            continue
        # Local variable / parameter / enclosing scope name: keep (needs only this module + its scanned imports)
        kept.append(item)
    return kept, needed_mods


def _scoped_repository(
    seed_modules: Iterable[ParsedModule],
    scanned_by_name: Mapping[str, ParsedModule],
) -> SourceProductFlowRepository:
    """Build a `SourceProductFlowRepository` over `seed_modules` plus 1 hop of their scanned imports."""
    selected: dict[str, ParsedModule] = {m.module_name: m for m in seed_modules}
    for mod in list(selected.values()):
        _, by_alias, _ = _module_import_bindings(mod)
        for targets in by_alias.values():
            for target in targets:
                imported = scanned_by_name.get(target)
                if imported is not None:
                    selected[imported.module_name] = imported
    return SourceProductFlowRepository(tuple(selected.values()))


def string_identity_written(
    modules: Iterable[tuple[str, ParsedModule]],
    changed: frozenset[str],
    base_sources: Mapping[str, str],
) -> tuple[DiffGateFinding, ...]:
    """The three rules over `modules` (repository-relative path, parse); a site counts when its
    file is in `changed` and its line's text is absent from that file's base copy."""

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
        (module, StringIdentitySites.of(path, module))
        for path, module in all_modules
        if path in changed
    ]
    findings: list[DiffGateFinding] = [
        DeclaredNameFlattenedToText(site, name)
        for _, sites in changed_sites
        for site, name in sites.flattened.items()
        if written(site)
    ]

    unchanged_modules = [(path, module) for path, module in all_modules if path not in changed]
    written_keyed_by_changed = [
        (module, sites, [value for value in sites.keyed if written(value.site)])
        for module, sites in changed_sites
    ]
    written_keyed_by_changed = [
        entry for entry in written_keyed_by_changed if entry[2]
    ]
    written_compared_literals = frozenset(
        literal
        for _, sites in changed_sites
        for literal, site in sites.compared
        if written(site)
    )

    unchanged_facts: dict[ParsedModule, StringIdentityModuleFacts] | None = None

    if written_keyed_by_changed:
        scanned_by_name = {module.module_name: module for _, module in all_modules}
        changed_keyed_by_path: dict[str, tuple[NominalKeyedValue, ...]] = {}
        target_classes: set[str] = set()
        for module, sites, written_values in written_keyed_by_changed:
            resolvable, seed_mods = _filter_resolvable_keyed(
                module, written_values, scanned_by_name
            )
            if not resolvable:
                continue
            scoped_repo = _scoped_repository(seed_mods, scanned_by_name)
            resolved = tuple(sites.nominal_keyed_values(module, scoped_repo, resolvable))
            if resolved:
                changed_keyed_by_path[sites.path] = resolved
                target_classes.update(kv.value_class for kv in resolved)

        if target_classes:
            keys_by_class: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
            for module, sites in changed_sites:
                if not sites.keyed:
                    continue
                resolvable, seed_mods = _filter_resolvable_keyed(
                    module, sites.keyed, scanned_by_name
                )
                if not resolvable:
                    continue
                scoped_repo = _scoped_repository(seed_mods, scanned_by_name)
                for keyed in sites.nominal_keyed_values(module, scoped_repo, resolvable):
                    if keyed.value_class in target_classes:
                        keys_by_class[keyed.value_class][keyed.value.key].add(sites.path)
            unchanged_facts = _cached_module_facts(module for _, module in unchanged_modules)
            for path, module in unchanged_modules:
                facts = unchanged_facts[module]
                if not facts.keyed:
                    continue
                rebased = _rebased_keyed(path, facts.keyed)
                resolvable, seed_mods = _filter_resolvable_keyed(
                    module, rebased, scanned_by_name
                )
                if not resolvable:
                    continue
                scoped_repo = _scoped_repository(seed_mods, scanned_by_name)
                stub = StringIdentitySites(path, [], resolvable, [], {}, set())
                for keyed in stub.nominal_keyed_values(module, scoped_repo, resolvable):
                    if keyed.value_class in target_classes:
                        keys_by_class[keyed.value_class][keyed.value.key].add(path)
            for _, sites in changed_sites:
                for keyed in changed_keyed_by_path.get(sites.path, ()):
                    family = keys_by_class[keyed.value_class]
                    spread = sorted({path for paths in family.values() for path in paths})
                    if len(spread) >= 2:
                        findings.append(
                            LiteralKeyedFamily(
                                keyed.value.site,
                                keyed.value_class,
                                keyed.value.key,
                                tuple(sorted(family)),
                                tuple(spread),
                            )
                        )

    if written_compared_literals:
        returners: dict[str, set[str]] = defaultdict(set)
        for _, sites in changed_sites:
            for key in sites.returned_keys:
                if key in written_compared_literals:
                    returners[key].add(sites.path)
        candidate_unchanged = [
            (path, module)
            for path, module in unchanged_modules
            if any(literal in module.source for literal in written_compared_literals)
        ]
        if candidate_unchanged:
            if unchanged_facts is None:
                unchanged_facts = _cached_module_facts(module for _, module in candidate_unchanged)
            for path, module in candidate_unchanged:
                for key in unchanged_facts[module].returned_keys:
                    if key in written_compared_literals:
                        returners[key].add(path)
        for _, sites in changed_sites:
            findings.extend(
                ComparesReturnedKey(site, literal, tuple(sorted(returners[literal])))
                for literal, site in sites.compared
                if literal in returners and written(site)
            )

    return tuple(findings)
