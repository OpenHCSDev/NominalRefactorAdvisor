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
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.product_flow_authority import SourceProductFlowRepository
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

DECLARED_NAME_ATTRIBUTES = frozenset({"declared_name", "family_name"})
"""Attributes that answer a declaration's own identity name."""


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
        for target in node.targets:
            for key in _SubscriptKey.of(target):
                self.keyed.append(
                    KeyedValueSite(key, self.site(node), SourceByteSpan.require_node(node.value))
                )
        self.generic_visit(node)

    def nominal_keyed_values(
        self, module: ParsedModule, repository: SourceProductFlowRepository
    ) -> Iterator[NominalKeyedValue]:
        """Join exact RHS calls to the existing lexical callee/return authority.

        Unresolved targets and returns supply no nominal-instance proof; they
        never become a family merely because their spelling starts uppercase.
        """
        if not self.keyed:
            return
        by_span: dict[SourceByteSpan, list[KeyedValueSite]] = defaultdict(list)
        for value in self.keyed:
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
    has_written_keyed = any(
        written(value.site) for _, sites in changed_sites for value in sites.keyed
    )
    written_compared_literals = frozenset(
        literal
        for _, sites in changed_sites
        for literal, site in sites.compared
        if written(site)
    )

    if not has_written_keyed:
        findings: list[DiffGateFinding] = [
            DeclaredNameFlattenedToText(site, name)
            for _, sites in changed_sites
            for site, name in sites.flattened.items()
            if written(site)
        ]
        if not written_compared_literals:
            return tuple(findings)
        returners: dict[str, set[str]] = defaultdict(set)
        for _, sites in changed_sites:
            for key in sites.returned_keys:
                if key in written_compared_literals:
                    returners[key].add(sites.path)
        for path, module in all_modules:
            if path in changed:
                continue
            source = module.source
            if not any(literal in source for literal in written_compared_literals):
                continue
            for key in StringIdentitySites.of(path, module).returned_keys:
                if key in written_compared_literals:
                    returners[key].add(path)
        for _, sites in changed_sites:
            findings.extend(
                ComparesReturnedKey(site, literal, tuple(sorted(returners[literal])))
                for literal, site in sites.compared
                if literal in returners and written(site)
            )
        return tuple(findings)

    changed_by_path = {sites.path: (module, sites) for module, sites in changed_sites}
    parsed_sites = [
        changed_by_path[path]
        if path in changed_by_path
        else (module, StringIdentitySites.of(path, module))
        for path, module in all_modules
    ]
    repository = SourceProductFlowRepository(tuple(module for module, _ in parsed_sites))
    keyed_by_path = {
        sites.path: tuple(sites.nominal_keyed_values(module, repository))
        for module, sites in parsed_sites
    }
    all_sites = [site_record for _, site_record in parsed_sites]
    keys_by_class: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    returners = defaultdict(set)
    for site_record in all_sites:
        for keyed in keyed_by_path[site_record.path]:
            keys_by_class[keyed.value_class][keyed.value.key].add(keyed.value.site.path)
        for key in site_record.returned_keys:
            returners[key].add(site_record.path)
    findings = []
    for site_record in all_sites:
        findings.extend(
            DeclaredNameFlattenedToText(site, name)
            for site, name in site_record.flattened.items()
            if written(site)
        )
        for keyed in keyed_by_path[site_record.path]:
            family = keys_by_class[keyed.value_class]
            spread = sorted({path for paths in family.values() for path in paths})
            if len(spread) >= 2 and written(keyed.value.site):
                findings.append(
                    LiteralKeyedFamily(
                        keyed.value.site, keyed.value_class, keyed.value.key,
                        tuple(sorted(family)), tuple(spread),
                    )
                )
        findings.extend(
            ComparesReturnedKey(site, literal, tuple(sorted(returners[literal])))
            for literal, site in site_record.compared
            if literal in returners and written(site)
        )
    return tuple(findings)
