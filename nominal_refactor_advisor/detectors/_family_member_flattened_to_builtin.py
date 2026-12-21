"""Detector for a family member's value coerced to a builtin that merges distinct members.

`CheckpointingMode` members declare `value: ClassVar[str | bool]`: `UnslothCheckpointing` is
`"unsloth"`, `TorchCheckpointing` is `True`. A consumer that applies `bool(mode.value)`
gets `True` for both, so it installs plain GPU checkpointing for the member whose contract
says CPU offload. The family declares two members; the consumer sees one."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.restated_fact_observations import (
    ModuleBuiltSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

Literal = bool | int | float | str | None

_COERCIONS: dict[str, type] = {"bool": bool, "int": int, "float": float, "str": str}


def _class_leaf(annotation: ast.expr | None) -> str:
    """The class an annotation names: `type[X]`, `X`, `X | None` and `"X"` all name X."""

    match annotation:
        case ast.Subscript(value=ast.Name(id="type") | ast.Attribute(attr="type"), slice=inner):
            return _class_leaf(inner)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return _class_leaf(left) or _class_leaf(right)
        case ast.Constant(value=None):
            return ""
        case ast.Constant(value=str(text)):
            try:
                return _class_leaf(ast.parse(text, mode="eval").body)
            except SyntaxError:
                return ""
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=attr):
            return attr
    return ""


@dataclass(frozen=True)
class Scalar:
    """A scalar a class body binds to an attribute."""

    value: Literal


def _scalar(node: ast.expr | None) -> Scalar | None:
    match node:
        case ast.Constant(value=bool() | int() | float() | str() | None as value):
            return Scalar(value)
    return None


def _classvar_kinds(annotation: ast.expr) -> tuple[str, ...]:
    """The builtin kinds a `ClassVar[A | B]` annotation admits, or none for any other annotation."""

    match annotation:
        case ast.Subscript(value=ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar"), slice=inner):
            return tuple(sorted({kind for kind in _union_names(inner) if kind in _COERCIONS}))
    return ()


def _union_names(node: ast.expr) -> Iterator[str]:
    match node:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            yield from _union_names(left)
            yield from _union_names(right)
        case ast.Name(id=name):
            yield name


@dataclass(frozen=True)
class FamilyAttributeSite(DetailNamedSite, RestatingSite):
    """A class body that declares attribute `name` for its family."""

    class_symbol: str


@dataclass(frozen=True)
class FamilyLiteralSite(FamilyAttributeSite):
    """A class body that binds `name` to a scalar."""

    value: Literal


@dataclass(frozen=True)
class FamilyKindsSite(FamilyAttributeSite):
    """A class body that annotates `name` as `ClassVar` of a union of builtin kinds."""

    kinds: tuple[str, ...]


@dataclass(frozen=True)
class TypedFieldSite(DetailNamedSite, RestatingSite):
    """A class body that annotates attribute `name` as holding class `class_leaf` or its type."""

    class_leaf: str


@dataclass(frozen=True)
class CoercionSite(RestatingSite):
    """`builtin(receiver.attr)`, or `receiver.attr` tested for truth, with what the receiver is.

    The receiver is a parameter annotated with a class (`receiver_class`) or a value read
    from an attribute (`receiver_field`); any other receiver is not collected."""

    builtin: str
    attr: str
    receiver_class: str
    receiver_field: str


@dataclass(frozen=True)
class FlatteningModule(RestatingSiteModule):
    """Family literals and kinds, typed fields and builtin coercions from one module."""

    sites: tuple[FamilyLiteralSite, ...]
    kinds: tuple[FamilyKindsSite, ...]
    fields: tuple[TypedFieldSite, ...]
    coercions: tuple[CoercionSite, ...]


class _FunctionScope:
    """What a function body knows about its names: parameter classes and attribute reads."""

    def __init__(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        arguments = function.args
        self.parameters = {
            argument.arg: leaf
            for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
            if (leaf := _class_leaf(argument.annotation))
        }
        self.reads: dict[str, str] = {}
        for node in ast.walk(function):
            match node:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Attribute(attr=field)):
                    self.reads[name] = field
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation) if _class_leaf(annotation):
                    self.parameters[name] = _class_leaf(annotation)

    def receiver(self, node: ast.expr) -> tuple[str, str] | None:
        match node:
            case ast.Name(id=name) if name in self.parameters:
                return (self.parameters[name], "")
            case ast.Name(id=name) if name in self.reads:
                return ("", self.reads[name])
            case ast.Attribute(attr=field):
                return ("", field)
        return None


class _ModuleProjection:
    """One module's walk, accumulating its family attributes, typed fields and coercions."""

    def __init__(
        self, parsed_module: ParsedModule, *, collect_coercions: bool = True
    ) -> None:
        self.parsed_module = parsed_module
        self.collect_coercions = collect_coercions
        self.literals: list[FamilyLiteralSite] = []
        self.kinds: list[FamilyKindsSite] = []
        self.fields: list[TypedFieldSite] = []
        self.coercions: list[CoercionSite] = []
        self.walk(parsed_module.module.body, ())

    def module(self) -> FlatteningModule:
        return FlatteningModule(
            module_name=self.parsed_module.module_name,
            sites=tuple(self.literals),
            kinds=tuple(self.kinds),
            fields=tuple(self.fields),
            coercions=tuple(self.coercions),
        )

    def symbol(self, qualname: tuple[str, ...]) -> str:
        return f"{self.parsed_module.module_name}.{'.'.join(qualname)}"

    def walk(self, body: Sequence[ast.stmt], qualname: tuple[str, ...]) -> None:
        for statement in body:
            match statement:
                case ast.ClassDef(name=name, body=class_body):
                    self.class_body(class_body, (*qualname, name))
                    self.walk(class_body, (*qualname, name))
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    if self.collect_coercions:
                        self.function(statement, (*qualname, name))

    def class_body(self, body: Sequence[ast.stmt], qualname: tuple[str, ...]) -> None:
        class_symbol = self.symbol(qualname)
        file_path = self.parsed_module.file_path
        for statement in body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=value) if (scalar := _scalar(value)):
                    self.literals.append(FamilyLiteralSite(
                        file_path, statement.lineno, f"{class_symbol}.{name}",
                        class_symbol, (name,), class_symbol, scalar.value,
                    ))
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=value):
                    location = (file_path, statement.lineno, f"{class_symbol}.{name}", class_symbol, (name,))
                    match (_scalar(value), _classvar_kinds(annotation)):
                        case (None, ()):
                            if leaf := _class_leaf(annotation):
                                self.fields.append(TypedFieldSite(*location, leaf))
                        case (scalar, kinds):
                            if scalar is not None:
                                self.literals.append(FamilyLiteralSite(*location, class_symbol, scalar.value))
                            if kinds:
                                self.kinds.append(FamilyKindsSite(*location, class_symbol, kinds))

    def function(self, function: ast.FunctionDef | ast.AsyncFunctionDef, qualname: tuple[str, ...]) -> None:
        scope = _FunctionScope(function)
        symbol = self.symbol(qualname)

        def coerced(builtin: str, node: ast.expr) -> None:
            match node:
                case ast.Attribute(value=receiver, attr=attr):
                    resolved = scope.receiver(receiver)
                    if resolved is not None:
                        self.coercions.append(CoercionSite(
                            self.parsed_module.file_path, node.lineno, symbol, symbol,
                            (builtin, attr), builtin, attr, *resolved,
                        ))

        for node in ast.walk(function):
            match node:
                case ast.Call(func=ast.Name(id=builtin), args=[argument]) if builtin in _COERCIONS:
                    coerced(builtin, argument)
                case ast.If(test=test) | ast.While(test=test) | ast.IfExp(test=test) | ast.Assert(test=test):
                    coerced("bool", test)
                case ast.UnaryOp(op=ast.Not(), operand=operand):
                    coerced("bool", operand)
                case ast.BoolOp(values=operands):
                    for operand in operands:
                        coerced("bool", operand)


class FlatteningProjectionFamily(ModuleBuiltSiteFamily[FlatteningModule]):
    """Per-module projection of family literals, typed attributes and builtin coercions."""

    item_type = FlatteningModule
    focused_report_local_only = False

    @classmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[RestatingSite, ...]
    ) -> FlatteningModule:
        del sites
        return _ModuleProjection(parsed_module).module()



@dataclass(frozen=True)
class CollapsedMembers:
    """Members of one family whose distinct values one builtin maps to one value."""

    site: CoercionSite
    root: str
    result: Literal
    members: tuple[FamilyLiteralSite, ...]


def _has_coercion_collision(sites: Sequence[FamilyLiteralSite]) -> bool:
    """Whether any builtin coercion maps two distinct literal types in `sites` to the same value."""
    if len({type(site.value) for site in sites}) <= 1:
        return False
    for coercion_fn in _COERCIONS.values():
        buckets: dict[tuple[type, Literal], set[type]] = defaultdict(set)
        for member in sites:
            try:
                result = coercion_fn(member.value)
            except (TypeError, ValueError):
                continue
            buckets[(type(result), result)].add(type(member.value))
        if any(len(types) > 1 for types in buckets.values()):
            return True
    return False


def _mro_owned_sites(
    class_index: CompactClassFamilyIndex,
    literals: dict[tuple[str, str], FamilyLiteralSite],
    candidates: Sequence[FamilyLiteralSite],
    attr: str,
) -> Iterator[FamilyLiteralSite]:
    """Filter candidate sites to those whose MRO lookup binds the member itself.

    Every caller tests for >= 2 distinct scalar value types across members;
    a subset of a single-type candidate set cannot have >= 2 types, so skip
    MRO construction completely when all candidates share one scalar type.
    """
    if not _has_coercion_collision(candidates):
        return
    authority = class_index.declared_mro_authority
    for site in candidates:
        member = site.class_symbol
        for owner in authority.lookup_prefix(member):
            owner_site = literals.get((owner.symbol, attr))
            if owner_site is not None:
                if owner.symbol == member:
                    yield owner_site
                break


def _member_values(
    class_index: CompactClassFamilyIndex,
    literals: dict[tuple[str, str], FamilyLiteralSite],
    root: str,
    attr: str,
) -> Iterator[FamilyLiteralSite]:
    """Each concrete member's literal for `attr`, the nearest one its MRO binds."""

    candidates = [
        site
        for member in (root, *class_index.descendant_symbols(root))
        if (site := literals.get((member, attr))) is not None
    ]
    yield from _mro_owned_sites(class_index, literals, candidates, attr)


def _collapses(
    class_index: CompactClassFamilyIndex,
    modules: Sequence[FlatteningModule],
    *,
    coercion_modules: Sequence[FlatteningModule] | None = None,
) -> Iterator[CollapsedMembers]:
    active_coercion_modules = modules if coercion_modules is None else coercion_modules
    active_attrs = frozenset(
        coercion.attr for module in active_coercion_modules for coercion in module.coercions
    )
    if not active_attrs:
        return
    literals_by_attr: dict[str, list[FamilyLiteralSite]] = defaultdict(list)
    for module in modules:
        for site in module.sites:
            if site.name in active_attrs:
                literals_by_attr[site.name].append(site)
    colliding_active_attrs = frozenset(
        attr for attr, sites in literals_by_attr.items() if _has_coercion_collision(sites)
    )
    if not colliding_active_attrs:
        return
    literals = {
        (site.class_symbol, site.name): site
        for attr in colliding_active_attrs
        for site in literals_by_attr[attr]
    }
    declared_by_attr: dict[str, set[str]] = defaultdict(set)
    for class_symbol, attr in literals:
        declared_by_attr[attr].add(class_symbol)
    for module in modules:
        for kind_site in module.kinds:
            if kind_site.name in colliding_active_attrs:
                declared_by_attr[kind_site.name].add(kind_site.class_symbol)
    authority = class_index.declared_mro_authority
    roots: dict[str, list[str]] = defaultdict(list)
    for attr in sorted(colliding_active_attrs):
        attr_symbols = declared_by_attr[attr]
        for class_symbol in sorted(attr_symbols):
            if class_symbol not in class_index.classes_by_symbol:
                continue
            ancestors = class_index.ancestor_symbols(class_symbol)
            if ancestors and any(anc in attr_symbols for anc in ancestors):
                inherited = any(
                    ancestor.symbol in attr_symbols
                    for ancestor in authority.lookup_prefix(class_symbol)[1:]
                )
            else:
                inherited = False
            if not inherited:
                roots[attr].append(class_symbol)
    symbols_by_leaf: dict[str, set[str]] = defaultdict(set)
    for symbol in class_index.classes_by_symbol:
        symbols_by_leaf[symbol.rpartition(".")[2]].add(symbol)
    active_fields = frozenset(
        coercion.receiver_field
        for module in active_coercion_modules
        for coercion in module.coercions
        if not coercion.receiver_class and coercion.receiver_field
    )
    field_classes: dict[str, set[str]] = defaultdict(set)
    if active_fields:
        for module in modules:
            for field in module.fields:
                if field.name in active_fields:
                    field_classes[field.name] |= symbols_by_leaf.get(field.class_leaf, set())

    family_by_root: dict[str, frozenset[str]] = {}
    member_values_by_root_attr: dict[tuple[str, str], tuple[FamilyLiteralSite, ...]] = {}
    for module in active_coercion_modules:
        for coercion in module.coercions:
            receivers = (
                symbols_by_leaf.get(coercion.receiver_class, set())
                if coercion.receiver_class
                else field_classes.get(coercion.receiver_field, set())
            )
            for root in roots.get(coercion.attr, ()):
                family = family_by_root.get(root)
                if family is None:
                    family = frozenset((root, *class_index.descendant_symbols(root)))
                    family_by_root[root] = family
                if not receivers & family:
                    continue
                cache_key = (root, coercion.attr)
                cached_members = member_values_by_root_attr.get(cache_key)
                if cached_members is None:
                    resolved_members = tuple(
                        _member_values(class_index, literals, root, coercion.attr)
                    )
                    cached_members = (
                        resolved_members
                        if len({type(member.value) for member in resolved_members}) > 1
                        else ()
                    )
                    member_values_by_root_attr[cache_key] = cached_members
                if not cached_members:
                    continue
                buckets: dict[tuple[type, Literal], list[FamilyLiteralSite]] = defaultdict(list)
                for member in cached_members:
                    try:
                        result = _COERCIONS[coercion.builtin](member.value)
                    except (TypeError, ValueError):
                        continue
                    buckets[(type(result), result)].append(member)
                for (_, result), members in sorted(buckets.items(), key=lambda item: repr(item[0])):
                    if len({type(member.value) for member in members}) > 1:
                        yield CollapsedMembers(coercion, root, result, tuple(members))


class FamilyMemberFlattenedToBuiltinDetector(CompactClassIndexMultiProjectionDetector):
    """Detect a builtin coercion of a family attribute that merges members of different kinds."""

    detector_id = "family_member_flattened_to_builtin"
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_flattening = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                FlatteningProjectionFamily, ()
            )
            if isinstance(item, FlatteningModule)
        )
        target_coercions = tuple(c for mod in target_flattening for c in mod.coercions)
        target_literals = tuple(s for mod in target_flattening for s in mod.sites)
        if not target_coercions and not target_literals:
            return {}

        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        target_mods = scope_context.target_module_names
        sources_by_mod = scope_context.sources_by_mod

        req_mods: set[str] = set(target_mods)
        has_any_candidate = bool(target_coercions)

        # Case A: target coercions need class bodies declaring their attr or receiver_field.
        needed_class_tokens: set[str] = {
            coercion.attr for coercion in target_coercions
        } | {
            coercion.receiver_field
            for coercion in target_coercions
            if not coercion.receiver_class and coercion.receiver_field
        }

        # Case B: target literals on a class that belongs to a >=2-member family.
        field_leaf_tokens: set[str] = set()
        if target_literals:
            target_literals_by_key = {
                (lit.class_symbol, lit.name): lit for lit in target_literals
            }
            live_literals: list[FamilyLiteralSite] = []
            live_family_symbols: set[str] = set()
            for lit in target_literals:
                if lit.class_symbol not in classes:
                    continue
                ancs = [
                    anc
                    for anc in class_index.ancestor_symbols(lit.class_symbol)
                    if anc in classes
                ]
                if not ancs and not class_index.descendant_symbols(lit.class_symbol):
                    continue
                lit_roots = {lit.class_symbol, *ancs}
                lit_family: set[str] = set(lit_roots)
                for root in lit_roots:
                    lit_family.update(class_index.descendant_symbols(root))
                lit_family_mods = scope_context.module_names_for_symbols(lit_family)
                if lit_family_mods <= target_mods:
                    # Complete family already present in target_flattening: verify collapse now.
                    collapses_locally = False
                    for root in lit_roots:
                        member_sites = tuple(
                            _member_values(
                                class_index, target_literals_by_key, root, lit.name
                            )
                        )
                        if len({type(member.value) for member in member_sites}) <= 1:
                            continue
                        for coercion_fn in _COERCIONS.values():
                            buckets: dict[tuple[type, Literal], set[type]] = defaultdict(
                                set
                            )
                            for member in member_sites:
                                try:
                                    result = coercion_fn(member.value)
                                except (TypeError, ValueError):
                                    continue
                                buckets[(type(result), result)].add(type(member.value))
                            if any(len(types) > 1 for types in buckets.values()):
                                collapses_locally = True
                                break
                        if collapses_locally:
                            break
                    if not collapses_locally:
                        continue
                live_literals.append(lit)
                live_family_symbols.update(lit_family)

            if live_literals:
                lit_dot_tokens = tuple(
                    f".{attr}" for attr in {lit.name for lit in live_literals}
                )
                coercion_candidate_mods = {
                    mod_name
                    for mod_name, source in sources_by_mod.items()
                    if mod_name not in target_mods
                    and any(token in source for token in lit_dot_tokens)
                }
                if coercion_candidate_mods:
                    has_any_candidate = True
                    req_mods.update(coercion_candidate_mods)
                    req_mods.update(
                        scope_context.module_names_for_symbols(live_family_symbols)
                    )
                    # Every TypedFieldSite resolving a non-target coercion's receiver_field
                    # into this family must mention a class leaf in live_family_symbols.
                    field_leaf_tokens.update(
                        sym.rpartition(".")[2] for sym in live_family_symbols
                    )

        if not has_any_candidate:
            return {}

        if needed_class_tokens:
            attr_pattern = re.compile(
                r"(?:(?<=[ \t])|class\b[^\n]*:\s*)(?:"
                + "|".join(re.escape(tok) for tok in sorted(needed_class_tokens))
                + r")\s*[:=]"
            )
            ident_needed = [tok for tok in needed_class_tokens if tok.isidentifier()]
            cand_mods = (
                scope_context.modules_mentioning_identifiers(ident_needed)
                if len(ident_needed) == len(needed_class_tokens)
                else sources_by_mod.keys()
            )
            for mod_name in cand_mods:
                if mod_name in req_mods:
                    continue
                source = sources_by_mod[mod_name]
                if "class " in source and attr_pattern.search(source) is not None:
                    req_mods.add(mod_name)

        if field_leaf_tokens:
            ident_leaves = [tok for tok in field_leaf_tokens if tok.isidentifier()]
            if len(ident_leaves) == len(field_leaf_tokens):
                for mod_name in scope_context.modules_mentioning_identifiers(ident_leaves):
                    if mod_name in req_mods:
                        continue
                    source = sources_by_mod[mod_name]
                    if "class " in source and ":" in source:
                        req_mods.add(mod_name)
            else:
                leaf_pattern = re.compile(
                    r"\b(?:"
                    + "|".join(re.escape(tok) for tok in sorted(field_leaf_tokens))
                    + r")\b"
                )
                for mod_name, source in sources_by_mod.items():
                    if (
                        mod_name not in req_mods
                        and "class " in source
                        and ":" in source
                        and leaf_pattern.search(source) is not None
                    ):
                        req_mods.add(mod_name)

        return {FlatteningProjectionFamily: frozenset(req_mods)}
    module_projection_families = (
        FlatteningProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.FAMILY_MEMBER_FLATTENED_TO_BUILTIN,
        "Family members merged by a builtin coercion of their value (BOUND-8)",
        "Members of one family bind an attribute to values of different kinds, and a consumer "
        "passes it through `bool()`, `int()`, `str()`, `float()` or a truth test that maps two "
        "of them to one result, so the consumer runs the same path for members the family "
        "declares distinct.",
        "ask the member what the consumer needs, as a property or method each member answers, "
        "instead of coercing its value; the value stays the wire spelling",
        "consumer reading a family attribute through a builtin coercion that merges members",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_collapses(
        self, collapses: Iterator[CollapsedMembers]
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for collapse in collapses:
            spelled = ", ".join(
                f"`{member.class_symbol.rpartition('.')[2]}` ({member.value!r})"
                for member in collapse.members
            )
            findings.append(self.build_finding(
                f"`{collapse.site.builtin}(….{collapse.site.attr})` in `{collapse.site.symbol}` maps "
                f"{spelled} to {collapse.result!r}: the consumer cannot tell apart members "
                f"that `{collapse.root}` declares distinct.",
                (collapse.site.location, *(member.location for member in collapse.members)),
            ))
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        modules = FlatteningProjectionFamily.modules_in(projections_by_family)
        return self._findings_from_collapses(_collapses(class_index, modules))

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_flattening = tuple(
            item
            for module in target_modules
            for item in collect_family_items(module, FlatteningProjectionFamily)
        )
        target_coercions = tuple(
            c for mod in target_flattening for c in mod.coercions
        )
        target_literals = tuple(
            s for mod in target_flattening for s in mod.sites
        )
        if not target_coercions and not target_literals:
            return []

        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        classes = class_index.classes_by_symbol
        target_paths = frozenset(m.file_path for m in target_modules)

        # Case B precheck: only collect non-target coercions if a target literal's
        # family (including siblings under shared scanned ancestors) actually collapses
        # two distinct scalar types under some builtin.
        collapsing_attrs: set[str] = set()

        if target_literals:
            target_literal_attrs = frozenset(lit.name for lit in target_literals)
            candidate_roots: set[str] = set()
            for lit in target_literals:
                if lit.class_symbol in classes:
                    candidate_roots.add(lit.class_symbol)
                for anc in class_index.ancestor_symbols(lit.class_symbol):
                    if anc in classes:
                        candidate_roots.add(anc)
            lineage_paths: set[str] = set(target_paths)
            for root in candidate_roots:
                indexed_root = classes.get(root)
                if indexed_root is not None:
                    lineage_paths.add(indexed_root.file_path)
                for desc in class_index.descendant_symbols(root):
                    indexed_desc = classes.get(desc)
                    if indexed_desc is not None:
                        lineage_paths.add(indexed_desc.file_path)
            lineage_literals: dict[tuple[str, str], FamilyLiteralSite] = {}
            for mod in target_flattening:
                for site in mod.sites:
                    lineage_literals[(site.class_symbol, site.name)] = site
            non_target_lineage_paths = lineage_paths - target_paths
            lineage_mods = tuple(
                module
                for module in modules.modules
                if module.file_path in non_target_lineage_paths
                and "class " in module.source
            )
            if lineage_mods:
                with suspend_cyclic_gc():
                    CollectedFamilyCacheContext.preload_family_batches(
                        lineage_mods, FlatteningProjectionFamily
                    )
                    for module in lineage_mods:
                        for mod_proj in collect_family_items(
                            module, FlatteningProjectionFamily
                        ):
                            for site in mod_proj.sites:
                                lineage_literals[(site.class_symbol, site.name)] = site
            sites_by_symbol: dict[str, list[FamilyLiteralSite]] = defaultdict(list)
            for site in lineage_literals.values():
                if site.name in target_literal_attrs:
                    sites_by_symbol[site.class_symbol].append(site)
            with suspend_cyclic_gc():
                for root in candidate_roots:
                    sites_by_attr: dict[str, list[FamilyLiteralSite]] = defaultdict(list)
                    for member in (root, *class_index.descendant_symbols(root)):
                        member_lit_sites = sites_by_symbol.get(member)
                        if not member_lit_sites:
                            continue
                        for site in member_lit_sites:
                            if site.name not in collapsing_attrs:
                                sites_by_attr[site.name].append(site)
                    for attr, raw_sites in sites_by_attr.items():
                        if attr in collapsing_attrs:
                            continue
                        if not _has_coercion_collision(raw_sites):
                            continue
                        member_sites = tuple(
                            _mro_owned_sites(class_index, lineage_literals, raw_sites, attr)
                        )
                        if _has_coercion_collision(member_sites):
                            collapsing_attrs.add(attr)

        if not target_coercions and not collapsing_attrs:
            return []

        # Collect coercions first for target modules and non-target modules with
        # attribute-access syntax for collapsing_attrs (`.attr`), then collect
        # class-body-only facts only for non-target modules mentioning active attrs/fields.
        class_modules_list: list[FlatteningModule] = list(target_flattening)
        coercion_modules_list: list[FlatteningModule] = list(target_flattening)
        coercion_paths: set[str] = set(target_paths)
        collapsing_dot_tokens = tuple(f".{attr}" for attr in collapsing_attrs)
        with suspend_cyclic_gc():
            if collapsing_dot_tokens:
                coercion_candidates = tuple(
                    module
                    for module in modules.modules
                    if module.file_path not in target_paths
                    and any(tok in module.source for tok in collapsing_dot_tokens)
                )
                if coercion_candidates:
                    CollectedFamilyCacheContext.preload_family_batches(
                        coercion_candidates, FlatteningProjectionFamily
                    )
                    for module in coercion_candidates:
                        full_items = collect_family_items(
                            module, FlatteningProjectionFamily
                        )
                        class_modules_list.extend(full_items)
                        coercion_modules_list.extend(full_items)
                        coercion_paths.add(module.file_path)
            needed_class_tokens = tuple(
                {
                    coercion.attr
                    for mod in coercion_modules_list
                    for coercion in mod.coercions
                }
                | {
                    coercion.receiver_field
                    for mod in coercion_modules_list
                    for coercion in mod.coercions
                    if not coercion.receiver_class and coercion.receiver_field
                }
            )
            if needed_class_tokens:
                class_candidates = tuple(
                    module
                    for module in modules.modules
                    if module.file_path not in coercion_paths
                    and "class " in module.source
                    and any(tok in module.source for tok in needed_class_tokens)
                )
                if class_candidates:
                    CollectedFamilyCacheContext.preload_family_batches(
                        class_candidates, FlatteningProjectionFamily
                    )
                    for module in class_candidates:
                        class_modules_list.extend(
                            collect_family_items(module, FlatteningProjectionFamily)
                        )

        findings = [
            finding
            for finding in self._findings_from_collapses(
                _collapses(
                    class_index,
                    class_modules_list,
                    coercion_modules=coercion_modules_list,
                )
            )
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]
        return self._normalize_findings(findings, config)
