"""Detector for repeated consumer raw-extraction + dict-assembly boilerplate (IMPL-12 / BOUND-2).

When three or more consumer functions across multiple modules outside an owned class family
extract values through the same zero-argument method on that family (e.g. ``obj.parameters()``)
and hand-assemble dictionaries sharing the same multi-key string schema (e.g.
``{"params": ..., "lr": ..., "weight_decay": ...}``), the consumers are restating an
assembly contract that belongs on one method of the owning family (Paper1 Thm 4.6 / IMPL-12).
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    PythonSourcePathPolicy,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    NonNestedScopeVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.probe_owner import ProbeOwner, ProbeOwnerResolver
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
    imported_module_names,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression

_ZERO_ARG_PUBLIC_METHOD_CALL_RE = re.compile(r"\.\s*[A-Za-z]\w*\s*\(\s*\)")
_COLLECTION_WRAPPERS = frozenset({"list", "tuple", "set", "frozenset"})
_MUTATING_COLLECTION_METHODS = frozenset({"append", "extend"})
_GENERIC_EXTRACTION_METHODS = frozenset(
    {
        "copy",
        "keys",
        "values",
        "items",
        "get",
        "pop",
        "to",
        "cpu",
        "cuda",
        "detach",
        "float",
        "int",
        "bool",
        "str",
        "strip",
        "lower",
        "upper",
        "split",
        "join",
        "format",
        "encode",
        "decode",
    }
)
_STDLIB_NON_EXTRACTION_BASES = frozenset(
    {
        "object",
        "ABC",
        "Protocol",
        "Generic",
        "Enum",
        "StrEnum",
        "IntEnum",
        "Flag",
        "IntFlag",
        "Exception",
        "BaseException",
        "ValueError",
        "RuntimeError",
        "TypeError",
        "KeyError",
        "LookupError",
        "NamedTuple",
        "TypedDict",
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
    }
)
_MIN_CONSUMER_FUNCTIONS = 3
_MIN_CONSUMER_MODULES = 2
_MIN_SCHEMA_KEYS = 2


@dataclass(frozen=True)
class ConsumerDictAssemblySite(RestatingSite):
    """One consumer dict literal assembling an extracted method result under a fixed key schema.

    ``group`` carries the extracted zero-argument method name and ``detail`` carries the sorted
    dictionary key schema.
    """

    enclosing_class_symbol: str
    owners: tuple[ProbeOwner, ...]
    target_key: str


@dataclass(frozen=True)
class ConsumerDictAssemblyModule(RestatingSiteModule):
    """All consumer dict-assembly sites collected from one parsed module."""

    sites: tuple[ConsumerDictAssemblySite, ...]


class _ReceiverChainVisitor(ShallowAstNodeProbe):
    """Inspect a receiver expression: simple Name/Attribute chain, root name, and attr steps."""

    def __init__(self) -> None:
        self.is_simple: bool = False
        self.root_name: str = ""
        self.attr_steps: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.is_simple = True
        self.root_name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        inner = _ReceiverChainVisitor()
        inner.visit(node.value)
        if inner.is_simple:
            self.is_simple = True
            self.root_name = inner.root_name
            self.attr_steps = [*inner.attr_steps, node.attr]


class _AttrCalleeVisitor(ShallowAstNodeProbe):
    """Extract ``(value, attr)`` from an ``ast.Attribute`` callee."""

    def __init__(self) -> None:
        self._matched: tuple[ast.expr, str] | None = None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._matched = (node.value, node.attr)

    @classmethod
    def extract(cls, node: ast.AST) -> tuple[ast.expr, str] | None:
        visitor = cls()
        visitor.visit(node)
        return visitor._matched


class _BareNameVisitor(ShallowAstNodeProbe):
    """Extract ``id`` from an ``ast.Name`` expression."""

    def __init__(self) -> None:
        self._name: str = ""

    def visit_Name(self, node: ast.Name) -> None:
        self._name = node.id

    @classmethod
    def extract(cls, node: ast.AST) -> str:
        visitor = cls()
        visitor.visit(node)
        return visitor._name


class _StarredValueVisitor(ShallowAstNodeProbe):
    """Extract ``value`` from an ``ast.Starred`` expression."""

    def __init__(self) -> None:
        self._value: ast.expr | None = None

    def visit_Starred(self, node: ast.Starred) -> None:
        self._value = node.value

    @classmethod
    def extract(cls, node: ast.AST) -> ast.expr | None:
        visitor = cls()
        visitor.visit(node)
        return visitor._value


class _RawMethodCallExtractor(ShallowAstNodeProbe):
    """Match a zero-arg receiver method call ``recv.m()`` (directly or wrapped in list/tuple/ifexp)."""

    def __init__(self, imported: frozenset[str], self_param: str) -> None:
        self._imported = imported
        self._self_param = self_param
        self._extraction: tuple[ast.expr, str] | None = None

    @classmethod
    def extract(
        cls, expr: ast.AST, imported: frozenset[str], self_param: str
    ) -> tuple[ast.expr, str] | None:
        visitor = cls(imported, self_param)
        visitor.visit(expr)
        return visitor._extraction

    def visit_Call(self, node: ast.Call) -> None:
        if not node.args and not node.keywords:
            matched = _AttrCalleeVisitor.extract(node.func)
            if matched is not None:
                receiver, method_name = matched
                if (
                    not method_name.startswith("_")
                    and method_name not in _GENERIC_EXTRACTION_METHODS
                ):
                    chain = _ReceiverChainVisitor()
                    chain.visit(receiver)
                    if (
                        chain.is_simple
                        and chain.root_name not in self._imported
                        and not (
                            self._self_param
                            and chain.root_name == self._self_param
                            and not chain.attr_steps
                        )
                    ):
                        self._extraction = (receiver, method_name)
                        return
        if len(node.args) == 1 and not node.keywords:
            if _BareNameVisitor.extract(node.func) in _COLLECTION_WRAPPERS:
                self.visit(node.args[0])

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.body)
        if self._extraction is None:
            self.visit(node.orelse)

    def _visit_sequence_elts(self, elements: list[ast.expr]) -> None:
        for element in elements:
            starred = _StarredValueVisitor.extract(element)
            if starred is not None:
                self.visit(starred)
                if self._extraction is not None:
                    return

    def visit_List(self, node: ast.List) -> None:
        self._visit_sequence_elts(node.elts)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._visit_sequence_elts(node.elts)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        if len(node.generators) == 1:
            self.visit(node.generators[0].iter)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        if len(node.generators) == 1:
            self.visit(node.generators[0].iter)


class _BindingTargetKeyVisitor(ShallowAstNodeProbe):
    """Identify a local variable ``name`` or ``self.<attr>`` binding target."""

    def __init__(self, self_param: str) -> None:
        self._self_param = self_param
        self._key: str = ""
        self._self_attr: str = ""

    def visit_Name(self, node: ast.Name) -> None:
        self._key = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self._self_param and _BareNameVisitor.extract(node.value) == self._self_param:
            self._key = f"{self._self_param}.{node.attr}"
            self._self_attr = node.attr

    @classmethod
    def extract(cls, node: ast.AST, self_param: str) -> tuple[str, str]:
        visitor = cls(self_param)
        visitor.visit(node)
        return visitor._key, visitor._self_attr


class _FunctionHasSchemaDictProbe(NonNestedScopeVisitor):
    """Fast precheck: True iff a function body contains a >=2-string-key Dict literal."""

    def __init__(self) -> None:
        self.found = False

    def visit_Dict(self, node: ast.Dict) -> None:
        if self.found:
            return
        if len(node.keys) >= _MIN_SCHEMA_KEYS:
            key_strings: set[str] = set()
            valid = True
            for key_node in node.keys:
                if key_node is None:
                    valid = False
                    break
                if isinstance(key_node, ast.Constant):
                    key_text = (
                        key_node.value
                        if isinstance(key_node.value, str)
                        else None
                    )
                else:
                    key_text = CompactValueExpression.project(key_node).constant_string
                if not key_text:
                    valid = False
                    break
                key_strings.add(key_text)
            if valid and len(key_strings) >= _MIN_SCHEMA_KEYS:
                self.found = True
                return
        self.generic_visit(node)


class _FunctionDictAssemblyVisitor(ast.NodeVisitor):
    """Scan one function body (without entering nested defs/classes) for raw-extraction dict assembly."""

    def __init__(
        self,
        parsed_module: ParsedModule,
        resolver_factory: Callable[[], ProbeOwnerResolver],
        imported: frozenset[str],
        symbol: str,
        enclosing_class_symbol: str,
        self_param: str,
    ) -> None:
        self._parsed_module = parsed_module
        self._resolver_factory = resolver_factory
        self._imported = imported
        self._symbol = symbol
        self._enclosing_class_symbol = enclosing_class_symbol
        self._self_param = self_param
        self._self_attr_rhs: dict[str, ast.expr] = {}
        self._extracted_vars: dict[str, tuple[ast.expr, str]] = {}
        self.sites: list[ConsumerDictAssemblySite] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node

    def _record_binding(self, target: ast.expr, value: ast.expr) -> None:
        key, self_attr = _BindingTargetKeyVisitor.extract(target, self._self_param)
        if not key:
            return
        if self_attr and self_attr not in self._self_attr_rhs:
            self._self_attr_rhs[self_attr] = value
        extracted = _RawMethodCallExtractor.extract(
            value, self._imported, self._self_param
        )
        if extracted is not None:
            self._extracted_vars[key] = extracted

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self._record_binding(node.targets[0], node.value)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        for value in optional_values(node):
            self._record_binding(node.target, value)
            self.visit(value)

    def visit_Call(self, node: ast.Call) -> None:
        if len(node.args) == 1 and not node.keywords:
            matched = _AttrCalleeVisitor.extract(node.func)
            if matched is not None and matched[1] in _MUTATING_COLLECTION_METHODS:
                key, _self_attr = _BindingTargetKeyVisitor.extract(
                    matched[0], self._self_param
                )
                if key:
                    extracted = _RawMethodCallExtractor.extract(
                        node.args[0], self._imported, self._self_param
                    )
                    if extracted is not None:
                        self._extracted_vars[key] = extracted
        self.generic_visit(node)

    def _owners_for(self, receiver: ast.expr) -> tuple[ProbeOwner, ...]:
        resolver = self._resolver_factory()
        owners: list[ProbeOwner] = [resolver.owner(receiver)]
        _key, self_attr = _BindingTargetKeyVisitor.extract(receiver, self._self_param)
        if self_attr and self_attr in self._self_attr_rhs:
            owners.append(resolver.owner(self._self_attr_rhs[self_attr]))
        return tuple(owners)

    def visit_Dict(self, node: ast.Dict) -> None:
        if len(node.keys) >= _MIN_SCHEMA_KEYS:
            key_strings: list[str] = []
            valid_schema = True
            for key_node in node.keys:
                if key_node is None:
                    valid_schema = False
                    break
                key_text = CompactValueExpression.project(key_node).constant_string
                if not key_text:
                    valid_schema = False
                    break
                key_strings.append(key_text)
            if valid_schema and len(set(key_strings)) >= _MIN_SCHEMA_KEYS:
                schema_keys = tuple(sorted(key_strings))
                for key_str, value_node in zip(key_strings, node.values):
                    extracted = _RawMethodCallExtractor.extract(
                        value_node, self._imported, self._self_param
                    )
                    if extracted is None:
                        ref_key, _self_attr = _BindingTargetKeyVisitor.extract(
                            value_node, self._self_param
                        )
                        if ref_key in self._extracted_vars:
                            extracted = self._extracted_vars[ref_key]
                    if extracted is not None:
                        receiver, method_name = extracted
                        self.sites.append(
                            ConsumerDictAssemblySite(
                                file_path=self._parsed_module.file_path,
                                lineno=node.lineno,
                                symbol=self._symbol,
                                group=method_name,
                                detail=schema_keys,
                                enclosing_class_symbol=self._enclosing_class_symbol,
                                owners=self._owners_for(receiver),
                                target_key=key_str,
                            )
                        )
        self.generic_visit(node)


class _ModuleFunctionCollector(ast.NodeVisitor):
    """Walk classes and functions in one module to run ``_FunctionDictAssemblyVisitor`` per scope."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._parsed_module = parsed_module
        self._resolver: ProbeOwnerResolver | None = None
        self._imported: frozenset[str] | None = None
        self._class_stack: list[str] = []
        self._fn_stack: list[str] = []
        self.sites: list[ConsumerDictAssemblySite] = []

    def _get_resolver(self) -> ProbeOwnerResolver:
        if self._resolver is None:
            self._resolver = ProbeOwnerResolver.of(self._parsed_module)
        return self._resolver

    def _get_imported(self) -> frozenset[str]:
        if self._imported is None:
            self._imported = frozenset(imported_module_names(self._parsed_module))
        return self._imported

    def _scan_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._fn_stack.append(node.name)
        dict_probe = _FunctionHasSchemaDictProbe()
        for statement in node.body:
            dict_probe.visit(statement)
            if dict_probe.found:
                break
        if dict_probe.found:
            qual_parts = [*self._class_stack, *self._fn_stack]
            symbol = f"{self._parsed_module.module_name}.{'.'.join(qual_parts)}"
            enclosing_class = (
                f"{self._parsed_module.module_name}.{'.'.join(self._class_stack)}"
                if self._class_stack
                else ""
            )
            params = (*node.args.posonlyargs, *node.args.args)
            self_param = params[0].arg if self._class_stack and params else ""
            body_visitor = _FunctionDictAssemblyVisitor(
                parsed_module=self._parsed_module,
                resolver_factory=self._get_resolver,
                imported=self._get_imported(),
                symbol=symbol,
                enclosing_class_symbol=enclosing_class,
                self_param=self_param,
            )
            for statement in node.body:
                body_visitor.visit(statement)
            self.sites.extend(body_visitor.sites)
        for statement in node.body:
            self.visit(statement)
        self._fn_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scan_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scan_function(node)


class ConsumerDictAssemblyFamily(RestatingSiteFamily[ConsumerDictAssemblyModule]):
    """Per-module projection collecting consumer raw-extraction + dict-assembly sites."""

    item_type = ConsumerDictAssemblyModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ConsumerDictAssemblySite]:
        if PythonSourcePathPolicy.is_test_path(parsed_module.path):
            return
        source = parsed_module.source
        if "{" not in source or ":" not in source:
            return
        if "(" not in source or "." not in source:
            return
        collector = _ModuleFunctionCollector(parsed_module)
        collector.visit(parsed_module.module)
        yield from collector.sites


def _owning_family_root(
    symbol: str,
    index: CompactClassFamilyIndex,
) -> str:
    """Return the highest scanned ancestor of ``symbol`` when unique, else ``symbol``."""

    ancestors = [
        anc
        for anc in index.ancestor_symbols(symbol)
        if anc in index.classes_by_symbol
    ]
    roots = [
        anc
        for anc in ancestors
        if not any(
            parent in index.classes_by_symbol
            for parent in index.ancestor_symbols(anc)
        )
    ]
    if len(roots) == 1:
        return roots[0]
    return symbol


class RepeatedConsumerDictAssemblyDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Detect repeated consumer extraction + multi-key dict assembly outside one owned family."""

    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                ConsumerDictAssemblyFamily, ()
            )
            if isinstance(item, ConsumerDictAssemblyModule)
            for site in item.sites
        )
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        target_paths = scope_context.target_file_paths
        target_roots = {
            sym
            for sym, indexed in classes.items()
            if indexed.file_path in target_paths
            and _owning_family_root(sym, class_index) == sym
        }
        if not target_sites and not target_roots:
            return {}

        target_methods = {site.group for site in target_sites}
        needs_full_scan = False
        for root in target_roots:
            for sym in (root, *class_index.descendant_symbols(root)):
                indexed = classes.get(sym)
                if indexed is None:
                    continue
                if not indexed.base_resolution_is_complete and any(
                    base.rpartition(".")[2] not in _STDLIB_NON_EXTRACTION_BASES
                    for base in indexed.unresolved_base_names
                ):
                    needs_full_scan = True
                    break
                for anc in class_index.ancestor_symbols(sym):
                    anc_indexed = classes.get(anc)
                    if anc_indexed is None:
                        if anc.rpartition(".")[2] not in _STDLIB_NON_EXTRACTION_BASES:
                            needs_full_scan = True
                            break
                        continue
                    for method_name in anc_indexed.method_names:
                        if (
                            not method_name.startswith("_")
                            and method_name not in _GENERIC_EXTRACTION_METHODS
                        ):
                            target_methods.add(method_name)
                if needs_full_scan:
                    break
                for method_name in indexed.method_names:
                    if (
                        not method_name.startswith("_")
                        and method_name not in _GENERIC_EXTRACTION_METHODS
                    ):
                        target_methods.add(method_name)
            if needs_full_scan:
                break

        if needs_full_scan:
            req_mods = set(scope_context.target_module_names)
            file_path_by_mod = scope_context.file_path_by_mod
            for mod_name, source in scope_context.sources_by_mod.items():
                if mod_name in req_mods:
                    continue
                if "{" not in source or ":" not in source:
                    continue
                file_path = file_path_by_mod.get(mod_name, "")
                if file_path and PythonSourcePathPolicy.is_test_path(Path(file_path)):
                    continue
                if _ZERO_ARG_PUBLIC_METHOD_CALL_RE.search(source) is not None:
                    req_mods.add(mod_name)
            return {ConsumerDictAssemblyFamily: frozenset(req_mods)}
        if not target_methods:
            return {}

        call_tokens = tuple(f".{method}" for method in target_methods)
        req_mods = set(scope_context.target_module_names)
        file_path_by_mod = scope_context.file_path_by_mod
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name in req_mods or "{" not in source or ":" not in source:
                continue
            file_path = file_path_by_mod.get(mod_name, "")
            if file_path and PythonSourcePathPolicy.is_test_path(Path(file_path)):
                continue
            if any(token in source for token in call_tokens):
                req_mods.add(mod_name)
        return {ConsumerDictAssemblyFamily: frozenset(req_mods)}
    module_projection_families = (
        ConsumerDictAssemblyFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.REPEATED_CONSUMER_DICT_ASSEMBLY,
        "Consumers repeatedly extract raw state from one family and assemble identical dicts (IMPL-12)",
        "Three or more consumer functions across multiple modules outside an owned class family "
        "call the same zero-argument extraction method on that family and hand-assemble dictionaries "
        "with the same multi-key literal schema. Policy changes to that assembled schema then "
        "require editing every consumer in lockstep (Paper1 Theorem 4.6 / IMPL-12 / BOUND-2).",
        "one assembly method on the owning class family replacing every consumer dict literal",
        "three or more external consumers across at least two modules assembling the same multi-key dict schema from one family's extraction method",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_modules(
        self,
        modules: Sequence[ConsumerDictAssemblyModule],
        typing: DeclaredReceiverTyping,
        context: CompactClassFamilyIndex,
    ) -> list[RefactorFinding]:
        scanned = context.classes_by_symbol

        grouped: dict[
            tuple[str, str, tuple[str, ...], str],
            dict[tuple[str, str], SourceLocation],
        ] = defaultdict(dict)

        for mod in modules:
            for site in mod.sites:
                resolved_symbols: set[str] = set()
                for owner in site.owners:
                    for sym in owner.instance_class_symbols(typing):
                        if sym in scanned:
                            resolved_symbols.add(sym)
                if not resolved_symbols:
                    continue
                family_roots = {
                    _owning_family_root(sym, context) for sym in resolved_symbols
                }
                if len(family_roots) != 1:
                    continue
                family_root = next(iter(family_roots))
                lineage = frozenset(
                    (
                        family_root,
                        *context.descendant_symbols(family_root),
                        *context.ancestor_symbols(family_root),
                    )
                )
                if site.enclosing_class_symbol in lineage:
                    continue
                group_key = (
                    family_root,
                    site.group,
                    site.detail,
                    site.target_key,
                )
                fn_key = (site.file_path, site.symbol)
                loc = site.location
                prev = grouped[group_key].get(fn_key)
                if prev is None or loc.line < prev.line:
                    grouped[group_key][fn_key] = loc

        findings: list[RefactorFinding] = []
        for (family_root, method_name, schema_keys, target_key), consumer_map in sorted(
            grouped.items()
        ):
            if len(consumer_map) < _MIN_CONSUMER_FUNCTIONS:
                continue
            distinct_modules = {fp for fp, _sym in consumer_map}
            if len(distinct_modules) < _MIN_CONSUMER_MODULES:
                continue
            root_info = scanned[family_root]
            authority_loc = SourceLocation(
                root_info.file_path,
                root_info.line,
                root_info.qualname,
            )
            consumers = tuple(
                consumer_map[k]
                for k in sorted(
                    consumer_map,
                    key=lambda item: (consumer_map[item].file_path, consumer_map[item].line),
                )
            )
            keys_display = ", ".join(repr(key) for key in schema_keys)
            summary = (
                f"{len(consumers)} consumer(s) across {len(distinct_modules)} module(s) "
                f"extract `.{method_name}()` from `{root_info.qualname}` and assemble "
                f"dict schema {{{keys_display}}} (key `{target_key}`). "
                f"Move this assembly onto `{root_info.qualname}` so every consumer calls one "
                f"entrypoint instead of restating the dictionary layout (IMPL-12 / BOUND-2)."
            )
            findings.append(
                self.build_finding(
                    summary,
                    (*consumers, authority_loc),
                    authority_evidence=authority_loc,
                )
            )
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: CompactClassFamilyIndex,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        modules = ConsumerDictAssemblyFamily.modules_in(projections_by_family)
        typing = DeclaredReceiverTyping.from_projections(projections, context)
        return self._findings_from_modules(modules, typing, context)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_assembly = tuple(
            item
            for module in target_modules
            for item in collect_family_items(module, ConsumerDictAssemblyFamily)
        )
        target_sites = tuple(site for mod in target_assembly for site in mod.sites)
        has_target_classes = any("class " in m.source for m in target_modules)
        if not target_sites and not has_target_classes:
            return []

        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_roots = {
            sym
            for sym, indexed in class_index.classes_by_symbol.items()
            if indexed.file_path in target_paths
            and _owning_family_root(sym, class_index) == sym
        }
        if not target_sites and not target_roots:
            return []

        target_methods = {site.group for site in target_sites}
        needs_full_scan = False
        for root in target_roots:
            for sym in (root, *class_index.descendant_symbols(root)):
                indexed = class_index.classes_by_symbol.get(sym)
                if indexed is None:
                    continue
                if not indexed.base_resolution_is_complete and any(
                    base.rpartition(".")[2] not in _STDLIB_NON_EXTRACTION_BASES
                    for base in indexed.unresolved_base_names
                ):
                    needs_full_scan = True
                    break
                for method_name in indexed.method_names:
                    if (
                        not method_name.startswith("_")
                        and method_name not in _GENERIC_EXTRACTION_METHODS
                    ):
                        target_methods.add(method_name)
            if needs_full_scan:
                break

        if not needs_full_scan and not target_methods:
            return []

        with suspend_cyclic_gc():
            if needs_full_scan:
                scan_modules = modules.modules
            else:
                call_tokens = tuple(f".{method}(" for method in target_methods)
                scan_modules = tuple(
                    module
                    for module in modules.modules
                    if module.file_path in target_paths
                    or any(token in module.source for token in call_tokens)
                )
            if scan_modules:
                CollectedFamilyCacheContext.preload_family_batches(
                    scan_modules, ConsumerDictAssemblyFamily
                )
            candidate_modules = tuple(
                item
                for module in scan_modules
                for item in collect_family_items(module, ConsumerDictAssemblyFamily)
                if item.sites
            )
        if not candidate_modules:
            return []

        # Quick cardinality precheck before building DeclaredReceiverTyping across all modules.
        schema_fns: dict[tuple[str, tuple[str, ...], str], set[tuple[str, str]]] = (
            defaultdict(set)
        )
        schema_mods: dict[tuple[str, tuple[str, ...], str], set[str]] = defaultdict(set)
        for mod in candidate_modules:
            for site in mod.sites:
                key = (site.group, site.detail, site.target_key)
                schema_fns[key].add((site.file_path, site.symbol))
                schema_mods[key].add(site.file_path)
        if not any(
            len(fns) >= _MIN_CONSUMER_FUNCTIONS
            and len(schema_mods[key]) >= _MIN_CONSUMER_MODULES
            and (bool(target_roots) or bool(schema_mods[key] & target_paths))
            for key, fns in schema_fns.items()
        ):
            return []

        typing = DeclaredReceiverTyping.from_modules(modules, class_index)
        findings = [
            finding
            for finding in self._findings_from_modules(
                candidate_modules, typing, class_index
            )
            if any(loc.file_path in target_paths for loc in finding.evidence)
        ]
        return self._normalize_findings(findings, config)


__all__ = (
    "ConsumerDictAssemblyFamily",
    "ConsumerDictAssemblyModule",
    "ConsumerDictAssemblySite",
    "RepeatedConsumerDictAssemblyDetector",
)
