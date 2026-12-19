"""Eliminate dead, single-owner, or typing-only phantom `Protocol` and pure-abstract `ABC` husks.

Proves from the repository class index and module import graph that a target `Protocol`
(or pure-abstract contract `ABC` with zero concrete methods, state, or registration
authority) either:
1. Has zero references and zero subclasses across the repository -> deletes the class
   (and deletes the module automatically via `SourceFileDeletion` when zero top-level
   declarations remain), OR
2. Maps to one real nominal owner (`replacement`, or the unique minimal covering concrete
   root owner in the repository) that is acyclically importable from every referencing
   module -> rewrites annotations, `cast(...)`, sound `isinstance`/`issubclass` checks,
   explicit bases, and imports directly to the owner, deletes the ceremony class plus any
   newly-orphaned same-module helper `Protocol`/pure-abstract `ABC`s, and deletes the
   module automatically when zero top-level declarations remain, OR
3. When `phantom_fallback_type` is `"Any"` or `"object"`, has zero subclasses and zero
   structural satisfiers and is referenced strictly in type annotations and/or
   `cast(Phantom, expr)` wrappers -> rewrites annotations (and subscripted `Phantom[...]`)
   to `Any`/`object`, unwraps `cast(Phantom, expr) -> expr`, deletes the husk plus any
   cascaded dead helper contracts, and deletes any emptied module.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    end_column_offsets,
    end_line_numbers,
    kwarg_parameters,
    vararg_parameters,
)
from nominal_refactor_advisor.ast_tools import NonNestedScopeVisitor, ParsedModule
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceFileDeletion,
    SourceSpanEdit,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _CollapseAstProbe,
    _ScopedRefCollectorBase,
    _SingleValueAstProbe,
    _TopLevelBindingsCollector,
    _append_import_lines_edit,
    _base_simple_name,
    _class_line_bounds,
    _module_has_future_annotations,
    _open_extension_ancestor_refusal_reason,
    _registered_family_refusal_reason,
    _string_import_refusal_reason,
)
from nominal_refactor_advisor.refactors.expression_pattern import _AtomExprProbe
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority

_PROTOCOL_BASE_NAME = "Protocol"
_PROTECTED_FILENAMES = frozenset({"__init__.py", "__main__.py"})
_CONTRACT_EXCLUDED_ATTRS = frozenset({"__slots__", "__doc__", "__all__", "__module__"})
_TEST_DIR_NAMES = frozenset({"tests", "test"})
_PHANTOM_FALLBACK_TYPES = frozenset({"Any", "object"})
_TYPING_MODULE_NAMES = frozenset({"typing", "typing_extensions"})
_NON_PHANTOM_BASE_NAMES: frozenset[str] = frozenset(
    {
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "ReprEnum",
        "TypedDict",
        "NamedTuple",
        "BaseException",
        "Exception",
        "RuntimeError",
        "ValueError",
        "TypeError",
        "KeyError",
        "LookupError",
        "OSError",
        "IOError",
        "AttributeError",
        "IndexError",
        "NotImplementedError",
        "Warning",
        "UserWarning",
        "DeprecationWarning",
    }
)


def _is_test_path(file_path: str) -> bool:
    path = Path(file_path)
    if path.name.startswith("test_") or path.name.endswith("_test.py"):
        return True
    return any(part in _TEST_DIR_NAMES for part in path.parts)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _is_required_method_name(name: str) -> bool:
    if name == "__call__":
        return True
    return not _is_dunder(name)


class _DecoratorLeafProbe(_SingleValueAstProbe[str]):
    """Extract the leaf identifier from a decorator expression."""

    def __init__(self) -> None:
        self.value = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.value = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.value = node.attr

    def visit_Call(self, node: ast.Call) -> None:
        self.visit(node.func)


def _decorator_leaf_name(decorator: ast.expr) -> str:
    return _DecoratorLeafProbe.of(decorator)


def _is_property_method(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(_decorator_leaf_name(dec) in {"property", "cached_property"} for dec in node.decorator_list)


def _is_abstract_method(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(_decorator_leaf_name(dec) == "abstractmethod" for dec in node.decorator_list)


class _StubStatementProbe(ast.NodeVisitor):
    """Check whether a statement is a stub (`pass`, `...`, or docstring)."""

    def __init__(self) -> None:
        self.is_stub = False

    def visit_Pass(self, node: ast.Pass) -> None:
        self.is_stub = True

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_stub = node.value is Ellipsis or _StringLiteralProbe.is_string(node)

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def matches(cls, stmt: ast.stmt) -> bool:
        probe = cls()
        probe.visit(stmt)
        return probe.is_stub


def _is_stub_body(stmts: Sequence[ast.stmt]) -> bool:
    """True when a function/class body contains only docstrings, `...`, or `pass`."""
    return all(_StubStatementProbe.matches(stmt) for stmt in stmts)


def _is_protocol_class(
    cls: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    """PEP 544: a class is a Protocol iff `Protocol` is listed directly in its own bases."""
    del class_index
    return any(base.rsplit(".", 1)[-1] == _PROTOCOL_BASE_NAME for base in cls.declared_base_names)


class _ContractBodyInspector(ast.NodeVisitor):
    """Inspect a class body to classify contract methods, properties, and concrete code."""

    def __init__(self) -> None:
        self.required_methods: set[str] = set()
        self.required_attrs: set[str] = set()
        self.has_concrete_method = False
        self.has_concrete_state = False

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.name == "__init__":
            self.has_concrete_state = True
            return
        if not (_is_abstract_method(node) or _is_stub_body(node.body)):
            self.has_concrete_method = True
        if _is_property_method(node):
            if not _is_dunder(node.name):
                self.required_attrs.add(node.name)
            return
        if _is_required_method_name(node.name):
            self.required_methods.add(node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = _CollapseAstProbe().name_id(node.target)
        if name is None or name in _CONTRACT_EXCLUDED_ATTRS:
            return
        if node.value is not None:
            self.has_concrete_state = True
        if not _is_dunder(name):
            self.required_attrs.add(name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = _CollapseAstProbe().name_id(target)
            if name is None or name in _CONTRACT_EXCLUDED_ATTRS:
                continue
            self.has_concrete_state = True
            if not _is_dunder(name):
                self.required_attrs.add(name)

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def inspect(cls, class_node: ast.ClassDef) -> _ContractBodyInspector:
        inspector = cls()
        for stmt in class_node.body:
            inspector.visit(stmt)
        return inspector


def _has_dataclass_decorator(class_node: ast.ClassDef) -> bool:
    return any(_decorator_leaf_name(dec) == "dataclass" for dec in class_node.decorator_list)


def _has_non_phantom_base(
    cls: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    for base in cls.declared_base_names:
        if base.rsplit(".", 1)[-1].split("[", 1)[0] in _NON_PHANTOM_BASE_NAMES:
            return True
    for anc_sym in class_index.ancestor_symbols(cls.symbol):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            if anc_sym.rsplit(".", 1)[-1] in _NON_PHANTOM_BASE_NAMES:
                return True
            continue
        if any(
            base.rsplit(".", 1)[-1].split("[", 1)[0] in _NON_PHANTOM_BASE_NAMES
            for base in anc.declared_base_names
        ):
            return True
    return False


def _is_pure_abstract_contract_abc(
    contract: OverlapClass,
    inspector: _ContractBodyInspector,
    class_index: CompactClassFamilyIndex | None = None,
    *,
    allow_empty_marker: bool = False,
) -> bool:
    if not contract.facts.is_abstract:
        return False
    if _has_dataclass_decorator(contract.node):
        return False
    if class_index is not None and _has_non_phantom_base(contract.facts, class_index):
        return False
    if inspector.has_concrete_method or inspector.has_concrete_state:
        return False
    if allow_empty_marker:
        return True
    return bool(inspector.required_methods or inspector.required_attrs)


def _base_generic_typevar_items(
    base: ast.expr,
    typevar_names: frozenset[str],
) -> tuple[str, ...]:
    """Return ordered generic type-variable parameter items carried by `base` (e.g. `('T',)` or `('*Ts',)`)."""
    return _ProtocolAstChecks.subscript_typevar_items(base, typevar_names)


def _base_is_direct_typevar_passthrough(
    base: ast.expr,
    typevar_names: frozenset[str],
) -> bool:
    """True when `base` subscripts its contract with distinct bare (or `*`-unpacked) TypeVars 1:1."""
    return _ProtocolAstChecks.subscript_is_direct_typevar_passthrough(base, typevar_names)


def _module_scoped_typevar_names(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
) -> frozenset[str]:
    """Collect `TypeVar`/`ParamSpec`/`TypeVarTuple` names declared in or imported into `file_path`."""
    projections = snapshot.compact_class_projections
    target_proj = next((proj for proj in projections if proj.file_path == file_path), None)
    if target_proj is None:
        parsed = snapshot.parsed_module_for_source_path(file_path)
        return _module_typevar_names(parsed.module)
    all_tv_symbols = {"typing.AnyStr"} | {
        f"{proj.module_name}.{tv}"
        for proj in projections
        for tv in proj.type_variable_names
    }
    in_scope = set(target_proj.type_variable_names)
    aliases_by_module = {
        proj.module_name: {
            **dict(proj.type_checking_import_aliases),
            **dict(proj.import_aliases),
        }
        for proj in projections
    }
    for local_name, target in aliases_by_module.get(target_proj.module_name, {}).items():
        current = target
        seen: set[str] = set()
        while current not in seen:
            if current in all_tv_symbols:
                in_scope.add(local_name)
                break
            seen.add(current)
            mod_name, dot, sym_name = current.rpartition(".")
            if not dot:
                break
            next_target = aliases_by_module.get(mod_name, {}).get(sym_name)
            if not next_target:
                break
            current = next_target
    return frozenset(in_scope)


def _direct_abstract_method_nodes(
    class_node: ast.ClassDef,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
    """Collect direct `@abstractmethod` function definitions in a class body."""
    return _ProtocolAstChecks.direct_abstract_methods(class_node)


_TYPEVAR_CONSTRUCTOR_NAMES: frozenset[str] = frozenset(
    {"TypeVar", "ParamSpec", "TypeVarTuple"}
)


def _module_typevar_names(tree_mod: ast.Module) -> frozenset[str]:
    """Collect module-level `T = TypeVar(...)` / `ParamSpec(...)` / `TypeVarTuple(...)` names."""
    return _ProtocolAstChecks.module_typevar_names(tree_mod)


def _type_param_names(params: Sequence[ast.type_param]) -> frozenset[str]:
    """Collect PEP 695 type parameter names without `isinstance`."""
    return _ProtocolAstChecks.type_param_names(params)


def _collect_allowed_name_nodes(
    root: ast.AST,
    allowed: frozenset[str],
) -> tuple[ast.Name, ...]:
    """Collect every `ast.Name` whose `id` is in `allowed`."""
    return _ProtocolAstChecks.collect_allowed_name_nodes(root, allowed)


def _collect_names_excluding_subtrees(
    root: ast.AST,
    allowed: frozenset[str],
    excluded_ids: frozenset[int],
) -> frozenset[str]:
    """Collect `ast.Name` IDs in `allowed`, skipping subtrees whose `id(node)` is excluded."""
    return _ProtocolAstChecks.collect_names_excluding_subtrees(root, allowed, excluded_ids)


def _annotation_mentions_name(ann: ast.expr, target_name: str) -> bool:
    """True when type annotation `ann` references `target_name` directly or as a string annotation."""
    return _ProtocolAstChecks.annotation_mentions_name(ann, target_name)


def _owner_wraps_contract_field(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
    contract_name: str,
) -> str:
    """Return the wrapped field/parameter name if `owner` (or an ancestor) holds a `contract_name`-typed field."""
    index = snapshot.overlap_class_index
    lineage_syms = (owner.symbol, *index.ancestor_symbols(owner.symbol))
    for sym in lineage_syms:
        if sym not in index.classes_by_symbol:
            continue
        cls_obj = OverlapClass.for_symbol(snapshot, sym)
        wrapped = _ProtocolAstChecks.class_wrapped_contract_field(cls_obj.node, contract_name)
        if wrapped:
            return wrapped
    return ""


def _node_within_any_subscript(
    name_node: ast.Name,
    subscripts: Sequence[ast.Subscript],
) -> bool:
    name_ends = end_column_offsets(name_node)
    name_end_col = name_ends[0] if name_ends else name_node.col_offset
    for sub in subscripts:
        sub_end_lns = end_line_numbers(sub)
        sub_end_ln = sub_end_lns[0] if sub_end_lns else sub.lineno
        sub_end_cols = end_column_offsets(sub)
        sub_end_col = sub_end_cols[0] if sub_end_cols else sub.col_offset
        if not (sub.lineno <= name_node.lineno <= sub_end_ln):
            continue
        if sub.lineno == name_node.lineno and name_node.col_offset < sub.col_offset:
            continue
        if sub_end_ln == name_node.lineno and name_end_col > sub_end_col:
            continue
        return True
    return False


def _class_is_generic(class_node: ast.ClassDef, facts: CompactIndexedClass) -> bool:
    if class_node.type_params:
        return True
    return any(
        base.rsplit(".", 1)[-1].split("[", 1)[0] in {"Generic", _PROTOCOL_BASE_NAME}
        and "[" in base
        for base in facts.declared_base_names
    ) or any(
        base.rsplit(".", 1)[-1] == "Generic"
        for base in facts.declared_base_names
    )


def _contract_required_members(
    snapshot: CodemodSourceSnapshot,
    contract: OverlapClass,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(required_non_property_methods, required_attrs_and_properties)` for `contract`."""
    inspector = _ContractBodyInspector.inspect(contract.node)
    req_methods = set(inspector.required_methods)
    req_attrs = set(inspector.required_attrs)
    index = snapshot.overlap_class_index
    for anc_sym in index.ancestor_symbols(contract.symbol):
        anc_facts = index.classes_by_symbol.get(anc_sym)
        if anc_facts is None or not _is_protocol_class(anc_facts, index):
            continue
        anc_class = OverlapClass.for_symbol(snapshot, anc_sym)
        anc_inspector = _ContractBodyInspector.inspect(anc_class.node)
        req_methods.update(anc_inspector.required_methods)
        req_attrs.update(anc_inspector.required_attrs)
    return frozenset(req_methods), frozenset(req_attrs)


def _mro_member_sets_for_class(
    class_index: CompactClassFamilyIndex,
    symbol: str,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(all_mro_members, callable_mro_methods)` for `symbol`."""
    members: set[str] = set()
    methods: set[str] = set()
    for anc_sym in (symbol, *class_index.ancestor_symbols(symbol)):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            continue
        members.update(anc.method_names)
        methods.update(anc.method_names)
        for decl in anc.direct_member_declarations:
            members.add(decl.name)
        for body_decl in anc.body_declarations:
            members.add(body_decl.name)
        members.update(attr for attr, _ in anc.init_attribute_annotations)
        dc_fields = class_index.standard_dataclass_field_names(anc_sym)
        if dc_fields is not None:
            members.update(dc_fields)
    return frozenset(members), frozenset(methods)


def _has_unscanned_external_base(
    class_index: CompactClassFamilyIndex,
    symbol: str,
) -> bool:
    for anc_sym in (symbol, *class_index.ancestor_symbols(symbol)):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            continue
        for base_sym in anc.resolved_base_symbols:
            leaf = base_sym.rsplit(".", 1)[-1]
            if leaf in {"object", "ABC", "Generic", _PROTOCOL_BASE_NAME}:
                continue
            if base_sym not in class_index.classes_by_symbol:
                return True
        if len(anc.declared_base_names) > len(anc.resolved_base_symbols):
            return True
    return False


class _StructuralSatisfierIndex:
    """One-pass inverted index over non-test non-Protocol classes for fast Protocol satisfaction lookup."""

    def __init__(self, class_index: CompactClassFamilyIndex) -> None:
        self._members_by_symbol: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self._symbols_by_method: dict[str, set[str]] = {}
        for sym, cls in class_index.classes_by_symbol.items():
            if _is_test_path(cls.file_path) or _is_protocol_class(cls, class_index):
                continue
            all_members, callable_methods = _mro_member_sets_for_class(class_index, sym)
            if not callable_methods:
                continue
            self._members_by_symbol[sym] = (all_members, callable_methods)
            for method_name in callable_methods:
                self._symbols_by_method.setdefault(method_name, set()).add(sym)

    def satisfiers(
        self,
        contract_symbol: str,
        req_methods: frozenset[str],
        req_attrs: frozenset[str],
    ) -> tuple[str, ...]:
        req_all = req_methods | req_attrs
        if not req_all or not req_methods:
            return ()
        method_buckets = [self._symbols_by_method.get(m) for m in req_methods]
        if any(bucket is None for bucket in method_buckets):
            return ()
        non_empty = [b for b in method_buckets if b is not None]
        non_empty.sort(key=len)
        candidates = set(non_empty[0])
        for bucket in non_empty[1:]:
            candidates.intersection_update(bucket)
            if not candidates:
                return ()
        candidates.discard(contract_symbol)
        if not req_attrs:
            return tuple(sorted(candidates))
        return tuple(
            sorted(
                sym
                for sym in candidates
                if req_all.issubset(self._members_by_symbol[sym][0])
            )
        )


def _structural_satisfiers(
    class_index: CompactClassFamilyIndex,
    contract_symbol: str,
    req_methods: frozenset[str],
    req_attrs: frozenset[str],
    *,
    satisfier_index: _StructuralSatisfierIndex | None = None,
) -> tuple[str, ...]:
    """Return all non-test non-Protocol classes whose MRO supplies the contract."""
    req_all = req_methods | req_attrs
    if not req_all:
        return ()
    if satisfier_index is not None and req_methods:
        return satisfier_index.satisfiers(contract_symbol, req_methods, req_attrs)
    satisfiers: list[str] = []
    for sym, cls in class_index.classes_by_symbol.items():
        if sym == contract_symbol or _is_test_path(cls.file_path):
            continue
        if _is_protocol_class(cls, class_index):
            continue
        all_members, callable_methods = _mro_member_sets_for_class(class_index, sym)
        if req_all.issubset(all_members) and req_methods.issubset(callable_methods):
            satisfiers.append(sym)
    return tuple(sorted(satisfiers))


def _minimal_inheritance_roots(
    class_index: CompactClassFamilyIndex,
    symbols: Iterable[str],
) -> tuple[str, ...]:
    sym_set = frozenset(symbols)
    roots = [
        sym
        for sym in sorted(sym_set)
        if not any(anc in sym_set for anc in class_index.ancestor_symbols(sym))
    ]
    return tuple(roots)


class _ImportEdgeCollector(NonNestedScopeVisitor):
    """Collect module-level runtime imported repository module names from a module AST."""

    def __init__(
        self,
        module_name: str,
        known_modules: frozenset[str],
        *,
        ignored_module: str = "",
        ignored_names: frozenset[str] = frozenset(),
    ) -> None:
        self._module_name = module_name
        self._known = known_modules
        self._ignored_module = ignored_module
        self._ignored_names = ignored_names
        self.edges: set[str] = set()

    def _resolve_relative(self, node: ast.ImportFrom) -> str:
        if node.level == 0:
            return node.module or ""
        parts = self._module_name.split(".")
        prefix = parts[: -node.level] if node.level <= len(parts) else []
        if node.module:
            return ".".join([*prefix, node.module])
        return ".".join(prefix)

    def _match_known(self, candidate: str) -> str:
        if candidate in self._known:
            return candidate
        dot = candidate.find(".")
        while dot != -1:
            suffix = candidate[dot + 1 :]
            if suffix in self._known:
                return suffix
            dot = candidate.find(".", dot + 1)
        return ""

    def visit_If(self, node: ast.If) -> None:
        if _CollapseAstProbe().name_id(node.test) == "TYPE_CHECKING":
            for stmt in node.orelse:
                self.visit(stmt)
            return
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            matched = self._match_known(alias.name)
            if matched:
                self.edges.add(matched)

    def _is_ignored_import_from(self, base_mod: str, node: ast.ImportFrom) -> bool:
        if not self._ignored_module or not self._ignored_names:
            return False
        if not _import_matches_module(base_mod, self._ignored_module):
            return False
        return all(alias.name in self._ignored_names for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base_mod = self._resolve_relative(node)
        matched = self._match_known(base_mod)
        if matched:
            if self._is_ignored_import_from(base_mod, node):
                return
            self.edges.add(matched)
        for alias in node.names:
            if base_mod:
                matched_sub = self._match_known(f"{base_mod}.{alias.name}")
                if matched_sub:
                    self.edges.add(matched_sub)


def _module_import_adjacency(
    snapshot: CodemodSourceSnapshot,
    *,
    ignored_module: str = "",
    ignored_names: frozenset[str] = frozenset(),
) -> dict[str, frozenset[str]]:
    known = frozenset(m.module_name for m in snapshot.parsed_modules)
    adj: dict[str, frozenset[str]] = {}
    for parsed in snapshot.parsed_modules:
        collector = _ImportEdgeCollector(
            parsed.module_name,
            known,
            ignored_module=ignored_module,
            ignored_names=ignored_names,
        )
        collector.visit(parsed.module)
        adj[parsed.module_name] = frozenset(collector.edges)
    return adj


def _module_reaches(
    adjacency: dict[str, frozenset[str]],
    source_module: str,
    target_module: str,
) -> bool:
    if source_module == target_module:
        return True
    seen: set[str] = {source_module}
    queue: deque[str] = deque([source_module])
    while queue:
        current = queue.popleft()
        for neighbor in adjacency.get(current, ()):
            if neighbor == target_module:
                return True
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return False


class _AnyReferenceFinder(ast.NodeVisitor):
    """Detect whether `target_name` appears anywhere outside excluded AST node ids."""

    def __init__(self, target_name: str, excluded_ids: frozenset[int]) -> None:
        self._target = target_name
        self._excluded = excluded_ids
        self.found = False
        self.first_lineno = 0

    def visit(self, node: ast.AST) -> None:
        if self.found or id(node) in self._excluded:
            return
        super().visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target:
            self.found = True
            self.first_lineno = node.lineno

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            self.found = True
            self.first_lineno = node.lineno
            return
        self.visit(node.value)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == self._target or alias.asname == self._target:
                self.found = True
                self.first_lineno = node.lineno
                return


class _StringSequenceProbe(_SingleValueAstProbe[tuple[str, ...]]):
    """Extract string literal elements from a list or tuple expression."""

    def __init__(self) -> None:
        self.value = ()

    def _collect(self, elts: Sequence[ast.expr]) -> None:
        names: list[str] = []
        for elt in elts:
            text = _StringLiteralProbe.of(elt)
            if not text:
                return
            names.append(text)
        self.value = tuple(names)

    def visit_List(self, node: ast.List) -> None:
        self._collect(node.elts)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._collect(node.elts)


class _StringLiteralProbe(_SingleValueAstProbe[str]):
    """Return string value for a string `ast.Constant`, else empty string."""

    def __init__(self) -> None:
        self.value = ""
        self.is_str = False

    def visit_Constant(self, node: ast.Constant) -> None:
        if type(node.value) is str:
            self.value = node.value
            self.is_str = True

    @classmethod
    def is_string(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_str


class _AllExportFinder(ast.NodeVisitor):
    """Locate a module-level `__all__` assignment statement and own its exclusion/pruning."""

    def __init__(self) -> None:
        self._all_node: ast.Assign | ast.AnnAssign | None = None
        self.all_names: tuple[str, ...] = ()

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and _CollapseAstProbe().name_id(node.targets[0]) == "__all__":
            self._all_node = node
            self.all_names = _StringSequenceProbe.of(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _CollapseAstProbe().name_id(node.target) == "__all__" and node.value is not None:
            self._all_node = node
            self.all_names = _StringSequenceProbe.of(node.value)

    def generic_visit(self, node: ast.AST) -> None:
        return

    def excluded_ids(self) -> frozenset[int]:
        if self._all_node is None:
            return frozenset()
        return frozenset((id(self._all_node),))

    def append_prune_edit(
        self,
        edits: list[NominalSourceEdit],
        file_path: str,
        deleted_names: frozenset[str],
        rationale: str,
    ) -> None:
        if self._all_node is None or not self.all_names:
            return
        kept = tuple(name for name in self.all_names if name not in deleted_names)
        if len(kept) == len(self.all_names):
            return
        start_ln = self._all_node.lineno
        end_ln = self._all_node.end_lineno or start_ln
        if not kept:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=file_path,
                    start_line=start_ln,
                    end_line=end_ln,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )
            return
        rendered_items = ", ".join(repr(name) for name in kept)
        suffix = "," if len(kept) == 1 else ""
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=start_ln,
                end_line=end_ln,
                replacement_lines=(f"__all__ = ({rendered_items}{suffix})\n",),
                rationale=rationale,
            )
        )

    @classmethod
    def in_module(cls, tree: ast.Module) -> _AllExportFinder:
        finder = cls()
        for stmt in tree.body:
            finder.visit(stmt)
        return finder


def _is_single_line_constant(node: ast.Constant) -> bool:
    if node.end_lineno is None or node.end_col_offset is None:
        return False
    return node.end_lineno == node.lineno


def _extract_node_source_utf8(
    source_lines_bytes: Sequence[bytes],
    node: ast.expr,
) -> str | None:
    """Slice exact source text for an AST expression using UTF-8 byte offsets."""
    end_lineno = node.end_lineno
    end_col = node.end_col_offset
    if end_lineno is None or end_col is None:
        return None
    lineno = node.lineno
    col = node.col_offset
    if lineno < 1 or end_lineno > len(source_lines_bytes):
        return None
    if lineno == end_lineno:
        return source_lines_bytes[lineno - 1][col:end_col].decode("utf-8")
    parts: list[bytes] = [source_lines_bytes[lineno - 1][col:]]
    for ln in range(lineno + 1, end_lineno):
        parts.append(source_lines_bytes[ln - 1])
    parts.append(source_lines_bytes[end_lineno - 1][:end_col])
    return b"".join(parts).decode("utf-8")


def _reindent_unwrapped_expr(expr_text: str, *, call_col: int, expr_col: int) -> str:
    """Adjust continuation-line indentation when unwrapping a multiline `cast(T, expr)`."""
    if "\n" not in expr_text or expr_col <= call_col:
        return expr_text
    shift = expr_col - call_col
    lines = expr_text.splitlines(keepends=True)
    adjusted: list[str] = [lines[0]]
    for line in lines[1:]:
        if not line.strip():
            adjusted.append(line)
            continue
        leading = len(line) - len(line.lstrip(" "))
        dedent = min(shift, leading)
        adjusted.append(line[dedent:])
    return "".join(adjusted)


class _AtomicUnwrapExprProbe(_AtomExprProbe):
    """True when unwrapping `cast(T, expr)` to `expr` never alters parent operator precedence."""

    visit_List = _AtomExprProbe._mark
    visit_Tuple = _AtomExprProbe._mark
    visit_Set = _AtomExprProbe._mark
    visit_Dict = _AtomExprProbe._mark
    visit_ListComp = _AtomExprProbe._mark
    visit_SetComp = _AtomExprProbe._mark
    visit_DictComp = _AtomExprProbe._mark
    visit_GeneratorExp = _AtomExprProbe._mark
    visit_JoinedStr = _AtomExprProbe._mark

    @classmethod
    def is_atomic(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_atom


class _ProtocolAstChecks(ast.NodeVisitor):
    """Shallow AST structural checks avoiding foreign class-pattern type switches."""

    def __init__(self) -> None:
        self.bit_or = False
        self.bare_target = False
        self.target_name = ""
        self.cast_attr_alias = ""
        self.call_name = ""
        self.type_checking_if: ast.If | None = None
        self.typing_aliases: list[str] = []
        self.has_typing_any = False
        self._walk_deep = False
        self._excluded_ids: frozenset[int] = frozenset()
        self._allowed_names: frozenset[str] = frozenset()
        self._word_re: re.Pattern[str] | None = None
        self._slice_node: ast.expr | None = None
        self._has_slice = False
        self._tuple_elts: tuple[ast.expr, ...] = ()
        self._abstract_methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self._typevar_names: set[str] = set()
        self._type_param_names: set[str] = set()
        self._matched_name_nodes: list[ast.Name] = []
        self._matched_name_ids: set[str] = set()
        self._starred_name_ids: set[str] = set()
        self._ann_mentioned = False
        self._wrapped_field = ""
        self._self_attr = ""
        self._in_init_body = False

    def visit(self, node: ast.AST) -> None:
        if self._excluded_ids and id(node) in self._excluded_ids:
            return
        super().visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        if self._walk_deep:
            super().generic_visit(node)

    def visit_BitOr(self, node: ast.BitOr) -> None:
        del node
        self.bit_or = True

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.visit(node.op)
        if self._walk_deep:
            super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.target_name:
            self.bare_target = True
            self._ann_mentioned = True
        if node.id in self._allowed_names:
            self._matched_name_nodes.append(node)
            self._matched_name_ids.add(node.id)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _CollapseAstProbe().name_id(node.value) == self.target_name:
            self.bare_target = True
        if self._slice_node is None:
            self._slice_node = node.slice
            self._has_slice = True
            elt_probe = _ProtocolAstChecks()
            elt_probe.visit(node.slice)
            self._tuple_elts = elt_probe._tuple_elts
        if self._walk_deep:
            super().generic_visit(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._tuple_elts = tuple(node.elts)
        if self._walk_deep:
            super().generic_visit(node)

    def visit_Starred(self, node: ast.Starred) -> None:
        starred_id = _CollapseAstProbe().name_id(node.value)
        if starred_id is not None and starred_id in self._allowed_names:
            self._starred_name_ids.add(starred_id)
        if self._walk_deep:
            super().generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        text = _StringLiteralProbe.of(node)
        if not text:
            return
        if self._word_re is not None and self._word_re.search(text):
            self._ann_mentioned = True
        stripped = text.strip()
        if stripped == self.target_name or stripped.startswith(f"{self.target_name}["):
            self.bare_target = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        recv_name = _CollapseAstProbe().name_id(node.value)
        if node.attr == "cast" and recv_name is not None:
            self.cast_attr_alias = recv_name
        if recv_name == "self":
            self._self_attr = node.attr
        if node.attr == self.target_name:
            self._ann_mentioned = True
        if self._walk_deep:
            super().generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if _is_abstract_method(node):
            self._abstract_methods.append(node)
        if node.name != "__init__" or not self.target_name:
            return
        if self._wrapped_field:
            return
        all_params = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *vararg_parameters(node.args),
            *kwarg_parameters(node.args),
        )
        for param in all_params:
            for ann in declared_annotations(param):
                if _ProtocolAstChecks.annotation_mentions_name(ann, self.target_name):
                    self._wrapped_field = param.arg
                    return
        prev = self._in_init_body
        self._in_init_body = True
        try:
            for init_stmt in node.body:
                if self._wrapped_field:
                    return
                self.visit(init_stmt)
        finally:
            self._in_init_body = prev

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if _is_abstract_method(node):
            self._abstract_methods.append(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        target_name = _CollapseAstProbe().name_id(node.targets[0])
        if target_name is None:
            return
        if _ProtocolAstChecks.direct_call_name(node.value) in _TYPEVAR_CONSTRUCTOR_NAMES:
            self._typevar_names.add(target_name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not self.target_name or self._wrapped_field:
            return
        if not _ProtocolAstChecks.annotation_mentions_name(node.annotation, self.target_name):
            return
        if self._in_init_body:
            attr_pair = _ProtocolAstChecks.self_attr_name(node.target)
            if attr_pair:
                self._wrapped_field = attr_pair
        else:
            attr_name = _CollapseAstProbe().name_id(node.target)
            if attr_name:
                self._wrapped_field = attr_name

    def visit_TypeVar(self, node: ast.TypeVar) -> None:
        self._type_param_names.add(node.name)

    def visit_ParamSpec(self, node: ast.ParamSpec) -> None:
        self._type_param_names.add(node.name)

    def visit_TypeVarTuple(self, node: ast.TypeVarTuple) -> None:
        self._type_param_names.add(node.name)

    def visit_Call(self, node: ast.Call) -> None:
        name = _CollapseAstProbe().name_id(node.func)
        if name is not None:
            self.call_name = name
        if self._walk_deep:
            super().generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        if _CollapseAstProbe().name_id(node.test) == "TYPE_CHECKING" and not node.orelse:
            self.type_checking_if = node
        if self._walk_deep:
            super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name in _TYPING_MODULE_NAMES:
                self.typing_aliases.append(alias.asname or alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module in _TYPING_MODULE_NAMES:
            if any((alias.asname or alias.name) == "Any" for alias in node.names):
                self.has_typing_any = True

    @classmethod
    def self_attr_name(cls, node: ast.AST) -> str:
        probe = cls()
        probe.visit(node)
        return probe._self_attr

    @classmethod
    def subscript_typevar_items(
        cls,
        base: ast.expr,
        typevar_names: frozenset[str],
    ) -> tuple[str, ...]:
        if not typevar_names:
            return ()
        slice_probe = cls()
        slice_probe.visit(base)
        slice_node = slice_probe._slice_node
        if slice_node is None:
            return ()
        walk = cls()
        walk._walk_deep = True
        walk._allowed_names = typevar_names
        walk.visit(slice_node)
        items: list[str] = []
        seen: set[str] = set()
        for name_node in walk._matched_name_nodes:
            if name_node.id in seen:
                continue
            seen.add(name_node.id)
            prefix = "*" if name_node.id in walk._starred_name_ids else ""
            items.append(f"{prefix}{name_node.id}")
        return tuple(items)

    @classmethod
    def subscript_is_direct_typevar_passthrough(
        cls,
        base: ast.expr,
        typevar_names: frozenset[str],
    ) -> bool:
        if not typevar_names:
            return False
        probe = cls()
        probe.visit(base)
        if probe._slice_node is None:
            return False
        elts = probe._tuple_elts or (probe._slice_node,)
        seen: set[str] = set()
        for elt in elts:
            item_probe = cls()
            item_probe._allowed_names = typevar_names
            item_probe.visit(elt)
            if item_probe._starred_name_ids:
                tv_id = next(iter(item_probe._starred_name_ids))
            elif len(item_probe._matched_name_nodes) == 1:
                tv_id = item_probe._matched_name_nodes[0].id
            else:
                return False
            if tv_id in seen:
                return False
            seen.add(tv_id)
        return True

    @classmethod
    def direct_abstract_methods(
        cls, class_node: ast.ClassDef
    ) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
        probe = cls()
        for stmt in class_node.body:
            probe.visit(stmt)
        return tuple(probe._abstract_methods)

    @classmethod
    def module_typevar_names(cls, tree_mod: ast.Module) -> frozenset[str]:
        probe = cls()
        for stmt in tree_mod.body:
            probe.visit(stmt)
        return frozenset(probe._typevar_names)

    @classmethod
    def type_param_names(cls, params: Sequence[ast.type_param]) -> frozenset[str]:
        if not params:
            return frozenset()
        probe = cls()
        for param in params:
            probe.visit(param)
        return frozenset(probe._type_param_names)

    @classmethod
    def collect_allowed_name_nodes(
        cls, root: ast.AST, allowed: frozenset[str]
    ) -> tuple[ast.Name, ...]:
        if not allowed:
            return ()
        probe = cls()
        probe._walk_deep = True
        probe._allowed_names = allowed
        probe.visit(root)
        return tuple(probe._matched_name_nodes)

    @classmethod
    def collect_names_excluding_subtrees(
        cls,
        root: ast.AST,
        allowed: frozenset[str],
        excluded_ids: frozenset[int],
    ) -> frozenset[str]:
        if not allowed:
            return frozenset()
        probe = cls()
        probe._walk_deep = True
        probe._allowed_names = allowed
        probe._excluded_ids = excluded_ids
        probe.visit(root)
        return frozenset(probe._matched_name_ids)

    @classmethod
    def annotation_mentions_name(cls, ann: ast.expr, target_name: str) -> bool:
        probe = cls()
        probe._walk_deep = True
        probe.target_name = target_name
        probe._word_re = re.compile(rf"\b{re.escape(target_name)}\b")
        probe.visit(ann)
        return probe._ann_mentioned

    @classmethod
    def class_wrapped_contract_field(cls, class_node: ast.ClassDef, contract_name: str) -> str:
        probe = cls()
        probe.target_name = contract_name
        for stmt in class_node.body:
            if probe._wrapped_field:
                return probe._wrapped_field
            probe.visit(stmt)
        return probe._wrapped_field

    @classmethod
    def is_bitor_binop(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.bit_or

    @classmethod
    def cast_arg_matches_bare_target(cls, arg: ast.expr, target_name: str) -> bool:
        probe = cls()
        probe.target_name = target_name
        probe.visit(arg)
        return probe.bare_target

    @classmethod
    def cast_attr_module_alias(cls, func: ast.expr) -> str:
        probe = cls()
        probe.visit(func)
        return probe.cast_attr_alias

    @classmethod
    def direct_call_name(cls, expr: ast.expr) -> str:
        probe = cls()
        probe.visit(expr)
        return probe.call_name

    @classmethod
    def as_type_checking_if(cls, stmt: ast.stmt) -> ast.If | None:
        probe = cls()
        probe.visit(stmt)
        return probe.type_checking_if

    @classmethod
    def collect_typing_import_aliases(cls, imp: ast.stmt) -> tuple[str, ...]:
        probe = cls()
        probe.visit(imp)
        return tuple(probe.typing_aliases)

    @classmethod
    def imports_typing_any(cls, stmt: ast.stmt) -> bool:
        probe = cls()
        probe.visit(stmt)
        return probe.has_typing_any


class _ProtocolRefCollector(_ScopedRefCollectorBase):
    """Collect safe type-position references and `cast(...)` unwraps for `target_name`."""

    def __init__(
        self,
        target_name: str,
        owner_name: str,
        excluded_ids: frozenset[int],
        *,
        allow_isinstance_rewrite: bool,
        in_owner_file: bool,
        owner_lineno: int,
        has_future_annotations: bool,
        source: str = "",
        unwrap_bare_cast: bool = False,
        collapse_subscript: bool = False,
        reject_subscript_refs: bool = False,
        typing_module_aliases: frozenset[str] = _TYPING_MODULE_NAMES,
        module_typevars: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(
            target_name,
            owner_name,
            excluded_ids,
            in_owner_file=in_owner_file,
            owner_lineno=owner_lineno,
            has_future_annotations=has_future_annotations,
        )
        self._isinstance_allowed = allow_isinstance_rewrite
        self._source = source
        self._source_lines_bytes = tuple(
            line.encode("utf-8") for line in source.splitlines(keepends=True)
        )
        self._unwrap_bare_cast = unwrap_bare_cast
        self._collapse_subscript = collapse_subscript
        self._reject_subscript_refs = reject_subscript_refs
        self._typing_module_aliases = typing_module_aliases
        self._module_typevars = module_typevars
        self._eager_annotation_depth = 0
        self._active_fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self._class_tvar_stack: list[frozenset[str]] = []
        self._collapsed_subscripts_by_fn: dict[int, list[ast.Subscript]] = {}
        self._word_re = re.compile(rf"\b{re.escape(target_name)}\b")
        self.string_annotation_lines: list[tuple[int, int, int]] = []
        self.range_replacements: list[tuple[int, int, int, int, str]] = []
        self.uses_owner_name = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        class_tvars: set[str] = set()
        if self._module_typevars:
            for base in node.bases:
                if _base_simple_name(base) != self._target:
                    class_tvars.update(
                        n.id for n in _collect_allowed_name_nodes(base, self._module_typevars)
                    )
        class_tvars.update(_type_param_names(node.type_params))
        self._class_tvar_stack.append(frozenset(class_tvars))
        try:
            super().visit_ClassDef(node)
        finally:
            self._class_tvar_stack.pop()

    def _check_function_collapsed_tvars(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        collapsed = self._collapsed_subscripts_by_fn.pop(id(node), ())
        if not collapsed or not self._module_typevars:
            return
        if self.unsafe_ref:
            return
        dropped_tvars: set[str] = set()
        collapsed_ids = frozenset(id(sub) for sub in collapsed)
        for sub in collapsed:
            dropped_tvars.update(
                n.id for n in _collect_allowed_name_nodes(sub.slice, self._module_typevars)
            )
        if not dropped_tvars:
            return
        surviving_tvars: set[str] = set(_type_param_names(node.type_params))
        for enclosing_tvars in self._class_tvar_stack:
            surviving_tvars.update(enclosing_tvars)
        all_params = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *vararg_parameters(node.args),
            *kwarg_parameters(node.args),
        )
        for param in all_params:
            for ann in declared_annotations(param):
                surviving_tvars.update(
                    _collect_names_excluding_subtrees(ann, self._module_typevars, collapsed_ids)
                )
        orphaned = frozenset(dropped_tvars - surviving_tvars)
        if not orphaned:
            return
        for stmt in node.body:
            body_orphans = _collect_names_excluding_subtrees(stmt, orphaned, collapsed_ids)
            if body_orphans:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"collapsing subscripted `{self._target}` to `{self._owner_name}` in "
                    f"`{node.name}` (line {node.lineno}) would leave TypeVar(s) "
                    f"{', '.join(sorted(body_orphans))} unbound in function body."
                )
                return
        ret_orphan_nodes: list[ast.Name] = [
            name_node
            for ret_ann in declared_annotations(node)
            for name_node in _collect_allowed_name_nodes(ret_ann, orphaned)
            if not _node_within_any_subscript(name_node, collapsed)
        ]
        if not ret_orphan_nodes:
            return
        if not self._unwrap_bare_cast:
            names_csv = ", ".join(sorted({n.id for n in ret_orphan_nodes}))
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"collapsing subscripted `{self._target}` to non-generic `{self._owner_name}` in "
                f"`{node.name}` (line {node.lineno}) would leave TypeVar(s) {names_csv} unbound."
            )
            return
        for name_node in ret_orphan_nodes:
            end_lns = end_line_numbers(name_node)
            end_cols = end_column_offsets(name_node)
            if not end_lns or not end_cols:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"cannot rewrite unbound TypeVar `{name_node.id}` in `{node.name}` return annotation."
                )
                return
            self.range_replacements.append(
                (name_node.lineno, name_node.col_offset, end_lns[0], end_cols[0], self._owner_name)
            )
            self.uses_owner_name = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._active_fn_stack.append(node)
        try:
            super().visit_FunctionDef(node)
        finally:
            self._active_fn_stack.pop()
        self._check_function_collapsed_tvars(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._active_fn_stack.append(node)
        try:
            super().visit_AsyncFunctionDef(node)
        finally:
            self._active_fn_stack.pop()
        self._check_function_collapsed_tvars(node)

    def _visit_eager_type_expr(self, node: ast.AST) -> None:
        self._eager_annotation_depth += 1
        try:
            self._visit_annotation(node)
        finally:
            self._eager_annotation_depth -= 1

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _base_simple_name(node.annotation) == "TypeAlias":
            self.visit(node.target)
            self._visit_annotation(node.annotation)
            value = node.value
            if value is not None:
                self._visit_eager_type_expr(value)
            return
        super().visit_AnnAssign(node)

    def _is_module_level_simple_target(self, targets: Sequence[ast.expr]) -> bool:
        if self._deferred_scope_depth != 0 or len(targets) != 1:
            return False
        return _CollapseAstProbe().name_id(targets[0]) is not None

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self.visit(target)
        if self._is_module_level_simple_target(node.targets) and _ProtocolAstChecks.is_bitor_binop(
            node.value
        ):
            self._visit_eager_type_expr(node.value)
            return
        self.visit(node.value)

    def _allow_isinstance_rewrite(self) -> bool:
        return self._isinstance_allowed

    def _is_redundant_owner_cast_value(self, expr: ast.expr) -> bool:
        if self._in_owner_class_body and _CollapseAstProbe().name_id(expr) == "self":
            return True
        return _ProtocolAstChecks.direct_call_name(expr) == self._owner_name

    def _can_unwrap_cast_call(self, node: ast.Call) -> bool:
        if len(node.args) != 2 or node.keywords:
            return False
        if not self._source_lines_bytes:
            return False
        if not _ProtocolAstChecks.cast_arg_matches_bare_target(node.args[0], self._target):
            return False
        return self._unwrap_bare_cast or self._is_redundant_owner_cast_value(node.args[1])

    def _try_unwrap_cast_call(self, node: ast.Call) -> bool:
        if not self._can_unwrap_cast_call(node):
            return False
        call_end_ln = node.end_lineno
        call_end_col = node.end_col_offset
        if call_end_ln is None or call_end_col is None:
            return False
        expr = node.args[1]
        expr_src = _extract_node_source_utf8(self._source_lines_bytes, expr)
        if expr_src is None:
            return False
        inner_finder = _AnyReferenceFinder(self._target, frozenset())
        inner_finder.visit(expr)
        if inner_finder.found:
            inner_collector = _ProtocolRefCollector(
                self._target,
                self._owner_name,
                self._excluded,
                allow_isinstance_rewrite=self._isinstance_allowed,
                in_owner_file=self._in_owner_file,
                owner_lineno=self._owner_lineno,
                has_future_annotations=self._has_future_annotations,
                source=self._source,
                unwrap_bare_cast=self._unwrap_bare_cast,
                collapse_subscript=self._collapse_subscript,
                typing_module_aliases=self._typing_module_aliases,
            )
            inner_collector.visit(expr)
            if inner_collector.unsafe_ref:
                self.unsafe_ref = True
                self.unsafe_reason = inner_collector.unsafe_reason
                return True
            inner_ranges = _collect_all_range_replacements(
                self._source,
                inner_collector,
                self._target,
                self._owner_name,
            )
            expr_src = _apply_ranges_to_slice(
                self._source_lines_bytes,
                expr.lineno,
                expr.col_offset,
                expr.end_lineno or expr.lineno,
                expr.end_col_offset or expr.col_offset,
                inner_ranges,
            )
            if inner_collector.uses_owner_name:
                self.uses_owner_name = True
        unwrapped = _reindent_unwrapped_expr(
            expr_src,
            call_col=node.col_offset,
            expr_col=expr.col_offset,
        )
        if not _AtomicUnwrapExprProbe.is_atomic(expr):
            unwrapped = f"({unwrapped})"
        self.range_replacements.append(
            (node.lineno, node.col_offset, call_end_ln, call_end_col, unwrapped)
        )
        return True

    def _visit_cast_call(self, node: ast.Call) -> None:
        if self._try_unwrap_cast_call(node):
            return
        super()._visit_cast_call(node)

    def visit_Call(self, node: ast.Call) -> None:
        mod_alias = _ProtocolAstChecks.cast_attr_module_alias(node.func)
        if mod_alias in self._typing_module_aliases and len(node.args) >= 2:
            self._visit_cast_call(node)
            return
        super().visit_Call(node)

    def _try_collapse_target_subscript(self, node: ast.Subscript) -> bool:
        if self._annotation_depth <= 0 or not self._collapse_subscript:
            return False
        if _CollapseAstProbe().name_id(node.value) != self._target:
            return False
        end_ln = node.end_lineno
        end_col = node.end_col_offset
        if end_ln is None or end_col is None:
            return False
        if not self._has_future_annotations and self._precedes_owner_at_import_time(node.lineno):
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"import-time annotation referencing `{self._target}` at line {node.lineno} "
                f"precedes `{self._owner_name}` (line {self._owner_lineno})."
            )
            return True
        self.range_replacements.append(
            (node.lineno, node.col_offset, end_ln, end_col, self._owner_name)
        )
        if self._active_fn_stack:
            self._collapsed_subscripts_by_fn.setdefault(
                id(self._active_fn_stack[-1]), []
            ).append(node)
        self.uses_owner_name = True
        return True

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            self._reject_subscript_refs
            and _CollapseAstProbe().name_id(node.value) == self._target
        ):
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"cannot rewrite subscripted `{self._target}[...]` to partially-specialized "
                f"`{self._owner_name}` at line {node.lineno}: generic parameter arity differs."
            )
            return
        if self._try_collapse_target_subscript(node):
            return
        super().visit_Subscript(node)

    def _reject_eager_forward_ref(self, node: ast.Name) -> bool:
        if node.id != self._target or self._eager_annotation_depth <= 0:
            return False
        if not self._precedes_owner_at_import_time(node.lineno):
            return False
        self.unsafe_ref = True
        self.unsafe_reason = (
            f"import-time type alias referencing `{self._target}` at line {node.lineno} "
            f"precedes `{self._owner_name}` (line {self._owner_lineno})."
        )
        return True

    def visit_Name(self, node: ast.Name) -> None:
        if self._reject_eager_forward_ref(node):
            return
        before = len(self.span_replacements)
        super().visit_Name(node)
        if len(self.span_replacements) > before:
            self.uses_owner_name = True

    def visit_Constant(self, node: ast.Constant) -> None:
        if self._annotation_depth <= 0:
            return
        text = _StringLiteralProbe.of(node)
        if not text or not self._word_re.search(text):
            return
        if not _is_single_line_constant(node):
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"multiline string annotation referencing `{self._target}` at line {node.lineno} "
                "cannot be span-rewritten."
            )
            return
        end_col = node.end_col_offset
        if end_col is not None:
            self.string_annotation_lines.append((node.lineno, node.col_offset, end_col))
            self.uses_owner_name = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"attribute reference `.{self._target}` at line {node.lineno} "
                "cannot be safely rewritten."
            )
            return
        if _CollapseAstProbe().name_id(node.value) == self._target:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"attribute access `{self._target}.{node.attr}` at line {node.lineno} "
                "cannot be safely rewritten."
            )
            return
        self.generic_visit(node)


def _line_byte_starts(source_lines_bytes: Sequence[bytes]) -> list[int]:
    starts = [0]
    offset = 0
    for line_b in source_lines_bytes:
        offset += len(line_b)
        starts.append(offset)
    return starts


def _apply_ranges_to_slice(
    source_lines_bytes: Sequence[bytes],
    start_ln: int,
    start_col: int,
    end_ln: int,
    end_col: int,
    ranges: Sequence[tuple[int, int, int, int, str]],
) -> str:
    """Apply `(ln0, col0, ln1, col1, repl)` replacements inside a sliced AST byte region."""
    starts = _line_byte_starts(source_lines_bytes)
    full_bytes = b"".join(source_lines_bytes)
    base_start = starts[start_ln - 1] + start_col
    base_end = starts[end_ln - 1] + end_col
    chunk = full_bytes[base_start:base_end]
    rel_edits: list[tuple[int, int, bytes]] = []
    for ln0, c0, ln1, c1, repl in ranges:
        abs0 = starts[ln0 - 1] + c0
        abs1 = starts[ln1 - 1] + c1
        if abs0 < base_start or abs1 > base_end:
            continue
        rel_edits.append((abs0 - base_start, abs1 - base_start, repl.encode("utf-8")))
    for rel0, rel1, repl_b in sorted(rel_edits, key=lambda item: (item[0], item[1]), reverse=True):
        chunk = chunk[:rel0] + repl_b + chunk[rel1:]
    return chunk.decode("utf-8")


def _collect_all_range_replacements(
    source: str,
    collector: _ProtocolRefCollector,
    old_name: str,
    new_name: str,
) -> list[tuple[int, int, int, int, str]]:
    """Combine single-line name spans, string annotations, and multiline range replacements."""
    out: list[tuple[int, int, int, int, str]] = list(collector.range_replacements)
    for ln, c0, c1, repl in collector.span_replacements:
        out.append((ln, c0, ln, c1, repl))
    for ln, c0, c1, repl in _string_annotation_span_replacements(
        source,
        collector.string_annotation_lines,
        old_name,
        new_name,
    ):
        out.append((ln, c0, ln, c1, repl))
    return out


def _apply_range_replacements_edits(
    file_path: str,
    source: str,
    replacements: Sequence[tuple[int, int, int, int, str]],
    rationale: str,
) -> tuple[SourceSpanEdit, ...]:
    """Emit minimal non-overlapping `SourceSpanEdit`s for UTF-8 AST range replacements."""
    if not replacements:
        return ()
    src_lines_bytes = [line.encode("utf-8") for line in source.splitlines(keepends=True)]
    starts = _line_byte_starts(src_lines_bytes)
    full_bytes = b"".join(src_lines_bytes)
    ordered = sorted(replacements, key=lambda item: (item[0], item[1], item[2], item[3]))
    windows: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    for ln0, c0, ln1, c1, repl in ordered:
        abs0 = starts[ln0 - 1] + c0
        abs1 = starts[ln1 - 1] + c1
        if windows and ln0 <= windows[-1][1]:
            w_start, w_end, w_items = windows[-1]
            windows[-1] = (w_start, max(w_end, ln1), [*w_items, (abs0, abs1, repl)])
        else:
            windows.append((ln0, ln1, [(abs0, abs1, repl)]))
    edits: list[SourceSpanEdit] = []
    for w_start, w_end, w_items in windows:
        win_start_byte = starts[w_start - 1]
        win_end_byte = starts[w_end]
        chunk = full_bytes[win_start_byte:win_end_byte]
        for abs0, abs1, repl in sorted(w_items, key=lambda item: (item[0], item[1]), reverse=True):
            rel0 = abs0 - win_start_byte
            rel1 = abs1 - win_start_byte
            chunk = chunk[:rel0] + repl.encode("utf-8") + chunk[rel1:]
        new_lines = tuple(chunk.decode("utf-8").splitlines(keepends=True))
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=w_start,
                end_line=w_end,
                replacement_lines=new_lines,
                rationale=rationale,
            )
        )
    return tuple(edits)


def _string_annotation_span_replacements(
    source: str,
    string_spans: Sequence[tuple[int, int, int]],
    old_name: str,
    new_name: str,
) -> list[tuple[int, int, int, str]]:
    """Expand string-literal annotations containing `old_name` into exact UTF-8 span replacements."""
    if not string_spans:
        return []
    src_lines = source.splitlines(keepends=True)
    word_re = re.compile(rf"\b{re.escape(old_name)}\b")
    out: list[tuple[int, int, int, str]] = []
    for lineno, col, end_col in string_spans:
        line_bytes = src_lines[lineno - 1].encode("utf-8")
        segment = line_bytes[col:end_col].decode("utf-8")
        for match in word_re.finditer(segment):
            start_b = col + len(segment[: match.start()].encode("utf-8"))
            end_b = col + len(segment[: match.end()].encode("utf-8"))
            out.append((lineno, start_b, end_b, new_name))
    return out


class _TopLevelClassCollector(ast.NodeVisitor):
    """Collect top-level `ast.ClassDef` nodes from a module body."""

    def __init__(self) -> None:
        self.classes: list[ast.ClassDef] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node)

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def in_module(cls, tree: ast.Module) -> tuple[ast.ClassDef, ...]:
        collector = cls()
        for stmt in tree.body:
            collector.visit(stmt)
        return tuple(collector.classes)


class _ThinModuleStatementProbe(ast.NodeVisitor):
    """True when a top-level statement is boilerplate allowed in an emptied contract module."""

    def __init__(self) -> None:
        self.allowed = False

    def visit_Import(self, node: ast.Import) -> None:
        self.allowed = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.allowed = True

    def visit_Expr(self, node: ast.Expr) -> None:
        self.allowed = bool(_StringLiteralProbe.of(node.value))

    def visit_Assign(self, node: ast.Assign) -> None:
        self.allowed = (
            len(node.targets) == 1 and _CollapseAstProbe().name_id(node.targets[0]) == "__all__"
        )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.allowed = _CollapseAstProbe().name_id(node.target) == "__all__"

    def visit_If(self, node: ast.If) -> None:
        self.allowed = (
            _CollapseAstProbe().name_id(node.test) == "TYPE_CHECKING" and not node.orelse
        )

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def is_boilerplate(cls, stmt: ast.stmt) -> bool:
        probe = cls()
        probe.visit(stmt)
        return probe.allowed


class _ExternalImportRetentionProbe(ast.NodeVisitor):
    """True when an import node retains a non-deleted symbol or bare module import."""

    def __init__(
        self,
        bindings: _TopLevelBindingsCollector,
        module_name: str,
        deleted_names: frozenset[str],
    ) -> None:
        self._bindings = bindings
        self._module_name = module_name
        self._deleted_names = deleted_names
        self.retains = False

    def visit_Import(self, node: ast.Import) -> None:
        if any(_import_matches_module(a.name, self._module_name) for a in node.names):
            self.retains = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved = self._bindings._resolve_import_from_module(node)
        if not _import_matches_module(resolved, self._module_name):
            return
        if any(a.name not in self._deleted_names for a in node.names):
            self.retains = True

    def generic_visit(self, node: ast.AST) -> None:
        return


def _cascading_dead_helper_protocols(
    snapshot: CodemodSourceSnapshot,
    contract: OverlapClass,
) -> tuple[ast.ClassDef, ...]:
    """Find same-module `Protocol` or pure-abstract helper `ABC` classes only used inside deleted classes."""
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    contract_parsed = parsed_by_path[contract.file_path]
    contract_mod = _CollapseAstProbe().as_module(contract_parsed.module)
    if contract_mod is None:
        return ()
    index = snapshot.overlap_class_index
    candidate_nodes: list[tuple[str, ast.ClassDef]] = []
    for cls_node in _TopLevelClassCollector.in_module(contract_mod):
        if id(cls_node) == id(contract.node):
            continue
        sym = index.symbol_for(file_path=contract.file_path, qualname=cls_node.name)
        if sym is None:
            continue
        facts = index.classes_by_symbol.get(sym)
        if facts is None:
            continue
        if index.descendant_symbols(sym):
            continue
        is_proto = _is_protocol_class(facts, index)
        if not is_proto:
            helper_oc = OverlapClass.for_symbol(snapshot, sym)
            helper_insp = _ContractBodyInspector.inspect(cls_node)
            if not _is_pure_abstract_contract_abc(helper_oc, helper_insp, index):
                continue
            if _registered_family_refusal_reason(snapshot, helper_oc):
                continue
            if _open_extension_ancestor_refusal_reason(snapshot, helper_oc):
                continue
        candidate_nodes.append((cls_node.name, cls_node))

    if not candidate_nodes:
        return ()
    all_finder = _AllExportFinder.in_module(contract_mod)
    deleted_ids: set[int] = {id(contract.node), *all_finder.excluded_ids()}
    cascaded: list[ast.ClassDef] = []
    changed = True
    while changed:
        changed = False
        remaining: list[tuple[str, ast.ClassDef]] = []
        for cls_name, cls_node in candidate_nodes:
            excluded_for_check = frozenset(deleted_ids | {id(cls_node)})
            referenced = False
            for parsed in snapshot.parsed_modules:
                if cls_name not in parsed.source:
                    continue
                finder = _AnyReferenceFinder(
                    cls_name,
                    excluded_for_check if parsed.file_path == contract.file_path else frozenset(),
                )
                finder.visit(parsed.module)
                if finder.found:
                    referenced = True
                    break
            if not referenced:
                cascaded.append(cls_node)
                deleted_ids.add(id(cls_node))
                changed = True
            else:
                remaining.append((cls_name, cls_node))
        candidate_nodes = remaining
    return tuple(cascaded)


def _is_module_emptied_by_deletions(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    module_name: str,
    deleted_class_nodes: Sequence[ast.ClassDef],
    deleted_names: frozenset[str],
) -> bool:
    """True when deleting `deleted_class_nodes` leaves a thin contract module completely empty."""
    if Path(file_path).name in _PROTECTED_FILENAMES:
        return False
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    parsed = parsed_by_path[file_path]
    tree_mod = _CollapseAstProbe().as_module(parsed.module)
    if tree_mod is None:
        return False
    deleted_ids = frozenset(id(n) for n in deleted_class_nodes)
    for stmt in tree_mod.body:
        if id(stmt) in deleted_ids:
            continue
        if not _ThinModuleStatementProbe.is_boilerplate(stmt):
            return False
    for other in snapshot.parsed_modules:
        if other.file_path == file_path or module_name not in other.source:
            continue
        bindings = _TopLevelBindingsCollector(other.module_name)
        bindings.collect_module(other.module)
        probe = _ExternalImportRetentionProbe(bindings, module_name, deleted_names)
        for imp in bindings.import_nodes:
            probe.visit(imp)
            if probe.retains:
                return False
    return True


def _import_matches_module(imported_module: str, target_module: str) -> bool:
    """True when `imported_module` equals `target_module` or shares it under a package prefix."""
    if imported_module == target_module:
        return True
    return imported_module.endswith(f".{target_module}")


def _resolve_owner_import_module(
    owner_module: str,
    contract_module: str,
    imported_contract_modules: Sequence[str],
) -> str:
    """Preserve any enclosing package prefix (e.g. `--root src/toad`) when importing `owner_module`."""
    suffix = f".{contract_module}"
    for imp_mod in imported_contract_modules:
        if imp_mod.endswith(suffix):
            prefix = imp_mod[: -len(contract_module)]
            if not owner_module.startswith(prefix):
                return f"{prefix}{owner_module}"
    return owner_module


def _binds_same_owner_import(
    bindings: _TopLevelBindingsCollector,
    owner_module_name: str,
    owner_name: str,
) -> bool:
    """True when `owner_name` in `bindings` already imports `owner_name` from `owner_module_name`."""
    for imp in bindings.import_nodes:
        imp_from = _CollapseAstProbe().as_import_from(imp)
        if imp_from is None:
            continue
        resolved = bindings._resolve_import_from_module(imp_from)
        if not _import_matches_module(resolved, owner_module_name):
            continue
        for alias in imp_from.names:
            bound = alias.asname or alias.name
            if alias.name == owner_name and bound == owner_name:
                return True
    return False


def _import_from_remaining_line(
    imp: ast.ImportFrom,
    dropped_names: frozenset[str],
) -> str:
    remaining = [alias for alias in imp.names if alias.name not in dropped_names]
    if not remaining:
        return ""
    indent = " " * imp.col_offset
    mod_str = f"{'.' * imp.level}{imp.module or ''}"
    rendered = [f"{a.name} as {a.asname}" if a.asname else a.name for a in remaining]
    if (imp.end_lineno or imp.lineno) > imp.lineno and len(rendered) > 3:
        inner = "".join(f"{indent}    {name},\n" for name in rendered)
        return f"{indent}from {mod_str} import (\n{inner}{indent})\n"
    names_str = ", ".join(rendered)
    return f"{indent}from {mod_str} import {names_str}\n"


def _type_checking_if_blocks(tree_mod: ast.Module) -> list[ast.If]:
    blocks: list[ast.If] = []
    for stmt in tree_mod.body:
        if_block = _ProtocolAstChecks.as_type_checking_if(stmt)
        if if_block is not None:
            blocks.append(if_block)
    return blocks


def _matches_deleted_contract_import(
    node: ast.AST,
    bindings: _TopLevelBindingsCollector,
    contract_module_name: str,
    deleted_names: frozenset[str],
) -> ast.ImportFrom | None:
    imp_from = _CollapseAstProbe().as_import_from(node)
    if imp_from is None:
        return None
    if not _import_matches_module(
        bindings._resolve_import_from_module(imp_from),
        contract_module_name,
    ):
        return None
    if not any(alias.name in deleted_names for alias in imp_from.names):
        return None
    return imp_from


def _matching_imports_in_module(
    tree_mod: ast.Module,
    bindings: _TopLevelBindingsCollector,
    contract_module_name: str,
    deleted_names: frozenset[str],
) -> tuple[list[ast.ImportFrom], list[tuple[ast.If, list[ast.ImportFrom]]]]:
    """Collect matching top-level and `if TYPE_CHECKING:` imports of `deleted_names`."""
    top_matches: list[ast.ImportFrom] = [
        imp_from
        for imp in bindings.import_nodes
        if (
            imp_from := _matches_deleted_contract_import(
                imp, bindings, contract_module_name, deleted_names
            )
        )
        is not None
    ]
    tc_matches: list[tuple[ast.If, list[ast.ImportFrom]]] = []
    for if_block in _type_checking_if_blocks(tree_mod):
        block_imps: list[ast.ImportFrom] = []
        for stmt in if_block.body:
            imp_from = _matches_deleted_contract_import(
                stmt, bindings, contract_module_name, deleted_names
            )
            if imp_from is not None:
                block_imps.append(imp_from)
        if block_imps:
            tc_matches.append((if_block, block_imps))
    return top_matches, tc_matches


def _has_local_contract_import(
    tree_mod: ast.Module,
    bindings: _TopLevelBindingsCollector,
    contract_module_name: str,
    deleted_names: frozenset[str],
    handled_ids: frozenset[int],
) -> int:
    """Return lineno of any unhandled local/conditional `ImportFrom` importing `deleted_names`, else 0."""
    for node in ast.walk(tree_mod):
        if id(node) in handled_ids:
            continue
        imp_from = _matches_deleted_contract_import(
            node, bindings, contract_module_name, deleted_names
        )
        if imp_from is not None:
            return imp_from.lineno
    return 0


def _typing_module_aliases_from_bindings(bindings: _TopLevelBindingsCollector) -> frozenset[str]:
    aliases: set[str] = set(_TYPING_MODULE_NAMES)
    for imp in bindings.import_nodes:
        aliases.update(_ProtocolAstChecks.collect_typing_import_aliases(imp))
    return frozenset(aliases)


def _typing_any_bound_in_type_checking(tree_mod: ast.Module) -> bool:
    for if_block in _type_checking_if_blocks(tree_mod):
        for stmt in if_block.body:
            if _ProtocolAstChecks.imports_typing_any(stmt):
                return True
    return False


def _binds_typing_any(bindings: _TopLevelBindingsCollector) -> bool:
    return _binds_same_owner_import(bindings, "typing", "Any") or _binds_same_owner_import(
        bindings, "typing_extensions", "Any"
    )


def _is_phantom_contract_symbol(
    snapshot: CodemodSourceSnapshot,
    symbol: str,
) -> bool:
    index = snapshot.overlap_class_index
    facts = index.classes_by_symbol.get(symbol)
    if facts is None:
        return False
    if _is_protocol_class(facts, index):
        return True
    cls = OverlapClass.for_symbol(snapshot, symbol)
    inspector = _ContractBodyInspector.inspect(cls.node)
    return _is_pure_abstract_contract_abc(cls, inspector, index, allow_empty_marker=True)


def _surviving_ancestors_have_abc(
    index: CompactClassFamilyIndex,
    subclass_symbol: str,
    contract_symbol: str,
    surviving_base_nodes: Sequence[ast.expr],
) -> bool:
    if any(_base_simple_name(b) == "ABC" for b in surviving_base_nodes):
        return True
    for anc_sym in index.ancestor_symbols(subclass_symbol):
        if anc_sym == contract_symbol or contract_symbol in index.ancestor_symbols(anc_sym):
            continue
        anc_facts = index.classes_by_symbol.get(anc_sym)
        if anc_facts is not None and anc_facts.is_abstract:
            return True
    return False


def _missing_abstract_method_nodes(
    index: CompactClassFamilyIndex,
    subclass: OverlapClass,
    contract: OverlapClass,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
    sub_own_members = subclass.facts.member_binding_names
    surviving_ancestor_members: set[str] = set()
    for anc_sym in index.ancestor_symbols(subclass.symbol):
        if anc_sym == contract.symbol or contract.symbol in index.ancestor_symbols(anc_sym):
            continue
        anc_facts = index.classes_by_symbol.get(anc_sym)
        if anc_facts is not None:
            surviving_ancestor_members.update(anc_facts.method_names)
    covered = sub_own_members | surviving_ancestor_members
    return tuple(
        abs_fn
        for abs_fn in _direct_abstract_method_nodes(contract.node)
        if abs_fn.name not in covered
    )


def _carry_abstract_methods_edit(
    *,
    snapshot: CodemodSourceSnapshot,
    subclass: OverlapClass,
    contract: OverlapClass,
    carried_nodes: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
    rationale: str,
) -> SourceSpanEdit:
    sub_ends = end_line_numbers(subclass.node)
    sub_end_ln = sub_ends[0] if sub_ends else subclass.node.lineno
    if sub_end_ln == subclass.node.lineno:
        names_csv = ", ".join(fn.name for fn in carried_nodes)
        raise NeedsInput(
            f"cannot carry `@abstractmethod`(s) {names_csv} into single-line class `{subclass.qualname}`.",
            NeededInput.OPERATION,
        )
    contract_lines = snapshot.sources_by_file_path[contract.file_path].splitlines(keepends=True)
    sub_lines = snapshot.sources_by_file_path[subclass.file_path].splitlines(keepends=True)
    body_indent = " " * (subclass.node.col_offset + 4)
    word_re = re.compile(rf"\b{re.escape(contract.facts.simple_name)}\b")
    carried_blocks: list[str] = []
    for fn_node in carried_nodes:
        fn_start = min((fn_node.lineno, *(dec.lineno for dec in fn_node.decorator_list)))
        fn_ends = end_line_numbers(fn_node)
        fn_end = fn_ends[0] if fn_ends else fn_node.lineno
        raw_block = contract_lines[fn_start - 1 : fn_end]
        non_empty_indents = [
            len(line) - len(line.lstrip(" ")) for line in raw_block if line.strip()
        ]
        min_indent = min(non_empty_indents) if non_empty_indents else 0
        carried_blocks.append("\n")
        for raw_line in raw_block:
            if not raw_line.strip():
                carried_blocks.append("\n")
            else:
                dedented = raw_line[min_indent:]
                rewritten = word_re.sub(subclass.facts.simple_name, dedented)
                carried_blocks.append(f"{body_indent}{rewritten}")
    tail = sub_lines[sub_end_ln - 1]
    if not tail.endswith("\n"):
        tail = f"{tail}\n"
    return SourceSpanEdit.from_replacement_lines(
        file_path=subclass.file_path,
        start_line=sub_end_ln,
        end_line=sub_end_ln,
        replacement_lines=(tail, *carried_blocks),
        rationale=rationale,
    )


def _drop_base_from_subclass_edits(
    snapshot: CodemodSourceSnapshot,
    subclass: OverlapClass,
    contract: OverlapClass,
    rationale: str,
) -> tuple[tuple[NominalSourceEdit, ...], tuple[str, ...]]:
    """Drop `contract` from `subclass`'s base list, carrying `ABC`, `Generic[...]`, and unimplemented `@abstractmethod`s when needed."""
    contract_simple = contract.facts.simple_name
    sub_source = snapshot.sources_by_file_path[subclass.file_path]
    header = ClassHeaderSpanSourceAuthority(subclass.node, sub_source)
    if not header.can_rewrite:
        raise NeedsInput(
            f"`{subclass.qualname}` has an unrewritable class header.",
            NeededInput.OPERATION,
        )

    index = snapshot.overlap_class_index
    contract_is_abstract_abc = contract.facts.is_abstract and not _is_protocol_class(
        contract.facts, index
    )
    surviving_base_nodes = [
        base for base in subclass.node.bases if _base_simple_name(base) != contract_simple
    ]
    dropped_base_nodes = [
        base for base in subclass.node.bases if _base_simple_name(base) == contract_simple
    ]
    new_bases: list[str] = [
        header.item_source_in(header.source, base) for base in surviving_base_nodes
    ]
    needed_imports: list[str] = []

    carried_abstract_nodes: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...] = (
        _missing_abstract_method_nodes(index, subclass, contract)
        if contract_is_abstract_abc
        else ()
    )
    if carried_abstract_nodes and subclass.file_path != contract.file_path:
        names_csv = ", ".join(fn.name for fn in carried_abstract_nodes)
        raise NeedsInput(
            f"dropping abstract base `{contract.qualname}` from `{subclass.qualname}` in another "
            f"module would drop `@abstractmethod` declaration(s): {names_csv}.",
            NeededInput.PROOF,
        )

    sub_has_abstract = bool(carried_abstract_nodes) or bool(
        _direct_abstract_method_nodes(subclass.node)
    )
    if contract_is_abstract_abc and sub_has_abstract:
        if not _surviving_ancestors_have_abc(
            index, subclass.symbol, contract.symbol, surviving_base_nodes
        ):
            new_bases.append("ABC")
            needed_imports.append("from abc import ABC")

    if not _class_is_generic(subclass.node, subclass.facts):
        typevar_names = _module_scoped_typevar_names(snapshot, subclass.file_path)
        surviving_tvs = tuple(
            dict.fromkeys(
                tv
                for base in surviving_base_nodes
                for tv in _base_generic_typevar_items(base, typevar_names)
            )
        )
        dropped_tvs = tuple(
            dict.fromkeys(
                tv
                for base in dropped_base_nodes
                for tv in _base_generic_typevar_items(base, typevar_names)
            )
        )
        if any(tv not in surviving_tvs for tv in dropped_tvs):
            all_tvs = tuple(dict.fromkeys((*surviving_tvs, *dropped_tvs)))
            new_bases.append(f"Generic[{', '.join(all_tvs)}]")
            needed_imports.append("from typing import Generic")

    edits: list[NominalSourceEdit] = list(
        header.source_edits(
            header.with_base_items(tuple(new_bases)),
            file_path=subclass.file_path,
            rationale=rationale,
        )
    )
    if carried_abstract_nodes:
        edits.append(
            _carry_abstract_methods_edit(
                snapshot=snapshot,
                subclass=subclass,
                contract=contract,
                carried_nodes=carried_abstract_nodes,
                rationale=rationale,
            )
        )
    return tuple(edits), tuple(needed_imports)


def _require_explicit_owner(
    snapshot: CodemodSourceSnapshot,
    contract: OverlapClass,
    replacement_file_path: str,
    replacement_qualname: str,
    req_methods: frozenset[str],
    req_attrs: frozenset[str],
) -> OverlapClass:
    """Resolve and validate an explicitly supplied replacement owner class."""
    index = snapshot.overlap_class_index
    owner = OverlapClass.require(
        snapshot,
        SourceRewriteTarget(
            file_path=replacement_file_path,
            qualname=replacement_qualname,
        ),
    )
    if owner.symbol == contract.symbol:
        raise NeedsInput(
            f"replacement owner for `{contract.qualname}` cannot be itself.",
            NeededInput.SOURCE_CHANGE,
        )
    owner_all, owner_methods = _mro_member_sets_for_class(index, owner.symbol)
    missing_methods = sorted(req_methods - owner_methods)
    missing_attrs = sorted(req_attrs - owner_all)
    if (missing_methods or missing_attrs) and not _has_unscanned_external_base(index, owner.symbol):
        missing = ", ".join([*missing_methods, *missing_attrs])
        raise NeedsInput(
            f"`{owner.qualname}` does not declare required contract member(s): {missing}.",
            NeededInput.PROOF,
        )
    return owner


def _has_any_contract_ref(
    snapshot: CodemodSourceSnapshot,
    contract: OverlapClass,
) -> bool:
    contract_name = contract.facts.simple_name
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    contract_mod = _CollapseAstProbe().as_module(parsed_by_path[contract.file_path].module)
    excluded_in_self: set[int] = {id(contract.node)}
    if contract_mod is not None:
        excluded_in_self.update(_AllExportFinder.in_module(contract_mod).excluded_ids())
    for parsed in snapshot.parsed_modules:
        if contract_name not in parsed.source:
            continue
        finder = _AnyReferenceFinder(
            contract_name,
            frozenset(excluded_in_self) if parsed.file_path == contract.file_path else frozenset(),
        )
        finder.visit(parsed.module)
        if finder.found:
            return True
    return False


def _auto_resolve_owner(
    snapshot: CodemodSourceSnapshot,
    contract: OverlapClass,
    req_methods: frozenset[str],
    req_attrs: frozenset[str],
    *,
    allow_phantom_fallback: bool = False,
) -> tuple[OverlapClass | None, bool]:
    """Resolve `(owner, is_dead)`:
    - `(None, True)`: dead unreferenced contract (0 refs, 0 descendants)
    - `(OverlapClass, False)`: unique single concrete nominal owner
    - `(None, False)`: 0-subclass, 0-satisfier typing-only phantom handle (only when `allow_phantom_fallback=True`)
    """
    index = snapshot.overlap_class_index
    has_any_ref = _has_any_contract_ref(snapshot, contract)
    all_descendants = tuple(index.descendant_symbols(contract.symbol))
    explicit_descendants = [
        desc_sym
        for desc_sym in all_descendants
        if (desc_cls := index.classes_by_symbol.get(desc_sym)) is not None
        and not _is_test_path(desc_cls.file_path)
    ]
    if not has_any_ref and not all_descendants:
        return (None, True)

    if explicit_descendants:
        roots = _minimal_inheritance_roots(index, explicit_descendants)
        if len(roots) == 1:
            root_sym = roots[0]
            subtree_syms = (root_sym, *index.descendant_symbols(root_sym))
            has_concrete = any(
                not _is_phantom_contract_symbol(snapshot, sym)
                for sym in subtree_syms
                if (cls := index.classes_by_symbol.get(sym)) is not None
                and not _is_test_path(cls.file_path)
            )
            if not has_concrete:
                child_names = ", ".join(
                    index.classes_by_symbol[sym].qualname
                    for sym in explicit_descendants
                    if sym in index.classes_by_symbol
                )
                raise NeedsInput(
                    f"`{contract.qualname}` only has abstract/Protocol descendant(s) ({child_names}) "
                    "and zero concrete subclasses; collapse the leaf phantom descendant(s) first.",
                    NeededInput.PROOF,
                )
            return (OverlapClass.for_symbol(snapshot, root_sym), False)
        raise NeedsInput(
            f"`{contract.qualname}` has {len(roots)} distinct inheriting subclass root(s); "
            "supply explicit `replacement_file_path` / `replacement_qualname` if collapsing to a common owner.",
            NeededInput.PROOF,
        )

    if all_descendants:
        raise NeedsInput(
            f"`{contract.qualname}` is subclassed in test file(s); cannot delete without migrating subclasses.",
            NeededInput.PROOF,
        )

    req_all = req_methods | req_attrs
    can_structural_match = (len(req_all) >= 2 and bool(req_methods)) or len(req_attrs) >= 3
    if can_structural_match:
        satisfiers = _structural_satisfiers(index, contract.symbol, req_methods, req_attrs)
        roots = _minimal_inheritance_roots(index, satisfiers)
        if len(roots) == 1:
            return (OverlapClass.for_symbol(snapshot, roots[0]), False)
        if len(roots) > 1:
            raise NeedsInput(
                f"`{contract.qualname}` has {len(roots)} structural owner root(s) in scanned sources; "
                "collapse-protocol requires 0 references (dead) or exactly 1 covering owner.",
                NeededInput.PROOF,
            )
        if allow_phantom_fallback:
            return (None, False)
        raise NeedsInput(
            f"`{contract.qualname}` has 0 structural owner root(s) in scanned sources; "
            "collapse-protocol requires 0 references (dead) or exactly 1 covering owner.",
            NeededInput.PROOF,
        )

    if allow_phantom_fallback:
        return (None, False)
    raise NeedsInput(
        f"`{contract.qualname}` has too few method requirements ({len(req_methods)} method(s), "
        f"{len(req_attrs)} attr(s)) for automatic structural owner resolution; "
        "supply explicit `replacement_file_path` / `replacement_qualname`.",
        NeededInput.PROOF,
    )


def _owner_name_is_shadowed(
    file_path: str,
    owner_file_path: str,
    owner_module_name: str,
    owner_name: str,
    bindings: _TopLevelBindingsCollector,
) -> bool:
    if file_path == owner_file_path or owner_name not in bindings.all_bound:
        return False
    return not _binds_same_owner_import(bindings, owner_module_name, owner_name)


class _ContractRewritePolicy(ABC):
    """Nominal replacement policy for rewriting references to a collapsed contract."""

    @property
    @abstractmethod
    def replacement_name(self) -> str: ...

    @property
    @abstractmethod
    def allow_isinstance_rewrite(self) -> bool: ...

    @property
    @abstractmethod
    def unwrap_bare_cast(self) -> bool: ...

    @property
    @abstractmethod
    def collapse_subscript(self) -> bool: ...

    @property
    def reject_subscript_refs(self) -> bool:
        return False

    @abstractmethod
    def default_rationale(self, contract: OverlapClass, contract_module: str, module_emptied: bool) -> str: ...

    @abstractmethod
    def drop_subclass_bases(
        self,
        snapshot: CodemodSourceSnapshot,
        contract: OverlapClass,
        rationale: str,
    ) -> tuple[list[NominalSourceEdit], dict[str, set[int]], dict[str, list[str]]]: ...

    @abstractmethod
    def owner_file_context(self, file_path: str) -> tuple[bool, int]: ...

    @abstractmethod
    def resolve_import_line(
        self,
        *,
        parsed: ParsedModule,
        tree_mod: ast.Module,
        bindings: _TopLevelBindingsCollector,
        contract: OverlapClass,
        contract_module: str,
        matching_imports: Sequence[ast.ImportFrom],
        has_future_ann: bool,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class _OwnerRewritePolicy(_ContractRewritePolicy):
    owner: OverlapClass
    owner_module: str
    allow_isinstance: bool
    owner_is_generic: bool
    adjacency: dict[str, frozenset[str]]
    owner_partial_generic_specialization: bool = False

    @property
    def replacement_name(self) -> str:
        return self.owner.facts.simple_name

    @property
    def allow_isinstance_rewrite(self) -> bool:
        return self.allow_isinstance

    @property
    def unwrap_bare_cast(self) -> bool:
        return False

    @property
    def collapse_subscript(self) -> bool:
        return not self.owner_is_generic

    @property
    def reject_subscript_refs(self) -> bool:
        return self.owner_partial_generic_specialization

    def default_rationale(self, contract: OverlapClass, contract_module: str, module_emptied: bool) -> str:
        suffix = (
            f" plus emptied thin contract module `{contract_module}`."
            if module_emptied
            else "."
        )
        return (
            f"Rewrites single-owner contract `{contract.qualname}` directly to "
            f"`{self.owner.qualname}` and deletes `{contract.qualname}`{suffix}"
        )

    def drop_subclass_bases(
        self,
        snapshot: CodemodSourceSnapshot,
        contract: OverlapClass,
        rationale: str,
    ) -> tuple[list[NominalSourceEdit], dict[str, set[int]], dict[str, list[str]]]:
        index = snapshot.overlap_class_index
        owner_lineage = frozenset((self.owner.symbol, *index.descendant_symbols(self.owner.symbol)))
        edits: list[NominalSourceEdit] = []
        dropped_base_owner_lines_by_file: dict[str, set[int]] = {}
        extra_imports_by_file: dict[str, list[str]] = {}
        for desc_sym in index.descendant_symbols(contract.symbol):
            desc_facts = index.classes_by_symbol.get(desc_sym)
            if desc_facts is None or contract.symbol not in desc_facts.resolved_base_symbols:
                continue
            if desc_sym not in owner_lineage:
                raise NeedsInput(
                    f"`{desc_facts.qualname}` explicitly inherits `{contract.qualname}` "
                    f"without inheriting `{self.owner.qualname}`; collapse cannot drop that base safely.",
                    NeededInput.PROOF,
                )
            sub_cls = OverlapClass.for_symbol(snapshot, desc_sym)
            sub_edits, sub_imports = _drop_base_from_subclass_edits(
                snapshot, sub_cls, contract, rationale
            )
            edits.extend(sub_edits)
            for imp_line in sub_imports:
                file_imps = extra_imports_by_file.setdefault(sub_cls.file_path, [])
                if imp_line not in file_imps:
                    file_imps.append(imp_line)
            dropped_base_owner_lines_by_file.setdefault(sub_cls.file_path, set()).add(
                sub_cls.node.lineno
            )
        return edits, dropped_base_owner_lines_by_file, extra_imports_by_file

    def owner_file_context(self, file_path: str) -> tuple[bool, int]:
        return (file_path == self.owner.file_path, self.owner.node.lineno)

    def resolve_import_line(
        self,
        *,
        parsed: ParsedModule,
        tree_mod: ast.Module,
        bindings: _TopLevelBindingsCollector,
        contract: OverlapClass,
        contract_module: str,
        matching_imports: Sequence[ast.ImportFrom],
        has_future_ann: bool,
    ) -> str:
        del tree_mod, has_future_ann
        file_path = parsed.file_path
        contract_name = contract.facts.simple_name
        owner_name = self.replacement_name
        if _owner_name_is_shadowed(
            file_path, self.owner.file_path, self.owner_module, owner_name, bindings
        ):
            raise NeedsInput(
                f"`{file_path}` already binds `{owner_name}` to another declaration; "
                f"rewriting `{contract_name}` to `{owner_name}` would shadow it.",
                NeededInput.PROOF,
            )
        if file_path == self.owner.file_path or owner_name in bindings.all_bound:
            return ""
        if _module_reaches(self.adjacency, self.owner_module, parsed.module_name):
            raise NeedsInput(
                f"rewriting `{contract.qualname}` to `{self.owner.qualname}` in `{parsed.module_name}` "
                f"would introduce an import cycle (`{self.owner_module}` already reaches "
                f"`{parsed.module_name}`).",
                NeededInput.PROOF,
            )
        owner_import_mod = _resolve_owner_import_module(
            self.owner_module,
            contract_module,
            tuple(bindings._resolve_import_from_module(imp) for imp in matching_imports),
        )
        return f"from {owner_import_mod} import {owner_name}"


@dataclass(frozen=True, slots=True)
class _PhantomFallbackPolicy(_ContractRewritePolicy):
    fallback_type: str

    @property
    def replacement_name(self) -> str:
        return self.fallback_type

    @property
    def allow_isinstance_rewrite(self) -> bool:
        return False

    @property
    def unwrap_bare_cast(self) -> bool:
        return True

    @property
    def collapse_subscript(self) -> bool:
        return True

    def default_rationale(self, contract: OverlapClass, contract_module: str, module_emptied: bool) -> str:
        suffix = (
            f" plus emptied thin contract module `{contract_module}`."
            if module_emptied
            else "."
        )
        return (
            f"Rewrites 0-subclass typing-only phantom `{contract.qualname}` to `{self.fallback_type}`, "
            f"unwraps `cast({contract.facts.simple_name}, ...)`, and deletes `{contract.qualname}`{suffix}"
        )

    def drop_subclass_bases(
        self,
        snapshot: CodemodSourceSnapshot,
        contract: OverlapClass,
        rationale: str,
    ) -> tuple[list[NominalSourceEdit], dict[str, set[int]], dict[str, list[str]]]:
        del snapshot, contract, rationale
        return [], {}, {}

    def owner_file_context(self, file_path: str) -> tuple[bool, int]:
        del file_path
        return (False, 0)

    def resolve_import_line(
        self,
        *,
        parsed: ParsedModule,
        tree_mod: ast.Module,
        bindings: _TopLevelBindingsCollector,
        contract: OverlapClass,
        contract_module: str,
        matching_imports: Sequence[ast.ImportFrom],
        has_future_ann: bool,
    ) -> str:
        del contract_module, matching_imports
        file_path = parsed.file_path
        contract_name = contract.facts.simple_name
        if self.fallback_type == "Any":
            if "Any" in bindings.all_bound and not _binds_typing_any(bindings):
                raise NeedsInput(
                    f"`{file_path}` already binds `Any` to a non-typing declaration; "
                    f"rewriting `{contract_name}` to `Any` would shadow it.",
                    NeededInput.PROOF,
                )
            if "Any" in bindings.all_bound:
                return ""
            if has_future_ann and _typing_any_bound_in_type_checking(tree_mod):
                return ""
            return "from typing import Any"
        if self.fallback_type in bindings.local_defs:
            raise NeedsInput(
                f"`{file_path}` shadows builtin `{self.fallback_type}`; "
                f"rewriting `{contract_name}` to `{self.fallback_type}` is unsafe.",
                NeededInput.PROOF,
            )
        return ""


@dataclass(frozen=True, kw_only=True)
class CollapseProtocolOperation(RepositorySourceReprovedOperation):
    """Eliminate a dead, single-owner, or 0-subclass phantom Protocol / pure-abstract ABC husk."""

    replacement_file_path: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    replacement_qualname: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    phantom_fallback_type: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )

    @classmethod
    def to_owner(
        cls,
        target: SourceRewriteTarget,
        replacement: SourceRewriteTarget,
        *,
        rationale: str = "",
    ) -> CollapseProtocolOperation:
        return cls(
            target=target,
            replacement_file_path=replacement.file_path,
            replacement_qualname=replacement.qualname,
            rationale=rationale,
        )

    @classmethod
    def phantom(
        cls,
        target: SourceRewriteTarget,
        *,
        replacement: SourceRewriteTarget | None = None,
        fallback_type: str | None = None,
        rationale: str = "",
    ) -> CollapseProtocolOperation:
        return cls(
            target=target,
            replacement_file_path=replacement.file_path if replacement is not None else None,
            replacement_qualname=replacement.qualname if replacement is not None else None,
            phantom_fallback_type=fallback_type,
            rationale=rationale,
        )

    def _plan_outcome(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
        def derive() -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
            fallback = self.phantom_fallback_type
            if fallback is not None and fallback not in _PHANTOM_FALLBACK_TYPES:
                raise NeedsInput(
                    f"invalid phantom_fallback_type `{fallback}`; expected one of: Any, object.",
                    NeededInput.OPERATION,
                )
            contract = OverlapClass.require(snapshot, self.target)
            index = snapshot.overlap_class_index
            is_proto = _is_protocol_class(contract.facts, index)
            inspector = _ContractBodyInspector.inspect(contract.node)
            allow_empty_marker = fallback is not None or bool(
                index.descendant_symbols(contract.symbol)
            )
            if not is_proto and not _is_pure_abstract_contract_abc(
                contract,
                inspector,
                index,
                allow_empty_marker=allow_empty_marker,
            ):
                raise NeedsInput(
                    f"`{contract.qualname}` is neither a `Protocol` nor a pure-abstract contract `ABC`; "
                    "use `collapse-mixin` for concrete-method bases.",
                    NeededInput.PROOF,
                )
            reg_reason = _registered_family_refusal_reason(snapshot, contract)
            if reg_reason:
                raise NeedsInput(reg_reason, NeededInput.PROOF)
            open_ext_reason = _open_extension_ancestor_refusal_reason(snapshot, contract)
            if open_ext_reason:
                raise NeedsInput(open_ext_reason, NeededInput.PROOF)

            parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
            contract_parsed = parsed_by_path[contract.file_path]
            contract_name = contract.facts.simple_name
            string_ref_reason = _string_import_refusal_reason(
                snapshot, contract_parsed.module_name, contract_name
            )
            if string_ref_reason:
                raise NeedsInput(string_ref_reason, NeededInput.PROOF)

            req_methods, req_attrs = _contract_required_members(snapshot, contract)
            is_dead = False
            if self.replacement_file_path is not None and self.replacement_qualname is not None:
                owner: OverlapClass | None = _require_explicit_owner(
                    snapshot,
                    contract,
                    self.replacement_file_path,
                    self.replacement_qualname,
                    req_methods,
                    req_attrs,
                )
            else:
                owner, is_dead = _auto_resolve_owner(
                    snapshot,
                    contract,
                    req_methods,
                    req_attrs,
                    allow_phantom_fallback=(fallback is not None),
                )

            cascaded_helpers = _cascading_dead_helper_protocols(snapshot, contract)
            deleted_class_nodes = (contract.node, *cascaded_helpers)
            deleted_names = frozenset(n.name for n in deleted_class_nodes)
            module_emptied = _is_module_emptied_by_deletions(
                snapshot,
                contract.file_path,
                contract_parsed.module_name,
                deleted_class_nodes,
                deleted_names,
            )

            if is_dead:
                rationale = self.rationale_text(
                    f"Deletes dead unreferenced contract `{contract.qualname}`"
                    + (
                        f" and its emptied thin contract module `{contract_parsed.module_name}`."
                        if module_emptied
                        else "."
                    )
                )
                return self._finalize_dead_edits(
                    snapshot,
                    contract,
                    deleted_class_nodes,
                    deleted_names,
                    module_emptied,
                    rationale,
                )

            if owner is None:
                policy: _ContractRewritePolicy = _PhantomFallbackPolicy(fallback or "Any")
            else:
                if is_proto:
                    wrapped_field = _owner_wraps_contract_field(snapshot, owner, contract_name)
                    if wrapped_field:
                        raise NeedsInput(
                            f"`{owner.qualname}` wraps `{contract.qualname}` via `{wrapped_field}`; "
                            f"collapsing `{contract.qualname}` into `{owner.qualname}` would make "
                            f"`{owner.qualname}.{wrapped_field}` self-referential and break structural callers.",
                            NeededInput.SOURCE_CHANGE,
                        )
                owner_parsed = parsed_by_path[owner.file_path]
                owner_lineage = frozenset((owner.symbol, *index.descendant_symbols(owner.symbol)))
                other_satisfiers = (
                    [
                        sym
                        for sym in _structural_satisfiers(
                            index, contract.symbol, req_methods, req_attrs
                        )
                        if sym not in owner_lineage
                    ]
                    if is_proto
                    else []
                )
                owner_typevar_names = _module_scoped_typevar_names(snapshot, owner.file_path)
                owner_dropped_bases = tuple(
                    base for base in owner.node.bases if _base_simple_name(base) == contract_name
                )
                owner_carried_tvs = tuple(
                    dict.fromkeys(
                        tv
                        for base in owner.node.bases
                        for tv in _base_generic_typevar_items(base, owner_typevar_names)
                    )
                )
                owner_dropped_tvs = tuple(
                    dict.fromkeys(
                        tv
                        for base in owner_dropped_bases
                        for tv in _base_generic_typevar_items(base, owner_typevar_names)
                    )
                )
                owner_partial_generic_specialization = bool(owner_dropped_tvs) and any(
                    not _base_is_direct_typevar_passthrough(base, owner_typevar_names)
                    for base in owner_dropped_bases
                )
                policy = _OwnerRewritePolicy(
                    owner=owner,
                    owner_module=owner_parsed.module_name,
                    allow_isinstance=(
                        not _is_protocol_class(owner.facts, index) and not other_satisfiers
                    ),
                    owner_is_generic=(
                        _class_is_generic(owner.node, owner.facts) or bool(owner_carried_tvs)
                    ),
                    owner_partial_generic_specialization=owner_partial_generic_specialization,
                    adjacency=_module_import_adjacency(
                        snapshot,
                        ignored_module=contract_parsed.module_name,
                        ignored_names=deleted_names,
                    ),
                )

            return self._finalize_rewrite_edits(
                snapshot,
                contract,
                policy,
                deleted_class_nodes,
                deleted_names,
                module_emptied,
            )

        return snapshot.retained_operation_derivation(
            (self, CollapseProtocolOperation._plan_outcome),
            derive,
        )

    def _finalize_dead_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        contract: OverlapClass,
        deleted_class_nodes: tuple[ast.ClassDef, ...],
        deleted_names: frozenset[str],
        module_emptied: bool,
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
        if module_emptied:
            return (
                (),
                (
                    SourceFileDeletion(
                        operation_type=type(self),
                        file_path=contract.file_path,
                        rationale=rationale,
                    ),
                ),
            )
        edits: list[NominalSourceEdit] = []
        for cls_node in deleted_class_nodes:
            start_ln, end_ln = _class_line_bounds(cls_node)
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=contract.file_path,
                    start_line=start_ln,
                    end_line=end_ln,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )
        parsed = {m.file_path: m for m in snapshot.parsed_modules}[contract.file_path]
        tree_mod = _CollapseAstProbe().as_module(parsed.module)
        if tree_mod is not None:
            _AllExportFinder.in_module(tree_mod).append_prune_edit(
                edits, contract.file_path, deleted_names, rationale
            )
        return (tuple(edits), ())

    def _finalize_rewrite_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        contract: OverlapClass,
        policy: _ContractRewritePolicy,
        deleted_class_nodes: tuple[ast.ClassDef, ...],
        deleted_names: frozenset[str],
        module_emptied: bool,
    ) -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        contract_parsed = parsed_by_path[contract.file_path]
        contract_name = contract.facts.simple_name
        replacement_name = policy.replacement_name
        rationale = self.rationale_text(
            policy.default_rationale(contract, contract_parsed.module_name, module_emptied)
        )
        edits, dropped_base_owner_lines_by_file, extra_imports_by_file = policy.drop_subclass_bases(
            snapshot, contract, rationale
        )
        deleted_class_lines = frozenset(node.lineno for node in deleted_class_nodes)

        for parsed in snapshot.parsed_modules:
            if contract_name not in parsed.source:
                continue
            file_path = parsed.file_path
            if module_emptied and file_path == contract.file_path:
                continue
            syntax = parsed.syntax_index
            tree_mod = syntax.module
            bindings = _TopLevelBindingsCollector(parsed.module_name)
            bindings.collect_module(tree_mod)

            # Carry source declarations across cache eviction, then take IDs
            # only from the exact tree visited below.
            excluded_ids = {
                id(base)
                for line in dropped_base_owner_lines_by_file.get(file_path, ())
                for base in syntax.classes_by_line[line].bases
                if _base_simple_name(base) == contract_name
            }
            if file_path == contract.file_path:
                excluded_ids.update(
                    id(syntax.classes_by_line[line]) for line in deleted_class_lines
                )
                excluded_ids.update(_AllExportFinder.in_module(tree_mod).excluded_ids())

            top_imports, tc_import_blocks = _matching_imports_in_module(
                tree_mod, bindings, contract_parsed.module_name, deleted_names
            )
            all_matching_imports: list[ast.ImportFrom] = [
                *top_imports,
                *(imp for _, block_imps in tc_import_blocks for imp in block_imps),
            ]
            handled_import_ids = frozenset(id(imp) for imp in all_matching_imports)
            local_imp_ln = _has_local_contract_import(
                tree_mod,
                bindings,
                contract_parsed.module_name,
                deleted_names,
                handled_import_ids,
            )
            if local_imp_ln:
                raise NeedsInput(
                    f"`{contract_name}` is imported inside a local scope at `{file_path}:{local_imp_ln}`; "
                    "cannot rewrite safely without missing references.",
                    NeededInput.PROOF,
                )

            in_contract_file = file_path == contract.file_path
            if not in_contract_file and not all_matching_imports:
                continue

            for imp in all_matching_imports:
                if any(alias.name == contract_name and alias.asname for alias in imp.names):
                    raise NeedsInput(
                        f"`{contract_name}` is imported with an alias in `{file_path}`.",
                        NeededInput.PROOF,
                    )

            has_future_ann = _module_has_future_annotations(tree_mod)
            in_owner_file, owner_lineno = policy.owner_file_context(file_path)
            collector = _ProtocolRefCollector(
                contract_name,
                replacement_name,
                frozenset(excluded_ids),
                allow_isinstance_rewrite=policy.allow_isinstance_rewrite,
                in_owner_file=in_owner_file,
                owner_lineno=owner_lineno,
                has_future_annotations=has_future_ann,
                source=parsed.source,
                unwrap_bare_cast=policy.unwrap_bare_cast,
                collapse_subscript=policy.collapse_subscript,
                reject_subscript_refs=policy.reject_subscript_refs,
                typing_module_aliases=_typing_module_aliases_from_bindings(bindings),
                module_typevars=_module_scoped_typevar_names(snapshot, file_path),
            )
            collector.visit(tree_mod)
            if collector.unsafe_ref:
                raise NeedsInput(
                    collector.unsafe_reason
                    or f"`{contract_name}` has non-rewritable reference in `{file_path}`.",
                    NeededInput.PROOF,
                )

            all_ranges = _collect_all_range_replacements(
                parsed.source,
                collector,
                contract_name,
                replacement_name,
            )
            replacement_import_line = (
                policy.resolve_import_line(
                    parsed=parsed,
                    tree_mod=tree_mod,
                    bindings=bindings,
                    contract=contract,
                    contract_module=contract_parsed.module_name,
                    matching_imports=all_matching_imports,
                    has_future_ann=has_future_ann,
                )
                if collector.uses_owner_name
                else ""
            )

            extra_file_imports = [
                imp_line
                for imp_line in extra_imports_by_file.get(file_path, ())
                if imp_line.rsplit(" ", 1)[-1] not in bindings.all_bound
            ]
            all_added_imports = [
                *(
                    (replacement_import_line,)
                    if replacement_import_line
                    else ()
                ),
                *extra_file_imports,
            ]
            skip_lines: set[int] = set()
            inserted_in_place = False
            for imp in top_imports:
                start_ln = imp.lineno
                end_ln = imp.end_lineno or imp.lineno
                skip_lines.update(range(start_ln, end_ln + 1))
                remaining_line = _import_from_remaining_line(imp, deleted_names)
                repl_lines: list[str] = [remaining_line] if remaining_line else []
                if all_added_imports and not inserted_in_place:
                    repl_lines.extend(f"{line}\n" for line in all_added_imports)
                    inserted_in_place = True
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=file_path,
                        start_line=start_ln,
                        end_line=end_ln,
                        replacement_lines=tuple(repl_lines),
                        rationale=rationale,
                    )
                )
            for if_block, block_imps in tc_import_blocks:
                block_imp_by_id = {id(imp): imp for imp in block_imps}
                empties_entire_block = all(
                    id(stmt) in block_imp_by_id
                    and not _import_from_remaining_line(block_imp_by_id[id(stmt)], deleted_names)
                    for stmt in if_block.body
                )
                if empties_entire_block:
                    start_ln = if_block.lineno
                    end_ln = if_block.end_lineno or start_ln
                    skip_lines.update(range(start_ln, end_ln + 1))
                    edits.append(
                        SourceSpanEdit.from_replacement_lines(
                            file_path=file_path,
                            start_line=start_ln,
                            end_line=end_ln,
                            replacement_lines=(),
                            rationale=rationale,
                        )
                    )
                else:
                    for imp in block_imps:
                        start_ln = imp.lineno
                        end_ln = imp.end_lineno or imp.lineno
                        skip_lines.update(range(start_ln, end_ln + 1))
                        remaining_line = _import_from_remaining_line(imp, deleted_names)
                        edits.append(
                            SourceSpanEdit.from_replacement_lines(
                                file_path=file_path,
                                start_line=start_ln,
                                end_line=end_ln,
                                replacement_lines=(remaining_line,) if remaining_line else (),
                                rationale=rationale,
                            )
                        )
            if all_added_imports and not inserted_in_place:
                edits.append(
                    _append_import_lines_edit(
                        file_path,
                        parsed.source,
                        tree_mod,
                        bindings.import_nodes,
                        tuple(all_added_imports),
                        frozenset(skip_lines),
                        rationale,
                    )
                )
            if all_ranges:
                edits.extend(
                    _apply_range_replacements_edits(
                        file_path,
                        parsed.source,
                        all_ranges,
                        rationale,
                    )
                )

        if module_emptied:
            edits = [edit for edit in edits if contract.file_path not in edit.affected_file_paths]
            deletions: tuple[SourceFileDeletion, ...] = (
                SourceFileDeletion(
                    operation_type=type(self),
                    file_path=contract.file_path,
                    rationale=rationale,
                ),
            )
            return (tuple(edits), deletions)

        for cls_node in deleted_class_nodes:
            start_ln, end_ln = _class_line_bounds(cls_node)
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=contract.file_path,
                    start_line=start_ln,
                    end_line=end_ln,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )
        contract_tree = _CollapseAstProbe().as_module(contract_parsed.module)
        if contract_tree is not None:
            _AllExportFinder.in_module(contract_tree).append_prune_edit(
                edits, contract.file_path, deleted_names, rationale
            )
        return (tuple(edits), ())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        return self._plan_outcome(snapshot)[0]

    def source_file_deletions(
        self, context: CodemodSelectorContext
    ) -> tuple[SourceFileDeletion, ...]:
        snapshot = context.execution_snapshot()
        return self.required_reproof(lambda: self._plan_outcome(snapshot)[1])


def evaluate_collapse_protocol_finding(
    synthesizer: FindingRecipeSynthesizer,
    finding: RefactorFinding,
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation:
    """Synthesize an executable collapse-protocol recipe for a P165 finding."""
    if not finding.evidence:
        return synthesizer.rejected_evaluation(
            "a redundant-protocol finding names the target contract class",
            (NeededInput.PROOF,),
        )
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    proto_ev = finding.evidence[0]
    proto_sym = index.symbol_for(file_path=proto_ev.file_path, qualname=proto_ev.symbol)
    if proto_sym is None or proto_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(
            f"`{proto_ev.symbol}` is no longer present in the class index",
            (NeededInput.PROOF,),
        )
    proto_cls = index.classes_by_symbol[proto_sym]
    if len(finding.evidence) >= 2:
        owner_ev = finding.evidence[1]
        owner_sym = index.symbol_for(file_path=owner_ev.file_path, qualname=owner_ev.symbol)
        if owner_sym is None or owner_sym not in index.classes_by_symbol:
            return synthesizer.rejected_evaluation(
                f"replacement owner `{owner_ev.symbol}` is no longer present in the class index",
                (NeededInput.PROOF,),
            )
        owner_cls = index.classes_by_symbol[owner_sym]
        operation = CollapseProtocolOperation.to_owner(
            target=source_rewrite_target(proto_cls),
            replacement=source_rewrite_target(owner_cls),
        )
        reason = (
            f"Rewrites single-owner protocol `{proto_ev.symbol}` directly to "
            f"`{owner_ev.symbol}` and deletes `{proto_ev.symbol}`."
        )
    else:
        operation = CollapseProtocolOperation(
            target=source_rewrite_target(proto_cls),
        )
        reason = f"Deletes dead unreferenced protocol `{proto_ev.symbol}`."
    try:
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=reason,
        ).with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error:
        return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)


__all__ = (
    "CollapseProtocolOperation",
    "evaluate_collapse_protocol_finding",
)
