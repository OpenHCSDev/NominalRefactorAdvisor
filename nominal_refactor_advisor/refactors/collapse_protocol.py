"""Eliminate dead or single-owner `Protocol` and pure-abstract contract classes/modules.

Proves from the repository class index and module import graph that a target `Protocol`
(or pure-abstract contract `ABC` with zero concrete methods, state, or registration
authority) either:
1. Has zero references and zero subclasses across the repository -> deletes the class
   (and deletes the module automatically via `SourceFileDeletion` when zero top-level
   declarations remain), OR
2. Maps to one real nominal owner (`replacement`, or the unique minimal covering root
   owner in the repository) that is acyclically importable from every referencing module
   -> rewrites annotations, `cast(...)`, sound `isinstance`/`issubclass` checks, explicit
   bases, and imports directly to the owner, deletes the ceremony class plus any
   newly-orphaned same-module helper `Protocol`s, and deletes the module automatically
   when zero top-level declarations remain.
"""

from __future__ import annotations

import ast
import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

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
    _rewrite_name_spans_edits,
    _string_import_refusal_reason,
)
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority

_PROTOCOL_BASE_NAME = "Protocol"
_PROTECTED_FILENAMES = frozenset({"__init__.py", "__main__.py"})
_CONTRACT_EXCLUDED_ATTRS = frozenset({"__slots__", "__doc__", "__all__", "__module__"})
_TEST_DIR_NAMES = frozenset({"tests", "test"})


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


def _is_pure_abstract_contract_abc(
    contract: OverlapClass,
    inspector: _ContractBodyInspector,
) -> bool:
    if not contract.facts.is_abstract:
        return False
    if inspector.has_concrete_method or inspector.has_concrete_state:
        return False
    return bool(inspector.required_methods or inspector.required_attrs)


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


class _ImportEdgeCollector(ast.NodeVisitor):
    """Collect imported repository module names from a module AST."""

    def __init__(self, module_name: str, known_modules: frozenset[str]) -> None:
        self._module_name = module_name
        self._known = known_modules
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

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            matched = self._match_known(alias.name)
            if matched:
                self.edges.add(matched)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base_mod = self._resolve_relative(node)
        matched = self._match_known(base_mod)
        if matched:
            self.edges.add(matched)
        for alias in node.names:
            if base_mod:
                matched_sub = self._match_known(f"{base_mod}.{alias.name}")
                if matched_sub:
                    self.edges.add(matched_sub)


def _module_import_adjacency(snapshot: CodemodSourceSnapshot) -> dict[str, frozenset[str]]:
    known = frozenset(m.module_name for m in snapshot.parsed_modules)
    adj: dict[str, frozenset[str]] = {}
    for parsed in snapshot.parsed_modules:
        collector = _ImportEdgeCollector(parsed.module_name, known)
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


class _ProtocolRefCollector(_ScopedRefCollectorBase):
    """Collect safe type-position references to `target_name` for rewriting to `owner_name`."""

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
        self._word_re = re.compile(rf"\b{re.escape(target_name)}\b")
        self.string_annotation_lines: list[tuple[int, int, int]] = []

    def _allow_isinstance_rewrite(self) -> bool:
        return self._isinstance_allowed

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


def _string_annotation_span_replacements(
    source: str,
    string_spans: Sequence[tuple[int, int, int]],
    old_name: str,
    new_name: str,
) -> list[tuple[int, int, int, str]]:
    """Expand string-literal annotations containing `old_name` into exact span replacements."""
    if not string_spans:
        return []
    src_lines = source.splitlines(keepends=True)
    word_re = re.compile(rf"\b{re.escape(old_name)}\b")
    out: list[tuple[int, int, int, str]] = []
    for lineno, col, end_col in string_spans:
        segment = src_lines[lineno - 1][col:end_col]
        for match in word_re.finditer(segment):
            out.append((lineno, col + match.start(), col + match.end(), new_name))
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
    """Find same-module `Protocol` classes whose only remaining uses live inside deleted classes."""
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
        if facts is None or not _is_protocol_class(facts, index):
            continue
        if index.descendant_symbols(sym):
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
    mod_str = f"{'.' * imp.level}{imp.module or ''}"
    names_str = ", ".join(
        f"{a.name} as {a.asname}" if a.asname else a.name for a in remaining
    )
    return f"from {mod_str} import {names_str}\n"


def _drop_base_from_subclass_edits(
    snapshot: CodemodSourceSnapshot,
    subclass: OverlapClass,
    contract_simple: str,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    sub_source = snapshot.sources_by_file_path[subclass.file_path]
    header = ClassHeaderSpanSourceAuthority(subclass.node, sub_source)
    if not header.can_rewrite:
        raise NeedsInput(
            f"`{subclass.qualname}` has an unrewritable class header.",
            NeededInput.OPERATION,
        )
    new_bases = tuple(
        header.item_source_in(header.source, base)
        for base in subclass.node.bases
        if _base_simple_name(base) != contract_simple
    )
    return header.source_edits(
        header.with_base_items(new_bases),
        file_path=subclass.file_path,
        rationale=rationale,
    )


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


def _auto_resolve_owner(
    snapshot: CodemodSourceSnapshot,
    contract: OverlapClass,
    req_methods: frozenset[str],
    req_attrs: frozenset[str],
) -> OverlapClass | None:
    """Resolve `None` (dead contract) or the unique single nominal owner `OverlapClass`."""
    index = snapshot.overlap_class_index
    contract_name = contract.facts.simple_name

    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    contract_mod = _CollapseAstProbe().as_module(parsed_by_path[contract.file_path].module)
    excluded_in_self: set[int] = {id(contract.node)}
    if contract_mod is not None:
        excluded_in_self.update(_AllExportFinder.in_module(contract_mod).excluded_ids())

    has_any_ref = False
    for parsed in snapshot.parsed_modules:
        if contract_name not in parsed.source:
            continue
        finder = _AnyReferenceFinder(
            contract_name,
            frozenset(excluded_in_self) if parsed.file_path == contract.file_path else frozenset(),
        )
        finder.visit(parsed.module)
        if finder.found:
            has_any_ref = True
            break

    explicit_descendants = [
        desc_sym
        for desc_sym in index.descendant_symbols(contract.symbol)
        if (desc_cls := index.classes_by_symbol.get(desc_sym)) is not None
        and not _is_test_path(desc_cls.file_path)
    ]
    if not has_any_ref and not explicit_descendants:
        return None

    if explicit_descendants:
        roots = _minimal_inheritance_roots(index, explicit_descendants)
        if len(roots) == 1:
            return OverlapClass.for_symbol(snapshot, roots[0])
        raise NeedsInput(
            f"`{contract.qualname}` has {len(roots)} distinct inheriting subclass root(s); "
            "supply explicit `replacement_file_path` / `replacement_qualname` if collapsing to a common owner.",
            NeededInput.PROOF,
        )

    req_all = req_methods | req_attrs
    if len(req_all) < 2 or not req_methods:
        raise NeedsInput(
            f"`{contract.qualname}` has too few method requirements ({len(req_methods)} method(s), "
            f"{len(req_attrs)} attr(s)) for automatic structural owner resolution; "
            "supply explicit `replacement_file_path` / `replacement_qualname`.",
            NeededInput.PROOF,
        )

    satisfiers = _structural_satisfiers(index, contract.symbol, req_methods, req_attrs)
    roots = _minimal_inheritance_roots(index, satisfiers)
    if len(roots) != 1:
        raise NeedsInput(
            f"`{contract.qualname}` has {len(roots)} structural owner root(s) in scanned sources; "
            "collapse-protocol requires 0 references (dead) or exactly 1 covering owner.",
            NeededInput.PROOF,
        )
    return OverlapClass.for_symbol(snapshot, roots[0])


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


@dataclass(frozen=True, kw_only=True)
class CollapseProtocolOperation(RepositorySourceReprovedOperation):
    """Eliminate a dead or single-owner Protocol / pure-abstract contract class (and emptied module)."""

    replacement_file_path: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    replacement_qualname: str | None = codemod_payload_field(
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

    def _plan_outcome(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
        def derive() -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
            contract = OverlapClass.require(snapshot, self.target)
            index = snapshot.overlap_class_index
            is_proto = _is_protocol_class(contract.facts, index)
            inspector = _ContractBodyInspector.inspect(contract.node)
            if not is_proto and not _is_pure_abstract_contract_abc(contract, inspector):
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
                owner = _auto_resolve_owner(snapshot, contract, req_methods, req_attrs)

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

            if owner is None:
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

            return self._finalize_owner_rewrite_edits(
                snapshot,
                contract,
                owner,
                req_methods,
                req_attrs,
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

    def _finalize_owner_rewrite_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        contract: OverlapClass,
        owner: OverlapClass,
        req_methods: frozenset[str],
        req_attrs: frozenset[str],
        deleted_class_nodes: tuple[ast.ClassDef, ...],
        deleted_names: frozenset[str],
        module_emptied: bool,
    ) -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
        index = snapshot.overlap_class_index
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        contract_parsed = parsed_by_path[contract.file_path]
        owner_parsed = parsed_by_path[owner.file_path]
        contract_name = contract.facts.simple_name
        owner_name = owner.facts.simple_name

        rationale = self.rationale_text(
            f"Rewrites single-owner contract `{contract.qualname}` directly to `{owner.qualname}` "
            f"and deletes `{contract.qualname}`"
            + (
                f" plus emptied thin contract module `{contract_parsed.module_name}`."
                if module_emptied
                else "."
            )
        )

        # Determine whether runtime isinstance/issubclass rewrite to `owner` is sound
        owner_lineage = frozenset((owner.symbol, *index.descendant_symbols(owner.symbol)))
        other_satisfiers = [
            sym
            for sym in _structural_satisfiers(index, contract.symbol, req_methods, req_attrs)
            if sym not in owner_lineage
        ]
        allow_isinstance_rewrite = not _is_protocol_class(owner.facts, index) and not other_satisfiers

        # Handle explicit subclasses of `contract`
        edits: list[NominalSourceEdit] = []
        excluded_bases_by_file: dict[str, set[int]] = {}
        for desc_sym in index.descendant_symbols(contract.symbol):
            desc_facts = index.classes_by_symbol.get(desc_sym)
            if desc_facts is None or contract.symbol not in desc_facts.resolved_base_symbols:
                continue
            if desc_sym not in owner_lineage:
                raise NeedsInput(
                    f"`{desc_facts.qualname}` explicitly inherits `{contract.qualname}` "
                    f"without inheriting `{owner.qualname}`; collapse cannot drop that base safely.",
                    NeededInput.PROOF,
                )
            sub_cls = OverlapClass.for_symbol(snapshot, desc_sym)
            edits.extend(_drop_base_from_subclass_edits(snapshot, sub_cls, contract_name, rationale))
            for base in sub_cls.node.bases:
                if _base_simple_name(base) == contract_name:
                    excluded_bases_by_file.setdefault(sub_cls.file_path, set()).add(id(base))

        adjacency = _module_import_adjacency(snapshot)
        deleted_node_ids = frozenset(id(n) for n in deleted_class_nodes)

        for parsed in snapshot.parsed_modules:
            if contract_name not in parsed.source:
                continue
            file_path = parsed.file_path
            if module_emptied and file_path == contract.file_path:
                continue
            tree_mod = _CollapseAstProbe().as_module(parsed.module)
            if tree_mod is None:
                continue
            bindings = _TopLevelBindingsCollector(parsed.module_name)
            bindings.collect_module(parsed.module)

            excluded_ids: set[int] = set(excluded_bases_by_file.get(file_path, ()))
            if file_path == contract.file_path:
                excluded_ids.update(deleted_node_ids)
                excluded_ids.update(_AllExportFinder.in_module(tree_mod).excluded_ids())

            matching_imports = [
                imp_from
                for imp in bindings.import_nodes
                if (imp_from := _CollapseAstProbe().as_import_from(imp)) is not None
                and _import_matches_module(
                    bindings._resolve_import_from_module(imp_from),
                    contract_parsed.module_name,
                )
                and any(alias.name in deleted_names for alias in imp_from.names)
            ]
            in_contract_file = file_path == contract.file_path
            if not in_contract_file and not matching_imports:
                continue

            for imp in matching_imports:
                if any(alias.name == contract_name and alias.asname for alias in imp.names):
                    raise NeedsInput(
                        f"`{contract_name}` is imported with an alias in `{file_path}`.",
                        NeededInput.PROOF,
                    )

            collector = _ProtocolRefCollector(
                contract_name,
                owner_name,
                frozenset(excluded_ids),
                allow_isinstance_rewrite=allow_isinstance_rewrite,
                in_owner_file=(file_path == owner.file_path),
                owner_lineno=owner.node.lineno,
                has_future_annotations=_module_has_future_annotations(tree_mod),
            )
            collector.visit(tree_mod)
            if collector.unsafe_ref:
                raise NeedsInput(
                    collector.unsafe_reason
                    or f"`{contract_name}` has non-rewritable reference in `{file_path}`.",
                    NeededInput.PROOF,
                )

            all_spans = [
                *collector.span_replacements,
                *_string_annotation_span_replacements(
                    parsed.source,
                    collector.string_annotation_lines,
                    contract_name,
                    owner_name,
                ),
            ]
            uses_owner_here = bool(all_spans)
            if uses_owner_here and _owner_name_is_shadowed(
                file_path, owner.file_path, owner_parsed.module_name, owner_name, bindings
            ):
                raise NeedsInput(
                    f"`{file_path}` already binds `{owner_name}` to another declaration; "
                    f"rewriting `{contract_name}` to `{owner_name}` would shadow it.",
                    NeededInput.PROOF,
                )
            need_owner_import = (
                uses_owner_here
                and file_path != owner.file_path
                and owner_name not in bindings.all_bound
            )
            if need_owner_import and _module_reaches(
                adjacency, owner_parsed.module_name, parsed.module_name
            ):
                raise NeedsInput(
                    f"rewriting `{contract.qualname}` to `{owner.qualname}` in `{parsed.module_name}` "
                    f"would introduce an import cycle (`{owner_parsed.module_name}` already reaches "
                    f"`{parsed.module_name}`).",
                    NeededInput.PROOF,
                )

            skip_lines: set[int] = set()
            owner_import_line = ""
            if need_owner_import:
                owner_import_mod = _resolve_owner_import_module(
                    owner_parsed.module_name,
                    contract_parsed.module_name,
                    tuple(bindings._resolve_import_from_module(imp) for imp in matching_imports),
                )
                owner_import_line = f"from {owner_import_mod} import {owner_name}"

            inserted_in_place = False
            for imp in matching_imports:
                start_ln = imp.lineno
                end_ln = imp.end_lineno or imp.lineno
                skip_lines.update(range(start_ln, end_ln + 1))
                remaining_line = _import_from_remaining_line(imp, deleted_names)
                repl_lines: list[str] = [remaining_line] if remaining_line else []
                if owner_import_line and not inserted_in_place:
                    repl_lines.append(f"{owner_import_line}\n")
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
            if owner_import_line and not inserted_in_place:
                edits.append(
                    _append_import_lines_edit(
                        file_path,
                        parsed.source,
                        tree_mod,
                        bindings.import_nodes,
                        (owner_import_line,),
                        frozenset(skip_lines),
                        rationale,
                    )
                )
            if all_spans:
                edits.extend(
                    _rewrite_name_spans_edits(
                        file_path,
                        parsed.source,
                        all_spans,
                        contract_name,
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
