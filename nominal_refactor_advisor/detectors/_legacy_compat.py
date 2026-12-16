"""Static legacy/compatibility slop detectors (P162–P163).

Shares one `AstFreeCollectedFamily` per-module projection (`LegacyCompatModuleFamily`) across:
1. `ReaderWithoutWriterDetector` (`P162`, `reader_without_writer`):
   Flags first-party dict-key reads (`d["old"]`, `d.get("old")`, `d.pop("old")`, `"old" in d`),
   multi-arm string variant branches (`if kind == "old": ... elif kind == "new": ...`), and
   `Literal["old", "new"]` declarations whose peer keys/variants ARE produced in non-test code
   while the flagged key/variant has zero production writers across the repository and `--with`
   sibling repos.
2. `FirstPartyDefensiveShimDetector` (`P163`, `first_party_defensive_shim`):
   Flags four first-party migration shims:
   (a) `try: from first_party.new import X except ImportError: from first_party.old import X`,
   (b) chained fallback lookups (`getattr(x, "new", getattr(x, "old", ...))`,
       `d.get("new") or d.get("old")`, `d.get("new", d.get("old"))`),
   (c) `isinstance(x, NewType | OldType)` / `(NewType, OldType)` where `OldType` is a scanned
       concrete class with zero production producers/subclasses outside tests,
   (d) pure re-export stub modules (non-`__init__.py` modules containing only first-party
       imports, `__all__`, and simple `Old = New` aliases).
"""

from __future__ import annotations

import ast
import re
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    AstFreeCollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._dispatch_tables import (
    _CaughtExceptionNamesProbe,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_CAMEL_BOUNDARY_RE = re.compile(r"(?<!^)(?=[A-Z])")
_SCHEMA_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_DICT_READ_METHODS = frozenset({"get", "pop"})
_DICT_WRITE_METHODS = frozenset({"setdefault", "update"})
_IMPORT_ERROR_NAMES = frozenset({"ImportError", "ModuleNotFoundError"})
_NON_WRITER_BUILTINS = frozenset({"getattr"})
_STUB_SKIP_FILENAMES = frozenset({"__init__.py", "__main__.py"})
_MIN_KEY_LENGTH = 2


def _camel_to_snake(name: str) -> str:
    return _CAMEL_BOUNDARY_RE.sub("_", name).lower()


def _root_package(module_name: str) -> str:
    return module_name.partition(".")[0]


def _is_schema_key(text: str) -> bool:
    """True for wire/dict/variant schema identifiers (excluding routes, flags, dunders, ENV)."""
    if len(text) < _MIN_KEY_LENGTH:
        return False
    if not _SCHEMA_KEY_RE.fullmatch(text):
        return False
    if text.startswith("__") and text.endswith("__"):
        return False
    return not text.isupper()


def _extract_str_key(node: ast.AST) -> str:
    text = _string_constant(node)
    if text is None or not _is_schema_key(text):
        return ""
    return text


def _bare_identifier(node: ast.AST) -> str:
    return ExpressionReference.decoded(node).identifier or ""


# ---------------------------------------------------------------------------
# Slotted AST-free projection records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DictKeyReadGroupRecord(FastSlottedState):
    """A dict variable in one function reading `>= 2` string literal keys."""

    location: SourceLocation
    var_name: str
    keys: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class VariantBranchGroupRecord(FastSlottedState):
    """One subject expression (or `Literal[...]`) testing `>= 2` string literals."""

    location: SourceLocation
    subject_text: str
    literals: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class ImportFallbackRecord(FastSlottedState):
    """A `try: from a import ... except ImportError: from b import ...` site."""

    location: SourceLocation
    primary_module: str
    fallback_module: str
    imported_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ChainedFallbackLookupRecord(FastSlottedState):
    """A chained `getattr` or `dict.get` fallback between two distinct keys on one receiver."""

    location: SourceLocation
    shim_kind: str
    receiver_text: str
    primary_key: str
    fallback_key: str


@dataclass(frozen=True, slots=True)
class UnionIsInstanceRecord(FastSlottedState):
    """An `isinstance(x, A | B)` or `isinstance(x, (A, B))` test with `>= 2` class names."""

    location: SourceLocation
    class_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReexportStubRecord(FastSlottedState):
    """A non-`__init__` module whose body consists solely of imports, `__all__`, and aliases."""

    location: SourceLocation
    module_name: str
    target_modules: tuple[str, ...]
    exported_count: int


@dataclass(frozen=True, slots=True)
class LegacyCompatModuleProjection(FastSlottedState):
    """Single-pass AST-free per-module summary for P162 and P163."""

    file_path: str
    module_name: str
    is_test: bool
    written_dict_keys: frozenset[str]
    written_variant_values: frozenset[str]
    dict_read_groups: tuple[DictKeyReadGroupRecord, ...]
    variant_branch_groups: tuple[VariantBranchGroupRecord, ...]
    import_fallbacks: tuple[ImportFallbackRecord, ...]
    chained_lookups: tuple[ChainedFallbackLookupRecord, ...]
    union_isinstance_checks: tuple[UnionIsInstanceRecord, ...]
    produced_type_names: frozenset[str]
    imported_modules: frozenset[str]
    reexport_stub: ReexportStubRecord | None


# ---------------------------------------------------------------------------
# Pure ShallowAstNodeProbe / AstNodeVisitor helpers (zero `ast.*` type switches)
# ---------------------------------------------------------------------------


class _FallbackCallProbe(ShallowAstNodeProbe):
    """Shared base for decoding chained `dict.get(...)` and `getattr(...)` fallbacks."""

    matched: bool = False
    receiver_text: str = ""
    key_name: str = ""
    default_expr: ast.expr | None = None

    def chains_to(self, other: _FallbackCallProbe) -> bool:
        if not self.matched or not other.matched:
            return False
        if self.receiver_text != other.receiver_text:
            return False
        return self.key_name != other.key_name

    @classmethod
    def decode(cls, node: ast.AST) -> _FallbackCallProbe:
        probe = cls()
        probe.visit(node)
        return probe


class _DictGetCallProbe(_FallbackCallProbe):
    """Decode `recv.get("key"[, default])` calls."""

    def visit_Call(self, node: ast.Call) -> None:
        ref = ExpressionReference.decoded(node.func)
        if not ref.attribute_chain or ref.terminal_name != "get":
            return
        if len(node.args) < 1 or len(node.args) > 2:
            return
        key = _extract_str_key(node.args[0])
        if not key:
            return
        receiver_chain = ref.attribute_chain[:-1]
        if not receiver_chain:
            return
        self.matched = True
        self.receiver_text = ".".join(receiver_chain)
        self.key_name = key
        if len(node.args) == 2:
            self.default_expr = node.args[1]


class _GetattrCallProbe(_FallbackCallProbe):
    """Decode 3-arg `getattr(obj, "attr", default)` calls."""

    def visit_Call(self, node: ast.Call) -> None:
        if _bare_identifier(node.func) != "getattr" or len(node.args) != 3:
            return
        attr = _extract_str_key(node.args[1])
        if not attr:
            return
        self.matched = True
        self.receiver_text = ast.unparse(node.args[0])
        self.key_name = attr
        self.default_expr = node.args[2]


class _UnionTypeNamesCollector(ast.NodeVisitor):
    """Extract simple class names from `(A, B)` or `A | B` second argument of `isinstance`."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.saw_union = False

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if len(node.elts) >= 2:
            self.saw_union = True
        for elt in node.elts:
            self.visit(elt)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrProbe()
        op_probe.visit(node.op)
        if op_probe.matched:
            self.saw_union = True
            self.visit(node.left)
            self.visit(node.right)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id and node.id[0].isupper():
            self.names.append(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr and node.attr[0].isupper():
            self.names.append(node.attr)


class _BitOrProbe(ShallowAstNodeProbe):
    matched: bool = False

    def visit_BitOr(self, node: ast.BitOr) -> None:
        del node
        self.matched = True


class _OrOpProbe(ShallowAstNodeProbe):
    matched: bool = False

    def visit_Or(self, node: ast.Or) -> None:
        del node
        self.matched = True


class _CompareOpKindProbe(ShallowAstNodeProbe):
    is_eq: bool = False
    is_in: bool = False

    def visit_Eq(self, node: ast.Eq) -> None:
        del node
        self.is_eq = True

    def visit_NotEq(self, node: ast.NotEq) -> None:
        del node
        self.is_eq = True

    def visit_In(self, node: ast.In) -> None:
        del node
        self.is_in = True

    def visit_NotIn(self, node: ast.NotIn) -> None:
        del node
        self.is_in = True


class _StringCollectionProbe(ShallowAstNodeProbe):
    """Extract string literals from a literal set/tuple/list or `frozenset({...})`."""

    def __init__(self) -> None:
        self.values: list[str] = []

    def _collect_elts(self, elts: Sequence[ast.expr]) -> None:
        for elt in elts:
            text = _extract_str_key(elt)
            if text:
                self.values.append(text)

    def visit_Set(self, node: ast.Set) -> None:
        self._collect_elts(node.elts)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._collect_elts(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self._collect_elts(node.elts)

    def visit_Call(self, node: ast.Call) -> None:
        if _bare_identifier(node.func) in ("frozenset", "set", "tuple") and len(
            node.args
        ) == 1:
            self.visit(node.args[0])


class _ImportStmtCollector(ShallowAstNodeProbe):
    """Collect imported module paths and names uniformly across any statement sequence."""

    def __init__(self, current_module: str) -> None:
        self._current_module = current_module
        self.modules: list[str] = []
        self.names: list[str] = []

    def _resolve_from_module(self, node: ast.ImportFrom) -> str:
        base = node.module or ""
        if node.level == 0:
            return base
        parts = self._current_module.split(".")
        keep = max(0, len(parts) - node.level)
        prefix = ".".join(parts[:keep])
        if prefix and base:
            return f"{prefix}.{base}"
        return prefix or base

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = self._resolve_from_module(node)
        if mod:
            self.modules.append(mod)
        for alias in node.names:
            self.names.append(alias.asname or alias.name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.modules.append(alias.name)
            self.names.append(alias.asname or alias.name)

    @classmethod
    def collect(cls, current_module: str, nodes: Sequence[ast.AST]) -> _ImportStmtCollector:
        collector = cls(current_module)
        for node in nodes:
            collector.visit(node)
        return collector


class _StubModuleClassifier(ShallowAstNodeProbe):
    """Determine if every non-docstring statement in a module is purely an import/alias/__all__."""

    def __init__(self, current_module: str) -> None:
        self._current_module = current_module
        self.has_non_stub_stmt = False
        self.target_modules: list[str] = []
        self.exported_count = 0

    def visit_Expr(self, node: ast.Expr) -> None:
        if _string_constant(node.value) is None:
            self.has_non_stub_stmt = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "__future__":
            return
        collected = _ImportStmtCollector.collect(self._current_module, (node,))
        self.target_modules.extend(collected.modules)
        self.exported_count += len(collected.names)

    def visit_Import(self, node: ast.Import) -> None:
        collected = _ImportStmtCollector.collect(self._current_module, (node,))
        self.target_modules.extend(collected.modules)
        self.exported_count += len(collected.names)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            self.has_non_stub_stmt = True
            return
        target_name = _bare_identifier(node.targets[0])
        if target_name == "__all__":
            return
        if target_name and _bare_identifier(node.value):
            self.exported_count += 1
            return
        self.has_non_stub_stmt = True

    def generic_visit(self, node: ast.AST) -> None:
        del node
        self.has_non_stub_stmt = True


class _SubscriptKeyProbe(ShallowAstNodeProbe):
    """Extract `(var_name, literal_key)` from `var["key"]`."""

    var_name: str = ""
    key: str = ""

    def visit_Subscript(self, node: ast.Subscript) -> None:
        var_name = _bare_identifier(node.value)
        key = _extract_str_key(node.slice)
        if var_name and key:
            self.var_name = var_name
            self.key = key


class _MatchCaseStringCollector(ShallowAstNodeProbe):
    """Extract string literal patterns from `match_case.pattern`."""

    def __init__(self) -> None:
        self.literals: list[str] = []

    def visit_MatchValue(self, node: ast.MatchValue) -> None:
        text = _extract_str_key(node.value)
        if text:
            self.literals.append(text)

    def visit_MatchOr(self, node: ast.MatchOr) -> None:
        for pat in node.patterns:
            self.visit(pat)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.pattern:
            self.visit(node.pattern)


class _ClassFieldProbe(ShallowAstNodeProbe):
    field_name: str = ""

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.field_name = _bare_identifier(node.target)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self.field_name = _bare_identifier(node.targets[0])


@dataclass(slots=True)
class _FunctionScopeState:
    """Mutable per-function accumulator pushed onto `_ModuleCompatCollector`'s stack."""

    symbol: str
    dict_reads: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(dict))
    variant_branches: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(dict)
    )

    def record_dict_read(self, var_name: str, key: str, lineno: int) -> None:
        if key not in self.dict_reads[var_name]:
            self.dict_reads[var_name][key] = lineno

    def record_variant(self, subject_text: str, lit: str, lineno: int) -> None:
        if lit not in self.variant_branches[subject_text]:
            self.variant_branches[subject_text][lit] = lineno


class _ModuleCompatCollector(ast.NodeVisitor):
    """Single-pass module visitor collecting writers, readers, imports, producers, and shims."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._is_test = is_test_module_path(parsed_module.file_path)
        self._class_stack: list[str] = []
        self._func_stack: list[_FunctionScopeState] = []
        self.written_dict_keys: set[str] = set()
        self.written_variant_values: set[str] = set()
        self.produced_type_names: set[str] = set()
        self.imported_modules: set[str] = set()
        self.dict_read_groups: list[DictKeyReadGroupRecord] = []
        self.variant_branch_groups: list[VariantBranchGroupRecord] = []
        self.import_fallbacks: list[ImportFallbackRecord] = []
        self.chained_lookups: list[ChainedFallbackLookupRecord] = []
        self.union_isinstance_checks: list[UnionIsInstanceRecord] = []
        self._in_compare_depth = 0

    def _in_prod_function(self) -> bool:
        return not self._is_test and bool(self._func_stack)

    def _current_symbol(self) -> str:
        if self._func_stack:
            return self._func_stack[-1].symbol
        if self._class_stack:
            return f"{self._module.module_name}.{'.'.join(self._class_stack)}"
        return self._module.module_name

    def _qualname(self, name: str) -> str:
        prefix = ".".join((*self._class_stack, name)) if self._class_stack else name
        return f"{self._module.module_name}.{prefix}"

    def _record_chained(
        self,
        lineno: int,
        shim_kind: str,
        primary: _FallbackCallProbe,
        fallback: _FallbackCallProbe,
    ) -> None:
        self.chained_lookups.append(
            ChainedFallbackLookupRecord(
                location=SourceLocation(self._module.file_path, lineno, self._current_symbol()),
                shim_kind=shim_kind,
                receiver_text=primary.receiver_text,
                primary_key=primary.key_name,
                fallback_key=fallback.key_name,
            )
        )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        collected = _ImportStmtCollector.collect(self._module.module_name, (node,))
        self.imported_modules.update(collected.modules)

    def visit_Import(self, node: ast.Import) -> None:
        collected = _ImportStmtCollector.collect(self._module.module_name, (node,))
        self.imported_modules.update(collected.modules)

    def visit_Try(self, node: ast.Try) -> None:
        if not self._is_test:
            try_imports = _ImportStmtCollector.collect(self._module.module_name, node.body)
            if try_imports.modules:
                for handler in node.handlers:
                    if not handler.type:
                        continue
                    caught = _CaughtExceptionNamesProbe.names_of(handler.type)
                    if not any(name in _IMPORT_ERROR_NAMES for name in caught):
                        continue
                    fb_imports = _ImportStmtCollector.collect(
                        self._module.module_name, handler.body
                    )
                    if fb_imports.modules and try_imports.modules[0] != fb_imports.modules[0]:
                        self.import_fallbacks.append(
                            ImportFallbackRecord(
                                location=SourceLocation(
                                    self._module.file_path,
                                    node.lineno,
                                    self._current_symbol(),
                                ),
                                primary_module=try_imports.modules[0],
                                fallback_module=fb_imports.modules[0],
                                imported_names=tuple(dict.fromkeys(try_imports.names)),
                            )
                        )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        for stmt in node.body:
            self._record_class_field(stmt)
        for kw in node.keywords:
            if kw.arg == "declared_name":
                val = _extract_str_key(kw.value)
                if val:
                    self.written_variant_values.add(val)
        self.generic_visit(node)
        self._class_stack.pop()

    def _record_class_field(self, stmt: ast.stmt) -> None:
        field_probe = _ClassFieldProbe()
        field_probe.visit(stmt)
        if field_probe.field_name:
            self.written_dict_keys.add(field_probe.field_name)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key_expr, val_expr in zip(node.keys, node.values, strict=True):
            if key_expr:
                key_text = _extract_str_key(key_expr)
                if key_text:
                    self.written_dict_keys.add(key_text)
            val_text = _extract_str_key(val_expr)
            if val_text:
                self.written_variant_values.add(val_text)
                if key_expr and _string_constant(key_expr) == "wire_name":
                    self.written_dict_keys.add(val_text)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            sub_probe = _SubscriptKeyProbe()
            sub_probe.visit(target)
            if sub_probe.key:
                self.written_dict_keys.add(sub_probe.key)
        val_text = _extract_str_key(node.value)
        if val_text:
            self.written_variant_values.add(val_text)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            val_text = _extract_str_key(node.value)
            if val_text:
                self.written_variant_values.add(val_text)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value:
            val_text = _extract_str_key(node.value)
            if val_text:
                self.written_variant_values.add(val_text)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not self._is_test:
            # `Literal["v1", "v2"]` type annotations / type aliases
            if ExpressionReference.decoded(node.value).terminal_name == "Literal":
                coll = _StringCollectionProbe()
                coll.visit(node.slice)
                if len(coll.values) >= 2:
                    unique_lits = tuple(
                        (lit, node.lineno) for lit in dict.fromkeys(coll.values)
                    )
                    self.variant_branch_groups.append(
                        VariantBranchGroupRecord(
                            location=SourceLocation(
                                self._module.file_path, node.lineno, self._current_symbol()
                            ),
                            subject_text="Literal[...]",
                            literals=unique_lits,
                        )
                    )
            elif self._func_stack and LoadContextProbe.is_load_context(node.ctx):
                var_name = _bare_identifier(node.value)
                key = _extract_str_key(node.slice)
                if var_name and key:
                    self._func_stack[-1].record_dict_read(var_name, key, node.lineno)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if not self._is_test and self._func_stack:
            or_probe = _OrOpProbe()
            or_probe.visit(node.op)
            if or_probe.matched and len(node.values) >= 2:
                first_get = _DictGetCallProbe.decode(node.values[0])
                second_get = _DictGetCallProbe.decode(node.values[1])
                if first_get.chains_to(second_get):
                    self._record_chained(node.lineno, "chained_dict_get_or", first_get, second_get)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if self._in_prod_function() and len(node.ops) == 1:
            scope = self._func_stack[-1]
            op_probe = _CompareOpKindProbe()
            op_probe.visit(node.ops[0])
            left_lit = _extract_str_key(node.left)
            right_lit = _extract_str_key(node.comparators[0])
            if op_probe.is_in and left_lit:
                var_name = _bare_identifier(node.comparators[0])
                if var_name:
                    scope.record_dict_read(var_name, left_lit, node.lineno)
            elif op_probe.is_eq:
                if right_lit and not left_lit:
                    scope.record_variant(ast.unparse(node.left), right_lit, node.lineno)
                elif left_lit and not right_lit:
                    scope.record_variant(ast.unparse(node.comparators[0]), left_lit, node.lineno)
            elif op_probe.is_in and not left_lit:
                coll = _StringCollectionProbe()
                coll.visit(node.comparators[0])
                if coll.values:
                    subj = ast.unparse(node.left)
                    for lit in coll.values:
                        scope.record_variant(subj, lit, node.lineno)
        self._in_compare_depth += 1
        self.generic_visit(node)
        self._in_compare_depth -= 1

    def visit_Match(self, node: ast.Match) -> None:
        if not self._is_test and self._func_stack:
            scope = self._func_stack[-1]
            subj = ast.unparse(node.subject)
            for case in node.cases:
                pat_probe = _MatchCaseStringCollector()
                pat_probe.visit(case.pattern)
                case_line = case.body[0].lineno if case.body else node.lineno
                for lit in pat_probe.literals:
                    scope.record_variant(subj, lit, case_line)
        self.generic_visit(node)

    def _scan_function_call_shims(self, node: ast.Call, ref: ExpressionReference) -> None:
        scope = self._func_stack[-1]
        if ref.attribute_chain and ref.terminal_name in _DICT_READ_METHODS:
            if node.args and len(ref.attribute_chain) == 2:
                key = _extract_str_key(node.args[0])
                if key:
                    scope.record_dict_read(ref.attribute_chain[0], key, node.lineno)

        # Chained dict.get("new", d.get("old"))
        outer_get = _DictGetCallProbe.decode(node)
        if outer_get.matched and outer_get.default_expr:
            inner_get = _DictGetCallProbe.decode(outer_get.default_expr)
            if outer_get.chains_to(inner_get):
                self._record_chained(node.lineno, "chained_dict_get", outer_get, inner_get)

        # Chained getattr(x, "new", getattr(x, "old", ...))
        outer_ga = _GetattrCallProbe.decode(node)
        if outer_ga.matched and outer_ga.default_expr:
            inner_ga = _GetattrCallProbe.decode(outer_ga.default_expr)
            if outer_ga.chains_to(inner_ga):
                self._record_chained(node.lineno, "chained_getattr", outer_ga, inner_ga)

        # isinstance(x, NewType | OldType) / isinstance(x, (NewType, OldType))
        if _bare_identifier(node.func) == "isinstance" and len(node.args) == 2:
            collector = _UnionTypeNamesCollector()
            collector.visit(node.args[1])
            unique_names = tuple(dict.fromkeys(collector.names))
            if collector.saw_union and len(unique_names) >= 2:
                self.union_isinstance_checks.append(
                    UnionIsInstanceRecord(
                        location=SourceLocation(
                            self._module.file_path, node.lineno, scope.symbol
                        ),
                        class_names=unique_names,
                    )
                )

    def visit_Call(self, node: ast.Call) -> None:
        func_name = _bare_identifier(node.func)
        ref = ExpressionReference.decoded(node.func)

        if not self._is_test and self._func_stack:
            self._scan_function_call_shims(node, ref)

        # Constructor calls `ClassName(...)` or factory calls `ClassName.from_*(...)`
        if func_name and func_name[0].isupper():
            self.produced_type_names.add(func_name)
        elif ref.attribute_chain:
            first_seg = ref.attribute_chain[0]
            if first_seg and first_seg[0].isupper():
                self.produced_type_names.add(first_seg)
            last_seg = ref.terminal_name or ""
            if last_seg and last_seg[0].isupper():
                self.produced_type_names.add(last_seg)
            if last_seg in _DICT_WRITE_METHODS and node.args:
                key_text = _extract_str_key(node.args[0])
                if key_text:
                    self.written_dict_keys.add(key_text)

        # Type arguments passed to decoders/factories like `FieldCodec.decode(Cls, data)`
        if func_name != "isinstance" and func_name != "issubclass":
            for arg in node.args:
                arg_name = _bare_identifier(arg)
                if arg_name and arg_name[0].isupper():
                    self.produced_type_names.add(arg_name)
                else:
                    arg_ref = ExpressionReference.decoded(arg)
                    if arg_ref.terminal_name and arg_ref.terminal_name[0].isupper():
                        self.produced_type_names.add(arg_ref.terminal_name)

        # Record string values passed as call kwargs/args outside comparisons (writers/builders)
        if self._in_compare_depth == 0:
            for kw in node.keywords:
                if kw.arg:
                    self.written_dict_keys.add(kw.arg)
                val_text = _extract_str_key(kw.value)
                if val_text:
                    self.written_variant_values.add(val_text)
            is_reader_call = (
                func_name in _NON_WRITER_BUILTINS
                or (ref.terminal_name or "") in _DICT_READ_METHODS
            )
            if not is_reader_call:
                for arg in node.args:
                    val_text = _extract_str_key(arg)
                    if val_text:
                        self.written_variant_values.add(val_text)
        self.generic_visit(node)

    def _scan_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        scope = _FunctionScopeState(symbol=self._qualname(node.name))
        self._func_stack.append(scope)
        self.generic_visit(node)
        self._func_stack.pop()
        if self._is_test:
            return
        for var_name, keys_map in sorted(scope.dict_reads.items()):
            if len(keys_map) >= 2:
                ordered = tuple(sorted(keys_map.items(), key=lambda item: item[1]))
                self.dict_read_groups.append(
                    DictKeyReadGroupRecord(
                        location=SourceLocation(
                            self._module.file_path, ordered[0][1], scope.symbol
                        ),
                        var_name=var_name,
                        keys=ordered,
                    )
                )
        for subj, lits_map in sorted(scope.variant_branches.items()):
            if len(lits_map) >= 2:
                ordered = tuple(sorted(lits_map.items(), key=lambda item: item[1]))
                self.variant_branch_groups.append(
                    VariantBranchGroupRecord(
                        location=SourceLocation(
                            self._module.file_path, ordered[0][1], scope.symbol
                        ),
                        subject_text=subj,
                        literals=ordered,
                    )
                )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scan_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scan_function(node)


def _detect_reexport_stub(parsed_module: ParsedModule) -> ReexportStubRecord | None:
    if is_test_module_path(parsed_module.file_path):
        return None
    if parsed_module.path.name in _STUB_SKIP_FILENAMES or not parsed_module.module.body:
        return None
    classifier = _StubModuleClassifier(parsed_module.module_name)
    for stmt in parsed_module.module.body:
        classifier.visit(stmt)
    if classifier.has_non_stub_stmt or not classifier.target_modules:
        return None
    return ReexportStubRecord(
        location=SourceLocation(parsed_module.file_path, 1, parsed_module.module_name),
        module_name=parsed_module.module_name,
        target_modules=tuple(dict.fromkeys(classifier.target_modules)),
        exported_count=classifier.exported_count,
    )


class LegacyCompatModuleFamily(AstFreeCollectedFamily[LegacyCompatModuleProjection]):
    """Per-module AST-free projection shared by P162 and P163."""

    item_type = LegacyCompatModuleProjection

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[LegacyCompatModuleProjection]:
        collector = _ModuleCompatCollector(parsed_module)
        collector.visit(parsed_module.module)
        return [
            LegacyCompatModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                is_test=is_test_module_path(parsed_module.file_path),
                written_dict_keys=frozenset(collector.written_dict_keys),
                written_variant_values=frozenset(collector.written_variant_values),
                dict_read_groups=tuple(collector.dict_read_groups),
                variant_branch_groups=tuple(collector.variant_branch_groups),
                import_fallbacks=tuple(collector.import_fallbacks),
                chained_lookups=tuple(collector.chained_lookups),
                union_isinstance_checks=tuple(collector.union_isinstance_checks),
                produced_type_names=frozenset(collector.produced_type_names),
                imported_modules=frozenset(collector.imported_modules),
                reexport_stub=_detect_reexport_stub(parsed_module),
            )
        ]


# ---------------------------------------------------------------------------
# Shared detector base + P162 + P163
# ---------------------------------------------------------------------------


class _LegacyCompatDetector(CompactClassIndexMultiProjectionDetector):
    """Shared projection & focused-scope substrate for P162 and P163."""

    module_projection_families = (
        LegacyCompatModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[LegacyCompatModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[LegacyCompatModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(
                class_index, projections, in_scope_paths
            )
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = LegacyCompatModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            LegacyCompatModuleFamily,
        )
        projections = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(module, LegacyCompatModuleFamily)
        )
        return self._build_all(class_index, projections, in_scope_paths)


def _in_scope(file_path: str, in_scope_paths: frozenset[str]) -> bool:
    return not in_scope_paths or file_path in in_scope_paths


def _has_peer_proof(written_peers: Sequence[str], test_only: Sequence[str]) -> bool:
    """Require either >= 2 prod-written sibling peers or a test-only writer beside >= 1 prod peer."""
    if len(written_peers) >= 2:
        return True
    return len(written_peers) >= 1 and bool(test_only)


def _derived_class_variant_names(class_index: CompactClassFamilyIndex) -> frozenset[str]:
    """Snake-case names derived from scanned class declarations (e.g. `DeclaredFamily` members)."""
    names: set[str] = set()
    for cls in class_index.classes_by_symbol.values():
        if is_test_module_path(cls.file_path):
            continue
        snake = _camel_to_snake(cls.simple_name)
        names.add(snake)
        names.add(cls.simple_name)
        parts = snake.split("_")
        if len(parts) >= 2:
            names.add("_".join(parts[:-1]))
    return frozenset(names)


class ReaderWithoutWriterDetector(_LegacyCompatDetector):
    """P162: Flag first-party dict-key reads, variant branches, and Literal[] tags with 0 prod writers."""

    detector_id = "reader_without_writer"
    finding_spec = finding_spec_template(
        PatternId.READER_WITHOUT_WRITER,
        "Reader or variant branch handles a key/tag with zero production writers",
        (
            "A parser, loader, `Literal[...]` declaration, or dispatch branch on a first-party "
            "record reads a dict key or variant literal that has zero production writers across "
            "the repository (and `--with` sibling repos), while sibling keys/variants on the same "
            "subject ARE written in production. That branch is a dead legacy/compatibility path "
            "(TIME-1, TIME-2)."
        ),
        "delete the unwritten compatibility key/variant branch and its test-only fixtures",
        (
            "a dict variable reading >= 2 schema keys or a subject/Literal comparing >= 2 variant "
            "literals where sibling peers have production writers (or unwritten values are written "
            "in tests only) and the flagged key/variant has zero production writers"
        ),
        (CapabilityTag.PROVENANCE, CapabilityTag.CLOSED_FAMILY_DISPATCH),
        (ObservationTag.BRANCH_DISPATCH, ObservationTag.LITERAL_BRANCH_DISPATCH),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[LegacyCompatModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        prod_written_keys: set[str] = set()
        test_written_keys: set[str] = set()
        prod_written_vals: set[str] = set()
        test_written_vals: set[str] = set()

        for proj in projections:
            if proj.is_test:
                test_written_keys.update(proj.written_dict_keys)
                test_written_vals.update(proj.written_variant_values)
            else:
                prod_written_keys.update(proj.written_dict_keys)
                prod_written_vals.update(proj.written_variant_values)

        derived_names = _derived_class_variant_names(class_index)
        all_prod_keys = prod_written_keys | derived_names
        all_prod_vals = prod_written_vals | prod_written_keys | derived_names

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test or not _in_scope(proj.file_path, in_scope_paths):
                continue

            for group in proj.dict_read_groups:
                written_peers = [k for k, _ln in group.keys if k in all_prod_keys]
                unwritten = [(k, ln) for k, ln in group.keys if k not in all_prod_keys]
                if not unwritten:
                    continue
                test_only = [k for k, _ln in unwritten if k in test_written_keys]
                if not _has_peer_proof(written_peers, test_only):
                    continue
                key_list = ", ".join(f"`{k}`" for k, _ln in unwritten[:4])
                peer_preview = ", ".join(f"`{k}`" for k in written_peers[:3])
                test_note = (
                    f" (written in tests only: {', '.join(f'`{k}`' for k in test_only[:3])})"
                    if test_only
                    else ""
                )
                evidence = tuple(
                    SourceLocation(proj.file_path, ln, group.location.symbol)
                    for _k, ln in unwritten[:6]
                )
                summary = (
                    f"`{group.location.symbol}` reads dict key(s) {key_list} on `{group.var_name}` "
                    f"with 0 production writers across scanned repos (peer keys {peer_preview} "
                    f"are produced in prod){test_note}; delete the dead legacy reader branch."
                )
                matches.append((summary, evidence))

            for vgroup in proj.variant_branch_groups:
                written_peers = [v for v, _ln in vgroup.literals if v in all_prod_vals]
                unwritten = [(v, ln) for v, ln in vgroup.literals if v not in all_prod_vals]
                if not unwritten:
                    continue
                test_only = [v for v, _ln in unwritten if v in test_written_vals]
                if not _has_peer_proof(written_peers, test_only):
                    continue
                val_list = ", ".join(f"`{v!r}`" for v, _ln in unwritten[:4])
                peer_preview = ", ".join(f"`{v!r}`" for v in written_peers[:3])
                test_note = (
                    f" (seen in tests only: {', '.join(f'`{v!r}`' for v in test_only[:3])})"
                    if test_only
                    else ""
                )
                evidence = tuple(
                    SourceLocation(proj.file_path, ln, vgroup.location.symbol)
                    for _v, ln in unwritten[:6]
                )
                summary = (
                    f"`{vgroup.location.symbol}` handles `{vgroup.subject_text}` variant(s) "
                    f"{val_list} with 0 production writers across scanned repos (peer variants "
                    f"{peer_preview} are produced in prod){test_note}; remove the dead compat branch."
                )
                matches.append((summary, evidence))

        return matches


class FirstPartyDefensiveShimDetector(_LegacyCompatDetector):
    """P163: Flag first-party ImportError fallbacks, chained lookups, dead union types, and re-export stubs."""

    detector_id = "first_party_defensive_shim"
    finding_spec = finding_spec_template(
        PatternId.FIRST_PARTY_DEFENSIVE_SHIM,
        "First-party defensive compatibility shim keeps leftover migration glue alive",
        (
            "Defensive compatibility glue against your own repository or `--with` sibling "
            "packages — `try: from pkg.new ... except ImportError: from pkg.old ...`, chained "
            "`getattr`/`dict.get` key fallbacks, `isinstance(x, New | Old)` where `Old` has zero "
            "production producers, or pure re-export stub modules — preserves dead migration paths "
            "(TIME-1, TIME-2, TIME-3)."
        ),
        "migrate remaining callers and delete the compatibility shim",
        (
            "a first-party ImportError fallback, chained getattr/dict.get fallback across two "
            "distinct keys, isinstance union containing an unproduced concrete class, or a pure "
            "first-party re-export stub module"
        ),
        (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.BRANCH_DISPATCH, ObservationTag.CLASS_FAMILY),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[LegacyCompatModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        first_party_pkgs = frozenset(
            _root_package(proj.module_name)
            for proj in projections
            if not proj.is_test and proj.module_name
        )
        prod_produced_types: set[str] = set()
        test_produced_types: set[str] = set()
        prod_importers_by_mod: dict[str, set[str]] = defaultdict(set)

        for proj in projections:
            if proj.is_test:
                test_produced_types.update(proj.produced_type_names)
            else:
                prod_produced_types.update(proj.produced_type_names)
                for imp in proj.imported_modules:
                    prod_importers_by_mod[imp].add(proj.module_name)

        concrete_by_name: dict[str, list[str]] = defaultdict(list)
        concrete_subclasses_by_name: dict[str, int] = defaultdict(int)
        for sym, cls in class_index.classes_by_symbol.items():
            if is_test_module_path(cls.file_path):
                continue
            if not cls.is_abstract:
                concrete_by_name[cls.simple_name].append(sym)
            for anc_sym in class_index.ancestor_symbols(sym):
                anc = class_index.classes_by_symbol.get(anc_sym)
                if anc and not cls.is_abstract:
                    concrete_subclasses_by_name[anc.simple_name] += 1

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test or not _in_scope(proj.file_path, in_scope_paths):
                continue

            # (2a) First-party ImportError fallback
            for fb in proj.import_fallbacks:
                if (
                    _root_package(fb.primary_module) in first_party_pkgs
                    and _root_package(fb.fallback_module) in first_party_pkgs
                ):
                    summary = (
                        f"First-party ImportError fallback in `{proj.module_name}` tries "
                        f"`{fb.primary_module}` then falls back to `{fb.fallback_module}`; "
                        "import directly from the one canonical module and delete the shim."
                    )
                    matches.append((summary, (fb.location,)))

            # (2b) Chained fallback lookups (`getattr` / `dict.get`)
            for lookup in proj.chained_lookups:
                summary = (
                    f"`{lookup.location.symbol}` chains fallback lookup ({lookup.shim_kind}) on "
                    f"`{lookup.receiver_text}` from `{lookup.primary_key}` to "
                    f"`{lookup.fallback_key}`; migrate producers to one canonical field/key and "
                    "delete the fallback."
                )
                matches.append((summary, (lookup.location,)))

            # (2c) isinstance(x, NewType | OldType) where OldType has 0 prod producers/subclasses
            for check in proj.union_isinstance_checks:
                known = [n for n in check.class_names if n in concrete_by_name]
                if len(known) < 2:
                    continue
                live = [
                    n
                    for n in known
                    if n in prod_produced_types or concrete_subclasses_by_name.get(n, 0) > 0
                ]
                dead = [
                    n
                    for n in known
                    if n not in prod_produced_types
                    and concrete_subclasses_by_name.get(n, 0) == 0
                ]
                if not live or not dead:
                    continue
                test_note = (
                    f" (instantiated in tests only: {', '.join(f'`{n}`' for n in dead if n in test_produced_types)})"
                    if any(n in test_produced_types for n in dead)
                    else ""
                )
                dead_list = ", ".join(f"`{n}`" for n in dead)
                live_list = ", ".join(f"`{n}`" for n in live)
                summary = (
                    f"`{check.location.symbol}` checks `isinstance` union including unproduced "
                    f"type(s) {dead_list} beside live {live_list} (0 production constructors/"
                    f"subclasses across scanned repos){test_note}; remove the dead compatibility type."
                )
                matches.append((summary, (check.location,)))

            # (2d) Pure first-party re-export stub module
            stub = proj.reexport_stub
            if stub and all(
                _root_package(target) in first_party_pkgs for target in stub.target_modules
            ):
                importers = sorted(
                    imp
                    for imp in prod_importers_by_mod.get(stub.module_name, ())
                    if imp != stub.module_name
                )
                targets_str = ", ".join(f"`{t}`" for t in stub.target_modules[:3])
                if not importers:
                    action = "0 live production importers — delete the stub module directly."
                else:
                    preview = ", ".join(f"`{imp}`" for imp in importers[:3])
                    action = (
                        f"{len(importers)} production importer(s) ({preview}) — migrate callers "
                        "to the canonical module and delete the stub."
                    )
                summary = (
                    f"`{stub.module_name}` is a pure first-party re-export stub aliasing "
                    f"{stub.exported_count} symbol(s) from {targets_str}; {action}"
                )
                matches.append((summary, (stub.location,)))

        return matches
