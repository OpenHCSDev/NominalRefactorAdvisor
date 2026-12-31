"""Unified stat-cached repository ProgramGraph, G^req admission blanket, and C3 gap engine."""

from __future__ import annotations

import ast
import hashlib
import os
import pickle
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import python_introspect
from metaclass_registry import MroDispatch, handles
from python_introspect import (
    FieldMember,
    MethodMember,
    StaticClassDeclaration,
    StaticMemberDeclaration,
    StaticResolvedClass,
    extract_module_class_declarations,
    extract_module_import_bindings,
    resolve_static_class_graph,
)

from nominal_refactor_advisor.model import StrataPolicy

_CACHE_SCHEMA_VERSION = "clean-core-v2"

_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "_build",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        "venv",
    }
)

_EXCEPTION_ROOT_SHORT_NAMES: frozenset[str] = frozenset(
    {
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "BaseException",
        "EOFError",
        "Exception",
        "ImportError",
        "KeyError",
        "LookupError",
        "NotImplementedError",
        "OSError",
        "RuntimeError",
        "TypeError",
        "ValueError",
    }
)

_BROAD_EXCEPTION_NAMES: frozenset[str] = frozenset({"BaseException", "Exception"})
_TRIVIAL_METHOD_BODIES: frozenset[str] = frozenset(
    {"pass", "...", "return", "return None"}
)
_DUNDER_SKIP_FACTORING: frozenset[str] = frozenset(
    {"__slots__", "__doc__", "__module__", "__qualname__", "__annotations__"}
)
_CONTAINER_MUTATOR_METHODS: frozenset[str] = frozenset(
    {
        "add",
        "append",
        "clear",
        "discard",
        "extend",
        "insert",
        "pop",
        "remove",
        "setdefault",
        "update",
    }
)
_DYNAMIC_BASE_ARG0_CALLEES: frozenset[str] = frozenset(
    {
        "declare_dataclass_member",
        "declare_dataclass_members",
        "declare_empty_members",
        "declare_member",
        "declare_members",
        "register_dataclass_member",
        "register_member",
    }
)
_BUILTIN_OR_META_ATTRS: frozenset[str] = frozenset(
    {
        "__annotations__",
        "__bases__",
        "__call__",
        "__class__",
        "__dataclass_fields__",
        "__dict__",
        "__doc__",
        "__eq__",
        "__format__",
        "__hash__",
        "__init__",
        "__init_subclass__",
        "__match_args__",
        "__module__",
        "__mro__",
        "__name__",
        "__ne__",
        "__new__",
        "__post_init__",
        "__qualname__",
        "__registry_config__",
        "__registry_key__",
        "__repr__",
        "__sizeof__",
        "__slots__",
        "__str__",
        "__subclasshook__",
        "DISCARD",
        "dispatch_async",
        "dispatch_sync",
        "get_registered",
        "members",
        "members_with",
        "registered_classes",
        "registered_keys",
        "resolve_registered",
    }
)
_ALLOWED_CLOSED_EXTERNAL_ANCESTORS: frozenset[str] = frozenset(
    {
        "ABC",
        "abc.ABC",
        "AutoRegisterMeta",
        "DeclaredFamily",
        "MroDispatch",
        "metaclass_registry.AutoRegisterMeta",
        "metaclass_registry.MroDispatch",
        "metaclass_registry.declared_family.DeclaredFamily",
        "object",
    }
)
_CUDA_SINK_CALLEES: frozenset[str] = frozenset(
    {"cpu", "cuda", "empty_cache", "item", "numpy", "pin_memory", "synchronize"}
)
_DISK_SINK_CALLEES: frozenset[str] = frozenset(
    {
        "mkdir",
        "open",
        "read_bytes",
        "read_text",
        "rename",
        "replace",
        " rmtree",
        "rmtree",
        "touch",
        "unlink",
        "write_bytes",
        "write_text",
    }
)
_DISK_QUALIFIED_PREFIXES: tuple[str, ...] = (
    "json.dump",
    "json.load",
    "os.remove",
    "os.unlink",
    "pickle.dump",
    "pickle.load",
    "shutil.copy",
    "shutil.move",
    "shutil.rmtree",
    "sqlite3.connect",
    "tarfile.open",
    "torch.load",
    "torch.save",
    "zipfile.ZipFile",
)
_PROC_QUALIFIED_PREFIXES: tuple[str, ...] = (
    "os.popen",
    "os.system",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
    "subprocess.run",
)
_NET_QUALIFIED_PREFIXES: tuple[str, ...] = (
    "httpx.",
    "requests.",
    "socket.create_connection",
    "urllib.request.urlopen",
)


def _short_name(symbol: str) -> str:
    return symbol.split("[", 1)[0].strip().rsplit(".", 1)[-1]


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _classify_sink_call(func_text: str, short_callee: str) -> str:
    if short_callee in _CUDA_SINK_CALLEES or func_text.startswith("torch.cuda."):
        return "cuda"
    if short_callee == "to" and (".to" in func_text):
        return "cuda"
    if any(func_text.startswith(p) for p in _PROC_QUALIFIED_PREFIXES):
        return "proc"
    if any(func_text.startswith(p) for p in _NET_QUALIFIED_PREFIXES):
        return "net"
    if short_callee in _DISK_SINK_CALLEES or any(
        func_text.startswith(p) for p in _DISK_QUALIFIED_PREFIXES
    ):
        return "disk"
    return ""


def _single_nominal_annotation(ann_node: ast.expr | None) -> str:
    """Return a single nominal class name when ``ann_node`` is not a union or ``Any``/``object``."""
    if ann_node is None:
        return ""
    raw = ast.unparse(ann_node).strip()
    if not raw or "|" in raw:
        return ""
    head = raw.split("[", 1)[0].strip()
    short_head = _short_name(head)
    if short_head in ("type", "Type") and "[" in raw and raw.endswith("]"):
        inner = raw.split("[", 1)[1][:-1].strip()
        if "|" in inner or "," in inner:
            return ""
        raw = inner
        head = raw.split("[", 1)[0].strip()
        short_head = _short_name(head)
    if short_head in (
        "Any",
        "Callable",
        "ClassVar",
        "Final",
        "Iterable",
        "Iterator",
        "Literal",
        "Mapping",
        "Optional",
        "Protocol",
        "Sequence",
        "Union",
        "bool",
        "bytes",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
    ):
        return ""
    return head if short_head[:1].isupper() else ""


@dataclass(frozen=True, slots=True)
class TopFunctionRecord:
    """Top-level module function signature and body metadata."""

    name: str
    lineno: int
    end_lineno: int
    return_annotation: str
    is_type_guard: bool
    body_digest: str


@dataclass(frozen=True, slots=True)
class FunctionFact:
    """Indexed module function, class method, or nested function with call and loop-sink edges."""

    qualname: str
    name: str
    enclosing_class: str
    lineno: int
    end_lineno: int
    signature_text: str
    return_annotation: str
    is_method: bool
    is_nested: bool
    calls: tuple[tuple[str, int, bool], ...]
    direct_sinks: tuple[tuple[str, str, int, bool], ...]


@dataclass(frozen=True, slots=True)
class TypedAttributeSite:
    """Indexed attribute read/write with statically inferred receiver class when available."""

    attr_name: str
    lineno: int
    is_write: bool
    in_loop: bool
    receiver_expr: str
    receiver_type: str
    enclosing_symbol: str


@dataclass(frozen=True, slots=True)
class TypeSwitchSite:
    """An ``isinstance`` / ``issubclass`` / ``match`` class-pattern dispatch site."""

    lineno: int
    end_lineno: int
    enclosing_class: str
    enclosing_function: str
    subject_expr: str
    tested_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForwardingMethodSite:
    """TOSEM Paper 1 Figure 3 ``RoutedA`` outside-inheritance forwarding method."""

    class_qualname: str
    method_name: str
    delegate_field: str
    forwarded_method: str
    lineno: int


@dataclass(frozen=True, slots=True)
class CallableSlotSite:
    """Wave-19 nominal-erasure callable slot (``_fn_*``/``_m_*`` field or Enum lambda tuple)."""

    class_qualname: str
    slot_name: str
    kind: str
    lineno: int


@dataclass(frozen=True, slots=True)
class SideTableSite:
    """Module-level dict mapping ``>= 2`` nominal class symbols outside their family."""

    target_name: str
    lineno: int
    end_lineno: int
    key_symbols: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BroadSwallowSite:
    """Broad ``except Exception:`` / bare ``except:`` handler dropping exception identity."""

    lineno: int
    caught_type: str
    reason: str


@dataclass(frozen=True, slots=True)
class CapabilityKey:
    """Hashable structural identity of one concrete class member implementation."""

    name: str
    member_kind: str
    body_digest: str
    line_count: int
    rendered_source: str


@dataclass(frozen=True, slots=True)
class QuotientMergeGroup:
    """TOSEM Paper 1 Theorem 4.8 equivalence class ($m_A = m_B$) of mergeable nominal classes."""

    canonical_qualname: str
    duplicate_qualnames: tuple[str, ...]
    removable_loc: int


@dataclass(frozen=True, slots=True)
class SharedCapabilityBundle:
    """Closed biclique ``(class_qualnames, capabilities)`` of unfactored shared implementations."""

    class_qualnames: tuple[str, ...]
    capabilities: tuple[CapabilityKey, ...]
    d_down: int
    e_excess: int
    is_crossing_product: bool
    removable_loc: int


@dataclass(frozen=True, slots=True)
class ParsedModule:
    """Single-pass static index of one Python source file."""

    path: Path
    repo_root: Path
    rel_path: str
    module_name: str
    is_package_init: bool
    is_writable: bool
    is_test: bool
    source: str
    line_count: int
    declarations: tuple[StaticClassDeclaration, ...]
    import_bindings: Mapping[str, str]
    imported_modules: frozenset[str]
    import_lines: Mapping[str, int]
    explicit_all: frozenset[str]
    has_explicit_all: bool
    top_functions: tuple[TopFunctionRecord, ...]
    functions: tuple[FunctionFact, ...]
    name_uses: Mapping[str, tuple[int, ...]]
    non_base_name_uses: Mapping[str, tuple[int, ...]]
    attribute_reads: Mapping[str, tuple[int, ...]]
    attribute_writes: Mapping[str, tuple[int, ...]]
    typed_attributes: tuple[TypedAttributeSite, ...]
    class_instance_attrs: Mapping[str, frozenset[str]]
    nominal_admissions: frozenset[str]
    type_switches: tuple[TypeSwitchSite, ...]
    forwarding_methods: tuple[ForwardingMethodSite, ...]
    callable_slot_sites: tuple[CallableSlotSite, ...]
    side_tables: tuple[SideTableSite, ...]
    broad_swallows: tuple[BroadSwallowSite, ...]


class _TypeTupleExtractor(MroDispatch):
    """Extract nominal class expression strings from ``isinstance``/``except``/``case`` ASTs."""

    def extract(self, node: object) -> tuple[str, ...]:
        out: list[str] = []
        self.dispatch_sync(node, out)
        return tuple(out)

    @handles(ast.Name)
    def _on_name(self, node: ast.Name, out: list[str]) -> object:
        out.append(node.id)
        return MroDispatch.DISCARD

    @handles(ast.Attribute)
    def _on_attr(self, node: ast.Attribute, out: list[str]) -> object:
        out.append(ast.unparse(node))
        return MroDispatch.DISCARD

    @handles(ast.Tuple)
    def _on_tuple(self, node: ast.Tuple, out: list[str]) -> object:
        for elt in node.elts:
            out.extend(self.extract(elt))
        return MroDispatch.DISCARD

    @handles(ast.BinOp)
    def _on_binop(self, node: ast.BinOp, out: list[str]) -> object:
        out.extend(self.extract(node.left))
        out.extend(self.extract(node.right))
        return MroDispatch.DISCARD


_TYPE_EXTRACTOR = _TypeTupleExtractor()


class _CalleeShortExtractor(MroDispatch):
    """Extract short callee name from a call target."""

    def of(self, node: object) -> str:
        out: list[str] = []
        self.dispatch_sync(node, out)
        return out[0] if out else ""

    @handles(ast.Name)
    def _name(self, node: ast.Name, out: list[str]) -> object:
        out.append(node.id)
        return MroDispatch.DISCARD

    @handles(ast.Attribute)
    def _attr(self, node: ast.Attribute, out: list[str]) -> object:
        out.append(node.attr)
        return MroDispatch.DISCARD


_CALLEE_SHORT = _CalleeShortExtractor()


class _ForwardingBodyDetector(MroDispatch):
    """Detect ``return self.<field>.<method>(...)`` Figure 3 ``RoutedA`` forwarding bodies."""

    def detect(
        self,
        class_qualname: str,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> tuple[ForwardingMethodSite, ...]:
        if (fn.name.startswith("__") and fn.name.endswith("__")) or fn.name.startswith(
            "visit_"
        ):
            return ()
        stmts = [
            s
            for i, s in enumerate(fn.body)
            if not (i == 0 and ast.unparse(s).strip().startswith(("'", '"')))
        ]
        if len(stmts) != 1:
            return ()
        all_pos = [*fn.args.posonlyargs, *fn.args.args]
        receiver = all_pos[0].arg if all_pos else "self"
        param_names = frozenset(
            [
                *(a.arg for a in all_pos[1:]),
                *(a.arg for a in fn.args.kwonlyargs),
                *([fn.args.vararg.arg] if fn.args.vararg else []),
                *([fn.args.kwarg.arg] if fn.args.kwarg else []),
            ]
        )
        out: list[ForwardingMethodSite] = []
        self.dispatch_sync(
            stmts[0], class_qualname, fn.name, receiver, param_names, fn.lineno, out
        )
        return tuple(out)

    @handles(ast.Return, ast.Expr)
    def _on_ret_or_expr(
        self,
        stmt: ast.Return | ast.Expr,
        class_qualname: str,
        method_name: str,
        receiver: str,
        param_names: frozenset[str],
        lineno: int,
        out: list[ForwardingMethodSite],
    ) -> object:
        if stmt.value is not None:
            _FORWARD_CALL_DETECTOR.dispatch_sync(
                stmt.value,
                class_qualname,
                method_name,
                receiver,
                param_names,
                lineno,
                out,
            )
        return MroDispatch.DISCARD


class _ForwardCallDetector(MroDispatch):
    """Match ``self.<delegate>.<target>(...)`` inside a single-statement method body."""

    @handles(ast.Call)
    def _on_call(
        self,
        call: ast.Call,
        class_qualname: str,
        method_name: str,
        receiver: str,
        param_names: frozenset[str],
        lineno: int,
        out: list[ForwardingMethodSite],
    ) -> object:
        passed_names = frozenset(
            child.id
            for expr in (*call.args, *(kw.value for kw in call.keywords))
            for child in ast.walk(expr)
            if isinstance(child, ast.Name)
        )
        forwards_all_params = bool(param_names) and param_names.issubset(passed_names)
        _FORWARD_ATTR_DETECTOR.dispatch_sync(
            call.func,
            class_qualname,
            method_name,
            receiver,
            forwards_all_params,
            lineno,
            out,
        )
        return MroDispatch.DISCARD


class _ForwardAttrDetector(MroDispatch):
    """Match ``self.<delegate>.<target>`` attribute chain excluding container mutators."""

    @handles(ast.Attribute)
    def _on_outer_attr(
        self,
        outer: ast.Attribute,
        class_qualname: str,
        method_name: str,
        receiver: str,
        forwards_all_params: bool,
        lineno: int,
        out: list[ForwardingMethodSite],
    ) -> object:
        parts = ast.unparse(outer.value).split(".")
        same_method = outer.attr == method_name
        non_mutator_forward = (
            forwards_all_params and outer.attr not in _CONTAINER_MUTATOR_METHODS
        )
        if (
            len(parts) == 2
            and parts[0] == receiver
            and not parts[1].startswith("__")
            and (same_method or non_mutator_forward)
        ):
            out.append(
                ForwardingMethodSite(
                    class_qualname=class_qualname,
                    method_name=method_name,
                    delegate_field=parts[1],
                    forwarded_method=outer.attr,
                    lineno=lineno,
                )
            )
        return MroDispatch.DISCARD


_FORWARD_BODY_DETECTOR = _ForwardingBodyDetector()
_FORWARD_CALL_DETECTOR = _ForwardCallDetector()
_FORWARD_ATTR_DETECTOR = _ForwardAttrDetector()


class _BroadHandlerAuditor(MroDispatch):
    """Check whether an ``except Exception:`` handler preserves or re-raises the error."""

    def audit_handler(self, handler: ast.ExceptHandler) -> tuple[BroadSwallowSite, ...]:
        caught = (
            ast.unparse(handler.type) if handler.type is not None else "BaseException"
        )
        short_caught = _short_name(caught)
        if handler.type is not None and short_caught not in _BROAD_EXCEPTION_NAMES:
            return ()
        err_name = handler.name or ""
        flags: dict[str, bool] = {"reraises": False, "carries_err": False}
        for stmt in handler.body:
            for child in ast.walk(stmt):
                self.dispatch_sync(child, err_name, flags)
        if flags["reraises"] or flags["carries_err"]:
            return ()
        return (
            BroadSwallowSite(
                lineno=handler.lineno,
                caught_type=caught,
                reason="broad exception caught without re-raise or nominal error carrier",
            ),
        )

    @handles(ast.Raise)
    def _on_raise(
        self,
        node: ast.Raise,
        err_name: str,
        flags: dict[str, bool],
    ) -> object:
        del node, err_name
        flags["reraises"] = True
        return MroDispatch.DISCARD

    @handles(ast.Call)
    def _on_call(
        self,
        call: ast.Call,
        err_name: str,
        flags: dict[str, bool],
    ) -> object:
        if not err_name:
            return MroDispatch.DISCARD
        all_arg_names = {
            n.id
            for arg in (*call.args, *(kw.value for kw in call.keywords))
            for n in ast.walk(arg)
            if isinstance(n, ast.Name)
        }
        if err_name in all_arg_names:
            callee = _CALLEE_SHORT.of(call.func)
            func_txt = ast.unparse(call.func)
            head = func_txt.split(".", 1)[0]
            if (
                (callee and callee[0].isupper())
                or (head and head[0].isupper())
                or callee in ("exception", "error", "warning", "add_note")
            ):
                flags["carries_err"] = True
        return MroDispatch.DISCARD


_BROAD_AUDITOR = _BroadHandlerAuditor()


class _ModuleDeepIndexer(ast.NodeVisitor):
    """Single-pass AST visitor collecting references, functions, typed attributes, and switches."""

    def __init__(self, module_name: str, is_package_init: bool) -> None:
        self.module_name = module_name
        self.is_package_init = is_package_init
        self.name_uses: dict[str, list[int]] = defaultdict(list)
        self.non_base_name_uses: dict[str, list[int]] = defaultdict(list)
        self.attribute_reads: dict[str, list[int]] = defaultdict(list)
        self.attribute_writes: dict[str, list[int]] = defaultdict(list)
        self.typed_attributes: list[TypedAttributeSite] = []
        self.class_instance_attrs: dict[str, set[str]] = defaultdict(set)
        self.imported_modules: set[str] = set()
        self.import_aliases: set[str] = set()
        self.import_lines: dict[str, int] = {}
        self.explicit_all: set[str] = set()
        self.has_explicit_all: bool = False
        self.top_functions: list[TopFunctionRecord] = []
        self.functions: list[FunctionFact] = []
        self.nominal_admissions: set[str] = set()
        self.type_switches: list[TypeSwitchSite] = []
        self.forwarding_methods: list[ForwardingMethodSite] = []
        self.callable_slot_sites: list[CallableSlotSite] = []
        self.side_tables: list[SideTableSite] = []
        self.broad_swallows: list[BroadSwallowSite] = []
        self._class_stack: list[str] = []
        self._func_stack: list[str] = []
        self._func_qual_stack: list[str] = []
        self._class_bases_stack: list[tuple[str, ...]] = []
        self._base_expr_depth: int = 0
        self._loop_depth: int = 0
        self._func_calls_stack: list[list[tuple[str, int, bool]]] = []
        self._func_sinks_stack: list[list[tuple[str, str, int, bool]]] = []
        self._scope_var_types: list[dict[str, str]] = [{}]

    def _resolve_rel(self, level: int, target: str) -> str:
        if level <= 0:
            return target
        parts = (
            self.module_name.split(".")
            if self.is_package_init
            else self.module_name.split(".")[:-1]
        )
        prefix = parts[: max(len(parts) - (level - 1), 0)]
        return (
            ".".join([*prefix, target])
            if (prefix and target)
            else (target or ".".join(prefix))
        )

    def _current_enclosing_symbol(self) -> str:
        if self._func_qual_stack:
            return self._func_qual_stack[-1]
        if self._class_stack:
            return self._class_stack[-1]
        return self.module_name

    def _lookup_var_type(self, var_name: str) -> str:
        for scope in reversed(self._scope_var_types):
            if var_name in scope:
                return scope[var_name]
        return ""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imported_modules.add(alias.name)
            self.import_lines.setdefault(alias.name, node.lineno)
            self.import_aliases.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = self._resolve_rel(node.level, node.module or "")
        if base:
            self.imported_modules.add(base)
            self.import_lines.setdefault(base, node.lineno)
            for alias in node.names:
                if alias.name != "*":
                    cand = f"{base}.{alias.name}"
                    self.imported_modules.add(cand)
                    self.import_lines.setdefault(cand, node.lineno)
                    self.import_aliases.add(alias.asname or alias.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qual = (
            f"{self._class_stack[-1]}.{node.name}"
            if self._class_stack
            else f"{self.module_name}.{node.name}"
        )
        bases = tuple(_short_name(ast.unparse(b)) for b in node.bases)
        for d in node.decorator_list:
            self.visit(d)
        self._base_expr_depth += 1
        for b in node.bases:
            self.visit(b)
        self._base_expr_depth -= 1
        for kw in node.keywords:
            self.visit(kw.value)
        self._class_stack.append(qual)
        self._class_bases_stack.append(bases)
        self._scope_var_types.append({})
        for stmt in node.body:
            self.visit(stmt)
        self._scope_var_types.pop()
        self._class_bases_stack.pop()
        self._class_stack.pop()

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        ret_ann = ast.unparse(node.returns) if node.returns is not None else ""
        short_ret = _short_name(ret_ann)
        is_tg = short_ret in ("TypeGuard", "TypeIs")
        if is_tg and "[" in ret_ann:
            inner = ret_ann.split("[", 1)[1].rsplit("]", 1)[0]
            self.nominal_admissions.add(_short_name(inner))

        is_method = bool(self._class_stack) and not self._func_stack
        is_nested = bool(self._func_stack)
        if self._func_qual_stack:
            fn_qual = f"{self._func_qual_stack[-1]}.{node.name}"
        elif self._class_stack:
            fn_qual = f"{self._class_stack[-1]}.{node.name}"
        else:
            fn_qual = f"{self.module_name}.{node.name}"

        if not self._class_stack and not self._func_stack:
            self.top_functions.append(
                TopFunctionRecord(
                    name=node.name,
                    lineno=node.lineno,
                    end_lineno=node.end_lineno or node.lineno,
                    return_annotation=ret_ann,
                    is_type_guard=is_tg,
                    body_digest=_digest_text(ast.unparse(node)),
                )
            )

        for dec in node.decorator_list:
            self.visit(dec)
            if _CALLEE_SHORT.of(dec) == "handles" and isinstance(dec, ast.Call):
                for arg in dec.args:
                    for t in _TYPE_EXTRACTOR.extract(arg):
                        self.nominal_admissions.add(t)

        for default in (
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ):
            self.visit(default)

        local_types: dict[str, str] = {}
        all_pos = [*node.args.posonlyargs, *node.args.args]
        if is_method and all_pos and all_pos[0].arg in ("self", "cls"):
            local_types[all_pos[0].arg] = self._class_stack[-1]

        all_arg_nodes = [
            *all_pos,
            *node.args.kwonlyargs,
            *([node.args.vararg] if node.args.vararg else []),
            *([node.args.kwarg] if node.args.kwarg else []),
        ]
        for arg_node in all_arg_nodes:
            if arg_node.annotation is not None:
                self.visit(arg_node.annotation)
                inferred = _single_nominal_annotation(arg_node.annotation)
                if inferred and arg_node.arg not in local_types:
                    local_types[arg_node.arg] = inferred
        if node.returns is not None:
            self.visit(node.returns)

        if is_method:
            self.forwarding_methods.extend(
                _FORWARD_BODY_DETECTOR.detect(self._class_stack[-1], node)
            )

        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        ret_suffix = f" -> {ret_ann}" if ret_ann else ""
        sig_txt = f"{prefix} {node.name}({ast.unparse(node.args)}){ret_suffix}"

        saved_loop = self._loop_depth
        self._loop_depth = 0
        self._func_stack.append(node.name)
        self._func_qual_stack.append(fn_qual)
        self._func_calls_stack.append([])
        self._func_sinks_stack.append([])
        self._scope_var_types.append(local_types)

        for stmt in node.body:
            self.visit(stmt)

        self._scope_var_types.pop()
        calls = tuple(self._func_calls_stack.pop())
        sinks = tuple(self._func_sinks_stack.pop())
        self._func_qual_stack.pop()
        self._func_stack.pop()
        self._loop_depth = saved_loop

        self.functions.append(
            FunctionFact(
                qualname=fn_qual,
                name=node.name,
                enclosing_class=self._class_stack[-1] if self._class_stack else "",
                lineno=node.lineno,
                end_lineno=node.end_lineno or node.lineno,
                signature_text=sig_txt,
                return_annotation=ret_ann,
                is_method=is_method,
                is_nested=is_nested,
                calls=calls,
                direct_sinks=sinks,
            )
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_loop_node(self, node: ast.AST) -> None:
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_For(self, node: ast.For) -> None:
        self._visit_loop_node(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_loop_node(node)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop_node(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_loop_node(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_loop_node(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_loop_node(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_loop_node(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            self._class_stack
            and not self._func_stack
            and isinstance(node.target, ast.Name)
        ):
            fname = node.target.id
            ann_txt = ast.unparse(node.annotation)
            if fname.startswith(("_fn_", "_m_")) or (
                fname.startswith("_") and "Callable[" in ann_txt
            ):
                self.callable_slot_sites.append(
                    CallableSlotSite(
                        class_qualname=self._class_stack[-1],
                        slot_name=fname,
                        kind="callable_field",
                        lineno=node.lineno,
                    )
                )
        elif self._func_stack and isinstance(node.target, ast.Name):
            inferred = _single_nominal_annotation(node.annotation)
            if inferred:
                self._scope_var_types[-1][node.target.id] = inferred
        self._check_top_side_table_or_all(
            [node.target], node.value, node.lineno, node.end_lineno
        )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if (
            self._class_stack
            and not self._func_stack
            and any(
                b in ("Enum", "IntEnum", "StrEnum") for b in self._class_bases_stack[-1]
            )
            and any(isinstance(child, ast.Lambda) for child in ast.walk(node.value))
        ):
            tname = ast.unparse(node.targets[0])
            self.callable_slot_sites.append(
                CallableSlotSite(
                    class_qualname=self._class_stack[-1],
                    slot_name=tname,
                    kind="enum_lambda_variant",
                    lineno=node.lineno,
                )
            )
        if (
            self._func_stack
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
        ):
            var_name = node.targets[0].id
            callee_short = _CALLEE_SHORT.of(node.value.func)
            if callee_short[:1].isupper() and var_name not in self._scope_var_types[-1]:
                self._scope_var_types[-1][var_name] = ast.unparse(node.value.func)
        self._check_top_side_table_or_all(
            node.targets, node.value, node.lineno, node.end_lineno
        )
        self.generic_visit(node)

    def _check_top_side_table_or_all(
        self,
        targets: Sequence[ast.expr],
        value: ast.expr | None,
        lineno: int,
        end_lineno: int | None,
    ) -> None:
        if value is None or self._class_stack or self._func_stack:
            return
        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            tname = targets[0].id
            if tname == "__all__" and isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                self.has_explicit_all = True
                for elt in value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        self.explicit_all.add(elt.value)
            elif isinstance(value, ast.Dict) and len(value.keys) >= 2:
                class_keys: list[str] = []
                for k in value.keys:
                    if k is not None:
                        extracted = _TYPE_EXTRACTOR.extract(k)
                        if (
                            len(extracted) == 1
                            and _short_name(extracted[0])[:1].isupper()
                        ):
                            class_keys.append(extracted[0])
                if len(class_keys) >= 2 and len(class_keys) == len(value.keys):
                    self.side_tables.append(
                        SideTableSite(
                            target_name=tname,
                            lineno=lineno,
                            end_lineno=end_lineno or lineno,
                            key_symbols=tuple(class_keys),
                        )
                    )

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            return
        self.name_uses[node.id].append(node.lineno)
        if self._base_expr_depth == 0:
            self.non_base_name_uses[node.id].append(node.lineno)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        is_write = isinstance(node.ctx, (ast.Store, ast.Del))
        if node.attr[:1].isupper() or (
            isinstance(node.value, ast.Name) and node.value.id in self.import_aliases
        ):
            self.name_uses[node.attr].append(node.lineno)
            if self._base_expr_depth == 0:
                self.non_base_name_uses[node.attr].append(node.lineno)
        if is_write:
            self.attribute_writes[node.attr].append(node.lineno)
            if (
                self._class_stack
                and isinstance(node.value, ast.Name)
                and node.value.id in ("self", "cls")
            ):
                self.class_instance_attrs[self._class_stack[-1]].add(node.attr)
        else:
            self.attribute_reads[node.attr].append(node.lineno)

        recv_expr = ast.unparse(node.value)
        recv_type = ""
        if isinstance(node.value, ast.Name):
            if node.value.id not in self.import_aliases:
                recv_type = self._lookup_var_type(node.value.id)
                if not recv_type and node.value.id[:1].isupper():
                    recv_type = node.value.id
        elif isinstance(node.value, ast.Call):
            c_short = _CALLEE_SHORT.of(node.value.func)
            if c_short[:1].isupper():
                recv_type = ast.unparse(node.value.func)

        self.typed_attributes.append(
            TypedAttributeSite(
                attr_name=node.attr,
                lineno=node.lineno,
                is_write=is_write,
                in_loop=self._loop_depth > 0,
                receiver_expr=recv_expr,
                receiver_type=recv_type,
                enclosing_symbol=self._current_enclosing_symbol(),
            )
        )
        self.visit(node.value)

    def visit_Dict(self, node: ast.Dict) -> None:
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is not None:
                self.visit(k_node)
            is_bases_key = isinstance(k_node, ast.Constant) and k_node.value == "_bases"
            if is_bases_key:
                self._base_expr_depth += 1
                self.visit(v_node)
                self._base_expr_depth -= 1
            else:
                self.visit(v_node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _CALLEE_SHORT.of(node.func)
        func_txt = ast.unparse(node.func)
        in_loop = self._loop_depth > 0
        if self._func_calls_stack:
            self._func_calls_stack[-1].append((func_txt, node.lineno, in_loop))
            sink_cat = _classify_sink_call(func_txt, callee)
            if sink_cat:
                self._func_sinks_stack[-1].append(
                    (sink_cat, func_txt, node.lineno, in_loop)
                )

        if callee in ("isinstance", "issubclass") and len(node.args) >= 2:
            types = _TYPE_EXTRACTOR.extract(node.args[1])
            for t in types:
                self.nominal_admissions.add(t)

        if callee in _DYNAMIC_BASE_ARG0_CALLEES and node.args:
            self.visit(node.func)
            self._base_expr_depth += 1
            self.visit(node.args[0])
            self._base_expr_depth -= 1
            for arg in node.args[1:]:
                self.visit(arg)
            for kw in node.keywords:
                if kw.arg == "_bases":
                    self._base_expr_depth += 1
                    self.visit(kw.value)
                    self._base_expr_depth -= 1
                else:
                    self.visit(kw.value)
            return

        if (
            callee in ("declare_record", "declare_records", "register_record")
            and node.keywords
        ):
            self.visit(node.func)
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                if kw.arg == "_bases":
                    self._base_expr_depth += 1
                    self.visit(kw.value)
                    self._base_expr_depth -= 1
                else:
                    self.visit(kw.value)
            return

        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        subject, chain_types, last_end = self._collect_isinstance_ladder(node)
        if len(chain_types) >= 2:
            self.type_switches.append(
                TypeSwitchSite(
                    lineno=node.lineno,
                    end_lineno=last_end,
                    enclosing_class=self._class_stack[-1] if self._class_stack else "",
                    enclosing_function=self._func_stack[-1] if self._func_stack else "",
                    subject_expr=subject,
                    tested_types=tuple(dict.fromkeys(chain_types)),
                )
            )
            for stmt in node.body:
                self.visit(stmt)
            cur: ast.If | None = node
            while cur is not None:
                if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                    nxt = cur.orelse[0]
                    for s in nxt.body:
                        self.visit(s)
                    cur = nxt
                else:
                    for s in cur.orelse:
                        self.visit(s)
                    cur = None
            return
        if len(chain_types) == 1 and self._class_stack:
            self.type_switches.append(
                TypeSwitchSite(
                    lineno=node.lineno,
                    end_lineno=last_end,
                    enclosing_class=self._class_stack[-1],
                    enclosing_function=self._func_stack[-1] if self._func_stack else "",
                    subject_expr=subject,
                    tested_types=tuple(chain_types),
                )
            )
        self.generic_visit(node)

    def _collect_isinstance_ladder(self, root_if: ast.If) -> tuple[str, list[str], int]:
        subject = ""
        collected: list[str] = []
        last_end = root_if.end_lineno or root_if.lineno
        cur: ast.If | None = root_if
        while cur is not None:
            sub, types = self._extract_isinstance_test(cur.test)
            if not types:
                break
            if not subject:
                subject = sub
            elif sub != subject:
                break
            collected.extend(types)
            last_end = cur.end_lineno or cur.lineno
            if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                cur = cur.orelse[0]
            else:
                cur = None
        return subject, collected, last_end

    def _extract_isinstance_test(self, test: ast.expr) -> tuple[str, tuple[str, ...]]:
        if (
            isinstance(test, ast.Call)
            and _CALLEE_SHORT.of(test.func) in ("isinstance", "issubclass")
            and len(test.args) >= 2
        ):
            return ast.unparse(test.args[0]), _TYPE_EXTRACTOR.extract(test.args[1])
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Is)
            and isinstance(test.left, ast.Call)
            and _CALLEE_SHORT.of(test.left.func) == "type"
            and test.left.args
        ):
            return ast.unparse(test.left.args[0]), _TYPE_EXTRACTOR.extract(
                test.comparators[0]
            )
        return "", ()

    def visit_Match(self, node: ast.Match) -> None:
        subj = ast.unparse(node.subject)
        cls_types: list[str] = []
        for case in node.cases:
            for child in ast.walk(case.pattern):
                if isinstance(child, ast.MatchClass):
                    for t in _TYPE_EXTRACTOR.extract(child.cls):
                        self.nominal_admissions.add(t)
                        cls_types.append(t)
        if len(cls_types) >= 2:
            self.type_switches.append(
                TypeSwitchSite(
                    lineno=node.lineno,
                    end_lineno=node.end_lineno or node.lineno,
                    enclosing_class=self._class_stack[-1] if self._class_stack else "",
                    enclosing_function=self._func_stack[-1] if self._func_stack else "",
                    subject_expr=subj,
                    tested_types=tuple(dict.fromkeys(cls_types)),
                )
            )
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            for t in _TYPE_EXTRACTOR.extract(node.type):
                self.nominal_admissions.add(t)
        self.broad_swallows.extend(_BROAD_AUDITOR.audit_handler(node))
        self.generic_visit(node)


_PARSED_MODULE_CACHE: dict[tuple[str, int, int, str], ParsedModule] = {}


def _default_disk_cache_dir() -> Path:
    explicit = os.environ.get("NRA_CACHE_HOME")
    if explicit:
        return Path(explicit) / "program-graph"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "nominal-refactor-advisor" / "program-graph"
    return Path.home() / ".cache" / "nominal-refactor-advisor" / "program-graph"


def _repo_cache_shard_path(repo_root: Path, cache_dir: Path | None) -> Path | None:
    resolved_root = repo_root.resolve()
    if cache_dir is None:
        root_str = str(resolved_root)
        if root_str.startswith("/tmp/") or "pytest-of-" in root_str:
            return None
        base_dir = _default_disk_cache_dir()
    else:
        base_dir = cache_dir.resolve()
    pi_ver = getattr(python_introspect, "__version__", "0.6.2")
    key = f"{_CACHE_SCHEMA_VERSION}:{pi_ver}:{resolved_root}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return base_dir / f"repo_{digest}.pkl"


def _load_repo_disk_shard(
    shard_path: Path | None,
) -> dict[str, tuple[int, int, str, ParsedModule]]:
    if shard_path is None or not shard_path.is_file():
        return {}
    try:
        with shard_path.open("rb") as fh:
            loaded = pickle.load(fh)
        if isinstance(loaded, dict):
            return loaded
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
    ):
        return {}
    return {}


def _save_repo_disk_shard(
    shard_path: Path | None,
    entries: dict[str, tuple[int, int, str, ParsedModule]],
) -> None:
    if shard_path is None or not entries:
        return
    try:
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = shard_path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as fh:
            pickle.dump(entries, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(shard_path)
    except OSError:
        return


def _infer_module_name(root: Path, file_path: Path) -> tuple[str, bool]:
    rel = (
        file_path.relative_to(root)
        if file_path.is_relative_to(root)
        else Path(file_path.name)
    )
    parts = list(rel.with_suffix("").parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    is_init = bool(parts) and parts[-1] == "__init__"
    if is_init:
        parts = parts[:-1]
    mod_name = ".".join(parts) if parts else root.name.replace("-", "_")
    return mod_name, is_init


def _is_test_rel_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if any(p in ("tests", "test", "testing", "benchmarks") for p in parts):
        return True
    stem = Path(rel_path).stem
    return stem.startswith("test_") or stem.endswith("_test") or stem == "conftest"


def _parse_module_source(
    repo_root: Path,
    resolved_path: Path,
    source: str,
    *,
    is_writable: bool,
) -> ParsedModule | None:
    resolved_root = repo_root.resolve()
    rel_path = (
        str(resolved_path.relative_to(resolved_root))
        if resolved_path.is_relative_to(resolved_root)
        else str(resolved_path)
    )
    mod_name, is_init = _infer_module_name(resolved_root, resolved_path)
    is_test = _is_test_rel_path(rel_path)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    decls = extract_module_class_declarations(tree, module_name=mod_name)
    bindings = extract_module_import_bindings(
        tree, module_name=mod_name, is_package_init=is_init
    )
    deep = _ModuleDeepIndexer(module_name=mod_name, is_package_init=is_init)
    deep.visit(tree)

    return ParsedModule(
        path=resolved_path,
        repo_root=resolved_root,
        rel_path=rel_path,
        module_name=mod_name,
        is_package_init=is_init,
        is_writable=is_writable,
        is_test=is_test,
        source=source,
        line_count=len(source.splitlines()),
        declarations=decls,
        import_bindings=bindings,
        imported_modules=frozenset(deep.imported_modules),
        import_lines=dict(deep.import_lines),
        explicit_all=frozenset(deep.explicit_all),
        has_explicit_all=deep.has_explicit_all,
        top_functions=tuple(deep.top_functions),
        functions=tuple(deep.functions),
        name_uses={k: tuple(v) for k, v in deep.name_uses.items()},
        non_base_name_uses={k: tuple(v) for k, v in deep.non_base_name_uses.items()},
        attribute_reads={k: tuple(v) for k, v in deep.attribute_reads.items()},
        attribute_writes={k: tuple(v) for k, v in deep.attribute_writes.items()},
        typed_attributes=tuple(deep.typed_attributes),
        class_instance_attrs={
            k: frozenset(v) for k, v in deep.class_instance_attrs.items()
        },
        nominal_admissions=frozenset(deep.nominal_admissions),
        type_switches=tuple(deep.type_switches),
        forwarding_methods=tuple(deep.forwarding_methods),
        callable_slot_sites=tuple(deep.callable_slot_sites),
        side_tables=tuple(deep.side_tables),
        broad_swallows=tuple(deep.broad_swallows),
    )


def _with_writable_flag(pm: ParsedModule, is_writable: bool) -> ParsedModule:
    if pm.is_writable == is_writable:
        return pm
    return replace(pm, is_writable=is_writable)


def _parse_repo_files_cached(
    repo_root: Path,
    files: Sequence[Path],
    *,
    is_writable: bool,
    source_overrides: Mapping[Path, str],
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[list[ParsedModule], int, int]:
    resolved_root = repo_root.resolve()
    shard_path = _repo_cache_shard_path(resolved_root, cache_dir) if use_cache else None
    disk_shard = _load_repo_disk_shard(shard_path) if use_cache else {}
    updated_shard = dict(disk_shard)
    dirty_shard = False
    hits = 0
    misses = 0
    modules: list[ParsedModule] = []

    for fp in files:
        resolved_fp = fp.resolve()
        if resolved_fp in source_overrides:
            override_src = source_overrides[resolved_fp]
            if not override_src:
                continue
            pm = _parse_module_source(
                resolved_root,
                resolved_fp,
                override_src,
                is_writable=is_writable,
            )
            if pm is not None:
                modules.append(pm)
            misses += 1
            continue

        try:
            st = resolved_fp.stat()
        except OSError:
            continue
        mod_name, _ = _infer_module_name(resolved_root, resolved_fp)
        mem_key = (str(resolved_fp), st.st_mtime_ns, st.st_size, mod_name)
        if use_cache and mem_key in _PARSED_MODULE_CACHE:
            hits += 1
            modules.append(
                _with_writable_flag(_PARSED_MODULE_CACHE[mem_key], is_writable)
            )
            continue

        disk_entry = disk_shard.get(str(resolved_fp)) if use_cache else None
        if (
            disk_entry is not None
            and disk_entry[0] == st.st_mtime_ns
            and disk_entry[1] == st.st_size
            and disk_entry[2] == mod_name
        ):
            cached_pm = disk_entry[3]
            _PARSED_MODULE_CACHE[mem_key] = cached_pm
            hits += 1
            modules.append(_with_writable_flag(cached_pm, is_writable))
            continue

        try:
            source = resolved_fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        pm = _parse_module_source(
            resolved_root,
            resolved_fp,
            source,
            is_writable=is_writable,
        )
        if pm is None:
            continue
        misses += 1
        if use_cache:
            _PARSED_MODULE_CACHE[mem_key] = pm
            updated_shard[str(resolved_fp)] = (st.st_mtime_ns, st.st_size, mod_name, pm)
            dirty_shard = True
        modules.append(pm)

    if use_cache and dirty_shard:
        _save_repo_disk_shard(shard_path, updated_shard)
    return modules, hits, misses


def _discover_python_files(root: Path, subtrees: Sequence[Path] = ()) -> list[Path]:
    if root.is_file() and root.suffix == ".py":
        return [root.resolve()]
    targets = list(subtrees) if subtrees else [root]
    found: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        resolved_t = target.resolve()
        if resolved_t.is_file() and resolved_t.suffix == ".py":
            if resolved_t not in seen:
                seen.add(resolved_t)
                found.append(resolved_t)
            continue
        if not resolved_t.is_dir():
            continue
        for p in sorted(resolved_t.rglob("*.py")):
            rel_parts = p.relative_to(resolved_t).parts[:-1]
            if any(
                part in _EXCLUDED_DIR_NAMES or part.startswith(".venv")
                for part in rel_parts
            ):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def _infer_repo_root(target: Path) -> Path:
    cur = target.resolve()
    if cur.is_file():
        cur = cur.parent
    for anc in (cur, *cur.parents):
        if (anc / "pyproject.toml").is_file() or (anc / ".git").exists():
            return anc
    return cur


class ProgramGraph:
    """Single canonical multi-repo Python declaration, MRO, reference, and Rung-5 gap graph."""

    def __init__(
        self,
        *,
        primary_root: Path,
        modules: Sequence[ParsedModule],
        strata_policy: StrataPolicy,
        sibling_roots: Sequence[Path] = (),
        mutate_siblings: bool = False,
        cache_hits: int = 0,
        cache_misses: int = 0,
        load_seconds: float = 0.0,
    ) -> None:
        self.primary_root = primary_root.resolve()
        self.sibling_roots: tuple[Path, ...] = tuple(r.resolve() for r in sibling_roots)
        self.mutate_siblings = mutate_siblings
        self.cache_hits = cache_hits
        self.cache_misses = cache_misses
        self.load_seconds = load_seconds
        self.modules: tuple[ParsedModule, ...] = tuple(modules)
        self.strata_policy = strata_policy
        self.modules_by_name: dict[str, ParsedModule] = {
            m.module_name: m for m in self.modules
        }
        self.modules_by_path: dict[Path, ParsedModule] = {
            m.path: m for m in self.modules
        }

        self.declarations: dict[str, StaticClassDeclaration] = {}
        self.class_module: dict[str, ParsedModule] = {}
        self.classes_by_short_name: dict[str, list[str]] = defaultdict(list)
        self.functions_by_qualname: dict[str, tuple[ParsedModule, FunctionFact]] = {}
        self.functions_by_short_name: dict[
            str, list[tuple[ParsedModule, FunctionFact]]
        ] = defaultdict(list)
        for mod in self.modules:
            for decl in mod.declarations:
                self.declarations[decl.qualname] = decl
                self.class_module[decl.qualname] = mod
                self.classes_by_short_name[decl.simple_name].append(decl.qualname)
            for fn in mod.functions:
                self.functions_by_qualname[fn.qualname] = (mod, fn)
                self.functions_by_short_name[fn.name].append((mod, fn))

        base_resolver = self._build_base_resolver()
        self.resolved_classes: dict[str, StaticResolvedClass] = (
            resolve_static_class_graph(
                self.declarations,
                base_resolver=base_resolver,
            )
        )

        self.direct_subclasses_of: dict[str, list[str]] = defaultdict(list)
        self.subclasses_of: dict[str, list[str]] = defaultdict(list)
        for qual, rcls in self.resolved_classes.items():
            for base_q in rcls.resolved_bases:
                self.direct_subclasses_of[base_q].append(qual)
            for anc_q in rcls.mro[1:]:
                if anc_q != "object":
                    self.subclasses_of[anc_q].append(qual)

        self.global_name_use_counts: dict[str, int] = defaultdict(int)
        self.global_non_base_use_counts: dict[str, int] = defaultdict(int)
        self.prod_name_use_counts: dict[str, int] = defaultdict(int)
        self.global_nominal_admissions: set[str] = set()
        self.public_reexports: set[str] = set()
        for mod in self.modules:
            for name, lines in mod.name_uses.items():
                self.global_name_use_counts[name] += len(lines)
                if not mod.is_test:
                    self.prod_name_use_counts[name] += len(lines)
            for name, lines in mod.non_base_name_uses.items():
                self.global_non_base_use_counts[name] += len(lines)
            for raw_adm in mod.nominal_admissions:
                resolved_adm = self.resolve_symbol(mod.module_name, raw_adm)
                self.global_nominal_admissions.add(resolved_adm)
                self.global_nominal_admissions.add(_short_name(raw_adm))
            if mod.is_package_init:
                for local_sym, target_sym in mod.import_bindings.items():
                    if not mod.has_explicit_all or local_sym in mod.explicit_all:
                        resolved_exp = self._follow_reexports(target_sym)
                        self.public_reexports.add(resolved_exp)
            if mod.has_explicit_all:
                for sym in mod.explicit_all:
                    cand = f"{mod.module_name}.{sym}"
                    if cand in self.declarations:
                        self.public_reexports.add(cand)

        self._family_member_cache: dict[str, frozenset[str]] = {}

    @classmethod
    def build(
        cls,
        target: Path,
        *,
        subtrees: Sequence[Path] = (),
        sibling_roots: Sequence[Path] = (),
        include_tests: bool = True,
        mutate_siblings: bool = False,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        source_overrides: Mapping[Path, str] = {},
    ) -> ProgramGraph:
        t0 = time.perf_counter()
        primary_root = _infer_repo_root(target)
        scan_subtrees: list[Path] = []
        if subtrees:
            scan_subtrees = [p.resolve() for p in subtrees]
        elif target.resolve() != primary_root:
            scan_subtrees = [target.resolve()]

        resolved_overrides = {p.resolve(): src for p, src in source_overrides.items()}
        primary_files = _discover_python_files(primary_root, scan_subtrees)
        primary_mods, hits, misses = _parse_repo_files_cached(
            primary_root,
            primary_files,
            is_writable=True,
            source_overrides=resolved_overrides,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        parsed_modules: list[ParsedModule] = [
            pm for pm in primary_mods if include_tests or not pm.is_test
        ]
        seen_paths = {m.path for m in parsed_modules}

        resolved_sib_roots: list[Path] = []
        for sib in sibling_roots:
            sib_root = _infer_repo_root(sib)
            resolved_sib_roots.append(sib_root)
            sib_sub = [sib.resolve()] if sib.resolve() != sib_root else ()
            sib_files = [
                fp
                for fp in _discover_python_files(sib_root, sib_sub)
                if fp.resolve() not in seen_paths
            ]
            sib_mods, s_hits, s_misses = _parse_repo_files_cached(
                sib_root,
                sib_files,
                is_writable=mutate_siblings,
                source_overrides=resolved_overrides,
                use_cache=use_cache,
                cache_dir=cache_dir,
            )
            hits += s_hits
            misses += s_misses
            for pm in sib_mods:
                if (include_tests and mutate_siblings) or not pm.is_test:
                    parsed_modules.append(pm)
                    seen_paths.add(pm.path)

        strata = StrataPolicy.from_pyproject(primary_root)
        elapsed = time.perf_counter() - t0
        return cls(
            primary_root=primary_root,
            modules=parsed_modules,
            strata_policy=strata,
            sibling_roots=resolved_sib_roots,
            mutate_siblings=mutate_siblings,
            cache_hits=hits,
            cache_misses=misses,
            load_seconds=elapsed,
        )

    def owning_repo_root(self, file_path: Path) -> Path:
        """Return the repository root (primary or sibling) that owns ``file_path``."""
        resolved = file_path.resolve()
        existing = self.modules_by_path.get(resolved)
        if existing is not None:
            return existing.repo_root
        best = self.primary_root
        best_len = -1
        for candidate in (self.primary_root, *self.sibling_roots):
            if resolved.is_relative_to(candidate) and len(str(candidate)) > best_len:
                best = candidate
                best_len = len(str(candidate))
        return best

    def dotted_module_for_path(self, file_path: Path) -> tuple[str, bool, Path]:
        """Return ``(module_name, is_package_init, owning_repo_root)`` for ``file_path``."""
        owner = self.owning_repo_root(file_path)
        mod_name, is_init = _infer_module_name(owner, file_path.resolve())
        return mod_name, is_init, owner

    def with_file_overrides(self, overrides: Mapping[Path, str]) -> ProgramGraph:
        """Return an updated in-memory ``ProgramGraph`` after applying ``overrides``."""
        resolved_overrides = {p.resolve(): src for p, src in overrides.items()}
        updated: list[ParsedModule] = []
        seen_paths: set[Path] = set()
        for mod in self.modules:
            seen_paths.add(mod.path)
            if mod.path in resolved_overrides:
                new_src = resolved_overrides[mod.path]
                if not new_src:
                    continue
                pm = _parse_module_source(
                    mod.repo_root,
                    mod.path,
                    new_src,
                    is_writable=mod.is_writable,
                )
                if pm is not None:
                    updated.append(pm)
            else:
                updated.append(mod)
        for path, new_src in resolved_overrides.items():
            if path not in seen_paths and new_src:
                owner = self.owning_repo_root(path)
                writable = owner == self.primary_root or self.mutate_siblings
                pm = _parse_module_source(owner, path, new_src, is_writable=writable)
                if pm is not None:
                    updated.append(pm)
        return ProgramGraph(
            primary_root=self.primary_root,
            modules=updated,
            strata_policy=self.strata_policy,
            sibling_roots=self.sibling_roots,
            mutate_siblings=self.mutate_siblings,
        )

    def _follow_reexports(self, symbol: str) -> str:
        cur = symbol
        seen: set[str] = set()
        while cur not in seen and cur not in self.declarations and "." in cur:
            seen.add(cur)
            mod_part, attr_part = cur.rsplit(".", 1)
            if mod_part not in self.modules_by_name:
                break
            mod = self.modules_by_name[mod_part]
            if attr_part in mod.import_bindings:
                cur = mod.import_bindings[attr_part]
            else:
                break
        return cur

    def resolve_symbol(self, module_name: str, raw_expr: str) -> str:
        """Resolve ``raw_expr`` inside ``module_name`` following transitive package re-exports."""
        clean = raw_expr.split("[", 1)[0].strip()
        if not clean:
            return ""
        if clean in self.declarations:
            return clean
        local_cand = f"{module_name}.{clean}"
        if local_cand in self.declarations:
            return local_cand
        mod = self.modules_by_name.get(module_name)
        if mod is not None:
            if clean in mod.import_bindings:
                target = self._follow_reexports(mod.import_bindings[clean])
                return target
            if "." in clean:
                head, rest = clean.split(".", 1)
                if head in mod.import_bindings:
                    qualified = f"{mod.import_bindings[head]}.{rest}"
                    return self._follow_reexports(qualified)
        followed = self._follow_reexports(clean)
        if followed in self.declarations:
            return followed
        short = _short_name(clean)
        candidates = self.classes_by_short_name.get(short, ())
        if len(candidates) == 1:
            return candidates[0]
        return followed

    def _build_base_resolver(self) -> dict[tuple[str, str], str]:
        resolver: dict[tuple[str, str], str] = {}
        for mod in self.modules:
            for decl in mod.declarations:
                for b_expr in decl.base_exprs:
                    stripped = b_expr.split("[", 1)[0].strip()
                    resolved = self.resolve_symbol(mod.module_name, stripped)
                    if resolved:
                        resolver[(mod.module_name, stripped)] = resolved
        return resolver

    def is_first_party_class(self, qualname: str) -> bool:
        return qualname in self.declarations

    def is_writable_prod_class(self, qualname: str) -> bool:
        mod = self.class_module.get(qualname)
        return mod is not None and mod.is_writable and not mod.is_test

    def has_closed_first_party_mro(self, qualname: str) -> bool:
        """Return True iff every ancestor in ``qualname``'s MRO is indexed or a known closed root."""
        rcls = self.resolved_classes.get(qualname)
        if rcls is None:
            return False
        for anc in rcls.mro:
            if anc in self.declarations or anc in _ALLOWED_CLOSED_EXTERNAL_ANCESTORS:
                continue
            if _short_name(anc) in (
                "ABC",
                "DeclaredFamily",
                "MroDispatch",
                "AutoRegisterMeta",
            ):
                continue
            return False
        return True

    def family_declared_members(self, qualname: str) -> frozenset[str]:
        """Return all members declared or written across ``MRO(qualname) U Subclasses(qualname)``."""
        cached = self._family_member_cache.get(qualname)
        if cached is not None:
            return cached
        rcls = self.resolved_classes.get(qualname)
        if rcls is None:
            return frozenset()
        related = set(rcls.mro) | set(self.subclasses_of.get(qualname, ()))
        members: set[str] = set(_BUILTIN_OR_META_ATTRS)
        for cls_q in related:
            decl = self.declarations.get(cls_q)
            if decl is not None:
                for m in decl.members:
                    members.add(m.name)
                for s_name in decl.slots_layout.slot_names:
                    members.add(s_name)
            c_mod = self.class_module.get(cls_q)
            if c_mod is not None:
                members.update(c_mod.class_instance_attrs.get(cls_q, ()))
        frozen = frozenset(members)
        self._family_member_cache[qualname] = frozen
        return frozen

    def is_exception_lineage(self, qualname: str) -> bool:
        rcls = self.resolved_classes.get(qualname)
        if rcls is None:
            return _short_name(qualname) in _EXCEPTION_ROOT_SHORT_NAMES
        return any(_short_name(anc) in _EXCEPTION_ROOT_SHORT_NAMES for anc in rcls.mro)

    def has_nominal_identity_obligation(self, qualname: str) -> bool:
        """TOSEM Paper 1 Proposition 3.3: whether ``qualname`` carries an irreducible nominal identity."""
        rcls = self.resolved_classes.get(qualname)
        if rcls is None:
            return True
        if rcls.has_registration_contract:
            return True
        if any(k != "metaclass" for k, _ in rcls.declaration.class_keywords):
            return True
        if qualname in self.public_reexports:
            return True
        if (
            qualname in self.global_nominal_admissions
            or rcls.declaration.simple_name in self.global_nominal_admissions
        ):
            return True
        return bool(
            self.is_exception_lineage(qualname)
            and len(self.subclasses_of.get(qualname, ())) >= 1
        )

    def find_classes_matching(self, query: str) -> tuple[str, ...]:
        if query in self.declarations:
            return (query,)
        if query in self.classes_by_short_name:
            return tuple(sorted(self.classes_by_short_name[query]))
        suffix = f".{query}"
        matches = [q for q in self.declarations if q.endswith(suffix)]
        return tuple(sorted(matches))

    def find_functions_matching(
        self, query: str
    ) -> tuple[tuple[ParsedModule, FunctionFact], ...]:
        if query in self.functions_by_qualname:
            return (self.functions_by_qualname[query],)
        if query in self.functions_by_short_name:
            return tuple(self.functions_by_short_name[query])
        suffix = f".{query}"
        matches = [
            pair
            for q, pair in sorted(self.functions_by_qualname.items())
            if q.endswith(suffix)
        ]
        return tuple(matches)

    def _member_capability_key(
        self, member: StaticMemberDeclaration
    ) -> CapabilityKey | None:
        if member.name in _DUNDER_SKIP_FACTORING:
            return None
        lines: list[str] = []
        member.emit_lines(lines)
        rendered = "\n".join(lines)
        if isinstance(member, MethodMember):
            if member.is_abstract:
                return None
            body_lines = [
                ln.strip()
                for ln in member.source_text.splitlines()[1:]
                if ln.strip() and not ln.strip().startswith(("'", '"'))
            ]
            if len(body_lines) <= 1 and (
                not body_lines or body_lines[0] in _TRIVIAL_METHOD_BODIES
            ):
                return None
        return CapabilityKey(
            name=member.name,
            member_kind=type(member).__name__,
            body_digest=member.body_digest,
            line_count=max(len(lines), 1),
            rendered_source=rendered,
        )

    def compute_quotient_equivalence_groups(self) -> tuple[QuotientMergeGroup, ...]:
        """Find TOSEM Paper 1 Theorem 4.8 exact $m_A = m_B$ mergeable duplicate class groups."""
        buckets: dict[tuple[object, ...], list[str]] = defaultdict(list)
        for qual, rcls in sorted(self.resolved_classes.items()):
            if not self.is_writable_prod_class(qual):
                continue
            decl = rcls.declaration
            if not decl.members and not rcls.resolved_bases:
                continue
            if self.has_nominal_identity_obligation(qual):
                continue
            if self.direct_subclasses_of.get(qual):
                continue
            dc_sig = (
                decl.dataclass_policy.is_dataclass,
                decl.dataclass_policy.frozen,
                decl.dataclass_policy.slots,
                decl.dataclass_policy.kw_only,
                decl.dataclass_policy.order,
            )
            slots_sig = (decl.slots_layout.is_slotted, decl.slots_layout.slot_names)
            mem_sig = tuple(
                (m.name, type(m).__name__, m.body_digest) for m in decl.members
            )
            key = (
                rcls.resolved_bases,
                decl.explicit_metaclass,
                decl.class_keywords,
                dc_sig,
                slots_sig,
                mem_sig,
            )
            buckets[key].append(qual)

        groups: list[QuotientMergeGroup] = []
        for members in buckets.values():
            if len(members) < 2:
                continue
            ordered = sorted(
                members,
                key=lambda q: (-self.global_name_use_counts.get(_short_name(q), 0), q),
            )
            canonical = ordered[0]
            dups = tuple(ordered[1:])
            rem_loc = sum(
                max(
                    self.declarations[d].end_lineno - self.declarations[d].lineno + 1, 2
                )
                for d in dups
            )
            groups.append(
                QuotientMergeGroup(
                    canonical_qualname=canonical,
                    duplicate_qualnames=dups,
                    removable_loc=rem_loc,
                )
            )
        groups.sort(
            key=lambda g: (
                -len(g.duplicate_qualnames),
                -g.removable_loc,
                g.canonical_qualname,
            )
        )
        return tuple(groups)

    def compute_biclique_bundles(self) -> tuple[SharedCapabilityBundle, ...]:
        """Compute closed shared-capability bicliques and exact TOSEM Paper 1 $d_\\downarrow + e_H$ gaps."""
        cap_to_classes: dict[CapabilityKey, set[str]] = defaultdict(set)
        for qual, rcls in self.resolved_classes.items():
            if not self.is_writable_prod_class(qual):
                continue
            decl = rcls.declaration
            for m in decl.members:
                if (
                    isinstance(m, FieldMember)
                    and decl.dataclass_policy.is_dataclass
                    and not decl.dataclass_policy.kw_only
                ):
                    continue
                cap = self._member_capability_key(m)
                if cap is not None:
                    cap_to_classes[cap].add(qual)

        unfactored_extents: dict[frozenset[str], list[CapabilityKey]] = defaultdict(
            list
        )
        for cap, holders in cap_to_classes.items():
            if len(holders) < 2:
                continue
            roots: set[str] = set()
            for h in holders:
                rcls = self.resolved_classes[h]
                inherited = any(anc in holders and anc != h for anc in rcls.mro[1:])
                if not inherited:
                    roots.add(h)
            if len(roots) >= 2:
                unfactored_extents[frozenset(roots)].append(cap)

        if not unfactored_extents:
            return ()

        extent_list = sorted(
            unfactored_extents.keys(), key=lambda s: (-len(s), sorted(s))
        )
        bundles: list[SharedCapabilityBundle] = []
        for ext in extent_list:
            caps = tuple(sorted(unfactored_extents[ext], key=lambda c: c.name))
            crossings = 0
            for other_ext in extent_list:
                if other_ext == ext:
                    continue
                inter = ext & other_ext
                if inter and (ext - other_ext) and (other_ext - ext):
                    crossings += 1
            anc_sets = [
                set(self.resolved_classes[q].mro[1:]) - {"builtins.object", "object"}
                for q in ext
            ]
            common_ancs = set.intersection(*anc_sets) if anc_sets else set()
            divergent_parents = sum(1 for a_set in anc_sets if a_set - common_ancs)
            eff_crossings = crossings + divergent_parents
            is_crossing = eff_crossings > 0
            total_duplicated_pairs = (len(ext) - 1) * len(caps)
            d_down = min(eff_crossings, total_duplicated_pairs) if is_crossing else 0
            e_excess = max(total_duplicated_pairs - d_down, 0)
            cap_lines = sum(c.line_count for c in caps)
            rem_loc = (len(ext) - 1) * cap_lines - 2
            if rem_loc >= 3 or len(caps) >= 2 or is_crossing:
                bundles.append(
                    SharedCapabilityBundle(
                        class_qualnames=tuple(sorted(ext)),
                        capabilities=caps,
                        d_down=d_down,
                        e_excess=e_excess,
                        is_crossing_product=is_crossing,
                        removable_loc=max(rem_loc, 1),
                    )
                )
        bundles.sort(
            key=lambda b: (
                -int(b.is_crossing_product),
                -b.removable_loc,
                -len(b.class_qualnames),
                b.class_qualnames[0],
            )
        )
        return tuple(bundles)
