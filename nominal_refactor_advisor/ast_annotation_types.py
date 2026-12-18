"""PEP 484 AST annotation receiver-type resolver.

Used in two places:
1. As the active `TypeCheckerSession` when `mypy` is not installed, so receivers
   with explicit PEP 484 annotations, `self`/`cls`, direct constructors, or
   annotated return types resolve without requiring `mypy`.
2. As a refinement when `mypy` returns `Any` because `follow_imports = "skip"`
   left a sibling repository module or imported symbol unanalyzed.
"""

from __future__ import annotations

import ast
import builtins
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.foreign_family import NestedScope
from nominal_refactor_advisor.lexical_bindings import ScopeBindingCollector
from nominal_refactor_advisor.ast_field_decoders import (
    end_column_offsets,
    end_line_numbers,
)
from nominal_refactor_advisor.ast_projection import (
    EXIT_STATEMENT_NODES,
    YIELD_EXPRESSION_NODES,
    ExpressionReference,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.probe_owner import (
    FailedReceiverType,
    InferredReceiverType,
    ReceiverType,
)

_BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type)
)
_METACLASS_BASES: frozenset[str] = frozenset(
    {
        "builtins.type",
        "typing.Type",
        "abc.ABCMeta",
        "enum.EnumMeta",
        "enum.EnumType",
        "metaclass_registry.AutoRegisterMeta",
    }
)
_PROTOCOL_BASES: frozenset[str] = frozenset(
    {
        "typing.Protocol",
        "typing_extensions.Protocol",
    }
)
_CLASS_CAPABLE_SYMBOLS: frozenset[str] = (
    _METACLASS_BASES
    | _PROTOCOL_BASES
    | frozenset(
        {
            "builtins.object",
            "typing.Any",
            "typing.Callable",
            "collections.abc.Callable",
        }
    )
)
_ANY_SPELLING_RE = re.compile(r"\b(?:Any|Unknown)\b")
_DYNAMIC_NAMES: frozenset[str] = frozenset({"Any", "Unknown", "object", "Protocol"})
_WRAPPER_UNIONS: frozenset[str] = frozenset({"Union", "Optional"})
_TYPE_WRAPPERS: frozenset[str] = frozenset({"type", "Type"})
_TUPLE_NAMES: frozenset[str] = frozenset({"tuple", "Tuple"})
_TRANSPARENT_QUALIFIERS: frozenset[str] = frozenset(
    {"InitVar", "ClassVar", "Final", "Required", "NotRequired", "ReadOnly"}
)
_ANNOTATED_QUALIFIERS: frozenset[str] = frozenset({"Annotated"})


def is_unresolved_any_type(inferred: InferredReceiverType) -> bool:
    """Whether mypy reported only `Any`/`Unknown` with no concrete class or family."""

    return (
        not inferred.classes
        and not inferred.families
        and bool(_ANY_SPELLING_RE.search(inferred.spelled))
    )


def _resolve_relative_import(
    current_module: str, imported_module: str | None, level: int
) -> str | None:
    if level == 0:
        return imported_module
    parts = current_module.split(".")
    if level > len(parts):
        return None
    prefix = parts[:-level]
    if imported_module:
        return ".".join((*prefix, imported_module))
    return ".".join(prefix) if prefix else None


def _extract_imports(module_name: str, tree: ast.Module) -> dict[str, str]:
    imports: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.partition(".")[0]
                target = alias.name if alias.asname else alias.name.partition(".")[0]
                imports[bound] = target
        elif isinstance(stmt, ast.ImportFrom):
            base = _resolve_relative_import(module_name, stmt.module, stmt.level)
            if base is None:
                continue
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                imports[alias.asname or alias.name] = f"{base}.{alias.name}"
    return imports


def _is_classmethod(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        isinstance(dec, ast.Name) and dec.id == "classmethod"
        for dec in fn.decorator_list
    )


def _is_staticmethod(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        isinstance(dec, ast.Name) and dec.id == "staticmethod"
        for dec in fn.decorator_list
    )


_PROPERTY_DECORATOR_NAMES = frozenset({"property", "cached_property"})


def _is_property(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        ExpressionReference.decoded(dec).terminal_name in _PROPERTY_DECORATOR_NAMES
        for dec in fn.decorator_list
    )


def _parse_annotation_expr(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return node
    return node


def _dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        if prefix is not None:
            return f"{prefix}.{node.attr}"
    return None


@dataclass
class _AstModuleIndex:
    file_path: str
    module_name: str
    tree: ast.Module
    imports: dict[str, str]
    classes: dict[str, ast.ClassDef]
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    module_ann: dict[str, ast.expr]
    module_assign: dict[str, ast.expr]
    type_aliases: dict[str, ast.expr]
    """Names the module scope binds exactly once by assignment: an annotation spelling
    one means the value it is bound to (`Value = str | Rows | None`); a value that
    names no type resolves to nothing."""
    _spans: dict[
        tuple[int, int, int, int],
        tuple[ast.expr, tuple[ast.ClassDef, ...], tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]],
    ] | None = None

    @classmethod
    def build(cls, file_path: str, module_name: str, tree: ast.Module) -> _AstModuleIndex:
        classes: dict[str, ast.ClassDef] = {}
        functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        module_ann: dict[str, ast.expr] = {}
        module_assign: dict[str, ast.expr] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                classes[stmt.name] = stmt
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions[stmt.name] = stmt
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                module_ann[stmt.target.id] = stmt.annotation
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        module_assign[target.id] = stmt.value
        module_scope = ScopeBindingCollector()
        for stmt in tree.body:
            module_scope.visit(stmt)
        type_aliases = {
            name: value
            for name, value in module_assign.items()
            if len(module_scope.binding_nodes[name]) == 1
        }
        return cls(
            file_path=file_path,
            module_name=module_name,
            tree=tree,
            imports=_extract_imports(module_name, tree),
            classes=classes,
            functions=functions,
            module_ann=module_ann,
            module_assign=module_assign,
            type_aliases=type_aliases,
        )

    def span_lookup(
        self, coords: tuple[int, int, int, int]
    ) -> tuple[
        ast.expr,
        tuple[ast.ClassDef, ...],
        tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
    ] | None:
        if self._spans is None:
            spans: dict[
                tuple[int, int, int, int],
                tuple[
                    ast.expr,
                    tuple[ast.ClassDef, ...],
                    tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
                ],
            ] = {}

            def visit(
                node: ast.AST,
                cls_stack: tuple[ast.ClassDef, ...],
                fn_stack: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
            ) -> None:
                if isinstance(node, ast.expr):
                    for end_lineno in end_line_numbers(node):
                        for end_col in end_column_offsets(node):
                            spans[(node.lineno, node.col_offset, end_lineno, end_col)] = (
                                node,
                                cls_stack,
                                fn_stack,
                            )
                next_cls = (*cls_stack, node) if isinstance(node, ast.ClassDef) else cls_stack
                next_fn = (
                    (*fn_stack, node)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else fn_stack
                )
                for child in ast.iter_child_nodes(node):
                    visit(child, next_cls, next_fn)

            visit(self.tree, (), ())
            self._spans = spans
        return self._spans.get(coords)


@dataclass
class AstAnnotationResolver:
    """Resolve expression receiver types directly from PEP 484 AST annotations and
    sibling repository declarations without invoking mypy."""

    path_by_module: dict[str, str]
    text_by_module: dict[str, str]
    parsed_by_path: dict[str, tuple[str, ast.Module]] = field(default_factory=dict)
    _module_by_path: dict[str, str] = field(default_factory=dict)
    _indices_by_path: dict[str, _AstModuleIndex] = field(default_factory=dict)
    _external_indices_by_module: dict[str, _AstModuleIndex | None] = field(
        default_factory=dict
    )
    _non_class_instance_cache: dict[str, bool] = field(default_factory=dict)
    _repo_root: Path | None = None
    _repo_root_checked: bool = False

    def __post_init__(self) -> None:
        for mod, path in self.path_by_module.items():
            self._module_by_path[os.path.normpath(path)] = mod
            self._module_by_path[path] = mod
        for path, (mod, _tree) in self.parsed_by_path.items():
            self._module_by_path[os.path.normpath(path)] = mod
            self._module_by_path[path] = mod
            self.path_by_module.setdefault(mod, path)

    def invalidate_paths(self, paths: Iterable[str]) -> None:
        for path in paths:
            self._indices_by_path.pop(path, None)
            self._indices_by_path.pop(os.path.normpath(path), None)
        self._non_class_instance_cache.clear()

    def _get_repo_root(self, file_path: str) -> Path | None:
        if not self._repo_root_checked:
            self._repo_root_checked = True
            self._repo_root = DeclaredRoot.enclosing_repo_root(Path(file_path))
        return self._repo_root

    def _index_for_path(self, file_path: str) -> _AstModuleIndex | None:
        cached = self._indices_by_path.get(file_path)
        if cached is not None:
            return cached
        norm = os.path.normpath(file_path)
        cached = self._indices_by_path.get(norm)
        if cached is not None:
            return cached
        parsed_entry = self.parsed_by_path.get(file_path) or self.parsed_by_path.get(norm)
        if parsed_entry is not None:
            mod_name, tree = parsed_entry
            idx = _AstModuleIndex.build(file_path, mod_name, tree)
            self._indices_by_path[file_path] = idx
            self._indices_by_path[norm] = idx
            return idx
        resolved_mod_name = self._module_by_path.get(file_path) or self._module_by_path.get(norm)
        if resolved_mod_name is None:
            return None
        file_text = self.text_by_module.get(resolved_mod_name)
        if file_text is None:
            try:
                file_text = Path(file_path).read_text(encoding="utf-8")
            except OSError:
                return None
        try:
            tree = ast.parse(file_text, filename=file_path)
        except SyntaxError:
            return None
        idx = _AstModuleIndex.build(file_path, resolved_mod_name, tree)
        self._indices_by_path[file_path] = idx
        self._indices_by_path[norm] = idx
        return idx

    def _index_for_module(
        self, module_name: str, anchor_file_path: str
    ) -> _AstModuleIndex | None:
        path = self.path_by_module.get(module_name)
        if path is not None:
            return self._index_for_path(path)
        if module_name in self._external_indices_by_module:
            return self._external_indices_by_module[module_name]
        repo_root = self._get_repo_root(anchor_file_path)
        if repo_root is None:
            self._external_indices_by_module[module_name] = None
            return None
        ext_path = DeclaredRoot.module_file(repo_root, module_name)
        if ext_path is None:
            self._external_indices_by_module[module_name] = None
            return None
        try:
            text = ext_path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(ext_path))
        except (OSError, SyntaxError):
            self._external_indices_by_module[module_name] = None
            return None
        idx = _AstModuleIndex.build(str(ext_path), module_name, tree)
        self._external_indices_by_module[module_name] = idx
        return idx

    def resolve_span(self, span: ReceiverSpan) -> InferredReceiverType | None:
        idx = self._index_for_path(span.file_path)
        if idx is None:
            return None
        found = idx.span_lookup((span.line, span.column, span.end_line, span.end_column))
        if found is None:
            return None
        expr, cls_stack, fn_stack = found
        return self._resolve_expr(expr, idx, cls_stack, fn_stack, depth=0)

    def _resolve_symbol_name(
        self, name: str, idx: _AstModuleIndex, cls_stack: tuple[ast.ClassDef, ...]
    ) -> str | None:
        if name == "Self" and cls_stack:
            return f"{idx.module_name}.{'.'.join(c.name for c in cls_stack)}"
        if name in _DYNAMIC_NAMES:
            return None
        if name in idx.classes:
            return f"{idx.module_name}.{name}"
        if name in idx.imports:
            return idx.imports[name]
        if name in _BUILTIN_TYPE_NAMES:
            return f"builtins.{name}"
        return None

    def _resolve_dotted_symbol(
        self, dotted: str, idx: _AstModuleIndex, cls_stack: tuple[ast.ClassDef, ...]
    ) -> str | None:
        if "." not in dotted:
            return self._resolve_symbol_name(dotted, idx, cls_stack)
        head, _, tail = dotted.partition(".")
        if head in idx.imports:
            return f"{idx.imports[head]}.{tail}"
        if head in idx.classes:
            return f"{idx.module_name}.{dotted}"
        return None

    def _resolve_base_symbol(self, dotted: str, idx: _AstModuleIndex) -> str | None:
        """Resolve a class-base spelling without discarding `Protocol` or `object`."""

        if "." not in dotted:
            if dotted in idx.classes:
                return f"{idx.module_name}.{dotted}"
            if dotted in idx.imports:
                return idx.imports[dotted]
            if dotted in _BUILTIN_TYPE_NAMES:
                return f"builtins.{dotted}"
            return None
        head, _, tail = dotted.partition(".")
        if head in idx.imports:
            return f"{idx.imports[head]}.{tail}"
        if head in idx.classes:
            return f"{idx.module_name}.{dotted}"
        if head == "builtins":
            return dotted
        return None

    def _inherits_metaclass(
        self, symbol: str, anchor_file_path: str, seen: set[str]
    ) -> bool:
        if symbol in _METACLASS_BASES:
            return True
        if symbol in seen:
            return False
        seen.add(symbol)
        found = self._find_class(symbol, anchor_file_path)
        if found is None:
            return False
        cls_idx, cls_node = found
        for base in cls_node.bases:
            chain = ExpressionReference.decoded(base).attribute_chain
            if chain is None:
                continue
            base_sym = self._resolve_base_symbol(".".join(chain), cls_idx)
            if base_sym is not None and self._inherits_metaclass(
                base_sym, cls_idx.file_path, seen
            ):
                return True
        return False

    def _is_non_class_instance_symbol(
        self, symbol: str, anchor_file_path: str
    ) -> bool:
        """Whether every instance of `symbol` is proved not to be a class object.

        Matches `InferredReceiverType.instances`: `type`, `object`, `Any`, `Callable`,
        metaclasses (transitively inheriting `type`), and `Protocol` classes (PEP 544
        direct `Protocol` bases) can hold class objects and must answer `False`.
        """

        if symbol in _CLASS_CAPABLE_SYMBOLS:
            return False
        cached = self._non_class_instance_cache.get(symbol)
        if cached is not None:
            return cached
        found = self._find_class(symbol, anchor_file_path)
        if found is None:
            self._non_class_instance_cache[symbol] = True
            return True
        cls_idx, cls_node = found
        for base in cls_node.bases:
            chain = ExpressionReference.decoded(base).attribute_chain
            if chain is None:
                continue
            base_sym = self._resolve_base_symbol(".".join(chain), cls_idx)
            if base_sym in _PROTOCOL_BASES:
                self._non_class_instance_cache[symbol] = False
                return False
        is_non_class = not self._inherits_metaclass(symbol, anchor_file_path, set())
        self._non_class_instance_cache[symbol] = is_non_class
        return is_non_class

    def _resolve_annotation(
        self,
        ann: ast.expr,
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        expanding: frozenset[str] = frozenset(),
    ) -> InferredReceiverType | None:
        """The type an annotation declares. A bare name the module binds once by
        assignment (`Value = str | Rows | None`) is what it is bound to; `expanding`
        holds the aliases being expanded, so two that name each other resolve to nothing."""

        expr = _parse_annotation_expr(ann)
        # X | Y union
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return self._merge_union_branches(
                (expr.left, expr.right), idx, cls_stack, expanding
            )
        if isinstance(expr, ast.Subscript):
            base_name = _dotted_name(expr.value)
            short = base_name.rpartition(".")[2] if base_name else ""
            if short == "Optional":
                return self._merge_union_branches(
                    (expr.slice, ast.Constant(value=None)), idx, cls_stack
                )
            if short == "Union":
                elts = (
                    tuple(expr.slice.elts)
                    if isinstance(expr.slice, ast.Tuple)
                    else (expr.slice,)
                )
                return self._merge_union_branches(elts, idx, cls_stack)
            if short in _TRANSPARENT_QUALIFIERS:
                return self._resolve_annotation(expr.slice, idx, cls_stack)
            if short in _ANNOTATED_QUALIFIERS:
                inner = (
                    expr.slice.elts[0]
                    if isinstance(expr.slice, ast.Tuple) and expr.slice.elts
                    else expr.slice
                )
                return self._resolve_annotation(inner, idx, cls_stack)
            if short in _TYPE_WRAPPERS:
                inner = self._resolve_annotation(expr.slice, idx, cls_stack)
                if inner is None or not inner.classes:
                    return None
                return InferredReceiverType(
                    spelled=f"type[{inner.spelled}]",
                    classes=inner.classes,
                    instances=False,
                    families=inner.classes,
                )
            # Generic instantiation like `list[X]` or `Foo[T]` -> base class `Foo`
            if base_name is not None:
                sym = self._resolve_dotted_symbol(base_name, idx, cls_stack)
                if sym is not None:
                    return InferredReceiverType(
                        spelled=sym,
                        classes=(sym,),
                        instances=self._is_non_class_instance_symbol(
                            sym, idx.file_path
                        ),
                        families=(),
                    )
            return None
        if isinstance(expr, ast.Constant) and expr.value is None:
            return InferredReceiverType(
                spelled="None", classes=(), instances=True, families=()
            )
        dotted = _dotted_name(expr)
        if dotted is None:
            return None
        sym = self._resolve_dotted_symbol(dotted, idx, cls_stack)
        if sym is None:
            alias = idx.type_aliases.get(dotted)
            if alias is None or dotted in expanding:
                return None
            return self._resolve_annotation(alias, idx, cls_stack, expanding | {dotted})
        return InferredReceiverType(
            spelled=sym,
            classes=(sym,),
            instances=self._is_non_class_instance_symbol(sym, idx.file_path),
            families=(),
        )

    def _merge_union_branches(
        self,
        branches: tuple[ast.expr, ...],
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        expanding: frozenset[str] = frozenset(),
    ) -> InferredReceiverType | None:
        flat: list[ast.expr] = []
        for branch in branches:
            parsed = _parse_annotation_expr(branch)
            if isinstance(parsed, ast.BinOp) and isinstance(parsed.op, ast.BitOr):
                flat.extend((parsed.left, parsed.right))
            else:
                flat.append(parsed)
        classes: list[str] = []
        families: list[str] = []
        spelled_parts: list[str] = []
        all_instances = True
        all_types = True
        for item in flat:
            if isinstance(item, ast.Constant) and item.value is None:
                spelled_parts.append("None")
                all_types = False
                continue
            resolved = self._resolve_annotation(item, idx, cls_stack, expanding)
            if resolved is None:
                return None
            spelled_parts.append(resolved.spelled)
            for sym in resolved.classes:
                if sym not in classes:
                    classes.append(sym)
            if resolved.instances:
                all_types = False
            else:
                all_instances = False
                for fam in resolved.families:
                    if fam not in families:
                        families.append(fam)
        if not classes:
            return None
        return InferredReceiverType(
            spelled=" | ".join(spelled_parts),
            classes=tuple(classes),
            instances=all_instances,
            families=tuple(families) if all_types else (),
        )

    def _find_class(
        self, symbol: str, anchor_file_path: str
    ) -> tuple[_AstModuleIndex, ast.ClassDef] | None:
        mod_name, sep, cls_name = symbol.rpartition(".")
        if not sep:
            return None
        idx = self._index_for_module(mod_name, anchor_file_path)
        if idx is None:
            return None
        cls_node = idx.classes.get(cls_name)
        if cls_node is None:
            return None
        return idx, cls_node

    def _find_function(
        self, symbol: str, anchor_file_path: str
    ) -> tuple[_AstModuleIndex, ast.FunctionDef | ast.AsyncFunctionDef] | None:
        mod_name, sep, fn_name = symbol.rpartition(".")
        if not sep:
            return None
        idx = self._index_for_module(mod_name, anchor_file_path)
        if idx is None:
            return None
        fn_node = idx.functions.get(fn_name)
        if fn_node is None:
            return None
        return idx, fn_node

    def _resolve_class_attribute(
        self,
        class_symbol: str,
        attr: str,
        anchor_file_path: str,
        visited: set[str] | None = None,
    ) -> InferredReceiverType | None:
        seen = visited if visited is not None else set()
        if class_symbol in seen:
            return None
        seen.add(class_symbol)
        found = self._find_class(class_symbol, anchor_file_path)
        if found is None:
            return None
        idx, cls_node = found
        cls_stack = (cls_node,)
        for stmt in cls_node.body:
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == attr
            ):
                ann_expr = _parse_annotation_expr(stmt.annotation)
                if isinstance(ann_expr, ast.Subscript):
                    ann_base = _dotted_name(ann_expr.value)
                    if ann_base is not None and ann_base.rpartition(".")[2] == "InitVar":
                        continue
                return self._resolve_annotation(stmt.annotation, idx, cls_stack)
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == attr
                and _is_property(stmt)
                and stmt.returns is not None
            ):
                return self._resolve_annotation(stmt.returns, idx, cls_stack)
        # Check `self.<attr>: T = ...` and `self.<attr> = <expr>` in `__init__` / `__post_init__`
        assigned_types: list[InferredReceiverType | None] = []
        for stmt in cls_node.body:
            if (
                isinstance(stmt, ast.FunctionDef)
                and stmt.name in ("__init__", "__post_init__")
                and stmt.args.args
            ):
                self_name = stmt.args.args[0].arg
                for inner in ast.walk(stmt):
                    if (
                        isinstance(inner, ast.AnnAssign)
                        and isinstance(inner.target, ast.Attribute)
                        and isinstance(inner.target.value, ast.Name)
                        and inner.target.value.id == self_name
                        and inner.target.attr == attr
                    ):
                        return self._resolve_annotation(
                            inner.annotation, idx, cls_stack
                        )
                    if isinstance(inner, ast.Assign):
                        for target in inner.targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id == self_name
                                and target.attr == attr
                            ):
                                assigned_types.append(
                                    self._resolve_expr(
                                        inner.value, idx, cls_stack, (stmt,), 1
                                    )
                                )
        if assigned_types and all(
            item is not None and item.instances and len(item.classes) == 1
            for item in assigned_types
        ):
            first = assigned_types[0]
            assert first is not None
            if all(
                item is not None and item.classes == first.classes
                for item in assigned_types
            ):
                return first
        # Walk direct bases
        for base in cls_node.bases:
            dotted = _dotted_name(base)
            if dotted is None:
                continue
            base_sym = self._resolve_dotted_symbol(dotted, idx, ())
            if base_sym is not None:
                inherited = self._resolve_class_attribute(
                    base_sym, attr, anchor_file_path, seen
                )
                if inherited is not None:
                    return inherited
        return None

    def _resolve_method_return(
        self,
        class_symbol: str,
        method_name: str,
        anchor_file_path: str,
        visited: set[str] | None = None,
    ) -> tuple[_AstModuleIndex, tuple[ast.ClassDef, ...], ast.expr] | None:
        seen = visited if visited is not None else set()
        if class_symbol in seen:
            return None
        seen.add(class_symbol)
        found = self._find_class(class_symbol, anchor_file_path)
        if found is None:
            return None
        idx, cls_node = found
        for stmt in cls_node.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == method_name
                and stmt.returns is not None
            ):
                return idx, (cls_node,), stmt.returns
        for base in cls_node.bases:
            dotted = _dotted_name(base)
            if dotted is None:
                continue
            base_sym = self._resolve_dotted_symbol(dotted, idx, ())
            if base_sym is not None:
                inherited = self._resolve_method_return(
                    base_sym, method_name, anchor_file_path, seen
                )
                if inherited is not None:
                    return inherited
        return None

    def _resolve_call_return_annotation(
        self,
        call: ast.Call,
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        fn_stack: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
        depth: int,
    ) -> tuple[_AstModuleIndex, tuple[ast.ClassDef, ...], ast.expr] | None:
        if isinstance(call.func, ast.Name):
            fname = call.func.id
            if fname in idx.functions:
                local_ret = idx.functions[fname].returns
                if local_ret is not None:
                    return idx, (), local_ret
            if fname in idx.imports:
                found = self._find_function(idx.imports[fname], idx.file_path)
                if found is not None and found[1].returns is not None:
                    return found[0], (), found[1].returns
            return None
        if isinstance(call.func, ast.Attribute):
            receiver = self._resolve_expr(
                call.func.value, idx, cls_stack, fn_stack, depth + 1
            )
            if receiver is not None and len(receiver.classes) == 1:
                return self._resolve_method_return(
                    receiver.classes[0], call.func.attr, idx.file_path
                )
            dotted = _dotted_name(call.func)
            if dotted is not None:
                sym = self._resolve_dotted_symbol(dotted, idx, cls_stack)
                if sym is not None:
                    found = self._find_function(sym, idx.file_path)
                    if found is not None and found[1].returns is not None:
                        return found[0], (), found[1].returns
        return None

    def _find_method(
        self,
        class_symbol: str,
        method_name: str,
        anchor_file_path: str,
        visited: set[str] | None = None,
    ) -> tuple[_AstModuleIndex, tuple[ast.ClassDef, ...], ast.FunctionDef | ast.AsyncFunctionDef] | None:
        seen = visited if visited is not None else set()
        if class_symbol in seen:
            return None
        seen.add(class_symbol)
        found = self._find_class(class_symbol, anchor_file_path)
        if found is None:
            return None
        idx, cls_node = found
        for stmt in cls_node.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == method_name
            ):
                return idx, (cls_node,), stmt
        for base in cls_node.bases:
            dotted = _dotted_name(base)
            if dotted is None:
                continue
            base_sym = self._resolve_dotted_symbol(dotted, idx, ())
            if base_sym is not None:
                inherited = self._find_method(
                    base_sym, method_name, anchor_file_path, seen
                )
                if inherited is not None:
                    return inherited
        return None

    @classmethod
    def _body_always_exits(cls, body: list[ast.stmt]) -> bool:
        for stmt in body:
            if isinstance(stmt, EXIT_STATEMENT_NODES):
                return True
            if isinstance(stmt, ast.If):
                if stmt.orelse and cls._body_always_exits(stmt.body) and cls._body_always_exits(stmt.orelse):
                    return True
            if isinstance(stmt, ast.Try):
                if cls._body_always_exits(stmt.finalbody):
                    return True
                if stmt.handlers and cls._body_always_exits(stmt.body) and all(
                    cls._body_always_exits(handler.body) for handler in stmt.handlers
                ):
                    return True
        return False

    def _infer_function_body_return(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        fn_idx: _AstModuleIndex,
        fn_cls_stack: tuple[ast.ClassDef, ...],
        depth: int,
        *,
        called_class_symbol: str | None = None,
    ) -> InferredReceiverType | None:
        if depth > 6 or not self._body_always_exits(fn.body):
            return None
        returns: list[ast.Return] = []
        stack: list[ast.AST] = list(fn.body)
        while stack:
            node = stack.pop()
            if isinstance(
                node,
                NestedScope.members,
            ):
                continue
            if isinstance(node, YIELD_EXPRESSION_NODES):
                return None
            if isinstance(node, ast.Return):
                returns.append(node)
                continue
            stack.extend(ast.iter_child_nodes(node))
        if not returns:
            return None
        cls_param_name: str | None = None
        if called_class_symbol is not None and _is_classmethod(fn):
            positional = (*fn.args.posonlyargs, *fn.args.args)
            if positional:
                cls_param_name = positional[0].arg
        resolved_type: InferredReceiverType | None = None
        for ret in returns:
            if ret.value is None:
                return None
            candidate: InferredReceiverType | None
            if (
                cls_param_name is not None
                and called_class_symbol is not None
                and isinstance(ret.value, ast.Call)
                and isinstance(ret.value.func, ast.Name)
                and ret.value.func.id == cls_param_name
            ):
                candidate = InferredReceiverType(
                    spelled=called_class_symbol,
                    classes=(called_class_symbol,),
                    instances=self._is_non_class_instance_symbol(
                        called_class_symbol, fn_idx.file_path
                    ),
                    families=(),
                )
            else:
                candidate = self._resolve_expr(
                    ret.value, fn_idx, fn_cls_stack, (fn,), depth + 1
                )
            if (
                candidate is None
                or not candidate.instances
                or len(candidate.classes) != 1
            ):
                return None
            if resolved_type is None:
                resolved_type = candidate
            elif resolved_type.classes != candidate.classes:
                return None
        return resolved_type

    def _resolve_unannotated_call_return(
        self,
        call: ast.Call,
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        fn_stack: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
        depth: int,
    ) -> InferredReceiverType | None:
        if isinstance(call.func, ast.Name):
            fname = call.func.id
            if fname in idx.functions:
                fn = idx.functions[fname]
                if fn.returns is None:
                    return self._infer_function_body_return(fn, idx, (), depth + 1)
            if fname in idx.imports:
                found = self._find_function(idx.imports[fname], idx.file_path)
                if found is not None and found[1].returns is None:
                    return self._infer_function_body_return(
                        found[1], found[0], (), depth + 1
                    )
            return None
        if isinstance(call.func, ast.Attribute):
            receiver = self._resolve_expr(
                call.func.value, idx, cls_stack, fn_stack, depth + 1
            )
            if receiver is not None and len(receiver.classes) == 1:
                class_symbol = receiver.classes[0]
                found_method = self._find_method(
                    class_symbol, call.func.attr, idx.file_path
                )
                if found_method is not None and found_method[2].returns is None:
                    m_idx, m_cls_stack, m_fn = found_method
                    return self._infer_function_body_return(
                        m_fn,
                        m_idx,
                        m_cls_stack,
                        depth + 1,
                        called_class_symbol=class_symbol if receiver.families else None,
                    )
        return None

    def _resolve_unpacked_element(
        self,
        rhs: ast.expr,
        element_index: int,
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        fn_stack: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
        depth: int,
    ) -> InferredReceiverType | None:
        if isinstance(rhs, ast.Call):
            ret = self._resolve_call_return_annotation(
                rhs, idx, cls_stack, fn_stack, depth
            )
            if ret is None:
                return None
            ret_idx, ret_cls_stack, ret_ann = ret
            parsed = _parse_annotation_expr(ret_ann)
            if isinstance(parsed, ast.Subscript):
                base_name = _dotted_name(parsed.value)
                short = base_name.rpartition(".")[2] if base_name else ""
                if short in _TUPLE_NAMES and isinstance(parsed.slice, ast.Tuple):
                    elts = parsed.slice.elts
                    if (
                        len(elts) == 2
                        and isinstance(elts[1], ast.Constant)
                        and elts[1].value is Ellipsis
                    ):
                        return self._resolve_annotation(elts[0], ret_idx, ret_cls_stack)
                    if element_index < len(elts):
                        return self._resolve_annotation(
                            elts[element_index], ret_idx, ret_cls_stack
                        )
        return None

    def _resolve_local_binding(
        self,
        name: str,
        before_line: int,
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        fn_stack: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
        depth: int,
    ) -> InferredReceiverType | None:
        for fn_pos in range(len(fn_stack) - 1, -1, -1):
            fn = fn_stack[fn_pos]
            sub_fn_stack = fn_stack[: fn_pos + 1]
            # 1. Method receiver (`self` / `cls`)
            if fn_pos == len(fn_stack) - 1 and cls_stack and not _is_staticmethod(fn):
                positional = (*fn.args.posonlyargs, *fn.args.args)
                if positional and positional[0].arg == name:
                    cls_sym = f"{idx.module_name}.{'.'.join(c.name for c in cls_stack)}"
                    if _is_classmethod(fn):
                        return InferredReceiverType(
                            spelled=f"type[{cls_sym}]",
                            classes=(cls_sym,),
                            instances=False,
                            families=(cls_sym,),
                        )
                    return InferredReceiverType(
                        spelled=cls_sym,
                        classes=(cls_sym,),
                        instances=self._is_non_class_instance_symbol(
                            cls_sym, idx.file_path
                        ),
                        families=(),
                    )
            # 2. Explicit parameter annotation
            all_args = (
                *fn.args.posonlyargs,
                *fn.args.args,
                *fn.args.kwonlyargs,
                *(arg for arg in (fn.args.vararg, fn.args.kwarg) if arg is not None),
            )
            for arg in all_args:
                if arg.arg == name and arg.annotation is not None:
                    resolved = self._resolve_annotation(arg.annotation, idx, cls_stack)
                    if resolved is not None:
                        return resolved
            # 3. Local annotated assignments and simple assignments before `before_line`
            best_ann: ast.expr | None = None
            best_assign: tuple[ast.expr, int | None] | None = None
            best_line = -1
            for stmt in _iter_local_stmts_before(fn.body, before_line):
                stmt_line = stmt.lineno
                if stmt_line < best_line:
                    continue
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == name
                ):
                    best_ann = stmt.annotation
                    best_assign = None
                    best_line = stmt_line
                elif isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id == name:
                            best_ann = None
                            best_assign = (stmt.value, None)
                            best_line = stmt_line
                        elif isinstance(target, (ast.Tuple, ast.List)):
                            for elem_i, elem in enumerate(target.elts):
                                if isinstance(elem, ast.Name) and elem.id == name:
                                    best_ann = None
                                    best_assign = (stmt.value, elem_i)
                                    best_line = stmt_line
            if best_ann is not None:
                resolved = self._resolve_annotation(best_ann, idx, cls_stack)
                if resolved is not None:
                    return resolved
            if best_assign is not None:
                rhs, unpacked_index = best_assign
                if unpacked_index is None:
                    resolved = self._resolve_expr(
                        rhs, idx, cls_stack, sub_fn_stack, depth + 1
                    )
                else:
                    resolved = self._resolve_unpacked_element(
                        rhs, unpacked_index, idx, cls_stack, sub_fn_stack, depth + 1
                    )
                if resolved is not None:
                    return resolved
        return None

    def _resolve_expr(
        self,
        expr: ast.expr,
        idx: _AstModuleIndex,
        cls_stack: tuple[ast.ClassDef, ...],
        fn_stack: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
        depth: int,
    ) -> InferredReceiverType | None:
        if depth > 6:
            return None
        if isinstance(expr, ast.Name):
            name = expr.id
            if fn_stack:
                local = self._resolve_local_binding(
                    name, expr.lineno, idx, cls_stack, fn_stack, depth
                )
                if local is not None:
                    return local
            if name in idx.classes:
                sym = f"{idx.module_name}.{name}"
                return InferredReceiverType(
                    spelled=f"type[{sym}]",
                    classes=(sym,),
                    instances=False,
                    families=(sym,),
                )
            if name in idx.module_ann:
                return self._resolve_annotation(idx.module_ann[name], idx, ())
            if name in idx.module_assign:
                return self._resolve_expr(idx.module_assign[name], idx, (), (), depth + 1)
            if name in idx.imports:
                target = idx.imports[name]
                if self._find_class(target, idx.file_path) is not None:
                    return InferredReceiverType(
                        spelled=f"type[{target}]",
                        classes=(target,),
                        instances=False,
                        families=(target,),
                    )
            return None
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name):
                fname = expr.func.id
                if fname in idx.classes:
                    sym = f"{idx.module_name}.{fname}"
                    return InferredReceiverType(
                        spelled=sym,
                        classes=(sym,),
                        instances=self._is_non_class_instance_symbol(
                            sym, idx.file_path
                        ),
                        families=(),
                    )
                if fname in idx.imports:
                    target = idx.imports[fname]
                    if self._find_class(target, idx.file_path) is not None:
                        return InferredReceiverType(
                            spelled=target,
                            classes=(target,),
                            instances=self._is_non_class_instance_symbol(
                                target, idx.file_path
                            ),
                            families=(),
                        )
            ret = self._resolve_call_return_annotation(
                expr, idx, cls_stack, fn_stack, depth
            )
            if ret is not None:
                ret_idx, ret_cls_stack, ret_ann = ret
                return self._resolve_annotation(ret_ann, ret_idx, ret_cls_stack)
            return self._resolve_unannotated_call_return(
                expr, idx, cls_stack, fn_stack, depth
            )
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id in idx.imports:
                target = f"{idx.imports[expr.value.id]}.{expr.attr}"
                if self._find_class(target, idx.file_path) is not None:
                    return InferredReceiverType(
                        spelled=f"type[{target}]",
                        classes=(target,),
                        instances=False,
                        families=(target,),
                    )
            base_type = self._resolve_expr(
                expr.value, idx, cls_stack, fn_stack, depth + 1
            )
            if base_type is not None and len(base_type.classes) == 1:
                return self._resolve_class_attribute(
                    base_type.classes[0], expr.attr, idx.file_path
                )
            return None
        return None


def _iter_local_stmts_before(
    body: list[ast.stmt], before_line: int
) -> Iterable[ast.stmt]:
    """Yield statements in `body` (descending into control-flow blocks, never into
    nested defs/classes) that start strictly before `before_line`."""

    for stmt in body:
        if stmt.lineno >= before_line:
            break
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield stmt
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            yield from _iter_local_stmts_before(stmt.body, before_line)
            if hasattr(stmt, "orelse"):
                yield from _iter_local_stmts_before(stmt.orelse, before_line)
        elif isinstance(stmt, ast.Try):
            yield from _iter_local_stmts_before(stmt.body, before_line)
            for handler in stmt.handlers:
                yield from _iter_local_stmts_before(handler.body, before_line)
            yield from _iter_local_stmts_before(stmt.orelse, before_line)
            yield from _iter_local_stmts_before(stmt.finalbody, before_line)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_local_stmts_before(case.body, before_line)


def build_ast_resolver_for_files(
    paths: Iterable[str],
    parsed_trees: Mapping[str, ast.Module] | None = None,
) -> AstAnnotationResolver:
    """Construct an `AstAnnotationResolver` for raw file paths without mypy."""

    trees = parsed_trees or {}
    path_by_module: dict[str, str] = {}
    parsed_by_path: dict[str, tuple[str, ast.Module]] = {}
    for file_path in sorted(paths):
        p = Path(file_path)
        repo_root = DeclaredRoot.enclosing_repo_root(p)
        if repo_root is not None:
            try:
                rel = p.resolve().relative_to(repo_root.resolve())
                parts = list(rel.with_suffix("").parts)
                if parts and parts[0] == "src" and len(parts) > 1:
                    parts = parts[1:]
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                mod_name = ".".join(parts) or p.stem
            except ValueError:
                mod_name = p.stem
        else:
            mod_name = p.stem
        path_by_module[mod_name] = file_path
        if file_path in trees:
            parsed_by_path[file_path] = (mod_name, trees[file_path])
    return AstAnnotationResolver(
        path_by_module=path_by_module,
        text_by_module={},
        parsed_by_path=parsed_by_path,
    )
