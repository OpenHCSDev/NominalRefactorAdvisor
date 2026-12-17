"""Collapse hand-copied dataclass converter chains into `dataclasses.replace` or `project_dataclass`.

Paper1 Theorem 4.7: copying `>= 3` declared fields verbatim from one dataclass instance into
another dataclass constructor (`Target(a=src.a, b=src.b, c=src.c, extra=v)`) restates the
shared field schema at every conversion site instead of deriving it from the declarations.

`CollapseConverterChainOperation` (`collapse-converter-chain`):
1. Proves both target and source are standard dataclasses with complete scanned MRO schemas
   (`ClassDeclarationIndex.standard_dataclass_fields`).
2. Proves every verbatim copied keyword is a declared field on both source and target, and
   every non-copied keyword is an `init=True` field on target.
3. Enforces exact behavioral preservation (Paper4 Theorem 2.6):
   - Same-type (`Source == Target`): requires every `init=True` target field to be covered by
     copied or override keywords so `dataclasses.replace(src, **overrides)` cannot silently
     copy an omitted defaulted field.
   - Cross-type (`Source != Target`): requires every overlapping `(source_fields & target_init)`
     field to be covered by copied or override keywords so `project_dataclass(Target, src,
     **overrides)` preserves default values identically.
4. Rewrites each proved call site and inserts `from dataclasses import replace` or
   `from python_introspect import project_dataclass` (or explicit `--projector mod:fn`) via
   `ModuleImportMutation`.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactDataclassFieldDeclaration,
    CompactIndexedClass,
    CompactModuleClassHeader,
    NotStandardDataclass,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    IntegerPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    RequiredIntegerPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.module_move_registration_wiring import _CallsProbe
from nominal_refactor_advisor.refactors.sibling_override_block import _method_binding_kind
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.source_geometry import SourceByteSpan

_DEFAULT_CROSS_TYPE_PROJECTOR = ("python_introspect", "project_dataclass")
_SAME_TYPE_PROJECTOR = ("dataclasses", "replace")


class _PureAttrChainProbe(ShallowAstNodeProbe):
    """Extract a pure dotted name/attribute chain (`src` or `self.cfg.item`) with zero calls."""

    def __init__(self) -> None:
        self.parts: tuple[str, ...] = ()

    def visit_Name(self, node: ast.Name) -> None:
        self.parts = (node.id,)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        inner = _PureAttrChainProbe()
        inner.visit(node.value)
        if inner.parts:
            self.parts = (*inner.parts, node.attr)

    @classmethod
    def extract(cls, expr: ast.AST) -> tuple[str, ...]:
        probe = cls()
        probe.visit(expr)
        return probe.parts


class _AnnotationBaseProbe(ShallowAstNodeProbe):
    """Unwrap simple type annotations (`Foo`, `mod.Foo`, `Annotated[Foo, ...]`, `Foo | None`)."""

    def __init__(self) -> None:
        self.parts: tuple[str, ...] = ()

    def visit_Name(self, node: ast.Name) -> None:
        self.parts = (node.id,)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.parts = _PureAttrChainProbe.extract(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        raw = _string_constant(node)
        if raw is None:
            return
        text = raw.strip()
        if text:
            try:
                parsed = ast.parse(text, mode="eval").body
            except SyntaxError:
                return
            self.visit(parsed)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        head = _PureAttrChainProbe.extract(node.value)
        if head and head[-1] == "Annotated":
            first_slice = _TupleFirstProbe.extract(node.slice)
            if first_slice is not None:
                self.visit(first_slice)
                return
        self.parts = head

    @classmethod
    def extract(cls, expr: ast.AST) -> tuple[str, ...]:
        probe = cls()
        probe.visit(expr)
        return probe.parts


class _TupleFirstProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.first: ast.expr | None = None

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if node.elts:
            self.first = node.elts[0]

    @classmethod
    def extract(cls, node: ast.AST) -> ast.expr | None:
        probe = cls()
        probe.visit(node)
        return probe.first


class _LocalBindingCollector(ast.NodeVisitor):
    """Collect simple top-level statements inside one function for local variable type resolution."""

    def __init__(self) -> None:
        self.annotated_vars: dict[str, tuple[str, ...]] = {}
        self.assigned_calls: dict[str, tuple[str, ...]] = {}
        self.assigned_names: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.assigned_names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.assigned_names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.assigned_names.add(node.name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target = _PureAttrChainProbe.extract(node.target)
        if len(target) == 1:
            var_name = target[0]
            self.assigned_names.add(var_name)
            ann = _AnnotationBaseProbe.extract(node.annotation)
            if ann:
                self.annotated_vars[var_name] = ann

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        target = _PureAttrChainProbe.extract(node.targets[0])
        if len(target) != 1:
            return
        var_name = target[0]
        self.assigned_names.add(var_name)
        callee = _CallCalleeProbe.extract(node.value)
        if callee:
            self.assigned_calls[var_name] = callee


class _CallCalleeProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.callee: tuple[str, ...] = ()

    def visit_Call(self, node: ast.Call) -> None:
        self.callee = _PureAttrChainProbe.extract(node.func)

    @classmethod
    def extract(cls, expr: ast.AST) -> tuple[str, ...]:
        probe = cls()
        probe.visit(expr)
        return probe.callee


class _ClassFieldAnnotationCollector(ShallowAstNodeProbe):
    """Collect annotated attribute types directly declared on a `ClassDef`."""

    def __init__(self) -> None:
        self.field_types: dict[str, tuple[str, ...]] = {}

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target = _PureAttrChainProbe.extract(node.target)
        if len(target) == 1:
            ann = _AnnotationBaseProbe.extract(node.annotation)
            if ann:
                self.field_types[target[0]] = ann

    @classmethod
    def collect(cls, class_node: ast.ClassDef) -> dict[str, tuple[str, ...]]:
        collector = cls()
        for stmt in class_node.body:
            collector.visit(stmt)
        return collector.field_types


class _FunctionTargetLocator(ast.NodeVisitor):
    """Locate one function/method node by qualname or enclosing call line."""

    def __init__(self, target_qualname: str, target_line: int | None) -> None:
        self._target_qualname = target_qualname
        self._target_line = target_line
        self._class_stack: list[ast.ClassDef] = []
        self._fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.matched_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        self.enclosing_class: ast.ClassDef | None = None
        self.enclosing_class_qualname: str = ""

    def _current_qualname(self, name: str) -> str:
        parts = [
            *(c.name for c in self._class_stack),
            *(f.name for f in self._fn_stack),
            name,
        ]
        return ".".join(parts)

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qn = self._current_qualname(node.name)
        if self._target_qualname:
            if qn == self._target_qualname:
                self.matched_fn = node
                if self._class_stack:
                    self.enclosing_class = self._class_stack[-1]
                    self.enclosing_class_qualname = ".".join(c.name for c in self._class_stack)
                return
        elif self._target_line is not None:
            end_ln = node.end_lineno or node.lineno
            if node.lineno <= self._target_line <= end_ln:
                self.matched_fn = node
                if self._class_stack:
                    self.enclosing_class = self._class_stack[-1]
                    self.enclosing_class_qualname = ".".join(c.name for c in self._class_stack)
        self._fn_stack.append(node)
        self.generic_visit(node)
        self._fn_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_fn(node)

    @classmethod
    def find(
        cls,
        module: ast.Module,
        target_qualname: str,
        target_line: int | None,
    ) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str] | None:
        locator = cls(target_qualname, target_line)
        locator.visit(module)
        if locator.matched_fn is None:
            return None
        return (locator.matched_fn, locator.enclosing_class_qualname)


class _TopClassDefFinder(ast.NodeVisitor):
    def __init__(self) -> None:
        self._stack: list[str] = []
        self.by_qualname: dict[str, ast.ClassDef] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        self.by_qualname[".".join(self._stack)] = node
        self.generic_visit(node)
        self._stack.pop()


def _lookup_class_or_installed(
    class_index: CompactClassFamilyIndex,
    symbol: str,
) -> CompactIndexedClass | None:
    return class_index.class_for(symbol) or class_index.installed_class_declaration(symbol)


def _resolve_symbol_from_parts(
    parts: tuple[str, ...],
    parsed: ParsedModule,
    class_index: CompactClassFamilyIndex,
    import_bindings: Mapping[str, str],
) -> CompactIndexedClass | None:
    if not parts:
        return None
    if len(parts) == 1:
        ident = parts[0]
        local_sym = f"{parsed.module_name}.{ident}"
        if (rec := class_index.class_for(local_sym)) is not None:
            return rec
        imported = import_bindings.get(ident)
        if imported is not None:
            return _lookup_class_or_installed(class_index, imported)
        return None
    imported_root = import_bindings.get(parts[0])
    if imported_root is not None:
        candidate = ".".join((imported_root, *parts[1:]))
        if (rec := _lookup_class_or_installed(class_index, candidate)) is not None:
            return rec
    dotted = ".".join(parts)
    if (rec := _lookup_class_or_installed(class_index, dotted)) is not None:
        return rec
    local_nested = f"{parsed.module_name}.{dotted}"
    return class_index.class_for(local_nested)


def _init_and_all_dataclass_fields(
    class_index: CompactClassFamilyIndex,
    cls_rec: CompactIndexedClass,
) -> tuple[tuple[frozenset[str], frozenset[str]] | None, str]:
    """Return `((all_semantic_fields, init_fields), '')` for a proved standard dataclass,
    or `(None, reason)` explaining what input is needed."""
    try:
        cls_rec.dataclass_declaration.require_standard("a mapping schema is a standard dataclass")
    except NotStandardDataclass:
        return None, f"`{cls_rec.qualname}` is not a standard dataclass"
    if "__init__" in cls_rec.method_names:
        return None, f"`{cls_rec.qualname}` defines custom `__init__`"
    fields_seq: tuple[tuple[str, str, CompactDataclassFieldDeclaration], ...] | None = (
        class_index.standard_dataclass_fields(cls_rec.symbol)
    )
    if fields_seq is None:
        unreadable = class_index.unreadable_external_bases(cls_rec.symbol)
        if unreadable:
            return (
                None,
                f"`{cls_rec.qualname}` inherits unreadable external base(s) "
                f"{', '.join(unreadable)}; pass `--with <repo>` so inherited fields can be proved",
            )
        return (
            None,
            f"`{cls_rec.qualname}` has an unresolved MRO or non-standard dataclass base",
        )
    if not fields_seq:
        return None, f"`{cls_rec.qualname}` declares no standard dataclass fields"
    all_names: set[str] = set()
    init_names: set[str] = set()
    for name, _owner_sym, decl in fields_seq:
        all_names.add(name)
        try:
            takes_init = decl.role.takes_init_parameter(f"`{cls_rec.symbol}`'s field `{name}`")
        except NeedsInput as exc:
            return None, str(exc)
        if takes_init:
            init_names.add(name)
    return (frozenset(all_names), frozenset(init_names)), ""


def _snapshot_has_python_introspect(snapshot: CodemodSourceSnapshot) -> bool:
    """True when the scanned repository imports `python_introspect` or declares it in pyproject.toml."""
    for parsed in snapshot.parsed_modules:
        if "python_introspect" in parsed.source:
            return True
    checked: set[Path] = set()
    for root in {Path(m.file_path).parent for m in snapshot.parsed_modules}:
        for parent in (root, *root.parents[:5]):
            pyproject = parent / "pyproject.toml"
            if pyproject in checked:
                continue
            checked.add(pyproject)
            if pyproject.is_file():
                try:
                    text = pyproject.read_text(encoding="utf-8")
                except OSError:
                    continue
                if "python-introspect" in text or "python_introspect" in text:
                    return True
    return False


def _parse_projector_spec(raw: str) -> tuple[str, str]:
    mod_name, sep, fn_name = raw.partition(":")
    mod_name = mod_name.strip()
    fn_name = fn_name.strip()
    if not sep or not mod_name:
        raise NeedsInput(
            f"invalid `--projector` {raw!r}; expected `module.path:function_name`",
            NeededInput.OPERATION,
        )
    if not fn_name or not fn_name.isidentifier():
        raise NeedsInput(
            f"invalid `--projector` {raw!r}; expected `module.path:function_name`",
            NeededInput.OPERATION,
        )
    return mod_name, fn_name


@dataclass(frozen=True)
class _ProvedConverterCall:
    call_node: ast.Call
    target_expr_src: str
    source_expr_src: str
    target_cls: CompactIndexedClass
    source_cls: CompactIndexedClass
    copied_fields: tuple[str, ...]
    override_keywords: tuple[ast.keyword, ...]
    projector_module: str
    projector_name: str
    is_same_type: bool


def _is_instance_method(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return not _method_binding_kind(fn).decorator_lines()


def _classmethod_param_name(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    binding = _method_binding_kind(fn)
    if not binding.decorator_lines():
        return ""
    pos_args = tuple(arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args))
    return binding.receiver_from_params(pos_args) if pos_args else ""


def _named_keywords(
    keywords: Sequence[ast.keyword],
) -> tuple[tuple[str, ast.keyword], ...] | None:
    named: list[tuple[str, ast.keyword]] = []
    for kw in keywords:
        kw_name = kw.arg
        if not kw_name:
            return None
        named.append((kw_name, kw))
    return tuple(named)


def _resolve_field_type_on_class(
    cls_rec: CompactIndexedClass,
    attr_name: str,
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
) -> CompactIndexedClass | None:
    """Resolve the declared annotated class type of `attr_name` along `cls_rec`'s C3 MRO."""
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    for anc_sym in (cls_rec.symbol, *class_index.ancestor_symbols(cls_rec.symbol)):
        anc = class_index.class_for(anc_sym)
        if anc is None:
            continue
        anc_parsed = parsed_by_path.get(anc.file_path)
        if anc_parsed is None:
            continue
        finder = _TopClassDefFinder()
        finder.visit(anc_parsed.module)
        cls_node = finder.by_qualname.get(anc.qualname)
        if cls_node is None:
            continue
        field_types = _ClassFieldAnnotationCollector.collect(cls_node)
        ann_parts = field_types.get(attr_name)
        if ann_parts:
            anc_header = CompactModuleClassHeader.from_module(anc_parsed)
            bindings = dict((*anc_header.type_checking_import_aliases, *anc_header.import_aliases))
            return _resolve_symbol_from_parts(ann_parts, anc_parsed, class_index, bindings)
    return None


def _resolve_source_dataclass(
    src_parts: tuple[str, ...],
    *,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_classes: tuple[CompactIndexedClass, ...],
    local_bindings: _LocalBindingCollector,
    parsed: ParsedModule,
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    import_bindings: Mapping[str, str],
) -> CompactIndexedClass | None:
    if not src_parts:
        return None
    root_name = src_parts[0]
    root_cls: CompactIndexedClass | None = None
    all_params = (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
    if enclosing_classes and all_params:
        if root_name == all_params[0].arg and _is_instance_method(fn_node):
            root_cls = enclosing_classes[0]
    if root_cls is None:
        for param in all_params:
            if param.arg == root_name:
                for ann_expr in declared_annotations(param):
                    ann = _AnnotationBaseProbe.extract(ann_expr)
                    root_cls = _resolve_symbol_from_parts(ann, parsed, class_index, import_bindings)
                break
    if root_cls is None and root_name in local_bindings.annotated_vars:
        root_cls = _resolve_symbol_from_parts(
            local_bindings.annotated_vars[root_name], parsed, class_index, import_bindings
        )
    if root_cls is None and root_name in local_bindings.assigned_calls:
        root_cls = _resolve_symbol_from_parts(
            local_bindings.assigned_calls[root_name], parsed, class_index, import_bindings
        )
    if root_cls is None:
        return None
    current = root_cls
    for attr in src_parts[1:]:
        nxt = _resolve_field_type_on_class(current, attr, snapshot, class_index)
        if nxt is None:
            return None
        current = nxt
    return current


def _format_replacement_call(
    source_text: str,
    proved: _ProvedConverterCall,
) -> str:
    call_node = proved.call_node
    override_parts: list[str] = []
    for kw in proved.override_keywords:
        val_src = ast.get_source_segment(source_text, kw.value) or ast.unparse(kw.value)
        override_parts.append(f"{kw.arg}={val_src}")

    if proved.is_same_type:
        head_args = [proved.source_expr_src]
    else:
        head_args = [proved.target_expr_src, proved.source_expr_src]
    all_args = [*head_args, *override_parts]
    one_line = f"{proved.projector_name}({', '.join(all_args)})"
    orig_multiline = (call_node.end_lineno or call_node.lineno) > call_node.lineno
    if not orig_multiline or len(one_line) <= 88:
        return one_line
    lines = source_text.splitlines()
    line_text = lines[call_node.lineno - 1] if 1 <= call_node.lineno <= len(lines) else ""
    base_indent = line_text[: len(line_text) - len(line_text.lstrip(" \t"))]
    arg_indent = base_indent + "    "
    joined = "".join(f"{arg_indent}{arg},\n" for arg in all_args)
    return f"{proved.projector_name}(\n{joined}{base_indent})"


def _compute_line_starts(lines: Sequence[str]) -> tuple[int, ...]:
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    return tuple(starts)


@dataclass(frozen=True)
class MultilineAstSpanEdit:
    """One UTF-8-aware AST expression replacement spanning 1+ lines."""

    span: SourceByteSpan
    replacement: str


def coalesce_multiline_span_edits(
    file_path: str,
    source: str,
    span_edits: Sequence[MultilineAstSpanEdit],
    rationale: str,
) -> tuple[SourceSpanEdit, ...]:
    """Coalesce arbitrary single- or multi-line AST expression edits into minimal `SourceSpanEdit`s."""
    if not span_edits:
        return ()
    lines = tuple(source.splitlines(keepends=True))
    line_starts = _compute_line_starts(lines)
    ordered = sorted(
        span_edits,
        key=lambda e: (
            e.span.start_line_index,
            e.span.start_byte,
            e.span.end_line_index,
            e.span.end_byte,
        ),
    )
    clusters: list[tuple[int, int, list[MultilineAstSpanEdit]]] = []
    for edit in ordered:
        s_idx = edit.span.start_line_index
        e_idx = edit.span.end_line_index
        if clusters and s_idx <= clusters[-1][1]:
            c_start, c_end, items = clusters[-1]
            items.append(edit)
            clusters[-1] = (c_start, max(c_end, e_idx), items)
        else:
            clusters.append((s_idx, e_idx, [edit]))

    result: list[SourceSpanEdit] = []
    for c_start_idx, c_end_idx, items in clusters:
        cluster_base_off = line_starts[c_start_idx]
        cluster_text = "".join(lines[c_start_idx : c_end_idx + 1])
        pieces = sorted(
            (
                (
                    s_off - cluster_base_off,
                    e_off - cluster_base_off,
                    e.replacement,
                )
                for e in items
                for s_off, e_off in (e.span.character_offsets(lines, line_starts),)
            ),
            key=lambda p: (p[0], p[1]),
            reverse=True,
        )
        updated = cluster_text
        for rel_start, rel_end, repl in pieces:
            updated = f"{updated[:rel_start]}{repl}{updated[rel_end:]}"
        result.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=c_start_idx + 1,
                end_line=c_end_idx + 1,
                replacement_lines=tuple(updated.splitlines(keepends=True)),
                rationale=rationale,
            )
        )
    return tuple(result)


def _find_proved_converter_calls(
    snapshot: CodemodSourceSnapshot,
    parsed: ParsedModule,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_classes: tuple[CompactIndexedClass, ...],
    *,
    min_copied_fields: int,
    custom_projectors: tuple[tuple[str, str], ...],
    call_lines: frozenset[int],
) -> tuple[list[_ProvedConverterCall], list[str]]:
    class_index = snapshot.compact_class_index
    header = CompactModuleClassHeader.from_module(parsed)
    runtime_bindings = dict(header.import_aliases)
    annotation_bindings = dict((*header.type_checking_import_aliases, *header.import_aliases))
    local_bindings = _LocalBindingCollector()
    for stmt in fn_node.body:
        local_bindings.visit(stmt)
    all_param_names = {
        arg.arg for arg in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
    }
    local_shadowed = local_bindings.assigned_names | all_param_names

    collector = _CallsProbe()
    for stmt in fn_node.body:
        collector.visit(stmt)

    has_introspect: bool | None = None
    cls_param_name = _classmethod_param_name(fn_node)

    proved_calls: list[_ProvedConverterCall] = []
    reasons: list[str] = []
    for call in collector.calls:
        if call_lines and call.lineno not in call_lines:
            continue
        if call.args or len(call.keywords) < min_copied_fields:
            continue
        named_kws = _named_keywords(call.keywords)
        if named_kws is None:
            continue
        callee_parts = _PureAttrChainProbe.extract(call.func)
        if not callee_parts:
            continue
        target_cls: CompactIndexedClass | None = None
        if enclosing_classes and cls_param_name:
            if callee_parts == (cls_param_name,):
                target_cls = enclosing_classes[0]
        if target_cls is None:
            target_cls = _resolve_symbol_from_parts(callee_parts, parsed, class_index, runtime_bindings)
        if target_cls is None:
            continue
        target_schema, target_reason = _init_and_all_dataclass_fields(class_index, target_cls)
        if target_schema is None:
            reasons.append(f"line {call.lineno}: {target_reason}")
            continue
        _target_all_fields, target_init_fields = target_schema

        by_src: dict[tuple[str, ...], list[tuple[str, ast.keyword]]] = defaultdict(list)
        for kw_name, kw in named_kws:
            val_parts = _PureAttrChainProbe.extract(kw.value)
            if len(val_parts) >= 2 and val_parts[-1] == kw_name:
                by_src[val_parts[:-1]].append((kw_name, kw))
        if not by_src:
            continue
        src_parts, copied_pairs = max(by_src.items(), key=lambda item: len(item[1]))
        if len(copied_pairs) < min_copied_fields:
            continue
        source_cls = _resolve_source_dataclass(
            src_parts,
            fn_node=fn_node,
            enclosing_classes=enclosing_classes,
            local_bindings=local_bindings,
            parsed=parsed,
            snapshot=snapshot,
            class_index=class_index,
            import_bindings=annotation_bindings,
        )
        if source_cls is None:
            reasons.append(
                f"line {call.lineno}: source `{'.'.join(src_parts)}` type is not a resolved dataclass"
            )
            continue
        source_schema, source_reason = _init_and_all_dataclass_fields(class_index, source_cls)
        if source_schema is None:
            reasons.append(f"line {call.lineno}: source {source_reason}")
            continue
        source_all_fields, _source_init_fields = source_schema

        copied_names = frozenset(name for name, _kw in copied_pairs)
        copied_ids = {id(kw) for _name, kw in copied_pairs}
        override_pairs = tuple((name, kw) for name, kw in named_kws if id(kw) not in copied_ids)
        override_kws = tuple(kw for _name, kw in override_pairs)
        override_names = frozenset(name for name, _kw in override_pairs)
        shared_fields = source_all_fields & target_init_fields

        if not copied_names.issubset(shared_fields):
            bad = sorted(copied_names - shared_fields)
            reasons.append(
                f"line {call.lineno}: copied attribute(s) {', '.join(bad)} are not declared "
                f"dataclass fields on both `{source_cls.qualname}` and `{target_cls.qualname}`"
            )
            continue
        if not override_names.issubset(target_init_fields):
            bad = sorted(override_names - target_init_fields)
            reasons.append(
                f"line {call.lineno}: override keyword(s) {', '.join(bad)} are not init fields on `{target_cls.qualname}`"
            )
            continue

        same_type = source_cls.symbol == target_cls.symbol
        if same_type:
            omitted = target_init_fields - (copied_names | override_names)
            if omitted:
                reasons.append(
                    f"line {call.lineno}: omitting defaulted field(s) {', '.join(sorted(omitted))} "
                    f"would change behavior under `dataclasses.replace`"
                )
                continue
            proj_mod, proj_fn = _SAME_TYPE_PROJECTOR
        else:
            omitted_shared = shared_fields - (copied_names | override_names)
            if omitted_shared:
                reasons.append(
                    f"line {call.lineno}: overlapping field(s) {', '.join(sorted(omitted_shared))} "
                    f"were omitted (relying on default) and would be copied by `project_dataclass`"
                )
                continue
            if custom_projectors:
                proj_mod, proj_fn = custom_projectors[0]
            else:
                if has_introspect is None:
                    has_introspect = _snapshot_has_python_introspect(snapshot)
                if not has_introspect:
                    reasons.append(
                        f"line {call.lineno}: cross-type projection `{source_cls.qualname}` -> "
                        f"`{target_cls.qualname}` requires `python_introspect.project_dataclass` "
                        "(or pass `--projector module:fn`)"
                    )
                    continue
                proj_mod, proj_fn = _DEFAULT_CROSS_TYPE_PROJECTOR

        if proj_fn in local_shadowed:
            reasons.append(f"line {call.lineno}: `{proj_fn}` is shadowed by a local variable/parameter")
            continue
        existing_binding = runtime_bindings.get(proj_fn)
        expected_fqn = f"{proj_mod}.{proj_fn}"
        if existing_binding is not None and existing_binding != expected_fqn:
            reasons.append(
                f"line {call.lineno}: `{proj_fn}` is already bound to `{existing_binding}` in module scope"
            )
            continue

        target_expr_src = ast.get_source_segment(parsed.source, call.func) or ".".join(callee_parts)
        source_expr_src = ".".join(src_parts)
        proved_calls.append(
            _ProvedConverterCall(
                call_node=call,
                target_expr_src=target_expr_src,
                source_expr_src=source_expr_src,
                target_cls=target_cls,
                source_cls=source_cls,
                copied_fields=tuple(sorted(copied_names)),
                override_keywords=override_kws,
                projector_module=proj_mod,
                projector_name=proj_fn,
                is_same_type=same_type,
            )
        )
    return proved_calls, reasons


@dataclass(frozen=True, kw_only=True)
class CollapseConverterChainOperation(RepositorySourceReprovedOperation):
    """Collapse hand-copied dataclass field projections into `replace` or `project_dataclass`."""

    min_copied_fields: int = codemod_payload_field(
        RequiredIntegerPayloadValueCodec(),
        default=3,
    )
    projector: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    call_line: int | None = codemod_payload_field(
        IntegerPayloadValueCodec(),
        default=None,
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if not self.target.file_path:
            raise NeedsInput(
                "collapse-converter-chain requires a target file path",
                NeededInput.OPERATION,
            )
        parsed = snapshot.parsed_module_for_source_path(self.target.file_path)
        located = _FunctionTargetLocator.find(parsed.module, self.target.qualname or "", self.call_line)
        if located is None:
            raise NeedsInput(
                f"cannot locate function `{self.target.qualname or self.call_line}` in `{self.target.file_path}`",
                NeededInput.OPERATION,
            )
        matched_fn, enclosing_cls_qualname = located
        class_index = snapshot.compact_class_index
        enclosing_cls = (
            class_index.class_for(f"{parsed.module_name}.{enclosing_cls_qualname}")
            if enclosing_cls_qualname
            else None
        )
        enclosing_classes = (enclosing_cls,) if enclosing_cls is not None else ()
        custom_projectors = (_parse_projector_spec(self.projector),) if self.projector else ()
        call_lines = frozenset((self.call_line,)) if self.call_line is not None else frozenset()
        proved_calls, reasons = _find_proved_converter_calls(
            snapshot,
            parsed,
            matched_fn,
            enclosing_classes,
            min_copied_fields=max(self.min_copied_fields, 2),
            custom_projectors=custom_projectors,
            call_lines=call_lines,
        )
        if not proved_calls:
            detail = "; ".join(reasons[:3]) if reasons else "no proved >=3-field dataclass copy calls found"
            raise NeedsInput(
                f"no collapsible converter chain in `{self.target.qualname or self.target.file_path}`: {detail}",
                NeededInput.PROOF,
            )

        # Keep only outermost non-overlapping call spans.
        lines = tuple(parsed.source.splitlines(keepends=True))
        line_starts = _compute_line_starts(lines)
        raw_spans: list[tuple[int, int, SourceByteSpan, _ProvedConverterCall]] = []
        for item in proved_calls:
            span = SourceByteSpan.from_node(item.call_node)
            if span is None:
                continue
            start_off, end_off = span.character_offsets(lines, line_starts)
            raw_spans.append((start_off, end_off, span, item))
        raw_spans.sort(key=lambda entry: (entry[0], -entry[1]))
        selected: list[tuple[int, int, SourceByteSpan, _ProvedConverterCall]] = []
        for start_off, end_off, span, item in raw_spans:
            if selected and start_off < selected[-1][1]:
                continue
            selected.append((start_off, end_off, span, item))

        total_copied = sum(len(item.copied_fields) for _, _, _, item in selected)
        rationale = self.rationale_text(
            f"Collapse {len(selected)} hand-copied dataclass projection call(s) "
            f"({total_copied} copied fields) onto declared dataclass projection."
        )
        span_edits = tuple(
            MultilineAstSpanEdit(
                span=span,
                replacement=_format_replacement_call(parsed.source, item),
            )
            for _, _, span, item in selected
        )
        edits: list[NominalSourceEdit] = list(
            coalesce_multiline_span_edits(
                parsed.file_path,
                parsed.source,
                span_edits,
                rationale,
            )
        )
        import_bindings = dict(CompactModuleClassHeader.from_module(parsed).import_aliases)
        needed_imports: dict[tuple[str, str], None] = {}
        for _, _, _, item in selected:
            expected_fqn = f"{item.projector_module}.{item.projector_name}"
            if import_bindings.get(item.projector_name) != expected_fqn:
                needed_imports[(item.projector_module, item.projector_name)] = None
        for proj_mod, proj_fn in needed_imports:
            edits.append(
                ModuleImportMutation.from_source(
                    file_path=parsed.file_path,
                    import_source=f"from {proj_mod} import {proj_fn}",
                    rationale=rationale,
                )
            )
        return tuple(edits)


__all__ = (
    "CollapseConverterChainOperation",
    "MultilineAstSpanEdit",
    "coalesce_multiline_span_edits",
)
