"""A module's public export contract: its __all__ declaration or Python's implicit underscore convention."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.ast_projection import iter_ast_preorder

import ast
import json
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import (
    cast,
)

from nominal_refactor_advisor.ast_projection import (
    FunctionDefVisitorMixin,
    StatementValues,
    single_name_targets,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.export_tools import PYTHON_PUBLIC_EXPORT_ASSIGNMENT
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.resident_store import SingletonValue
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.taxonomy import AttributedStrEnum


class CompactPublicNameExposure(AttributedStrEnum):
    """Proof result for one name on a module's declared public surface."""

    PUBLIC = "public", True
    PRIVATE = "private", False
    UNRESOLVED = "unresolved", True

    _blocks_closed_boundary: bool

    @property
    def blocks_closed_boundary(self) -> bool:
        return self._blocks_closed_boundary

    @property
    def proves_public_exposure(self) -> bool:
        return self is type(self).PUBLIC

    @property
    def introduces_uncertainty(self) -> bool:
        return self is type(self).UNRESOLVED


class CompactModulePublicExportContract(ABC):
    """Representation-independent declaration of one module's export policy."""

    __slots__ = ()

    @abstractmethod
    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        raise NotImplementedError

    @abstractmethod
    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        """The moved names whose removal from this module breaks its contract."""

        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class CompactImplicitPublicExportContract(
    CompactModulePublicExportContract, SingletonValue
):
    """Python's implicit convention: leading-underscore bindings are private."""

    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        return (
            CompactPublicNameExposure.PRIVATE
            if name.startswith("_")
            else CompactPublicNameExposure.PUBLIC
        )

    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        del moved_names
        return ()


@dataclass(frozen=True)
class CompactExplicitPublicExportContract(CompactModulePublicExportContract):
    """One statically complete ``__all__`` membership declaration."""

    exported_names: tuple[str, ...]

    @classmethod
    def from_declaration(
        cls,
        declaration: ModulePublicExportSourceAuthority,
    ) -> CompactExplicitPublicExportContract | None:
        names = declaration.exported_names
        if names is None:
            return None
        return cls(names)

    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        return (
            CompactPublicNameExposure.PUBLIC
            if name in self.exported_names
            else CompactPublicNameExposure.PRIVATE
        )

    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        """An exported name may not leave while `__all__` stays and lists it.
        When `__all__` moves with every name it lists, the contract moves whole
        and nothing is broken."""

        if "__all__" in moved_names and frozenset(self.exported_names) <= frozenset(
            moved_names
        ):
            return ()
        return tuple(name for name in moved_names if name in self.exported_names)


@dataclass(frozen=True)
class CompactUnresolvedPublicExportContract(CompactModulePublicExportContract):
    """A dynamic or otherwise incomplete ``__all__`` declaration."""

    def exposure_for(self, name: str) -> CompactPublicNameExposure:
        del name
        return CompactPublicNameExposure.UNRESOLVED

    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]:
        return moved_names


def _module_scope_name_reference_collector_fn(_target: ast.AST, name: str) -> list[ast.Name]:
    references: list[ast.Name] = []
    stack: list[ast.AST] = [_target]
    while stack:
        cur = stack.pop()
        match cur:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
                continue
            case ast.Name(id=ident) if ident == name:
                references.append(cur)
        children = list(ast.iter_child_nodes(cur))
        if children:
            stack.extend(reversed(children))
    return references


def _module_scope_name_references(
    module: ast.Module,
    name: str,
) -> tuple[ast.Name, ...]:
    _collector_references = _module_scope_name_reference_collector_fn(module, name)
    return tuple(_collector_references)


@dataclass(frozen=True)
class PublicExportNameReference:
    """One exact string literal in a static public-export declaration."""

    literal: ast.Constant

    @property
    def name(self) -> str:
        return cast(str, self.literal.value)

    def __post_init__(self) -> None:
        if not isinstance(self.literal.value, str):
            raise ValueError("Public export reference must contain a string")

    def renamed_source(self, literal_source: str, new_name: str) -> str:
        if literal_source.count(self.name) != 1:
            raise ValueError("Public export reference cannot be reconstructed")
        return literal_source.replace(self.name, new_name, 1)


class _ShallowNodeVisitor(ast.NodeVisitor):
    """AST visitor that dispatches only on the directly visited node."""

    def generic_visit(self, node: ast.AST) -> None:
        return


def _single_name_id_reader(expr: ast.expr) -> str | None:
    name_id: str | None = None
    match expr:
        case ast.Name():
            name_id = expr.id
    return name_id


class _PublicNamesModuleBindingCollector(FunctionDefVisitorMixin, _ShallowNodeVisitor):
    """Collect module-scope bindings relevant to `public_names_from_objects(...)`."""

    def __init__(self) -> None:
        self.direct_helper_names: set[str] = set()
        self.module_helper_names: set[str] = set()
        self.binding_counts: dict[str, int] = {}
        self.direct_object_names: dict[str, str] = {}
        self.simple_aliases: dict[str, str] = {}

    def collect(self, module: ast.Module) -> None:
        for statement in module.body:
            for bound_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)):
                self.binding_counts[bound_name] = self.binding_counts.get(bound_name, 0) + 1
            self.visit(statement)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.direct_object_names[node.name] = node.name

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.direct_object_names[node.name] = node.name

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "python_introspect":
                self.module_helper_names.add(alias.asname or alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        is_introspect = node.module == "python_introspect" and node.level == 0
        for alias in node.names:
            bound = alias.asname or alias.name
            if is_introspect and alias.name == "public_names_from_objects":
                self.direct_helper_names.add(bound)
            elif bound == alias.name and alias.name != "*":
                self.direct_object_names[alias.name] = alias.name

    def visit_Assign(self, node: ast.Assign) -> None:
        targets = single_name_targets(node)
        if len(targets) != 1:
            return
        source_name = _single_name_id_reader(node.value)
        if source_name is not None:
            self.simple_aliases[targets[0].id] = source_name

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        targets = single_name_targets(node)
        if len(targets) != 1:
            return
        for _target, supplied in StatementValues.keyed(((targets[0], node),)).supplied:
            source_name = _single_name_id_reader(supplied.value)
            if source_name is not None:
                self.simple_aliases[targets[0].id] = source_name

    def resolved_object_name_map(self) -> dict[str, str]:
        object_name_map: dict[str, str] = {
            name: resolved
            for name, resolved in self.direct_object_names.items()
            if self.binding_counts.get(name) == 1
        }
        for alias_name in self.simple_aliases:
            if self.binding_counts.get(alias_name) != 1:
                continue
            cursor = alias_name
            seen: set[str] = set()
            while cursor in self.simple_aliases and cursor not in seen:
                if self.binding_counts.get(cursor) != 1:
                    break
                seen.add(cursor)
                cursor = self.simple_aliases[cursor]
            if cursor in object_name_map:
                object_name_map[alias_name] = object_name_map[cursor]
        return object_name_map


def _public_names_callee_matcher(_node: ast.AST, collector: _PublicNamesModuleBindingCollector):
    _collector = collector
    matched = False
    match _node:
        case ast.Name():
            matched = _node.id in _collector.direct_helper_names and _collector.binding_counts.get(_node.id) == 1
        case ast.Attribute():
            if _node.attr != 'public_names_from_objects':
                return matched
            mod_name = _single_name_id_reader(_node.value)
            matched = mod_name is not None and mod_name in _collector.module_helper_names and (_collector.binding_counts.get(mod_name) == 1)
    return matched


def _string_constant_decoder(expr: ast.expr) -> PublicExportNameReference | None:
    reference: PublicExportNameReference | None = None
    match expr:
        case ast.Constant():
            try:
                reference = PublicExportNameReference(expr)
            except ValueError:
                reference = None
    return reference


def _string_sequence_decoder(_node: ast.AST):
    references: list[PublicExportNameReference] = []
    valid = False
    is_tuple = False

    def _decode_elements(elements: list[ast.expr]) -> None:
        nonlocal references, valid
        refs: list[PublicExportNameReference] = []
        for elt in elements:
            ref = _string_constant_decoder(elt)
            if ref is None:
                return
            refs.append(ref)
        references = refs
        valid = True
    match _node:
        case ast.List():
            is_tuple = False
            _decode_elements(_node.elts)
        case ast.Tuple():
            is_tuple = True
            _decode_elements(_node.elts)
    return (is_tuple, references, valid)


class _PublicNamesArgDecoder(ast.NodeVisitor):
    """Decode positional arguments of `public_names_from_objects(...)`."""

    def __init__(self, object_name_map: dict[str, str]) -> None:
        self._object_name_map = object_name_map
        self.exported: list[str] = []
        self.literal_refs: list[PublicExportNameReference] = []
        self.valid = True

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            ref = PublicExportNameReference(node)
        except ValueError:
            self.valid = False
            return
        self.exported.append(ref.name)
        self.literal_refs.append(ref)

    def visit_Name(self, node: ast.Name) -> None:
        resolved = self._object_name_map.get(node.id)
        if resolved is None:
            self.valid = False
            return
        self.exported.append(resolved)

    def generic_visit(self, node: ast.AST) -> None:
        self.valid = False


def _public_names_call_decoder(_node: ast.AST, collector: _PublicNamesModuleBindingCollector):
    _collector = collector
    result: tuple[tuple[str, ...], tuple[PublicExportNameReference, ...]] | None = None
    match _node:
        case ast.Call():
            callee = _public_names_callee_matcher(_node.func, _collector)
            if not callee:
                return result
            arg_decoder = _PublicNamesArgDecoder(_collector.resolved_object_name_map())
            for arg in _node.args:
                arg_decoder.visit(arg)
                if not arg_decoder.valid:
                    return result
            for keyword in _node.keywords:
                if keyword.arg != 'extra_names':
                    return result
                _seq_decoder_is_tuple, _seq_decoder_references, _seq_decoder_valid = _string_sequence_decoder(keyword.value)
                if not _seq_decoder_valid:
                    return result
                for ref in _seq_decoder_references:
                    arg_decoder.exported.append(ref.name)
                    arg_decoder.literal_refs.append(ref)
            result = (sorted_tuple(arg_decoder.exported), tuple(arg_decoder.literal_refs))
    return result


def _resolve_public_names_from_objects_call(
    module: ast.Module,
    value: ast.expr,
) -> tuple[tuple[str, ...], tuple[PublicExportNameReference, ...]] | None:
    """Statically resolve `__all__ = public_names_from_objects(...)` imported from
    `python_introspect` when every argument's runtime exported name is proven."""

    collector = _PublicNamesModuleBindingCollector()
    collector.collect(module)
    decoder = _public_names_call_decoder(value, collector)
    return decoder


def _export_assignment_prefix_reader(statement: ast.Assign | ast.AnnAssign) -> str:
    prefix: str = f'{PYTHON_PUBLIC_EXPORT_ASSIGNMENT} = '
    match statement:
        case ast.AnnAssign():
            prefix = f'{PYTHON_PUBLIC_EXPORT_ASSIGNMENT}: {ast.unparse(statement.annotation)} = '
    return prefix


def format_export_string_sequence(
    names: tuple[str, ...],
    *,
    is_tuple: bool,
    multiline: bool,
    indent: str = "",
    double_quotes: bool = False,
) -> str:
    open_ch, close_ch = ("(", ")") if is_tuple else ("[", "]")
    if not names:
        return f"{open_ch}{close_ch}"
    render_name = json.dumps if double_quotes else repr
    if multiline:
        item_indent = f"{indent}    "
        body = "\n".join(f"{item_indent}{render_name(name)}," for name in names)
        return f"{open_ch}\n{body}\n{indent}{close_ch}"
    if is_tuple and len(names) == 1:
        return f"({render_name(names[0])},)"
    return f"{open_ch}{', '.join(render_name(name) for name in names)}{close_ch}"


def _pruned_public_names_arg_filter(_node: ast.AST, object_name_map: dict[str, str], removed_names: frozenset[str]):
    _object_name_map = object_name_map
    _removed_names = removed_names
    keep = True
    pruned_name_id: str = ''
    match _node:
        case ast.Name():
            resolved = _object_name_map.get(_node.id, _node.id)
            if resolved in _removed_names or _node.id in _removed_names:
                keep = False
                pruned_name_id = _node.id
        case ast.Constant():
            ref = _string_constant_decoder(_node)
            if ref is not None and ref.name in _removed_names:
                keep = False
    return (keep, pruned_name_id)


class _PrunedExportValueRenderer(_ShallowNodeVisitor):
    """Render a statically proven `__all__` value after removing relocated names."""

    def __init__(
        self,
        module: ast.Module,
        removed_names: frozenset[str],
        *,
        multiline: bool,
    ) -> None:
        self._module = module
        self._removed_names = removed_names
        self._multiline = multiline
        self.rendered_value: str | None = None
        self.pruned_name_ids: set[str] = set()

    def _render_sequence(self, elements: list[ast.expr], *, is_tuple: bool) -> None:
        kept: list[str] = []
        for elt in elements:
            ref = _string_constant_decoder(elt)
            if ref is None:
                return
            if ref.name not in self._removed_names:
                kept.append(ref.name)
        self.rendered_value = format_export_string_sequence(
            tuple(kept),
            is_tuple=is_tuple,
            multiline=self._multiline,
        )

    def visit_List(self, node: ast.List) -> None:
        self._render_sequence(node.elts, is_tuple=False)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._render_sequence(node.elts, is_tuple=True)

    def visit_Call(self, node: ast.Call) -> None:
        collector = _PublicNamesModuleBindingCollector()
        collector.collect(self._module)
        object_name_map = collector.resolved_object_name_map()
        kept_args: list[str] = []
        for arg in node.args:
            _filt_keep, _filt_pruned_name_id = _pruned_public_names_arg_filter(arg, object_name_map, self._removed_names)
            if _filt_keep:
                kept_args.append(ast.unparse(arg))
            elif _filt_pruned_name_id:
                self.pruned_name_ids.add(_filt_pruned_name_id)
        kept_extra_names: list[str] = []
        has_extra_kw = False
        extra_is_tuple = True
        for kw in node.keywords:
            if kw.arg != "extra_names":
                return
            has_extra_kw = True
            _seq_decoder_is_tuple, _seq_decoder_references, _seq_decoder_valid = _string_sequence_decoder(kw.value)
            if not _seq_decoder_valid:
                return
            extra_is_tuple = _seq_decoder_is_tuple
            for ref in _seq_decoder_references:
                if ref.name not in self._removed_names:
                    kept_extra_names.append(ref.name)
        if not kept_args and not kept_extra_names:
            self.rendered_value = "[]"
            return
        callee_src = ast.unparse(node.func)
        rendered_items = list(kept_args)
        if has_extra_kw and kept_extra_names:
            rendered_items.append(
                "extra_names="
                + format_export_string_sequence(
                    tuple(kept_extra_names),
                    is_tuple=extra_is_tuple,
                    multiline=False,
                )
            )
        if self._multiline:
            body = "\n".join(f"    {item}," for item in rendered_items)
            self.rendered_value = f"{callee_src}(\n{body}\n)"
        else:
            self.rendered_value = f"{callee_src}({', '.join(rendered_items)})"

    def render_statement(
        self,
        statement: ast.Assign | ast.AnnAssign,
        value: ast.expr,
    ) -> tuple[str, frozenset[str]] | None:
        self.visit(value)
        if self.rendered_value is None:
            return None
        prefix = _export_assignment_prefix_reader(statement)
        return (f"{prefix}{self.rendered_value}", frozenset(self.pruned_name_ids))


@dataclass(frozen=True)
class ModulePublicExportSourceAuthority:
    """Exact source declaration from which a module export contract is derived."""

    statement: ast.Assign | ast.AnnAssign
    target: ast.Name
    value: ast.expr
    _call_exported_names: tuple[str, ...] | None = None
    _call_literal_references: tuple[PublicExportNameReference, ...] | None = None

    def pruned_assignment_source(
        self,
        module: ast.Module,
        removed_names: frozenset[str],
    ) -> tuple[str, frozenset[str]] | None:
        """Render this static `__all__` declaration with `removed_names` pruned out."""

        if self.exported_names is None:
            return None
        multiline = (
            self.statement.end_lineno is not None
            and self.statement.end_lineno > self.statement.lineno
        )
        return _PrunedExportValueRenderer(
            module,
            removed_names,
            multiline=multiline,
        ).render_statement(self.statement, self.value)

    @cached_property
    def literal_references(self) -> tuple[PublicExportNameReference, ...] | None:
        """Validate the whole literal sequence before exposing any member sites."""
        if self._call_literal_references is not None:
            return self._call_literal_references
        if not isinstance(self.value, ast.List | ast.Tuple):
            return None
        references = []
        for element in self.value.elts:
            if not isinstance(element, ast.Constant):
                return None
            try:
                references.append(PublicExportNameReference(element))
            except ValueError:
                return None
        return tuple(references)

    @cached_property
    def exported_names(self) -> tuple[str, ...] | None:
        """Complete static set of exported names, if proven."""
        if self._call_exported_names is not None:
            return self._call_exported_names
        references = self.literal_references
        if references is None:
            return None
        return sorted_tuple({reference.name for reference in references})

    @staticmethod
    def export_targets(
        statement: ast.Assign | ast.AnnAssign,
    ) -> tuple[ast.Name, ...]:
        """The `__all__` name a module-scope assignment binds, if it binds it."""

        return tuple(
            target
            for target in single_name_targets(statement)
            if target.id == PYTHON_PUBLIC_EXPORT_ASSIGNMENT
        )

    @classmethod
    def from_module(
        cls,
        module: ast.Module,
    ) -> ModulePublicExportSourceAuthority | None:
        # A bare `__all__: T` declares no export list.
        declarations = tuple(
            cls(statement, target, supplied.value)
            for (target, statement), supplied in StatementValues.keyed(
                ((target, statement), statement)
                for statement in module.body
                if isinstance(statement, ast.Assign | ast.AnnAssign)
                for target in cls.export_targets(statement)
            ).supplied
        )
        if len(declarations) != 1:
            return None
        declaration = declarations[0]
        references = _module_scope_name_references(
            module,
            PYTHON_PUBLIC_EXPORT_ASSIGNMENT,
        )
        if references != (declaration.target,):
            return None
        resolved_call = _resolve_public_names_from_objects_call(
            module, declaration.value
        )
        if resolved_call is None:
            return declaration
        call_exported_names, call_literal_refs = resolved_call
        return cls(
            statement=declaration.statement,
            target=declaration.target,
            value=declaration.value,
            _call_exported_names=call_exported_names,
            _call_literal_references=call_literal_refs,
        )

    def name_references(self, name: str) -> tuple[PublicExportNameReference, ...]:
        references = self.literal_references
        if references is None:
            return ()
        return tuple(reference for reference in references if reference.name == name)


def module_public_export_contract(
    parsed_module: ParsedModule,
) -> CompactModulePublicExportContract:
    module = parsed_module.module
    if PYTHON_PUBLIC_EXPORT_ASSIGNMENT not in (
        LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(module.body)
    ):
        return CompactImplicitPublicExportContract()
    declaration = ModulePublicExportSourceAuthority.from_module(module)
    if declaration is None:
        return CompactUnresolvedPublicExportContract()
    return (
        CompactExplicitPublicExportContract.from_declaration(declaration)
        or CompactUnresolvedPublicExportContract()
    )


LazyExportTableEntry = declare_record('LazyExportTableEntry', [('value_node', 'ast.expr'), ('names', 'tuple[str, ...]'), ('is_tuple', 'bool')])


def _lazy_export_entry_removal_offsets(
    source: str,
    key_start: int,
    val_end: int,
) -> tuple[int, int]:
    """Return `(start, end)` offsets that cleanly delete an emptied `lazy_exports` dict entry."""

    line_start = source.rfind("\n", 0, key_start) + 1
    if not source[line_start:key_start].strip():
        nl = source.find("\n", val_end)
        tail = source[val_end:] if nl == -1 else source[val_end:nl]
        stripped_tail = tail.lstrip()
        after_comma = stripped_tail[1:] if stripped_tail.startswith(",") else stripped_tail
        if not after_comma.strip() or after_comma.lstrip().startswith("#"):
            return line_start, (len(source) if nl == -1 else nl + 1)
    idx = val_end
    while idx < len(source) and source[idx] in " \t":
        idx += 1
    if idx < len(source) and source[idx] == ",":
        idx += 1
        while idx < len(source) and source[idx] in " \t":
            idx += 1
        return key_start, idx
    back = key_start - 1
    while back >= 0 and source[back] in " \t":
        back -= 1
    if back >= 0 and source[back] == ",":
        return back, val_end
    return key_start, val_end


def _line_indent_at(source: str, offset: int) -> tuple[str, bool]:
    line_start = source.rfind("\n", 0, offset) + 1
    prefix = source[line_start:offset]
    if not prefix.strip():
        return prefix, True
    full_line_end = source.find("\n", line_start)
    line_text = source[line_start:] if full_line_end == -1 else source[line_start:full_line_end]
    indent = line_text[: len(line_text) - len(line_text.lstrip(" \t"))]
    return indent, False


@dataclass(frozen=True)
class LazyExportTableRewrite(ABC):
    """One `lazy_exports(..., {module: (names...)})` dict entry group affected by a symbol move."""

    source_key: ast.expr
    source_entry: LazyExportTableEntry
    remaining_source_names: tuple[str, ...]
    relocated_names: tuple[str, ...]

    @abstractmethod
    def span_replacements(
        self,
        source: str,
        *,
        destination_module_name: str,
        node_offsets: Callable[[ast.AST], tuple[int, int]],
    ) -> tuple[tuple[int, int, str], ...]:
        """Compute non-overlapping `(start, end, replacement)` tuples for this `lazy_exports` dict."""

        raise NotImplementedError


@dataclass(frozen=True)
class LazyExportTableInsertDestinationRewrite(LazyExportTableRewrite):
    """Insert a new destination module entry beside the updated source entry."""

    def span_replacements(
        self,
        source: str,
        *,
        destination_module_name: str,
        node_offsets: Callable[[ast.AST], tuple[int, int]],
    ) -> tuple[tuple[int, int, str], ...]:
        key_start, _ = node_offsets(self.source_key)
        val_start, val_end = node_offsets(self.source_entry.value_node)
        src_multiline = "\n" in source[val_start:val_end]
        double_quotes = key_start < len(source) and source[key_start] == '"'
        render_key = json.dumps if double_quotes else repr
        line_indent, key_on_own_line = _line_indent_at(source, key_start)
        dest_key_src = render_key(destination_module_name)
        dest_val_src = format_export_string_sequence(
            self.relocated_names,
            is_tuple=self.source_entry.is_tuple,
            multiline=src_multiline,
            indent=line_indent,
            double_quotes=double_quotes,
        )
        if not self.remaining_source_names:
            return ((key_start, val_end, f"{dest_key_src}: {dest_val_src}"),)
        new_src_val = format_export_string_sequence(
            self.remaining_source_names,
            is_tuple=self.source_entry.is_tuple,
            multiline=src_multiline,
            indent=line_indent,
            double_quotes=double_quotes,
        )
        separator = f",\n{line_indent}" if key_on_own_line else ", "
        return (
            (val_start, val_end, f"{new_src_val}{separator}{dest_key_src}: {dest_val_src}"),
        )


@dataclass(frozen=True)
class LazyExportTableMergeDestinationRewrite(LazyExportTableRewrite):
    """Merge relocated symbols into an existing destination module entry."""

    destination_entry: LazyExportTableEntry

    def span_replacements(
        self,
        source: str,
        *,
        destination_module_name: str,
        node_offsets: Callable[[ast.AST], tuple[int, int]],
    ) -> tuple[tuple[int, int, str], ...]:
        del destination_module_name
        key_start, _ = node_offsets(self.source_key)
        val_start, val_end = node_offsets(self.source_entry.value_node)
        src_multiline = "\n" in source[val_start:val_end]
        double_quotes = key_start < len(source) and source[key_start] == '"'
        line_indent, _ = _line_indent_at(source, key_start)
        if self.remaining_source_names:
            source_replacement = (
                val_start,
                val_end,
                format_export_string_sequence(
                    self.remaining_source_names,
                    is_tuple=self.source_entry.is_tuple,
                    multiline=src_multiline,
                    indent=line_indent,
                    double_quotes=double_quotes,
                ),
            )
        else:
            rm_start, rm_end = _lazy_export_entry_removal_offsets(
                source, key_start, val_end
            )
            source_replacement = (rm_start, rm_end, "")
        dest_val_start, dest_val_end = node_offsets(self.destination_entry.value_node)
        dest_slice = source[dest_val_start:dest_val_end]
        dest_multiline = "\n" in dest_slice
        dest_indent, _ = _line_indent_at(source, dest_val_start)
        dest_double_quotes = (
            '"' in dest_slice if ('"' in dest_slice or "'" in dest_slice) else double_quotes
        )
        merged_names = tuple(
            dict.fromkeys((*self.destination_entry.names, *self.relocated_names))
        )
        dest_replacement = (
            dest_val_start,
            dest_val_end,
            format_export_string_sequence(
                merged_names,
                is_tuple=self.destination_entry.is_tuple,
                multiline=dest_multiline,
                indent=dest_indent,
                double_quotes=dest_double_quotes,
            ),
        )
        return (source_replacement, dest_replacement)


def _lazy_exports_callee_probe(node: ast.expr) -> bool:
    matched = False
    match node:
        case ast.Name():
            matched = node.id == 'lazy_exports'
        case ast.Attribute():
            matched = node.attr == 'lazy_exports'
    return matched


class _DictLiteralCollector(_ShallowNodeVisitor):
    """Collect direct `ast.Dict` argument expressions without `isinstance` dispatch."""

    def __init__(self) -> None:
        self.dicts: list[ast.Dict] = []

    def visit_Dict(self, node: ast.Dict) -> None:
        self.dicts.append(node)


def _lazy_exports_dict_collector_fn(_target: ast.AST):
    dicts = AliasProperty[list[ast.Dict]]('_collector.dicts')
    _collector = _DictLiteralCollector()
    for _ast_node in iter_ast_preorder(_target):
        match _ast_node:
            case ast.Call() as node:
                if _lazy_exports_callee_probe(node.func):
                    for arg in node.args:
                        _collector.visit(arg)
                    for kw in node.keywords:
                        _collector.visit(kw.value)
    return dicts


def _decode_static_string_sequence(
    expr: ast.expr,
) -> LazyExportTableEntry | None:
    _decoder_is_tuple, _decoder_references, _decoder_valid = _string_sequence_decoder(expr)
    if not _decoder_valid:
        return None
    return LazyExportTableEntry(
        value_node=expr,
        names=tuple(ref.name for ref in _decoder_references),
        is_tuple=_decoder_is_tuple,
    )


def lazy_export_table_rewrites(
    module: ast.Module,
    *,
    source_module_name: str,
    destination_module_name: str,
    moved_names: frozenset[str],
) -> tuple[LazyExportTableRewrite, ...]:
    """Find `lazy_exports(...)` dict mappings referencing moved symbols from `source_module_name`."""

    if not moved_names or source_module_name == destination_module_name:
        return ()
    _collector_dicts = _lazy_exports_dict_collector_fn(module)
    rewrites: list[LazyExportTableRewrite] = []
    for mapping in _collector_dicts:
        entries_by_module: dict[str, tuple[ast.expr, LazyExportTableEntry]] = {}
        for key_node, val_node in zip(mapping.keys, mapping.values, strict=True):
            if key_node is None:
                continue
            key_ref = _string_constant_decoder(key_node)
            if key_ref is None:
                continue
            entry = _decode_static_string_sequence(val_node)
            if entry is None:
                continue
            entries_by_module[key_ref.name] = (key_node, entry)
        source_pair = entries_by_module.get(source_module_name)
        if source_pair is None:
            continue
        src_key, src_entry = source_pair
        relocated = tuple(name for name in src_entry.names if name in moved_names)
        if not relocated:
            continue
        remaining = tuple(name for name in src_entry.names if name not in moved_names)
        dest_pair = entries_by_module.get(destination_module_name)
        if dest_pair is not None:
            rewrites.append(
                LazyExportTableMergeDestinationRewrite(
                    source_key=src_key,
                    source_entry=src_entry,
                    remaining_source_names=remaining,
                    relocated_names=relocated,
                    destination_entry=dest_pair[1],
                )
            )
        else:
            rewrites.append(
                LazyExportTableInsertDestinationRewrite(
                    source_key=src_key,
                    source_entry=src_entry,
                    remaining_source_names=remaining,
                    relocated_names=relocated,
                )
            )
    return tuple(rewrites)
