"""Module and symbol import redirect planning for module moves."""
from __future__ import annotations
from metaclass_registry import AutoRegisterMeta
import ast
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import ClassVar, cast
from nominal_refactor_advisor.ast_field_decoders import alias_names
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, SharedRegistryRootBase
from nominal_refactor_advisor.class_creation_store import FunctionNode
from nominal_refactor_advisor.class_index import module_import_aliases, nominal_reference_root
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import import_from_source_source, ImportLayout, ModuleImportInsertionPoint, ModuleImportMutation
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpan, SourceTextSpanReplacement, TextFileEdit
from nominal_refactor_advisor.foreign_family import AssignStatement, LoopIteration, _SequenceDisplay, ast_within
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, ImportFromModuleName
from nominal_refactor_advisor.module_node_index import ModuleImportStatements, ModuleNodeIndex, ScopedImportBindings
from nominal_refactor_advisor.public_exports import CompactModulePublicExportContract, module_public_export_contract
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.module_consumer_files import ModuleConsumerFiles
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME
from nominal_refactor_advisor.source_index import SourceFileDigest
from nominal_refactor_advisor.value_expression import LexicalValueReference
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from dataclasses import KW_ONLY

@dataclass(frozen=True)
class FilesReachingModule:
    context: CodemodSelectorContext
    module_name: str
    def __iter__(self) -> Iterator[tuple[SourceFileDigest, ParsedModule]]: yield from ModuleConsumerFiles.in_context(self.context).matching_files(self.module_name)

@dataclass(frozen=True)
class ModuleNameRedirect:
    source_path: str
    destinations: Mapping[str, str]
    destination_names: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    allowed_source_module_observers: tuple[str, ...] = field(default=(), kw_only=True)
    def _remapped_alias(self, alias: ast.alias) -> ast.alias: return alias if (target_name := self.destination_names.get(alias.name, alias.name)) == alias.name else ast.alias(name=target_name, asname=None if (bound_name := (alias.asname or alias.name)) == target_name else bound_name)
    whole_module_home = ConstantProperty(None)
    def _validate_consumer_edits(self, context: CodemodSelectorContext, *, excluded_paths: frozenset[str]) -> None:
        if self.whole_module_home is not None and self.allowed_source_module_observers: raise ValueError('allow_source_module_observers cannot be used when the source module is removed whole')
    def consumer_edits(self, context: CodemodSelectorContext, *, excluded_paths: frozenset[str]) -> tuple[NominalSourceEdit, ...]:
        self._validate_consumer_edits(context, excluded_paths=excluded_paths)
        import_graph = context.module_import_graph
        source_module_name = self.source_module_name(import_graph)
        moved_names = frozenset(self.destinations)
        star_exported = _StarExportedNames.of(module_public_export_contract(context.parsed_module_for_source_path(self.source_path)), tuple(sorted(moved_names)))
        edits: list[NominalSourceEdit] = []
        for source_file, parsed in FilesReachingModule(context, source_module_name):
            if (consumer_path := source_file.file_path) in excluded_paths: continue
            module = parsed.module
            identity = source_file.module_path_identity
            sorted_block = self._sorted_block_import_ids(context.sources_by_file_path[consumer_path], consumer_path, parsed)
            sorted_moved_statements: list[tuple[ModuleImportScope, ast.ImportFrom]] = []
            for scope in ModuleImportScope:
                for statement in scope.import_statements(module):
                    if not isinstance(statement, ast.ImportFrom) or identity.resolve_import_from_module(imported_module=statement.module, level=statement.level) != source_module_name: continue
                    edits.extend(self._owner_imports(import_graph, consumer_path, scope, tuple((ast.alias(name=name, asname=name) for alias in statement.names if alias.name == '*' for name in star_exported.required(consumer_path)))))
                    if self.whole_module_home is not None and any((alias.name == '*' for alias in statement.names)):
                        edits.append(ModuleImportMutation.remove_names(file_path=consumer_path, module_name=ImportFromModuleName.from_node(statement).source, names=('*',), scope=scope))
                    if (statement.lineno, statement.col_offset) in sorted_block: sorted_moved_statements.append((scope, statement))
            if sorted_moved_statements:
                prunable_bound_names = self._prunable_unused_consumer_names(context, parsed, consumer_path, frozenset((alias.asname or alias.name for _scope, statement in sorted_moved_statements for alias in statement.names if alias.name != '*' and alias.name in self.destinations)))
                for scope, statement in sorted_moved_statements: edits.extend(self._sorted_owner_imports(import_graph, consumer_path, scope, statement, prunable_bound_names=prunable_bound_names))
            if (retargets := _SourceModuleAliasRetargets.of(parsed, source_module_name=source_module_name, owners=_RedirectOwners(self, import_graph))).aliases:
                edits.extend(retargets.rewrite(consumer_path, context.sources_by_file_path[consumer_path]))
            if (module_reads := _SourceModuleObjectReads.of(parsed, identity, source_module_name=source_module_name, moved_names=moved_names, file_path=consumer_path, retargeted=retargets.bindings, source_removed=self.whole_module_home is not None, selector_context=context, allowed_source_module_observers=self.allowed_source_module_observers)).names:
                edits.extend(self._owner_imports(import_graph, consumer_path, ModuleImportScope.RUNTIME, tuple((ast.alias(name=name) for name in module_reads.names))))
            module_objects: list[tuple[ast.expr, str, str]] = []
            for __node, access in module_reads.accesses:
                if (module_name := import_graph.module_name_for_file_path(access.target_path(self, consumer_path))) is None:
                    raise ValueError(f'{consumer_path!r} reaches {access.member_name!r} through {access.accessor!r} in a module outside the index')
                package, _, _binding = module_name.rpartition('.')
                if _binding in module_reads.bound_names: raise ValueError(f'{consumer_path!r} already binds {_binding!r}, which its {access.accessor!r} of {access.member_name!r} would be redirected to')
                module_objects.append((__node, _binding, f'from {package} import {_binding}\n' if package else f'import {_binding}\n'))
            module_objects = tuple(module_objects)
            edits.extend((ModuleImportMutation.from_source(file_path=consumer_path, import_source=import_source) for import_source in sorted({source for _node, _name, source in module_objects})))
            if module_reads.reads or module_objects: edits.append(module_reads.rewrite(context.sources_by_file_path[consumer_path], tuple(((node, name) for node, name, _source in module_objects))))
            edits.extend((ModuleImportMutation.remove_bound_names(file_path=consumer_path, names=(binding,), scope=scope) for binding, scope in module_reads.unread_bindings))
            if (run_only := _RunOnlyImports.of(parsed, consumer_path, source_module_name, retargeted_aliases=retargets.alias_positions)).statements:
                edits.extend(self.run_import_edits(import_graph, run_only, source_module_name, context.sources_by_file_path[consumer_path]))
            scope_by_statement = {id(_statement): _scope_2 for _scope_2 in ModuleImportScope for _statement in _scope_2.import_statements(parsed.module)}
            replacements: list[tuple[ast.ImportFrom, str]] = []
            _geometry = SourceTextGeometry(parsed.source)
            for _statement in parsed.fact(ModuleImportStatements).import_froms:
                if identity.resolve_import_from_module(imported_module=_statement.module, level=_statement.level) != source_module_name or not (moved := tuple((_alias for _alias in _statement.names if _alias.name in self.destinations))):
                    continue
                if any((_alias.name == '*' for _alias in _statement.names)): raise ValueError(f'{consumer_path!r}:{_statement.lineno} star-imports locally')
                if (_statement.lineno, _statement.col_offset) in sorted_block: continue
                kept = tuple((_alias for _alias in _statement.names if _alias.name not in self.destinations))
                _scope_2 = scope_by_statement.get(id(_statement), ModuleImportScope.RUNTIME)
                if (intact_destination := self._intact_import_destination(_statement)) is not None:
                    _module_name = _scope_2.required_module_reference(import_graph, importing_file_path=consumer_path, imported_file_path=intact_destination, imported_name=_statement.names[0].name)
                    _start, _end = _geometry.required_node_offsets(_statement)
                    tokens = _geometry.tokens_in_span(SourceTextSpan(_start, _end))
                    import_index = next((index for index, token in enumerate(tokens) if token.string == 'import'))
                    replacements.append((_statement, _geometry.source_with_replacements_in_span(_start, _end, (SourceTextSpanReplacement.from_offsets(start_offset=_geometry.token_position_offset(tokens[1].start), end_offset=_geometry.token_position_offset(tokens[import_index - 1].end), replacement_source=_module_name),))))
                    continue
                lines = [import_from_source_source(_f_module_name=_scope_2.required_module_reference(import_graph, importing_file_path=consumer_path, imported_file_path=destination_path, imported_name=owned[0].name), _f_aliases=owned, _f_layout=ImportLayout.of(_statement, consumer_path)).strip() for destination_path in sorted({self.destinations[_alias.name] for _alias in moved}) for owned in (tuple((self._remapped_alias(_alias) for _alias in moved if self.destinations[_alias.name] == destination_path)),)]
                if kept: lines.append(import_from_source_source(_f_module_name=ImportFromModuleName.from_node(_statement).source, _f_aliases=kept, _f_layout=ImportLayout.of(_statement, consumer_path)).strip())
                replacements.append((_statement, '\n'.join(lines).replace('\n', '\n' + ' ' * _statement.col_offset)))
            local_imports = tuple(replacements)
            edits.extend(self.import_string_edits(context, consumer_path))
            if local_imports:
                geometry = SourceTextGeometry(context.sources_by_file_path[consumer_path])
                edits.append(geometry.nominal_edit(file_path=consumer_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement) for statement, replacement in local_imports for start, end in (geometry.required_node_offsets(statement),)))))
        return tuple(edits)
    def run_import_edits(self, import_graph: SourceModuleImportGraph, run_only: _RunOnlyImports, source_module_name: str, source: str) -> tuple[NominalSourceEdit, ...]: return ()
    def _intact_import_destination(self, statement: ast.ImportFrom) -> str | None: return None if len((destinations := {self.destinations.get(alias.name) for alias in statement.names})) != 1 or any((self._remapped_alias(alias) is not alias for alias in statement.names)) else next(iter(destinations))
    def _sorted_block_import_ids(self, source: str, file_path: str, parsed: ParsedModule) -> frozenset[tuple[int, int]]:
        intact_imports = frozenset(((statement.lineno, statement.col_offset) for statement in parsed.fact(ModuleImportStatements).import_froms if self._intact_import_destination(statement) is not None))
        return frozenset(((statement.lineno, statement.col_offset) for statement in (*ModuleImportInsertionPoint(source, file_path, module_node=parsed.module).leading_import_statements, *(statement for scope in ModuleImportScope if scope.is_guarded for statement in scope.import_statements(parsed.module))))) - intact_imports
    @staticmethod
    def _prunable_unused_consumer_names(context: CodemodSelectorContext, parsed: ParsedModule, consumer_path: str, moved_bound_names: frozenset[str]) -> frozenset[str]:
        if not moved_bound_names or PurePosixPath(consumer_path).name == PACKAGE_INIT_FILE_NAME or (consumer_module_name := (import_graph := context.module_import_graph).module_name_for_file_path(consumer_path)) is None:
            return frozenset()
        consumer_table = ModuleSymbolTable(file_path=consumer_path, source=parsed.source, module=parsed.module)
        if not (candidate_names := (moved_bound_names - (consumer_table.explicit_reexport_bound_names | consumer_table.declared_names | frozenset(context.execution_snapshot().names_imported_from_module(consumer_path, consumer_module_name)) | _noqa_f401_bound_names(consumer_table)))):
            return frozenset()
        referenced_names = consumer_table.referenced_names_excluding((), candidate_names)
        prunable: set[str] = {name for name in candidate_names - referenced_names if len((bindings := consumer_table.import_bindings_by_name.get(name, ()))) == 1 and bindings[0].can_prune_unused_binding(import_graph, file_path=consumer_path, bound_name=name, binding_count=1)}
        return frozenset(prunable)
    def _sorted_owner_imports(self, import_graph: SourceModuleImportGraph, consumer_path: str, scope: ModuleImportScope, statement: ast.ImportFrom, *, prunable_bound_names: frozenset[str]=frozenset()) -> tuple[ModuleImportMutation, ...]:
        if not (moved := tuple((alias for alias in statement.names if alias.name != '*' and alias.name in self.destinations))): return ()
        kept_moved = tuple((alias for alias in moved if (alias.asname or alias.name) not in prunable_bound_names))
        return (ModuleImportMutation.remove_names(file_path=consumer_path, module_name=ImportFromModuleName.from_node(statement).source, names=(alias.name for alias in moved), scope=scope), *(self._owner_imports(import_graph, consumer_path, scope, kept_moved, layout=ImportLayout.of(statement, consumer_path)) if kept_moved else ()))
    def _import_string_replacements(self, import_graph: SourceModuleImportGraph, parsed: ParsedModule, source_module_name: str) -> tuple[SourceTextSpanReplacement, ...]:
        if source_module_name not in (source := parsed.source) or not (matches := tuple(re.compile(f'\\bfrom\\s+{re.escape(source_module_name)}\\s+import\\b').finditer(source))): return ()
        if (real_import_starts := {(statement.lineno, statement.col_offset) for statement in parsed.fact(ModuleImportStatements).import_froms if statement.level == 0 and statement.module == source_module_name}):
            line_offsets = [0]
            offset = 0
            for line in source.splitlines(keepends=True):
                offset += len(line)
                line_offsets.append(offset)
            real_byte_starts = {line_offsets[lineno - 1] + col_offset for lineno, col_offset in real_import_starts if 1 <= lineno <= len(line_offsets) - 1}
            if all((match.start() in real_byte_starts for match in matches)): return ()
        geometry = SourceTextGeometry(source)
        embedded = _EmbeddedImportFrom(source_module_name)
        replacements: list[SourceTextSpanReplacement] = []
        for node in parsed.fact(ModuleNodeIndex).string_constants:
            if (statement := single_import_from_text_of(str(node.value))) is None or statement.level or statement.module != source_module_name:
                replacements.extend(self._embedded_import_replacements(import_graph, geometry, node, embedded))
                continue
            if not (moved := tuple((alias for alias in statement.names if alias.name in self.destinations))): continue
            kept = tuple((alias for alias in statement.names if alias.name not in self.destinations))
            lines = [import_from_source_source(_f_module_name=import_graph.required_module_name_for_file_path(destination_path), _f_aliases=tuple((alias for alias in moved if self.destinations[alias.name] == destination_path)), _f_layout=ImportLayout.in_string()).strip() for destination_path in sorted({self.destinations[alias.name] for alias in moved})]
            if kept: lines.append(import_from_source_source(_f_module_name=source_module_name, _f_aliases=kept, _f_layout=ImportLayout.in_string()).strip())
            start, end = geometry.required_node_offsets(node)
            quote = source[start]
            text = '\n'.join(lines)
            replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=repr(text) if quote not in '"\'' or quote in text or '\n' in text else f'{quote}{text}{quote}'))
        return tuple(replacements)
    def source_module_name(self, import_graph: SourceModuleImportGraph) -> str:
        if (source_module_name := import_graph.module_name_for_file_path(self.source_path)) is None: raise ValueError(f'Source module identity is unavailable for {self.source_path!r}')
        return source_module_name
    def import_string_edits(self, context: CodemodSelectorContext, file_path: str) -> tuple[NominalSourceEdit, ...]:
        import_graph = context.module_import_graph
        return () if not (replacements := self._import_string_replacements(import_graph, context.parsed_module_for_source_path(file_path), self.source_module_name(import_graph))) else (SourceTextGeometry(context.sources_by_file_path[file_path]).nominal_edit(file_path=file_path, replacements=replacements),)
    def moved_text(self, import_graph: SourceModuleImportGraph, text: str) -> str:
        source_module_name = self.source_module_name(import_graph)
        return TextFileEdit.applied(text, sorted(((replacement.start_offset, replacement.end_offset, replacement.replacement_source) for replacement in self._import_string_replacements(import_graph, ParsedModule(path=Path(self.source_path), module_name=source_module_name, module=ast.parse(text), source=text), source_module_name))))
    def _embedded_import_replacements(self, import_graph: SourceModuleImportGraph, geometry: SourceTextGeometry, node: ast.Constant, embedded: _EmbeddedImportFrom) -> tuple[SourceTextSpanReplacement, ...]:
        if (offsets := geometry.node_offsets(node)) is None: return ()
        start, end = offsets
        replacements: list[SourceTextSpanReplacement] = []
        for match in embedded.matches(geometry.source[start:end]):
            names = embedded.names(match)
            if not any((name in self.destinations for name in names)): continue
            by_owner: dict[str, list[str]] = {}
            for name in names: by_owner.setdefault(import_graph.required_module_name_for_file_path(self.destinations[name]) if name in self.destinations else embedded.module_name, []).append(name)
            replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=start + match.start(), end_offset=start + match.end(), replacement_source='; '.join((f"from {owner} import {', '.join(owned)}" for owner, owned in by_owner.items()))))
        return tuple(replacements)
    def name_reader_paths(self, name: str) -> frozenset[str]: return frozenset()
    def binding_reader_paths(self, name: str) -> frozenset[str]: return frozenset()
    def patched_reader_path(self, name: str, file_path: str) -> str:
        match tuple(self.name_reader_paths(name)):
            case (reader_path,):
                return reader_path
            case _:
                raise ValueError(f'{file_path!r} patches {name!r} on the source module, whose readers the move spreads across owners')
    def _owner_imports(self, import_graph: SourceModuleImportGraph, consumer_path: str, scope: ModuleImportScope, aliases: tuple[ast.alias, ...], layout: ImportLayout | None=None) -> Iterator[ModuleImportMutation]:
        for destination_path in sorted({self.destinations[alias.name] for alias in aliases}):
            owned = tuple((self._remapped_alias(alias) for alias in aliases if self.destinations[alias.name] == destination_path))
            yield ModuleImportMutation.from_source(file_path=consumer_path, import_source=import_from_source_source(_f_module_name=scope.required_module_reference(import_graph, importing_file_path=consumer_path, imported_file_path=destination_path, imported_name=owned[0].name), _f_aliases=owned, _f_layout=layout or ImportLayout.fitted(consumer_path)), scope=scope)
_WHOLE_MODULE_OBJECT_DUNDERS: frozenset[str] = frozenset(('__name__', '__doc__', '__package__', '__spec__', '__loader__', '__cached__', '__file__', '__all__', '__annotations__', '__dict__'))

@dataclass(frozen=True)
class RelocationNameRedirect(ModuleNameRedirect):
    reader_path: str
    reader_bindings: frozenset[str] = frozenset()
    home: str | None = None
    whole_module_home = AliasProperty[str | None]('home')
    def name_reader_paths(self, name: str) -> frozenset[str]: return frozenset((self.reader_path,))
    def binding_reader_paths(self, name: str) -> frozenset[str]: return frozenset((self.reader_path,)) if name in self.reader_bindings or (self.home is not None and name in _WHOLE_MODULE_OBJECT_DUNDERS) else frozenset()
    def run_import_edits(self, import_graph: SourceModuleImportGraph, run_only: _RunOnlyImports, source_module_name: str, source: str) -> tuple[NominalSourceEdit, ...]:
        if (reader := import_graph.module_name_for_file_path(self.reader_path)) is None: raise ValueError(f'Destination module identity is unavailable for {self.reader_path!r}')
        runs = self.run_module_names(source_module_name, reader)
        if not run_only.package_head_change_safe(source_module_name.partition('.')[0], reader.partition('.')[0], keeps_source_head=source_module_name in runs):
            raise ValueError(f'{run_only.file_path!r}:{run_only.statements[0].lineno} imports {source_module_name!r} to run it, and {reader!r} binds another package head')
        return (run_only.edit(source, source_module_name, runs),)
    def run_module_names(self, source_module: str, reader: str) -> tuple[str, ...]: return (source_module, reader)
@dataclass(frozen=True)
class InertRelocationNameRedirect(RelocationNameRedirect):
    def run_import_edits(self, import_graph, run_only, source_module_name, source): return ()
@dataclass(frozen=True)
class WholeModuleNameRedirect(RelocationNameRedirect):
    def run_module_names(self, source_module, reader): return (reader,)

@ScanCache.cached
def _reads_dotted_path(module: ast.Module, module_name: str) -> bool:
    parts = tuple(module_name.split('.'))
    return any(((reference := LexicalValueReference.from_expression(node)) is not None and reference.parts == parts for node in ast.walk(module) if isinstance(node, ast.Attribute)))

def _load_context_probe(_root):
    _s_is_load = False
    if isinstance(_root, ast.Load): _s_is_load = True
    return _s_is_load

def _package_head_conflict_probe(_root: ast.AST, old_head: str, new_head: str, *, keeps_source_head: bool):
    has_conflict = False
    def _visit_named_declaration(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        nonlocal has_conflict
        if node.name == new_head: has_conflict = True
        visit_children(node, _visit)
    def _visit(_node: ast.AST) -> None:
        nonlocal has_conflict
        match _node:
            case ast.Name():
                if _node.id == new_head:
                    has_conflict = True
                    return
                if not keeps_source_head and _node.id == old_head and _load_context_probe(_node.ctx): has_conflict = True
            case ast.arg():
                if _node.arg == new_head: has_conflict = True
                visit_children(_node, _visit)
            case ast.ExceptHandler():
                if _node.name == new_head: has_conflict = True
                visit_children(_node, _visit)
            case ast.ImportFrom():
                if any(((alias.asname or alias.name) == new_head for alias in _node.names)): has_conflict = True
            case ast.Import():
                for alias in _node.names:
                    if alias.asname == new_head and alias.name != new_head: has_conflict = True
            case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef(): _visit_named_declaration(_node)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return has_conflict

def _noqa_only_suffix(trailing: str) -> str:
    if not (stripped := trailing.lstrip()).startswith('#'): return ''
    if not (body := stripped[1:].lstrip()).lower().startswith('noqa'): return ''
    next_hash = body.find('#')
    return f'{trailing[:len(trailing) - len(stripped)]}# {(body if next_hash == -1 else body[:next_hash].rstrip())}'

@dataclass(frozen=True)
class _RunOnlyImports:
    file_path: str
    statements: tuple[ast.Import, ...]
    module: ast.Module
    @classmethod
    def of(cls, parsed: ParsedModule, file_path: str, module_name: str, *, retargeted_aliases: frozenset[tuple[int, int]]=frozenset()) -> _RunOnlyImports:
        statements = tuple((statement for statement in parsed.fact(ModuleImportStatements).plain_imports if any((not alias_names(alias) and alias.name == module_name and ((alias.lineno, alias.col_offset) not in retargeted_aliases) for alias in statement.names))))
        return cls(file_path, (), parsed.module) if not statements or _reads_dotted_path(parsed.module, module_name) else cls(file_path, statements, parsed.module)
    def package_head_change_safe(self, old_head: str, new_head: str, *, keeps_source_head: bool) -> bool: return True if old_head == new_head else not _package_head_conflict_probe(self.module, old_head, new_head, keeps_source_head=keeps_source_head)
    def edit(self, source: str, module_name: str, runs: tuple[str, ...]) -> NominalSourceEdit:
        geometry = SourceTextGeometry(source)
        replacements: list[SourceTextSpanReplacement] = []
        for statement in self.statements:
            if not (names := tuple(dict.fromkeys((name for alias in statement.names for name in (runs if not alias_names(alias) and alias.name == module_name else (ast.unparse(alias),)))))):
                raise ValueError(f'{self.file_path!r}:{statement.lineno} imports {module_name!r} only to run it, and it runs nothing now')
            if names == tuple((ast.unparse(alias) for alias in statement.names)): continue
            start, end = geometry.required_node_offsets(statement)
            line_end = source.find('\n', end)
            end_with_trailing = len(source) if line_end == -1 else line_end
            trailing = source[end:end_with_trailing]
            extra_suffix = _noqa_only_suffix(trailing)
            comment_anchor = module_name if module_name in names else names[-1]
            rendered_lines = tuple((f'import {name}{(trailing if name == comment_anchor else extra_suffix)}' for name in names))
            replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end_with_trailing, replacement_source=f"\n{' ' * statement.col_offset}".join(rendered_lines)))
        return geometry.nominal_edit(file_path=self.file_path, replacements=tuple(replacements))

@dataclass(frozen=True)
class _StarExportedNames:
    names: tuple[str, ...]
    unresolved: tuple[str, ...]
    @classmethod
    def of(cls, contract: CompactModulePublicExportContract, moved_symbol_names: tuple[str, ...]) -> _StarExportedNames:
        exposures = tuple(((name, contract.exposure_for(name)) for name in moved_symbol_names))
        return cls(names=tuple((name for name, exposure in exposures if exposure.proves_public_exposure)), unresolved=tuple((name for name, exposure in exposures if exposure.introduces_uncertainty)))
    def required(self, file_path: str) -> tuple[str, ...]:
        if self.unresolved: raise ValueError(f'{file_path!r} star-imports the source, whose export contract does not decide {self.unresolved!r}')
        return self.names
@dataclass(frozen=True)
class _EmbeddedImportFrom:
    module_name: str
    def matches(self, text): return re.finditer(f'from[ \\t]+{re.escape(self.module_name)}[ \\t]+import[ \\t]+(\\w+(?:[ \\t]*,[ \\t]*\\w+)*)', text)
    @staticmethod
    def names(match): return [name.strip() for name in match.group(1).split(',')]

def single_import_from_text_of(text: str) -> ast.ImportFrom | None:
    if 'import' not in text: return None
    try: parsed = ast.parse(text)
    except SyntaxError: return None
    return None if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.ImportFrom) else parsed.body[0]

@dataclass(frozen=True)
class _NamedModuleMemberAccess(SharedRegistryRootBase, ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_NamedModuleMemberAccess]]] = {}
    _registry_root = True
    accessor: str
    member_name: str
    ACCESSORS: ClassVar[frozenset[str]] = frozenset()
    @classmethod
    def of(cls, module_object: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> _NamedModuleMemberAccess | None:
        if not (isinstance((call := parents.get(module_object)), ast.Call) and len(call.args) >= 2 and (call.args[0] is module_object) and isinstance((member := call.args[1]), ast.Constant) and isinstance(member.value, str)):
            return None
        accessor = ast.unparse(call.func)
        return next((member_type(accessor=accessor, member_name=member.value) for member_type in cls.__registry__.values() if accessor in member_type.ACCESSORS), None)
    @abstractmethod
    def target_path(self, redirect: ModuleNameRedirect, file_path: str) -> str: raise NotImplementedError
    @abstractmethod
    def reached_paths(self, redirect: ModuleNameRedirect) -> frozenset[str]: raise NotImplementedError

@dataclass(frozen=True)
class _NamedModuleMemberRead(_NamedModuleMemberAccess):
    ACCESSORS: ClassVar[frozenset[str]] = frozenset(('getattr', 'hasattr'))
    def target_path(self, redirect: ModuleNameRedirect, file_path: str) -> str: return redirect.destinations[self.member_name]
    def reached_paths(self, redirect: ModuleNameRedirect) -> frozenset[str]: return frozenset((redirect.destinations[self.member_name],))

@dataclass(frozen=True)
class _NamedModuleMemberPatch(_NamedModuleMemberAccess):
    ACCESSORS: ClassVar[frozenset[str]] = frozenset(('setattr', 'delattr', 'monkeypatch.setattr', 'monkeypatch.delattr', 'patch.object', 'mock.patch.object', 'unittest.mock.patch.object'))
    def target_path(self, redirect: ModuleNameRedirect, file_path: str) -> str: return redirect.patched_reader_path(self.member_name, file_path)
    def reached_paths(self, redirect: ModuleNameRedirect) -> frozenset[str]: return redirect.name_reader_paths(self.member_name)

@dataclass(frozen=True)
class _RedirectOwners(ABC):
    redirect: ModuleNameRedirect
    import_graph: SourceModuleImportGraph
    def attribute_owners(self, name): return frozenset() if name not in self.redirect.destinations else self._modules((self.redirect.destinations[name],))
    whole_module_home = AliasProperty[str | None]('redirect.whole_module_home')
    def attribute_readers(self, name): return self.attribute_owners(name) | self._modules(self.redirect.binding_reader_paths(name))
    def access_owners(self, access): return frozenset() if access.member_name not in self.redirect.destinations else self._modules(access.reached_paths(self.redirect))
    def access_readers(self, access): return owners if (owners := self.access_owners(access)) else self._modules(self.redirect.binding_reader_paths(access.member_name)) if self.redirect.whole_module_home is not None and access.member_name in _WHOLE_MODULE_OBJECT_DUNDERS else frozenset()
    def _modules(self, paths): return frozenset() if None in (modules := frozenset((self.import_graph.module_name_for_file_path(path) for path in paths))) else cast(frozenset[str], modules)

    def whole_module_readers(self) -> frozenset[str]: return frozenset() if (home := self.whole_module_home) is None else frozenset((home,))
@dataclass(frozen=True)
class _DestinationOwners(ABC):
    whole_module_home = ConstantProperty(None)
    module_name: str
    names: frozenset[str]
    def attribute_owners(self, name): return frozenset((self.module_name,)) if name in self.names else frozenset()
    def access_owners(self, access): return frozenset()

    def access_readers(self, access: _NamedModuleMemberAccess) -> frozenset[str]: return self.access_owners(access)

    def whole_module_readers(self) -> frozenset[str]: return frozenset() if (home := self.whole_module_home) is None else frozenset((home,))

    def attribute_readers(self, name: str) -> frozenset[str]: return self.attribute_owners(name)
@dataclass(frozen=True)
class _ModuleObjectBinding(ABC):
    alias: ast.alias
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_follows: object = None
    _fn_replacements: object = None
    _fn_mutations: object = None
    @property
    def binding(self): return self.alias.asname or self.alias.name
    def follows(self, owner, owners): return self._fn_follows(owner, owners) if self._fn_follows is not None else True
    def replacements(self, geometry, owner): return self._fn_replacements(self, geometry, owner) if self._fn_replacements is not None else ()
    def mutations(self, file_path, owner): return self._fn_mutations(self, file_path, owner) if self._fn_mutations is not None else ()

@dataclass(frozen=True)
class _ImportedModuleAlias(_ModuleObjectBinding):
    @classmethod
    def for_source(cls, alias: ast.alias, source_module_name: str) -> _ImportedModuleAlias | None: return None if alias.name != source_module_name or (not alias_names(alias) and '.' in alias.name) else cls(alias)
    def replacements(self, geometry: SourceTextGeometry, owner: str) -> tuple[SourceTextSpanReplacement, ...]:
        start, end = geometry.required_node_offsets(self.alias)
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=f'{owner} as {self.binding}'),)

def _FromImportedModule(alias, statement: ast.ImportFrom, _state: tuple[object, ...] = (), _fn_replacements: object = None, _fn_mutations: object = None) -> _ModuleObjectBinding: return _ModuleObjectBinding(alias=alias, _state=(statement, _state, _fn_replacements, _fn_mutations), _fn_follows=lambda owner, owners: owner == owners.whole_module_home, _fn_replacements=lambda self, geometry, owner: self._state[2](geometry, owner), _fn_mutations=lambda self, file_path, owner: self._state[3](self, file_path, owner))
def __fromimportedmoduleamong_mutations(self, file_path, owner): return (ModuleImportMutation.remove_names(file_path=file_path, module_name=self.statement.module or '', names=(self.alias.name,), scope=self._state[0], rationale='The module it names moved.'), ModuleImportMutation.from_source(file_path=file_path, import_source=_from_import(owner, self.binding) + '\n', scope=self._state[0], rationale='The module moved here whole.'))
def _FromImportedModuleAmong(alias, statement, scope: ModuleImportScope) -> _ModuleObjectBinding: return _FromImportedModule(alias=alias, statement=statement, _state=(scope,), _fn_replacements=lambda geometry, owner: (), _fn_mutations=__fromimportedmoduleamong_mutations)

def _from_import(owner: str, binding: str) -> str:
    package, _, leaf = owner.rpartition('.')
    return f"from {package} import {(leaf if leaf == binding else f'{leaf} as {binding}')}"

def _module_import_scope(index: ModuleNodeIndex, statement: ast.ImportFrom) -> ModuleImportScope | None:
    root: ast.AST = statement
    while (parent := index.parents.get(root)) is not None:
        root = parent
    return None if not isinstance(root, ast.Module) else next((scope for scope in ModuleImportScope if any((own is statement for own in scope.import_statements(root)))), None)

@dataclass(frozen=True)
class _SourceModuleAliasRetargets:
    aliases: tuple[tuple[_ModuleObjectBinding, str], ...]
    @property
    def bindings(self) -> frozenset[str]: return frozenset((binding.binding for binding, _owner in self.aliases))
    @property
    def alias_positions(self) -> frozenset[tuple[int, int]]: return frozenset(((binding.alias.lineno, binding.alias.col_offset) for binding, _owner in self.aliases))
    @classmethod
    def of(cls, parsed: ParsedModule, *, source_module_name: str, owners: _RedirectOwners | _DestinationOwners) -> _SourceModuleAliasRetargets:
        package, _, leaf = source_module_name.rpartition('.')
        if not any((isinstance(node, ast.Import) and any((_ImportedModuleAlias.for_source(alias, source_module_name) is not None for alias in node.names)) or (isinstance(node, ast.ImportFrom) and package and (not node.level) and (node.module == package) and any((alias.name == leaf for alias in node.names))) for node in parsed.fact(ModuleImportStatements).imports)):
            return cls(())
        index = parsed.fact(ModuleNodeIndex)
        candidates: tuple[_ModuleObjectBinding, ...] = (*(binding for node in index.imports if isinstance(node, ast.Import) for alias in node.names if (binding := _ImportedModuleAlias.for_source(alias, source_module_name)) is not None), *(_FromImportedModule(node.names[0], node) for node in index.imports if isinstance(node, ast.ImportFrom) and package and (not node.level) and (node.module == package) and (len(node.names) == 1) and (node.names[0].name == leaf)), *(_FromImportedModuleAmong(alias, node, scope) for node in index.imports if isinstance(node, ast.ImportFrom) and package and (not node.level) and (node.module == package) and (len(node.names) > 1) and ((scope := _module_import_scope(index, node)) is not None) for alias in node.names if alias.name == leaf))
        return cls(()) if not candidates else cls(tuple(((candidate, owner) for candidate in candidates if index.bindings_in(candidate.binding, (binding_scope := index.scope_of(candidate.alias))) == 1 for owner in cls._sole_owner(index, candidate.binding, binding_scope, owners) if candidate.follows(owner, owners))))
    @staticmethod
    def _sole_owner(index: ModuleNodeIndex, binding: str, scope: ast.AST | None, owners: _RedirectOwners | _DestinationOwners) -> tuple[str, ...]:
        owned: list[frozenset[str]] = []
        readable: list[frozenset[str]] = []
        if not (uses := tuple(index.uses_of(binding, scope))): return () if (home := owners.whole_module_home) is None else (home,)
        for node in uses:
            if isinstance((parent := index.parents.get(node)), ast.Attribute) and parent.value is node:
                owned.append(owners.attribute_owners(parent.attr))
                readable.append(owners.attribute_readers(parent.attr))
            elif (access := _NamedModuleMemberAccess.of(node, index.parents)):
                owned.append(owners.access_owners(access))
                readable.append(owners.access_readers(access))
            elif (whole := owners.whole_module_readers()): readable.append(whole)
            else: return ()
        for reached in (owned, readable):
            if len((common := (frozenset.intersection(*reached) if reached else frozenset()))) == 1: return tuple(common)
        return ()
    def localized_edits(self, parsed: ParsedModule, *, file_path: str, source: str, reader_module: str) -> tuple[NominalSourceEdit, ...]:
        if not self.aliases: return ()
        index = parsed.fact(ModuleNodeIndex)
        if not (local := tuple((binding for binding, owner in self.aliases if owner == reader_module and index.scope_of(binding.alias) is None))): return ()
        geometry = SourceTextGeometry(source)
        return (geometry.nominal_edit(file_path=file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=parent.attr) for binding in local for node in index.uses_of(binding.binding, None) if isinstance((parent := index.parents.get(node)), ast.Attribute) for start, end in (geometry.required_node_offsets(parent),)))), ModuleImportMutation.remove_bound_names(file_path=file_path, names=tuple((binding.binding for binding in local)), rationale='The reader declares every name the alias read.'))
    def rewrite(self, file_path: str, source: str) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(source)
        replacements = tuple((replacement for binding, owner in self.aliases for replacement in binding.replacements(geometry, owner)))
        return (*((geometry.nominal_edit(file_path=file_path, replacements=replacements),) if replacements else ()), *(edit for binding, owner in self.aliases for edit in binding.mutations(file_path, owner)))
ATTRIBUTES: frozenset[str] = frozenset(('__name__', '__file__', '__package__', '__spec__', '__loader__', '__path__', '__doc__', '__cached__'))
CALLEES: frozenset[str] = frozenset(('inspect.getfile', 'inspect.getsourcefile', 'inspect.getmodule'))

def _module_identity_reads_index(parsed: ParsedModule) -> ModuleNodeIndex: return parsed.fact(ModuleNodeIndex)

def _module_identity_reads_only_identity(parsed: ParsedModule, value: ast.expr, iterated: frozenset[ast.AST]=frozenset()) -> bool:
    holder = _module_identity_reads_index(parsed).parents.get(value)
    if any((access.attr in ATTRIBUTES for access in ast_within((holder,), ast.Attribute))): return True
    call = ExpressionReference.decoded(holder)
    return _module_identity_reads_resolved_callee(parsed, call.callee.referenced) in CALLEES if any((argument is value for argument in call.arguments)) else False if holder is None or holder in iterated else (seq := _SequenceDisplay.decoded(holder)) is not None and seq.holds(value) and _module_identity_reads_iterated_only_for_identity(parsed, holder, iterated | {holder})

def _module_identity_reads_iterated_only_for_identity(parsed: ParsedModule, literal: ast.AST, iterated: frozenset[ast.AST]) -> bool:
    return False if (loop := LoopIteration.decoded((index := _module_identity_reads_index(parsed)).parents.get(literal))) is None or loop.iterable is not literal or (name := ExpressionReference.decoded(loop.target).identifier) is None else index.bindings_in(name, (scope := index.binding_scope(loop.target, name))) == 1 and all((use is loop.target or _module_identity_reads_only_identity(parsed, use, iterated) for use in index.uses_of(name, scope)))

def _module_identity_reads_resolved_callee(parsed: ParsedModule, callee: ast.expr) -> str | None:
    root = nominal_reference_root(callee)
    chain = ExpressionReference.decoded(callee).attribute_chain
    if root is None or chain is None: return None
    scope = _module_identity_reads_index(parsed).binder_of(root, root.id)
    return None if (imported := (module_import_aliases(parsed) if scope is None else parsed.fact(ScopedImportBindings).imported_names.get(scope, {})).get(root.id)) is None else '.'.join((imported, *chain[1:]))

@dataclass(frozen=True)
class _SourceModuleObjectReads:
    file_path: str
    reads: tuple[tuple[ast.expr, str], ...]
    accesses: tuple[tuple[ast.expr, _NamedModuleMemberAccess], ...]
    bound_names: frozenset[str]
    unread_bindings: tuple[tuple[str, ModuleImportScope], ...]
    imported_names: frozenset[str] = frozenset()
    @property
    def names(self) -> tuple[str, ...]: return tuple(sorted({name for _node, name in self.reads if name not in self.imported_names}))
    @classmethod
    def _stored_only_for_module_metadata(cls, outermost: ast.expr, parents: Mapping[ast.AST, ast.AST], selector_context: CodemodSelectorContext) -> bool:
        stmt = parents.get(outermost)
        attr_name: str | None = None
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if value is outermost: attr_name = name
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if value is outermost: attr_name = name
        if attr_name is None or stmt is None or (not isinstance(parents.get(stmt), ast.ClassDef)): return False
        for path, source in selector_context.sources_by_file_path.items():
            if attr_name not in source or path not in selector_context.module_nodes_by_file_path: continue
            scanned = selector_context.parsed_module_for_source_path(path)
            scanned_parents = scanned.syntax_index.parent_index
            for _idx, call in scanned.syntax_index.indexed_nodes_of_type(ast.Call):
                match call:
                    case ast.Call(func=ast.Name(id='getattr'), args=[_, ast.Constant(value=str() as accessed), *_]) if accessed == attr_name: return False
            for _idx, attr_node in scanned.syntax_index.indexed_nodes_of_type(ast.Attribute):
                if not (attr_node.attr != attr_name or not isinstance(attr_node.ctx, ast.Load)):
                    match scanned_parents.get(attr_node):
                        case ast.Attribute(value=target, attr=meta_attr, ctx=ast.Load()) if target is attr_node and meta_attr in ATTRIBUTES: continue
                        case _: return False
        return True
    @classmethod
    def of(cls, parsed: ParsedModule, identity: PythonModulePathIdentity, *, source_module_name: str, moved_names: frozenset[str], file_path: str, retargeted: frozenset[str]=frozenset(), source_removed: bool=False, selector_context: CodemodSelectorContext, allowed_source_module_observers: tuple[str, ...]=()) -> _SourceModuleObjectReads:
        source_parts = tuple(source_module_name.split('.'))
        if not any((True for node in parsed.fact(ModuleImportStatements).imports for _chain in cls._chains_of(node, identity, source_parts))): return cls(file_path, (), (), frozenset(), ())
        index = parsed.fact(ModuleNodeIndex)
        for _node_2 in index.imports:
            function = index.parents.get(_node_2)
            while function is not None and (not isinstance(function, FunctionNode)):
                function = index.parents.get(function)
            if function is None: continue
            for _chain_2 in cls._chains_of(_node_2, identity, source_parts):
                if _chain_2[0] not in retargeted:
                    for _name in ast.walk(function):
                        if not (isinstance(_name, ast.Name) and _name.id == _chain_2[0]): continue
                        _outermost, _parts = cls._read_chain(_name, index.parents, len(_chain_2) + 1)
                        if _parts[:len(_chain_2)] == _chain_2 and len(_parts) > len(_chain_2) and (_parts[-1] in moved_names):
                            raise ValueError(f"{file_path!r} imports the source module {'.'.join(source_parts)!r} inside {function.name!r} and reads {_parts[-1]!r} off it there, which this move does not rewrite")
        chains, aliasing = cls._expand_module_aliases(parsed.module, frozenset((chain for chain in cls._bound_chains(index, identity, source_parts) if chain[0] not in retargeted)))
        if not chains: return cls(file_path, (), (), frozenset(), ())
        bindings = index.bound_name_counts
        parents = index.parents
        reads: list[tuple[ast.expr, str]] = []
        accesses: list[tuple[ast.expr, _NamedModuleMemberAccess]] = []
        rewritten_loads: Counter[str] = Counter()
        for chain in chains:
            if index.module_scope_bindings(chain[0]) > 1: raise ValueError(f'{file_path!r} rebinds {chain[0]!r}, which binds the source module {source_module_name!r}')
            for node in index.module_scope_names(chain[0]):
                outermost, parts = cls._read_chain(node, parents, len(chain) + 1)
                if parts[:len(chain)] == chain and len(parts) > len(chain):
                    if parts[-1] in moved_names:
                        reads.append((outermost, parts[-1]))
                        rewritten_loads[chain[0]] += 1
                    elif source_removed: raise ValueError(f"{file_path!r} reads {'.'.join(parts)!r} through source module {source_module_name!r}, which moves whole without retargeting {chain[0]!r}")
                elif chain[:len(parts)] == parts and (named := _NamedModuleMemberAccess.of(outermost, parents)):
                    if (reached := (*parts, named.member_name)) == chain: raise ValueError(f"{file_path!r} names {'.'.join(reached)!r}, which reaches the moved names, through {named.accessor!r}")
                    if parts == chain and named.member_name in moved_names:
                        accesses.append((outermost, named))
                        rewritten_loads[chain[0]] += 1
                    elif parts == chain and source_removed: raise ValueError(f"{file_path!r} accesses {'.'.join(reached)!r} through {named.accessor!r} on source module {source_module_name!r}, which moves whole without retargeting {chain[0]!r}")
                else:
                    if parts == chain and outermost in aliasing: continue
                    if parts == chain:
                        if not source_removed and (_module_identity_reads_only_identity(parsed, outermost) or cls._stored_only_for_module_metadata(outermost, parents, selector_context) or cls._is_admitted_observer(file_path, outermost.lineno, parsed.module_name, allowed_source_module_observers)):
                            continue
                        raise ValueError(f"""{file_path}:{outermost.lineno} uses the source module object {'.'.join(parts)!r} other than by reading an attribute{('' if source_removed else f"; if this observer intentionally references the surviving source module object, admit it explicitly via allow_source_module_observers=({f'{file_path}:{outermost.lineno}'!r},) (or --allow-source-module-observer)")}""")
        imported = frozenset((name for _node, name in reads if cls._imports_source_name(parsed, identity, source_module_name, name)))
        if (taken := tuple(sorted({name for _node, name in reads if bindings[name] and name not in imported}))):
            raise ValueError(f'{file_path!r} already binds {taken!r}, which its source-module reads would be redirected to')
        return cls(file_path, tuple(reads), tuple(accesses), frozenset((name for name, count in bindings.items() if count)), cls._unread_bindings(parsed, chains, rewritten_loads), imported)
    @staticmethod
    def _matches_observer_spec(normalized_path: str, consumer_module_name: str, target_spec: str) -> bool:
        return True if target_spec == consumer_module_name or normalized_path == (normalized_spec := target_spec.replace('\\', '/')) else False if normalized_spec.startswith('/') else False if not (relative_spec := normalized_spec.lstrip('./')) else normalized_path == relative_spec or normalized_path.endswith(f'/{relative_spec}')
    @classmethod
    def _is_admitted_observer(cls, file_path: str, lineno: int, consumer_module_name: str, allowed_observers: tuple[str, ...]) -> bool:
        if not allowed_observers: return False
        normalized_path = file_path.replace('\\', '/')
        for raw_entry in allowed_observers:
            if not (entry := raw_entry.strip()): continue
            target_spec = entry
            target_line: int | None = None
            if ':' in entry:
                spec_part, line_part = entry.rsplit(':', 1)
                if line_part.isdigit():
                    target_spec = spec_part.strip()
                    target_line = int(line_part)
            if target_line is not None and target_line != lineno: continue
            if cls._matches_observer_spec(normalized_path, consumer_module_name, target_spec): return True
        return False
    @staticmethod
    def _imports_source_name(parsed: ParsedModule, identity: PythonModulePathIdentity, source_module_name: str, name: str) -> bool:
        sites = parsed.fact(ModuleNodeIndex).binding_sites.get(name, ())
        return bool(sites) and all((isinstance(site, ast.ImportFrom) and site in parsed.module.body and (identity.resolve_import_from_module(imported_module=site.module, level=site.level) == source_module_name) and any((alias.name == name and alias.asname in (None, name) for alias in site.names)) for site in sites))
    @staticmethod
    def _unread_bindings(parsed: ParsedModule, chains: frozenset[tuple[str, ...]], rewritten_loads: Counter[str]) -> tuple[tuple[str, ModuleImportScope], ...]:
        index = parsed.fact(ModuleNodeIndex)
        bound_by_alias = tuple(((name, scope) for scope in ModuleImportScope for name in scope.bindings(parsed.module)))
        alias_counts = Counter((name for name, _scope in bound_by_alias))
        scope_by_bound_name = {name: scope for name, scope in bound_by_alias if alias_counts[name] == 1}
        return tuple(sorted(((binding, scope_by_bound_name[binding]) for binding in {chain[0] for chain in chains} if binding in scope_by_bound_name and rewritten_loads[binding] and (rewritten_loads[binding] == index.module_scope_loads(binding)))))
    @classmethod
    def bound_and_aliased_chains(cls, parsed: ParsedModule, identity: PythonModulePathIdentity, source_parts: tuple[str, ...]) -> frozenset[tuple[str, ...]]:
        imported = frozenset((chain for node in parsed.fact(ModuleImportStatements).imports for chain in cls._chains_of(node, identity, source_parts)))
        return imported if not imported else cls._expand_module_aliases(parsed.module, imported)[0]
    @classmethod
    def _expand_module_aliases(cls, module: ast.Module, initial: frozenset[tuple[str, ...]]) -> tuple[frozenset[tuple[str, ...]], frozenset[ast.expr]]:
        chains = set(initial)
        aliasing: set[ast.expr] = set()
        assigns = tuple(AssignStatement.within(module.body))
        grew = True
        while grew:
            grew = False
            for assign in assigns:
                targets = assign.targets
                if len(targets) != 1:
                    continue
                val = assign.value
                if not val or val in aliasing:
                    continue
                val_spelled = cls._spelled(val)
                if not val_spelled or val_spelled not in chains:
                    continue
                target_spelled = cls._spelled(targets[0])
                if target_spelled and len(target_spelled) == 1:
                    chains.add(target_spelled)
                    aliasing.update((val, targets[0]))
                    grew = True
        return (frozenset(chains), frozenset(aliasing))
    @staticmethod
    def _bound_chains(index: ModuleNodeIndex, identity: PythonModulePathIdentity, source_parts: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
        for node in index.imports: yield from _SourceModuleObjectReads._chains_of(node, identity, source_parts)
    @staticmethod
    def _chains_of(node: ast.Import | ast.ImportFrom, identity: PythonModulePathIdentity, source_parts: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
        if isinstance(node, ast.Import):
            for alias in node.names:
                alias_parts = tuple(alias.name.split('.'))
                if not alias_names(alias) and alias_parts[0] == source_parts[0]: yield source_parts
                else:
                    for import_alias in alias_names(alias):
                        if source_parts[:len(alias_parts)] == alias_parts: yield (import_alias, *source_parts[len(alias_parts):])
        elif isinstance(node, ast.ImportFrom):
            package = identity.resolve_import_from_module(imported_module=node.module, level=node.level)
            for alias in node.names:
                alias_parts = (*(package or '').split('.'), alias.name)
                if package and source_parts[:len(alias_parts)] == alias_parts: yield (ImportBoundNameProjection(node).alias_bound_name(alias), *source_parts[len(alias_parts):])
    @staticmethod
    def _spelled(node: ast.expr) -> tuple[str, ...] | None:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        return (node.id, *reversed(parts)) if isinstance(node, ast.Name) else None
    @staticmethod
    def _read_chain(node: ast.Name, parents: Mapping[ast.AST, ast.AST], depth: int) -> tuple[ast.expr, tuple[str, ...]]:
        outermost: ast.expr = node
        parts = [node.id]
        while len(parts) < depth:
            if not (isinstance((parent := parents.get(outermost)), ast.Attribute) and parent.value is outermost): break
            outermost = parent
            parts.append(parent.attr)
        return (outermost, tuple(parts))
    def rewrite(self, source: str, module_objects: tuple[tuple[ast.expr, str], ...]) -> NominalSourceEdit:
        geometry = SourceTextGeometry(source)
        return geometry.nominal_edit(file_path=self.file_path, replacements=tuple((SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement) for node, replacement in (*self.reads, *module_objects) for start, end in (geometry.required_node_offsets(node),))))
_NOQA_F401_RE = re.compile('#\\s*noqa\\b(?:\\s*:\\s*[^#\\n]*\\bF401\\b|\\s*(?:$|\\())', re.IGNORECASE)

def _noqa_f401_bound_names(source_table: ModuleSymbolTable) -> frozenset[str]:
    source_lines = source_table.source.splitlines()
    protected: set[str] = set()
    for scope in ModuleImportScope:
        for statement in scope.import_statements(source_table.module):
            if not any((_NOQA_F401_RE.search(line) for line in source_lines[max(0, statement.lineno - 1):min(len(source_lines), statement.end_lineno or statement.lineno)])): continue
            projection = ImportBoundNameProjection(statement)
            protected.update((bound_name for alias in statement.names if (bound_name := projection.alias_bound_name(alias))))
    return frozenset(protected)
