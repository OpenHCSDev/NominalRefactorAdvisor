from __future__ import annotations
import ast
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority, nominal_reference_root_name
from nominal_refactor_advisor.codemod_declaration_source import ClassBodySourceAuthority, ClassMemberInsertion, ClassMemberSource
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation, SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import direct_class_declaration_authority_annotated_field, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation
from nominal_refactor_advisor.codemod_source_edits import PhysicalSourceEdit, SourceTextGeometry, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.source_index import AstTargetDigest, AstTargetNodeKind
from nominal_refactor_advisor.value_expression import LiteralExpressionEffects
from typing import Annotated, ClassVar, cast
from nominal_refactor_advisor.codemod_selector_models import SelectionCountPayloadValueCodec, SourceRewriteTarget
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind, codemod_payload_field

@dataclass(frozen=True)
class FieldMetadataKeywordRemoval(SourceTextGeometry):
    snapshot: CodemodSourceSnapshot
    owner: ResolvedClassTarget
    callee: AstTargetDigest
    field_name: str
    keyword_names: tuple[str, ...]
    selection_count: SelectionCountExpectation
    @cached_property
    def field(self) -> ast.AnnAssign: return direct_class_declaration_authority_annotated_field(self.field_name, _f_source_segments=self, _f_node=self.owner.node)
    @cached_property
    def bindings(self) -> ModuleNominalBindingAuthority: return ModuleNominalBindingAuthority(self.snapshot.parsed_module_for_source_path(self.owner.file_path))
    def stable_name(self, reference: ast.expr) -> str | None:
        return None if (root := nominal_reference_root_name(reference)) is None or root in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.owner.node.body) else before if (before := self.bindings.qualified_name_at(reference, line=self.owner.node.lineno)) == self.bindings.qualified_name_at(reference, line=None) else None
    def candidates(self) -> tuple[ast.Call, ...]:
        syntax = self.snapshot.parsed_module_for_source_path(self.owner.file_path).syntax_index
        calls = [call for index, call in syntax.indexed_nodes_of_type(ast.Call) if not (self.field not in (ancestors := syntax.ancestor_nodes(index)) or any((isinstance(ancestor, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for ancestor in ancestors)))]
        return tuple(calls)
    @cached_property
    def call(self) -> ast.Call:
        symbol = self.snapshot.source_index.symbol_for_target(self.callee)
        if len((calls := tuple((call for call in self.candidates() if self.stable_name(call.func) == symbol)))) != 1: raise ValueError(f'Expected one metadata call to {symbol!r}; found {len(calls)}')
        self.selection_count.require_actual_count(len(calls))
        call, = calls
        if CallKeywords.of(call.keywords).splats: raise ValueError('Expanded keyword arguments leave metadata removal ambiguous')
        return call
    @cached_property
    def discarded(self) -> tuple[ast.keyword, ...]:
        if len((selected := tuple((keyword for keyword in self.call.keywords if keyword.arg in self.keyword_names)))) != len(self.keyword_names) or {k.arg for k in selected} != set(self.keyword_names):
            raise ValueError('Requested metadata keywords must occur exactly once')
        for keyword in selected: LiteralExpressionEffects(keyword.value).require_closed()
        return selected
    def replacements(self) -> tuple[SourceTextSpanReplacement, ...]: return self.empty_call_replacements() if not self.call.args and len(self.discarded) == len(self.call.keywords) else self.keyword_replacements()
    def keyword_replacements(self) -> tuple[SourceTextSpanReplacement, ...]: return self.remove_separated_elements((*self.call.args, *self.call.keywords), self.discarded, self.call_argument_span(self.call))
    def empty_call_replacements(self) -> tuple[SourceTextSpanReplacement, ...]: return self.keyword_replacements()
class PrunedFieldMetadataKeywordRemoval(FieldMetadataKeywordRemoval):
    @cached_property
    def annotation(self) -> ast.Subscript:
        if not isinstance((annotation := self.field.annotation), ast.Subscript) or self.stable_name(annotation.value) != f'{Annotated.__module__}.{Annotated.__qualname__}':
            raise ValueError('Selected field must directly use the original typing.Annotated')
        if not isinstance(annotation.slice, ast.Tuple) or len(annotation.slice.elts) < 2: raise ValueError('Selected annotation has no metadata entries')
        return annotation
    @property
    def entries(self) -> tuple[ast.expr, ...]: return tuple(cast(ast.Tuple, self.annotation.slice).elts)
    def candidates(self) -> tuple[ast.Call, ...]: return tuple((entry for entry in self.entries[1:] if isinstance(entry, ast.Call)))
    def empty_call_replacements(self) -> tuple[SourceTextSpanReplacement, ...]:
        if len(self.entries) > 2: return self.remove_separated_elements(self.entries, (self.call,), SourceTextSpan(*self.required_node_offsets(self.annotation.slice)))
        value, = self.entries[:1]
        start, end = self.required_node_offsets(self.annotation)
        value_start, value_end = self.required_node_offsets(value)
        if any((self.span_contains_comment(span) for span in (SourceTextSpan(start, value_start), SourceTextSpan(value_end, end)))): raise ValueError('Annotation elision would remove a comment')
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=self.source[value_start:value_end]),)
@dataclass(frozen=True, kw_only=True)
class InsertClassMemberOperation(SourceReprovedOperation):
    source: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[ClassMemberInsertion, ...]:
        _, target, node = self.target_node_from_context(snapshot)
        return (ClassMemberInsertion(target_id=target.target_id, members=((member := ClassMemberSource.from_source(self.source, indentation=ClassBodySourceAuthority(node=node, source=snapshot.sources_by_file_path[target.file_path]).indentation)),), rationale=self.rationale or f'Insert member {member.name!r} in {target.qualname!r}.'),)
@dataclass(frozen=True, kw_only=True)
class RemoveFieldMetadataKeywordsOperation(RepositorySourceReprovedOperation):
    callee: SourceRewriteTarget = codemod_payload_field(SinglePayloadRecordValueCodecABC(
        kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC,
        record_type=SourceRewriteTarget,
    ))
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)
    field_name: str
    keyword_names: tuple[str, ...]
    source_authority: ClassVar[type[FieldMetadataKeywordRemoval]] = FieldMetadataKeywordRemoval
    def __post_init__(self) -> None:
        if not self.field_name.isidentifier(): raise ValueError('Selected field must be one identifier')
        if not self.keyword_names or len(set(self.keyword_names)) != len(self.keyword_names): raise ValueError('Metadata keyword removal requires unique keyword names')
        if not all((name.isidentifier() for name in self.keyword_names)): raise ValueError('Metadata keyword names must be identifiers')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        if '.' in (owner := ResolvedClassTarget.from_rewrite_target(snapshot, self.target)).qualname: raise ValueError('Field metadata editing requires a module-level class; enclosing bindings remain open')
        callee = snapshot.source_index.target_by_id[self.callee.required_target_id(snapshot.source_index)]
        callee.require_kind(AstTargetNodeKind.CLASS, 'Field metadata requires a selected constructor class')
        authority = type(self).source_authority(source=snapshot.sources_by_file_path[owner.file_path], snapshot=snapshot, owner=owner, callee=callee, field_name=self.field_name, keyword_names=self.keyword_names, selection_count=self.selection_count)
        return authority.physical_edits(file_path=owner.file_path, replacements=authority.replacements(), rationale=self.rationale_text(f'Remove selected metadata keywords from {owner.qualname}.{self.field_name}.'))
@dataclass(frozen=True, kw_only=True)
class PruneFieldMetadataKeywordsOperation(RemoveFieldMetadataKeywordsOperation):
    source_authority = PrunedFieldMetadataKeywordRemoval
