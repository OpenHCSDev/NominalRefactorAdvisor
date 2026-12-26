from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children
import ast
import io
import sys
import tokenize
from bisect import bisect_left, bisect_right
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import groupby, pairwise
from operator import attrgetter
from pathlib import Path
from typing import ClassVar, Self, TypeVar, cast
from nominal_refactor_advisor.audit.repository import Repository
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, statement_start_line
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.codemod_paths import SourceCreationPathAuthority as SourceCreationPathAuthority
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord, DataclassPayloadProjection, PayloadRecordArrayValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewritePlanItem
from nominal_refactor_advisor.codemod_semantics import RewriteOperation
from nominal_refactor_advisor.codemod_spacing import SourceInsertionBoundary, SourceInsertionLayer
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.source_geometry import SourceByteSpan, SourceLineSegmentAuthority, read_source_text
from nominal_refactor_advisor.source_identity import python_source_cache_signature
from nominal_refactor_advisor.source_index import AstTargetDigest, SourceIndex, SourceTargetSpan
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from functools import partial
from dataclasses import KW_ONLY

@dataclass
class TokenDelimiterScanState:
    depth: int = 0
    seen_open: bool = False
    stopped: bool = False
_OPEN_DELIMITERS = frozenset({'(', '[', '{'})
_CLOSE_DELIMITERS = frozenset({')', ']', '}'})

def source_token_delimiter_for_op(token: tokenize.TokenInfo) -> str | None:
    return (token.string) if token.type == tokenize.OP and token.string in ('(', '[', '{', ')', ']', '}', ':') else None

def source_token_delimiter_advance_reverse_call_parens(tok: str, depth: int) -> tuple[int, bool]:
    if tok == '(':
        return ((d := (depth - 1)), d == 0)
    if tok == ')':
        return (depth + 1, False)
    return (depth, False)

def source_token_delimiter_advance_signature_scan(tok: str, state: TokenDelimiterScanState) -> bool:
    if tok in _OPEN_DELIMITERS:
        state.depth += 1
        state.seen_open = True
        return False
    if tok in _CLOSE_DELIMITERS:
        state.depth -= 1
        return False
    return tok == ':' and state.seen_open and (state.depth == 0)

def source_token_delimiter_advance_enclosing_scan(tok: str, state: TokenDelimiterScanState, tok_end: int, rel_end: int) -> bool:
    if tok in _OPEN_DELIMITERS:
        state.depth += 1
        return False
    if tok in _CLOSE_DELIMITERS:
        if state.depth == 0:
            state.stopped = True
            return False
        state.depth -= 1
        return tok_end > rel_end and state.depth == 0
    return False

@dataclass(frozen=True, kw_only=True)
class SourceNodeDecoratorPolicy(Case):
    includes_decorators: bool
    value: object | None = None
    includes_decorators: bool | None = None
    _fn_node_start_line: object = None
    _fn_validate_replacement: object = None
    _fn_region_start: object = None
    _fn_start_line: object = None

    def validate_replacement(cls, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if cls._fn_validate_replacement is not None:
            return cls._fn_validate_replacement(node)
        if node.decorator_list:
            raise ValueError('Replacement decorators require a decorator-inclusive source region')

    def start_line(cls, node: ast.stmt) -> int:
        if cls._fn_start_line is not None:
            return cls._fn_start_line(node)
        return node.lineno

    def region_start(cls, node: Callable[[], ast.stmt]) -> int | None:
        if cls._fn_region_start is not None:
            return cls._fn_region_start(cls, node)
        return None

    def node_start_line(cls, node, self):
        if cls._fn_node_start_line is not None:
            return cls._fn_node_start_line(node, self)
        return self.decorated_node_start_line(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else node.lineno

    def __call__(self):
        return self
Exclude = SourceNodeDecoratorPolicy(value='exclude', includes_decorators=False, _fn_node_start_line=lambda node, self: node.lineno)
Include = SourceNodeDecoratorPolicy(value='include', includes_decorators=True, _fn_validate_replacement=lambda node: None, _fn_region_start=lambda cls, node: cls.start_line(node()), _fn_start_line=lambda node: statement_start_line(node))

@dataclass(frozen=True, kw_only=True)
class ReplacementSource:
    replacement_source: str

@dataclass(frozen=True)
class SourceEditOrigin(DataclassPayloadProjection):
    recipe_id: str
    plan_item_declaration: str
    plan_item_index: int

    @property
    def identity(self):
        return (self.recipe_id, self.plan_item_declaration, self.plan_item_index)

    def contributor_for(self, source_edit, sources_by_file_path):
        return SourceRewriteContributor.from_source_edit(recipe_id=self.recipe_id, plan_item_declaration=self.plan_item_declaration, plan_item_index=self.plan_item_index, source_edit=source_edit, sources_by_file_path=sources_by_file_path)

    @classmethod
    def merge(cls, *origin_groups):
        return tuple({origin.identity: origin for origin_group in origin_groups for origin in origin_group}.values())

@dataclass(frozen=True, kw_only=True)
class SourceRewriteContributor(SourceEditOrigin, CodemodPayloadRecord):
    file_path: str
    line: int
    end_line: int
    source_hash: str

    @classmethod
    def from_target(cls, *, recipe_id: str, plan_item_declaration: str, plan_item_index: int, target: AstTargetDigest, sources_by_file_path: Mapping[str, str]) -> SourceRewriteContributor:
        return cls.from_source_span(recipe_id=recipe_id, plan_item_declaration=plan_item_declaration, plan_item_index=plan_item_index, file_path=target.file_path, line=target.line, end_line=target.end_line, sources_by_file_path=sources_by_file_path)

    @classmethod
    def from_source_edit(cls, *, recipe_id: str, plan_item_declaration: str, plan_item_index: int, source_edit: PhysicalSourceEdit, sources_by_file_path: Mapping[str, str]) -> SourceRewriteContributor:
        return cls.from_source_span(recipe_id=recipe_id, plan_item_declaration=plan_item_declaration, plan_item_index=plan_item_index, file_path=source_edit.file_path, line=source_edit.start_line, end_line=source_edit.end_line, sources_by_file_path=sources_by_file_path)

    @classmethod
    def from_source_span(cls, *, recipe_id: str, plan_item_declaration: str, plan_item_index: int, file_path: str, line: int, end_line: int, sources_by_file_path: Mapping[str, str]) -> SourceRewriteContributor:
        return cls(recipe_id=recipe_id, plan_item_declaration=plan_item_declaration, plan_item_index=plan_item_index, file_path=file_path, line=line, end_line=end_line, source_hash=CodemodSourceRevision.hash_source(SourceLineSpan(line, end_line).source_from(sources_by_file_path[file_path])))

    def for_target(self, target: AstTargetDigest, sources_by_file_path: Mapping[str, str]) -> SourceRewriteContributor:
        return type(self).from_target(recipe_id=self.recipe_id, plan_item_declaration=self.plan_item_declaration, plan_item_index=self.plan_item_index, target=target, sources_by_file_path=sources_by_file_path)

    @property
    def identity(self) -> tuple[object, ...]:
        return (*super().identity, self.file_path, self.line, self.end_line)

    def require_source(self, sources_by_file_path: Mapping[str, str]) -> None:
        if (source := sources_by_file_path.get(self.file_path)) is None or self.source_hash != CodemodSourceRevision.hash_source(SourceLineSpan(self.line, self.end_line).source_from(source)):
            raise CodemodSourceRevisionError(f'Compiled source rewrite contributor no longer matches {self.file_path}:{self.line}-{self.end_line}: {self.recipe_id}/{self.plan_item_declaration}[{self.plan_item_index}]')
_SourcePeerInput = TypeVar('_SourcePeerInput')

@dataclass(frozen=True, kw_only=True)
class NominalSourceEdit(ABC):
    rationale: str = ''
    contributors: tuple[SourceRewriteContributor, ...] = ()
    origins: tuple[SourceEditOrigin, ...] = ()
    affected_file_paths = ConstantProperty(())

    @classmethod
    def peer_coalescence_conflicts(cls, left: Self, right: Self) -> bool:
        return False

    @classmethod
    def projected_peers(cls, inputs: Iterable[_SourcePeerInput], declaration: Callable[[_SourcePeerInput], NominalSourceEdit]) -> Iterator[tuple[_SourcePeerInput, Self]]:
        for item in inputs:
            if type((peer := declaration(item))) is not cls:
                raise ValueError('Source peer groups require the exact nominal declaration')
            yield (item, cast(Self, peer))

    def resolved_peer_windows(self, peers: tuple[NominalSourceEdit, ...], context: CodemodSelectorContext) -> tuple[SourceEditWindowABC, ...]:
        return tuple((window for edit in self.coalesced_with_peers(peers, context) for window in edit.resolved_windows(context)))

    @abstractmethod
    def resolved_windows(self, context: CodemodSelectorContext) -> tuple[SourceEditWindowABC, ...]:
        pass

    @classmethod
    def declaration_groups(cls, inputs: Iterable[_SourcePeerInput], declaration: Callable[[_SourcePeerInput], NominalSourceEdit]) -> tuple[tuple[_SourcePeerInput, ...], ...]:
        groups: dict[type[NominalSourceEdit], list[_SourcePeerInput]] = {}
        for item in inputs:
            groups.setdefault(type(declaration(item)), []).append(item)
        return tuple((tuple(group) for group in groups.values()))

    def with_evidence_from(self, peers: Iterable[NominalSourceEdit]) -> Self:
        peers = tuple(peers)
        return replace(self, rationale=_joined_rationales((peer.rationale for peer in peers)), contributors=self.merged_contributors(peers), origins=self.merged_origins(peers))

    def with_origin(self, origin: SourceEditOrigin) -> NominalSourceEdit:
        return replace(self, origins=SourceEditOrigin.merge(self.origins, (origin,)))

    def coalesced_with_peers(self, peers: tuple[NominalSourceEdit, ...], context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        return tuple((window.physical_edit for window in self.resolved_peer_windows(peers, context)))

    @staticmethod
    def merged_origins(edits: Iterable[NominalSourceEdit]) -> tuple[SourceEditOrigin, ...]:
        return SourceEditOrigin.merge(*(edit.origins for edit in edits))

    @staticmethod
    def merged_contributors(edits: Iterable[NominalSourceEdit]) -> tuple[SourceRewriteContributor, ...]:
        return SourceRewriteContributor.merge(*(edit.contributors for edit in edits))

    def classify_edit(self, import_mutations_by_file, non_import_files):
        non_import_files.add(self.file_path)

class PhysicalSourceEditConflictError(ValueError):
    pass

class SourceIntervalProjectionABC(ABC):

    @abstractmethod
    def original_span(self, geometry: SourceTextGeometry) -> SourceOffsetSpan:
        pass

    @property
    @abstractmethod
    def replacement_length(self) -> int:
        pass

    def project_retained_interiors(self, spans: Iterable[SourceTextSpan]) -> tuple[SourceTextSpan, ...]:
        return self._project_retained_interiors(spans) if (spans := tuple(spans)) else ()

    def _project_retained_interiors(self, spans: tuple[SourceTextSpan, ...]) -> tuple[SourceTextSpan, ...]:
        raise ValueError('Opaque source window has no unchanged-text correspondence')

class SourceEditWindowABC(SourceIntervalProjectionABC):

    @property
    def replacement_length(self):
        return sum((len(line) for line in self.physical_edit.replacement_lines))

    def original_span(self, geometry):
        return self.physical_edit.original_span(geometry)

    @property
    @abstractmethod
    def physical_edit(self):
        return None


@dataclass(frozen=True, kw_only=True)
class PhysicalSourceEdit(SourceEditWindowABC, NominalSourceEdit):

    file_path: str
    @property
    @abstractmethod
    def start_line(self) -> int:
        pass

    @property
    @abstractmethod
    def end_line(self) -> int:
        pass
    replacement_lines = ConstantProperty[tuple[str, ...]](())

    def resolved_peer_windows(self, peers: tuple[NominalSourceEdit, ...], context: CodemodSelectorContext) -> tuple[SourceEditWindowABC, ...]:
        return self.coalesced_window_peers(cast(tuple[PhysicalSourceEdit, ...], peers), context)

    @classmethod
    def coalesced_window_peers(cls, windows: tuple[SourceEditWindowABC, ...], context: CodemodSelectorContext) -> tuple[SourceEditWindowABC, ...]:
        return tuple((CoalescedSourceWindow(group) for group in cls.projected_peer_groups(windows, lambda window: window.physical_edit)))

    @classmethod
    @abstractmethod
    def coalesced_group(cls, peers: tuple[Self, ...]) -> Self:
        pass

    @classmethod
    @abstractmethod
    def projected_peer_groups(cls, inputs: Iterable[_SourcePeerInput], declaration: Callable[[_SourcePeerInput], NominalSourceEdit]) -> tuple[tuple[_SourcePeerInput, ...], ...]:
        pass

    @abstractmethod
    def original_span(self, geometry: SourceTextGeometry) -> SourceTextSpan:
        pass

    @property
    def physical_edit(self) -> PhysicalSourceEdit:
        return self

    def resolved_windows(self, context: CodemodSelectorContext) -> tuple[PhysicalSourceEdit, ...]:
        return (self,)

    @abstractmethod
    def conflicts_with(self, other: PhysicalSourceEdit) -> bool:
        pass

    @abstractmethod
    def conflicts_with_span(self, start_line: int, end_line: int) -> bool:
        pass

    def conflicts_with_deletion(self, start_line: int, end_line: int) -> bool:
        return self.conflicts_with_span(start_line, end_line)

    @abstractmethod
    def conflicts_with_insertion(self, insertion_line: int, enclosing_header_lines: tuple[int, ...]=()) -> bool:
        pass

    @classmethod
    def require_compatible(cls, edits: tuple[PhysicalSourceEdit, ...]) -> tuple[PhysicalSourceEdit, ...]:
        for index, first in enumerate(edits):
            for second in edits[index + 1:]:
                if first.file_path == second.file_path and first.conflicts_with(second):
                    raise PhysicalSourceEditConflictError(f'Physical source edits conflict in {first.file_path}:{first.start_line}-{first.end_line} and {second.start_line}-{second.end_line}')
        return edits

    def inserts_at_same_line(self, left):
        return False
    declared_member_names = ConstantProperty[tuple[str, ...]](())
    insertion_anchor_line = ConstantProperty[int](-1)

    def collect_overlapping_class_symbols(self, class_spans: Sequence[tuple[int, int, str]], touched_classes: set[str]) -> None:
        pe_s = self.start_line
        pe_e = max(self.start_line, self.end_line)
        for cs, ce, csym in class_spans:
            if cs - 2 <= pe_e and pe_s <= ce + 1:
                touched_classes.add(csym)

    def conflicts_on_declared_members(self, other: PhysicalSourceEdit) -> bool:
        if self.insertion_anchor_line < 0 or self.insertion_anchor_line != other.insertion_anchor_line:
            return False
        return bool(self.declared_member_names and other.declared_member_names and (not frozenset(self.declared_member_names).isdisjoint(other.declared_member_names)))

    @property
    def affected_file_paths(self):
        return (self.file_path,)

@dataclass(frozen=True)
class CoalescedSourceWindow(SourceEditWindowABC):
    windows: tuple[SourceEditWindowABC, ...]

    def original_span(self, geometry: SourceTextGeometry) -> SourceOffsetSpan:
        for window in self.windows:
            window.original_span(geometry)
        return super().original_span(geometry)

    def __post_init__(self) -> None:
        if not self.windows:
            raise ValueError('Coalesced source window requires actual input windows')
        self.physical_edit

    @cached_property
    def physical_edit(self) -> PhysicalSourceEdit:
        return (peers := tuple((window.physical_edit for window in self.windows)))[0].coalesced_group(peers)

    def _project_retained_interiors(self, spans: tuple[SourceTextSpan, ...]) -> tuple[SourceTextSpan, ...]:
        projected = self.windows[0].project_retained_interiors(spans)
        for window in self.windows[1:]:
            if window.project_retained_interiors(spans) != projected:
                raise ValueError('Coalesced source windows disagree on retained interior positions')
        return projected

@dataclass(frozen=True, kw_only=True)
class SourceSpanEdit(PhysicalSourceEdit):
    span: SourceLineSpan
    start_line = AliasProperty[int]('span.start_line')
    end_line = AliasProperty[int]('span.end_line')

    def original_span(self, geometry: SourceTextGeometry) -> SourceTextSpan:
        return SourceTextSpan(*geometry.line_span_offsets(self.start_line, self.end_line))

    def __post_init__(self) -> None:
        if self.start_line > self.end_line:
            raise ValueError('Source span edits require a non-empty span')

    @classmethod
    def from_replacement_lines(cls, *, file_path: str, start_line: int, end_line: int, replacement_lines: tuple[str, ...], rationale: str='', contributors: tuple[SourceRewriteContributor, ...]=(), origins: tuple[SourceEditOrigin, ...]=()) -> SourceSpanEdit:
        return SourceSpanDeletion(file_path=file_path, span=SourceLineSpan(start_line, end_line), rationale=rationale, contributors=contributors, origins=origins) if not replacement_lines else SourceSpanReplacement(file_path=file_path, span=SourceLineSpan(start_line, end_line), replacement_lines=replacement_lines, rationale=rationale, contributors=contributors, origins=origins)

    def conflicts_with(self, other: PhysicalSourceEdit) -> bool:
        return other.conflicts_with_span(self.start_line, self.end_line)

    def conflicts_with_span(self, start_line: int, end_line: int) -> bool:
        return self.start_line <= end_line and start_line <= self.end_line

    def conflicts_with_insertion(self, insertion_line: int, enclosing_header_lines: tuple[int, ...]=()) -> bool:
        return True if self.start_line < insertion_line <= self.end_line else False if self.end_line < insertion_line - 1 else any((self.start_line <= header_line < self.end_line for header_line in enclosing_header_lines))

class KeyedSourceEdit(NominalSourceEdit):

    @classmethod
    def projected_peer_groups(cls, inputs: Iterable[_SourcePeerInput], declaration: Callable[[_SourcePeerInput], NominalSourceEdit]) -> tuple[tuple[_SourcePeerInput, ...], ...]:
        groups: dict[Hashable, list[_SourcePeerInput]] = {}
        for item, peer in cls.projected_peers(inputs, declaration):
            groups.setdefault(peer.coalescence_key, []).append(item)
        return tuple((tuple(group) for group in groups.values()))

    @property
    @abstractmethod
    def coalescence_key(self) -> Hashable:
        pass

    @classmethod
    def peer_groups(cls, peers: Iterable[Self]) -> tuple[tuple[Self, ...], ...]:
        return cls.projected_peer_groups(peers, lambda peer: peer)

class KeyedSourceEditCoalescence(KeyedSourceEdit):

    @classmethod
    def peer_coalescence_conflicts(cls, left: Self, right: Self) -> bool:
        if left.coalescence_key != right.coalescence_key:
            return False
        try:
            cls._coalesced_group((left, right))
        except PhysicalSourceEditConflictError:
            return True
        return False

    @classmethod
    def _coalesced_owned_group(cls, peers: tuple[Self, ...]) -> Self:
        return cls._coalesced_group(peers).with_evidence_from(peers)

    @staticmethod
    @abstractmethod
    def _coalesced_group(peers: tuple[Self, ...]) -> Self:
        pass

    @classmethod
    def coalesced_group(cls, peers: tuple[Self, ...]) -> Self:
        if len((groups := cls.peer_groups(peers))) != 1:
            raise ValueError('Coalescence requires one nonempty source peer group')
        return cls._coalesced_owned_group(groups[0])

    def coalesced_with_peers(self, peers: tuple[NominalSourceEdit, ...], context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        return tuple((self._coalesced_owned_group(group) for group in self.peer_groups(cast(tuple[Self, ...], peers))))

@dataclass(frozen=True, kw_only=True)
class SourceSpanReplacement(KeyedSourceEditCoalescence, SourceSpanEdit):
    replacement_lines: tuple[str, ...]

    @property
    def coalescence_key(self) -> Hashable:
        return (self.file_path, self.start_line, self.end_line)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.replacement_lines:
            raise ValueError('Source span replacements require replacement lines; use SourceSpanDeletion to remove source')

    @staticmethod
    def _coalesced_group(replacements: tuple[SourceSpanReplacement, ...]) -> SourceSpanReplacement:
        first = replacements[0]
        if any((replacement.replacement_lines != first.replacement_lines for replacement in replacements[1:])):
            raise PhysicalSourceEditConflictError(f'Conflicting source span replacements target {first.file_path}:{first.start_line}-{first.end_line}')
        return first

@dataclass(frozen=True, kw_only=True)
class SourceSpanDeletion(SourceSpanEdit):

    @classmethod
    def coalesced_group(cls, peers: tuple[Self, ...]) -> Self:
        if len((groups := cls.projected_peer_groups(peers, lambda peer: peer))) != 1:
            raise ValueError('Coalescence requires one nonempty source peer group')
        merged = groups[0][0]
        for peer in groups[0][1:]:
            merged = replace(merged, span=SourceLineSpan(merged.start_line, max(merged.end_line, peer.end_line))).with_evidence_from((merged, peer))
        return merged

    @classmethod
    def projected_peer_groups(cls, inputs: Iterable[_SourcePeerInput], declaration: Callable[[_SourcePeerInput], NominalSourceEdit]) -> tuple[tuple[_SourcePeerInput, ...], ...]:
        projected = sorted(cls.projected_peers(inputs, declaration), key=lambda pair: (pair[1].file_path, pair[1].start_line, pair[1].end_line))
        groups: list[list[_SourcePeerInput]] = []
        last_path = None
        end_line = 0
        for item, peer in projected:
            if groups and peer.file_path == last_path and (peer.start_line <= end_line):
                groups[-1].append(item)
                end_line = max(end_line, peer.end_line)
            else:
                groups.append([item])
                last_path, end_line = (peer.file_path, peer.end_line)
        return tuple((tuple(group) for group in groups))

    def conflicts_with(self, other: PhysicalSourceEdit) -> bool:
        return other.conflicts_with_deletion(self.start_line, self.end_line)

    def conflicts_with_insertion(self, insertion_line: int, enclosing_header_lines: tuple[int, ...]=()) -> bool:
        return True if super().conflicts_with_insertion(insertion_line, enclosing_header_lines) else any((self.start_line <= header_line <= self.end_line for header_line in enclosing_header_lines))

    @classmethod
    def target_span(cls, context: CodemodSelectorContext, target_digest: AstTargetDigest) -> SourceLineSpan:
        return SourceTextGeometry(context.sources_by_file_path[target_digest.file_path]).node_line_span(SourceNodeSpan(target_node, Include)) if isinstance((target_node := context.ast_target_nodes_by_id.get(target_digest.target_id)), ast.stmt) else SourceLineSpan(target_digest.line, target_digest.end_line)

    @classmethod
    def for_target(cls, context: CodemodSelectorContext, target_digest: AstTargetDigest, *, rationale: str='') -> Self:
        return cls(file_path=target_digest.file_path, span=cls.target_span(context, target_digest), rationale=rationale or f'Delete target {target_digest.qualname!r}.')

    @classmethod
    def for_statement(cls, context: CodemodSelectorContext, target_digest: AstTargetDigest, *, rationale: str='') -> Self:
        return cls.for_statement_span(file_path=target_digest.file_path, source=context.sources_by_file_path[target_digest.file_path], statement_span=cls.target_span(context, target_digest), rationale=rationale or f'Delete target {target_digest.qualname!r}.')

    @classmethod
    def for_statement_node(cls, *, file_path: str, source: str, statement: ast.stmt, rationale: str='') -> Self:
        return cls.for_statement_span(file_path=file_path, source=source, statement_span=SourceTextGeometry(source).node_line_span(SourceNodeSpan(statement, Include)), rationale=rationale)

    @classmethod
    def for_statement_span(cls, *, file_path: str, source: str, statement_span: SourceLineSpan, rationale: str='') -> Self:
        return cls(file_path=file_path, span=SourceTextGeometry(source).statement_deletion_span(statement_span), rationale=rationale)

@dataclass(frozen=True, kw_only=True)
class SourceInsertion(KeyedSourceEditCoalescence, PhysicalSourceEdit):
    insertion_line: int
    inserted_lines: tuple[str, ...] = ()
    leading_boundary: SourceInsertionBoundary = SourceInsertionBoundary.PRESERVE
    layer: SourceInsertionLayer = SourceInsertionLayer.BODY
    declared_member_names: tuple[str, ...] = ()
    enclosing_header_lines: tuple[int, ...] = ()

    def original_span(self, geometry: SourceTextGeometry) -> SourceTextSpan:
        return SourceTextSpan((offset := geometry.line_anchor_offset(self.insertion_line)), offset)

    @property
    def coalescence_key(self) -> Hashable:
        return (self.file_path, self.insertion_line)
    start_line = AliasProperty[int]('insertion_line')
    insertion_anchor_line = AliasProperty[int]('insertion_line')

    def collect_overlapping_class_symbols(self, class_spans: Sequence[tuple[int, int, str]], touched_classes: set[str]) -> None:
        self.layer.collect_overlapping_class_symbols(self.start_line, max(self.start_line, self.end_line), class_spans, touched_classes)

    @property
    def end_line(self) -> int:
        return self.insertion_line - 1
    replacement_lines = AliasProperty[tuple[str, ...]]('inserted_lines')

    def _with_enclosing_headers(self, context: CodemodSelectorContext) -> SourceInsertion:
        return self if self.enclosing_header_lines or (source := context.sources_by_file_path.get(self.file_path)) is None else self if not (enclosing := SourceTextGeometry(source).enclosing_header_lines_for_insertion(self.insertion_line, self.inserted_lines, module_node=context.module_nodes_by_file_path.get(self.file_path))) else replace(self, enclosing_header_lines=enclosing)

    def resolved_peer_windows(self, peers: tuple[NominalSourceEdit, ...], context: CodemodSelectorContext) -> tuple[SourceEditWindowABC, ...]:
        return self.coalesced_window_peers(tuple((cast(SourceInsertion, peer)._with_enclosing_headers(context) for peer in peers)), context)

    def conflicts_with(self, other: PhysicalSourceEdit) -> bool:
        return other.conflicts_with_insertion(self.insertion_line, self.enclosing_header_lines)

    def conflicts_with_span(self, start_line: int, end_line: int) -> bool:
        return True if start_line < self.insertion_line <= end_line else False if end_line < self.insertion_line - 1 else any((start_line <= header_line < end_line for header_line in self.enclosing_header_lines))

    def conflicts_with_deletion(self, start_line: int, end_line: int) -> bool:
        return True if self.conflicts_with_span(start_line, end_line) else any((start_line <= header_line <= end_line for header_line in self.enclosing_header_lines))

    def conflicts_with_insertion(self, insertion_line: int, enclosing_header_lines: tuple[int, ...]=()) -> bool:
        return False

    @staticmethod
    def _coalesced_group(insertions: tuple[SourceInsertion, ...]) -> SourceInsertion:
        unique_insertions: list[SourceInsertion] = []
        seen_sources: set[tuple[str, ...]] = set()
        seen_member_names: set[str] = set()
        seen_enclosing_headers: set[int] = set()
        for insertion in insertions:
            seen_enclosing_headers.update(insertion.enclosing_header_lines)
            if insertion.inserted_lines in seen_sources:
                continue
            if (overlap := seen_member_names.intersection(insertion.declared_member_names)):
                raise PhysicalSourceEditConflictError(f'Conflicting class member insertions declare {tuple(sorted(overlap))!r} at {insertion.file_path}:{insertion.insertion_line}')
            seen_sources.add(insertion.inserted_lines)
            seen_member_names.update(insertion.declared_member_names)
            unique_insertions.append(insertion)
        unique_insertions.sort(key=lambda insertion: (insertion.layer.sort_bucket(indentation=_insertion_indentation(insertion.inserted_lines), attaches_to_following=any((header_line >= insertion.insertion_line for header_line in insertion.enclosing_header_lines))), insertion.declared_member_names if insertion.layer.commutes_within_layer else (), insertion.inserted_lines if insertion.layer.commutes_within_layer else ()))
        coalesced_lines = unique_insertions[0].inserted_lines
        for insertion in unique_insertions[1:]:
            coalesced_lines = insertion.leading_boundary.coalesce_lines(coalesced_lines, insertion.inserted_lines)
        deduped_lines: list[str] = []
        seen_imports: set[str] = set()
        for line in coalesced_lines:
            stripped = line.strip()
            if stripped.startswith(('from ', 'import ')) and (not line.startswith((' ', '\t'))):
                if stripped in seen_imports:
                    continue
                seen_imports.add(stripped)
            deduped_lines.append(line)
        return replace(unique_insertions[0], inserted_lines=tuple(deduped_lines), declared_member_names=tuple(sorted(seen_member_names)), enclosing_header_lines=tuple(sorted(seen_enclosing_headers)))

    def inserts_at_same_line(self, left):
        return left.insertion_line == self.insertion_line


@dataclass(frozen=True, kw_only=True)
class SourceFileCreation(NominalSourceEdit):
    operation_type: type[SourceRewritePlanItem]
    file_path: str
    rationale: str = ''
    source: str = ''

    @classmethod
    def peer_coalescence_conflicts(cls, left: Self, right: Self) -> bool:
        return left.file_path == right.file_path and left.source != right.source

    @classmethod
    def from_operation(cls, operation: SourceRewritePlanItem, *, requested_path: str, source_index: SourceIndex, source: str) -> SourceFileCreation:
        file_path = SourceCreationPathAuthority.from_source_index(requested_path, source_index).required_path()
        return cls(operation_type=type(operation), file_path=file_path, source=source, rationale=operation.rationale_text(f'Create source file {file_path!r}.'))

    @classmethod
    def distinct(cls, creations: Iterable[SourceFileCreation]) -> tuple[SourceFileCreation, ...]:
        return tuple({(creation.file_path, creation.source): creation for creation in creations}.values())

    @staticmethod
    def conflicting_paths(creations: tuple[SourceFileCreation, ...]) -> tuple[str, ...]:
        return tuple(sorted((path for path, count in Counter((creation.file_path for creation in creations)).items() if count > 1)))

    def coalesced_with_peers(self, peers: tuple[NominalSourceEdit, ...], context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        if (duplicate_paths := SourceFileCreation.conflicting_paths((creations := SourceFileCreation.distinct((cast(SourceFileCreation, peer) for peer in peers))))):
            raise ValueError(f'Source files require one creation authority: {duplicate_paths!r}')
        return creations

    def resolved_windows(self, context: CodemodSelectorContext) -> tuple[PhysicalSourceEdit, ...]:
        if context.sources_by_file_path[self.file_path] != self.source:
            raise ValueError(f'Virtual source for {self.file_path!r} disagrees with its creation')
        return (SourceInsertion(file_path=self.file_path, insertion_line=1, inserted_lines=(), rationale=self.rationale or f'Create source file {self.file_path!r}.', contributors=self.contributors, origins=self.origins),)

    @property
    def affected_file_paths(self):
        return (self.file_path,)

    @property
    def operation_key(self):
        return self.operation_type.operation_key()

@dataclass(frozen=True, kw_only=True)
class SourceFileDeletion:
    operation_type: type[SourceRewritePlanItem]
    file_path: str
    rationale: str = ''

    @property
    def operation_key(self):
        return self.operation_type.operation_key()

@dataclass(frozen=True, kw_only=True)
class TextFileChange(ABC):

    operation_type: type[SourceRewritePlanItem]
    file_path: str
    rationale: str = ''
    @classmethod
    @abstractmethod
    def folded(cls, changes: tuple[Self, ...]) -> tuple[TextFileRewrite, ...]:
        pass

    @staticmethod
    def rewrites(changes: Iterable[TextFileChange]) -> tuple[TextFileRewrite, ...]:
        rewrites: list[TextFileRewrite] = []
        for file_path, group in groupby(sorted(changes, key=attrgetter('file_path')), key=attrgetter('file_path')):
            file_changes = tuple(group)
            if len((kinds := {type(change) for change in file_changes})) != 1:
                raise PhysicalSourceEditConflictError(f'{file_path!r} is both edited and carried: {tuple(sorted((kind.__name__ for kind in kinds)))!r}')
            kind, = kinds
            rewrites.extend(kind.folded(file_changes))
        return tuple(rewrites)

    @property
    def operation_key(self):
        return self.operation_type.operation_key()

@dataclass(frozen=True, kw_only=True)
class TextFileEdit(TextFileChange):
    source: str
    replacements: tuple[SourceTextSpanReplacement, ...]

    @property
    def rewritten(self) -> str:
        return self.applied(self.source, sorted(((replacement.start_offset, replacement.end_offset, replacement.replacement_source) for replacement in self.replacements)))

    @staticmethod
    def applied(source: str, spans: Sequence[tuple[int, int, str]]) -> str:
        rewritten = source
        for start, end, replacement in reversed(spans):
            rewritten = rewritten[:start] + replacement + rewritten[end:]
        return rewritten

    @classmethod
    def folded(cls, changes: tuple[TextFileEdit, ...]) -> tuple[TextFileRewrite, ...]:
        file_path = changes[0].file_path
        if len((sources := {edit.source for edit in changes})) != 1:
            raise PhysicalSourceEditConflictError(f'Text edits of {file_path!r} read different texts')
        source, = sources
        spans = sorted({(replacement.start_offset, replacement.end_offset, replacement.replacement_source) for edit in changes for replacement in edit.replacements})
        for (_, first_end, _), (second_start, _, _) in pairwise(spans):
            if second_start < first_end:
                raise PhysicalSourceEditConflictError(f'Text edits of {file_path!r} overlap at offset {second_start}')
        return () if (rewritten := cls.applied(source, spans)) == source else (TextFileRewrite(file_path=file_path, before=PresentFileText(source), after=PresentFileText(rewritten)),)

@dataclass(frozen=True, kw_only=True)
class TextFileCarryEnd(TextFileChange):
    text: str
    _fn_rewrite: object = None

    @classmethod
    def carry(cls, operation: SourceRewritePlanItem, *, source_path: str, destination_path: str, text: str) -> tuple[TextFileCarryEnd, ...]:
        rationale = operation.rationale_text(f'Carry {source_path!r} to {destination_path!r} with the module that reads it.')
        return (TextFileCreation(operation_type=type(operation), file_path=destination_path, text=text, rationale=rationale), TextFileRemoval(operation_type=type(operation), file_path=source_path, text=text, rationale=rationale))

    @classmethod
    def folded(cls, changes: tuple[Self, ...]) -> tuple[TextFileRewrite, ...]:
        if len(changes) != 1:
            raise ValueError(f'{changes[0].file_path!r} is carried more than once')
        change, = changes
        return (change.rewrite(),)

    def rewrite(self) -> TextFileRewrite:
        return self._fn_rewrite(self)
TextFileCreation = partial(TextFileCarryEnd, _fn_rewrite=lambda self: TextFileRewrite(file_path=self.file_path, before=AbsentFileText(), after=PresentFileText(self.text)))
TextFileRemoval = partial(TextFileCarryEnd, _fn_rewrite=lambda self: TextFileRewrite(file_path=self.file_path, before=PresentFileText(self.text), after=AbsentFileText()))

@dataclass(frozen=True, kw_only=True)
class FileText(ABC):

    def sources(self, file_path):
        return self._fn_sources(self, file_path)
    _state: tuple[object, ...] = ()
    _fn_sources: object = None
    _fn_required_text: object = None
    _fn_identity: object = None

    def required_text(self, path):
        return self._fn_required_text(self, path)

    @property
    def identity(self):
        return self._fn_identity(self)

def PresentFileText(text: str) -> FileText:
    return FileText(_state=(text,), _fn_sources=lambda self, file_path: {file_path: self._state[0]}, _fn_required_text=lambda self, path: self._state[0], _fn_identity=lambda self: f'present\x00{self._state[0]}')

def _absentfiletext_required_text(self, path: Path) -> str:
    raise ValueError(f'{path.as_posix()!r} is gone in this state of the plan')
AbsentFileText = partial(FileText, _fn_identity=lambda self: 'absent', _fn_sources=lambda self, file_path: {}, _fn_required_text=_absentfiletext_required_text)

@dataclass(frozen=True, kw_only=True)
class TextFileRewrite:
    file_path: str
    before: FileText
    after: FileText

    @staticmethod
    def carried(text_files, rewrites):
        return {**text_files, **{rewrite.file_path: rewrite.after for rewrite in rewrites}}

@dataclass(frozen=True)
class SourceOffsetSpan:
    start_offset: int
    end_offset: int

    def is_within(self, other):
        return other.start_offset <= self.start_offset <= self.end_offset <= other.end_offset

    def overlaps(self, other):
        return self.start_offset < other.end_offset and other.start_offset < self.end_offset

@dataclass(frozen=True)
class SourceTextSpan(SourceOffsetSpan):

    @classmethod
    def from_offsets(cls, offsets: tuple[int, int]) -> SourceTextSpan:
        start_offset, end_offset = offsets
        return cls(start_offset=start_offset, end_offset=end_offset)

    def source_text(self, source: str) -> str:
        return source[self.start_offset:self.end_offset]

    def contains_comment(self, source: str) -> bool:
        try:
            return any((token.type == tokenize.COMMENT for token in tokenize.generate_tokens(io.StringIO(self.source_text(source)).readline)))
        except (IndentationError, tokenize.TokenError):
            return True

    def replacement(self, source: str, new_source: str) -> SourceTextReplacement:
        return SourceTextReplacement(old_source=self.source_text(source), new_source=new_source)

@dataclass(frozen=True)
class SourceTextSpanReplacement(ReplacementSource, SourceOffsetSpan, SourceIntervalProjectionABC):

    @property
    def replacement_length(self):
        return len(self.replacement_source)

    def original_span(self, geometry):
        return self

    @classmethod
    def from_offsets(cls, *, start_offset, end_offset, replacement_source):
        return cls(start_offset=start_offset, end_offset=end_offset, replacement_source=replacement_source)

@dataclass(frozen=True, kw_only=True)
class SourceTextMutation(KeyedSourceEdit):
    revision: CodemodSourceRevision
    replacements: tuple[SourceTextSpanReplacement, ...]

    def resolved_windows(self, context):
        return self.resolved_peer_windows((self,), context)

    def resolved_peer_windows(self, peers, context):
        return tuple((window for resolution in self.peer_resolutions(cast(tuple[Self, ...], peers), context) for window in resolution.windows))
    file_path = AliasProperty[str]('revision.file_path')
    coalescence_key = AliasProperty[Hashable]('revision.file_path')

    @classmethod
    def peer_resolutions(cls, peers, context):
        return tuple((ExactSourceEditResolution(group, SourceTextGeometry(context.sources_by_file_path[group[0].revision.file_path]), module_node=context.module_nodes_by_file_path.get(group[0].revision.file_path)) for group in cls.peer_groups(peers)))

@dataclass(frozen=True)
class ExactSourceEditResolution:
    mutations: tuple[SourceTextMutation, ...]
    geometry: SourceTextGeometry
    module_node: ast.Module | None = None

    def __post_init__(self) -> None:
        if not self.mutations:
            raise ValueError('Exact source resolution requires nonempty mutation peers')
        if not isinstance((first := self.mutations[0]), SourceTextMutation) or any((type(peer) is not type(first) for peer in self.mutations)):
            raise ValueError('Exact source resolution requires one nominal mutation declaration')
        if any((peer.revision != first.revision for peer in self.mutations)):
            raise CodemodSourceRevisionError('Exact edits require one original source revision')
        if not first.revision.matches_source(self.geometry.source):
            raise CodemodSourceRevisionError('Exact edits no longer match their original source revision')

    @cached_property
    def replacement_inputs(self) -> dict[SourceTextSpanReplacement, tuple[tuple[SourceTextMutation, SourceTextSpanReplacement], ...]]:
        inputs: dict[SourceTextSpanReplacement, list[tuple[SourceTextMutation, SourceTextSpanReplacement]]] = defaultdict(list)
        for mutation in self.mutations:
            for replacement in mutation.replacements:
                inputs[replacement].append((mutation, replacement))
        return {replacement: tuple(occurrences) for replacement, occurrences in inputs.items()}

    @cached_property
    def projections(self) -> tuple[tuple[PhysicalSourceEdit, tuple[SourceTextSpanReplacement, ...]], ...]:
        return self.geometry.physical_edit_projections(file_path=self.mutations[0].revision.file_path, replacements=self.replacement_inputs, module_node=self.module_node)

    @cached_property
    def windows(self) -> tuple[ExactSourceWindow, ...]:
        return tuple((ExactSourceWindow(self, index) for index in range(len(self.projections))))

@dataclass(frozen=True)
class ExactSourceWindow(SourceEditWindowABC):
    resolution: ExactSourceEditResolution
    projection_index: int

    @cached_property
    def retained_span_index(self) -> SourceRetainedSpanIndex:
        return self.resolution.geometry.exact_span_index(self.replacements)

    def original_span(self, geometry: SourceTextGeometry) -> SourceOffsetSpan:
        if geometry.source != self.resolution.geometry.source:
            raise ValueError('Exact source window requires its original source geometry')
        return super().original_span(geometry)

    def __post_init__(self) -> None:
        if not 0 <= self.projection_index < len(self.resolution.projections):
            raise ValueError('Exact source window requires an actual resolution projection')

    @property
    def replacements(self) -> tuple[SourceTextSpanReplacement, ...]:
        return self.resolution.projections[self.projection_index][1]

    @cached_property
    def replacement_inputs(self) -> tuple[tuple[SourceTextMutation, SourceTextSpanReplacement], ...]:
        return tuple((occurrence for replacement in self.replacements for occurrence in self.resolution.replacement_inputs[replacement]))

    @cached_property
    def physical_edit(self) -> PhysicalSourceEdit:
        return self.resolution.projections[self.projection_index][0].with_evidence_from((mutation for mutation, replacement in self.replacement_inputs))

    def _project_retained_interiors(self, spans: tuple[SourceTextSpan, ...]) -> tuple[SourceTextSpan, ...]:
        domain = self.original_span(self.resolution.geometry)
        if any((not span.is_within(domain) for span in spans)):
            raise ValueError('Retained source interiors must belong to their physical window')
        return tuple((SourceTextSpan(span.start_offset - domain.start_offset, span.end_offset - domain.start_offset) for span in self.retained_span_index.project(spans)))

@dataclass(frozen=True)
class SourceTextReplacement(CodemodPayloadRecord):
    old_source: str
    new_source: str = ''

    def __post_init__(self) -> None:
        if not self.old_source:
            raise ValueError('Exact source replacement requires non-empty old_source')
        if self.old_source == self.new_source:
            raise ValueError('Exact source replacement must change its source')

    def apply_exactly_once(self, source: str, *, subject: str) -> str:
        match_offset = self.exact_match_offset(source, subject=subject)
        return f'{source[:match_offset]}{self.new_source}{source[match_offset + len(self.old_source):]}'

    def exact_match_offset(self, source: str, *, subject: str) -> int:
        match_count = 0
        match_offset = -1
        search_offset = 0
        while (candidate_offset := source.find(self.old_source, search_offset)) >= 0:
            if match_count == 0:
                match_offset = candidate_offset
            match_count += 1
            search_offset = candidate_offset + 1
        if match_count != 1:
            raise ValueError(f"Expected exactly one match for source text {(self.old_source if len(self.old_source) <= 120 else f'{self.old_source[:117]}...')!r} in {subject!r}; found {match_count}")
        return match_offset

@dataclass(frozen=True, kw_only=True)
class SourceTextPatch:
    replacements: tuple[SourceTextReplacement, ...] = codemod_payload_field(PayloadRecordArrayValueCodec(SourceTextReplacement))

    def __post_init__(self) -> None:
        if not self.replacements:
            raise ValueError('Source text patch requires at least one replacement')

    def apply(self, source: str, *, subject: str) -> str:
        replacement_source = source
        for replacement in self.replacements:
            replacement_source = replacement.apply_exactly_once(replacement_source, subject=subject)
        if replacement_source == source:
            raise ValueError('Source text patch leaves its source unchanged')
        return replacement_source

@dataclass(frozen=True)
class SourceNodeSpan:
    node: ast.stmt
    decorator_policy: type[SourceNodeDecoratorPolicy] = Exclude
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_end_line: object = None

    @property
    def start_line(self):
        return self.decorator_policy.start_line(self.node)

    @property
    def end_line(self):
        return self._fn_end_line(self) if self._fn_end_line is not None else self.node.end_lineno or self.node.lineno

    @property
    def line_span(self):
        return SourceLineSpan(start_line=self.start_line, end_line=self.end_line)

def ExtendedNodeSpan(node, decorator_policy=Exclude, *, through: ast.stmt) -> SourceNodeSpan:
    return SourceNodeSpan(node=node, decorator_policy=decorator_policy, _state=(through,), _fn_end_line=lambda self: self._state[0].end_lineno or self._state[0].lineno)

@dataclass(frozen=True)
class SourceRetainedSpanIndex:
    geometry: SourceTextGeometry
    ordered_inputs: tuple[SourceIntervalProjectionABC, ...]

    def __post_init__(self) -> None:
        self._prefix_deltas

    @cached_property
    def _domain(self) -> SourceTextSpan:
        return SourceTextSpan(0, self.geometry.end_offset)

    @cached_property
    def _input_spans(self) -> tuple[SourceOffsetSpan, ...]:
        spans = tuple((item.original_span(self.geometry) for item in self.ordered_inputs))
        if any((not span.is_within(self._domain) for span in spans)):
            raise ValueError('Projection input interval must fit its original source')
        if any((second.start_offset < first.end_offset for first, second in pairwise(spans))):
            raise ValueError('Projection input intervals require monotone nonoverlap')
        return spans

    @cached_property
    def _replacement_lengths(self) -> tuple[int, ...]:
        lengths = tuple((item.replacement_length for item in self.ordered_inputs))
        if any((length < 0 for length in lengths)):
            raise ValueError('Projection replacement lengths must be nonnegative')
        return lengths

    @cached_property
    def _disruption_indices(self) -> tuple[int, ...]:
        return tuple((index for index, (span, length) in enumerate(zip(self._input_spans, self._replacement_lengths, strict=True)) if span.start_offset != span.end_offset or length))

    @cached_property
    def _starts(self) -> tuple[int, ...]:
        return tuple((self._input_spans[index].start_offset for index in self._disruption_indices))

    @cached_property
    def _ends(self) -> tuple[int, ...]:
        return tuple((self._input_spans[index].end_offset for index in self._disruption_indices))

    @cached_property
    def _prefix_deltas(self) -> tuple[int, ...]:
        deltas = [0]
        for index in self._disruption_indices:
            span = self._input_spans[index]
            deltas.append(deltas[-1] + self._replacement_lengths[index] - (span.end_offset - span.start_offset))
        return tuple(deltas)

    def project(self, spans: Iterable[SourceTextSpan]) -> tuple[SourceTextSpan, ...]:
        spans = tuple(spans)
        projected: dict[int, SourceTextSpan] = {}
        interiors: dict[int, list[tuple[int, SourceTextSpan]]] = {}
        for position, span in enumerate(spans):
            if not span.is_within(self._domain) or span.start_offset == span.end_offset:
                raise ValueError('Retained source span must be nonempty and fit its source')
            if (preceding := bisect_right(self._ends, span.start_offset)) == (following := bisect_left(self._starts, span.end_offset)):
                delta = self._prefix_deltas[preceding]
                projected[position] = SourceTextSpan(span.start_offset + delta, span.end_offset + delta)
            elif following == preceding + 1 and span.is_within(self._input_spans[self._disruption_indices[preceding]]):
                interiors.setdefault(preceding, []).append((position, span))
            else:
                raise ValueError('Edited source span has no unchanged-text correspondence across window boundaries')
        for event, occurrences in interiors.items():
            index = self._disruption_indices[event]
            relative_spans = self.ordered_inputs[index].project_retained_interiors(tuple((span for _position, span in occurrences)))
            after_start = self._input_spans[index].start_offset + self._prefix_deltas[event]
            output_domain = SourceTextSpan(0, self._replacement_lengths[index])
            for (position, original), relative in zip(occurrences, relative_spans, strict=True):
                if not relative.is_within(output_domain) or relative.end_offset - relative.start_offset != original.end_offset - original.start_offset:
                    raise ValueError('Retained interior must preserve its extent within replacement output')
                projected[position] = SourceTextSpan(after_start + relative.start_offset, after_start + relative.end_offset)
        return tuple((projected[position] for position in range(len(spans))))

@dataclass(frozen=True)
class SourceTextGeometry(SourceLineSegmentAuthority):
    literal_node_types: ClassVar[tuple[type[ast.expr], ...]] = (ast.Constant, ast.JoinedStr, *((ast.TemplateStr,) if sys.version_info >= (3, 14) else ()))

    def exact_span_index(self, replacements: Iterable[SourceTextSpanReplacement]) -> SourceRetainedSpanIndex:
        return SourceRetainedSpanIndex(self, self.replacements_in_span(0, self.end_offset, replacements))

    @cached_property
    def logical_lines(self) -> tuple[str, ...]:
        return self.lines or ('',)

    def line_anchor_offset(self, line: int) -> int:
        if not 1 <= line <= len(self.line_offsets) + 1:
            raise ValueError('Line anchor is outside source geometry')
        return self.end_offset if line == len(self.line_offsets) + 1 else self.line_offsets[line - 1]

    def enclosing_header_lines_for_insertion(self, insertion_line: int, inserted_lines: tuple[str, ...], *, module_node: ast.Module | None=None) -> tuple[int, ...]:
        if (min_indent := _insertion_indentation(inserted_lines)) <= 0:
            return ()
        if (parsed := module_node) is None:
            try:
                parsed = ast.parse(self.source)
            except SyntaxError:
                return ()
        return tuple(sorted(_enclosing_block_collector(parsed, self.lines, insertion_line, min_indent)))

    def physical_edit_projections(self, *, file_path: str, replacements: Iterable[SourceTextSpanReplacement], rationale: str='', module_node: ast.Module | None=None) -> tuple[tuple[PhysicalSourceEdit, tuple[SourceTextSpanReplacement, ...]], ...]:
        ordered = self.replacements_in_span(0, self.end_offset, replacements)
        line_windows: list[tuple[int, int, list[SourceTextSpanReplacement]]] = []
        insertions: list[tuple[PhysicalSourceEdit, tuple[SourceTextSpanReplacement, ...]]] = []
        for replacement in ordered:
            if (insertion_line := self._line_start_insertion_line(replacement)) is not None:
                inserted_lines = tuple(replacement.replacement_source.splitlines(keepends=True))
                insertions.append((SourceInsertion(file_path=file_path, insertion_line=insertion_line, inserted_lines=inserted_lines, enclosing_header_lines=self.enclosing_header_lines_for_insertion(insertion_line, inserted_lines, module_node=module_node), rationale=rationale), (replacement,)))
                continue
            start_line = self.line_number_for_offset(replacement.start_offset)
            end_line = self.line_number_for_offset(max(replacement.start_offset, replacement.end_offset - 1))
            if line_windows and start_line <= line_windows[-1][1]:
                previous_start, previous_end, previous_replacements = line_windows[-1]
                line_windows[-1] = (previous_start, max(previous_end, end_line), [*previous_replacements, replacement])
                continue
            line_windows.append((start_line, end_line, [replacement]))
        return (*tuple(((SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=start_line, end_line=end_line, replacement_lines=tuple(self.source_with_replacements_in_span(*self.line_span_offsets(start_line, end_line), window_replacements).splitlines(keepends=True)), rationale=rationale), tuple(window_replacements)) for start_line, end_line, window_replacements in line_windows)), *insertions)

    def nominal_edit(self, *, file_path: str, replacements: tuple[SourceTextSpanReplacement, ...], rationale: str='') -> SourceTextMutation:
        return SourceTextMutation(revision=CodemodSourceRevision(file_path, CodemodSourceRevision.hash_source(self.source)), replacements=replacements, rationale=rationale)
    line_offsets = AliasProperty[tuple[int, ...]]('layout.line_offsets')
    end_offset = AliasProperty[int]('layout.end_offset')

    def token_position_offset(self, position: tuple[int, int]) -> int:
        return self.layout.token_position_offset(position)

    def byte_span_offsets(self, span: SourceByteSpan) -> tuple[int, int]:
        return span.character_offsets(self.lines, self.line_offsets)
    token_start_offsets = AliasProperty[tuple[int, ...]]('layout.token_start_offsets')

    def tokens_in_span(self, span: SourceTextSpan) -> tuple[tokenize.TokenInfo, ...]:
        return self.tokens[bisect_left(self.token_start_offsets, span.start_offset):bisect_left(self.token_start_offsets, span.end_offset)]

    def span_contains_comment(self, span: SourceTextSpan) -> bool:
        return any((token.type == tokenize.COMMENT for token in self.tokens_in_span(span)))

    def remove_separated_elements(self, elements: tuple[ast.AST, ...], selected: tuple[ast.AST, ...], body_span: SourceTextSpan) -> tuple[SourceTextSpanReplacement, ...]:
        if not (chosen := frozenset(selected)) or len(chosen) != len(selected) or (not chosen.issubset((ordered := tuple(sorted(elements, key=self.required_node_offsets))))):
            raise ValueError('Element deletion requires unique selected original elements')
        spans = tuple((SourceTextSpan(*self.required_node_offsets(node)) for node in ordered))
        if any((not span.is_within(body_span) for span in spans)):
            raise ValueError('Separated element is outside its source body')
        replacements = []
        for removed, group in groupby(enumerate(ordered), key=lambda item: item[1] in chosen):
            if not removed:
                continue
            run = tuple(group)
            first, last = (run[0][0], run[-1][0])
            if self.span_contains_comment((span := (body_span if len(chosen) == len(ordered) else SourceTextSpan(spans[first].start_offset, spans[last + 1].start_offset) if last + 1 < len(ordered) else SourceTextSpan(spans[first - 1].end_offset, spans[last].end_offset)))):
                raise ValueError('Element deletion would remove a comment')
            replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=span.start_offset, end_offset=span.end_offset, replacement_source=''))
        return tuple(replacements)

    def literal_continuation_lines(self, root: ast.AST) -> frozenset[int]:
        return frozenset((line_number for node in ast.walk(root) if isinstance(node, self.literal_node_types) for line_number in range(node.lineno + 1, SourceByteSpan.require_node(node).end_line_index + 2)))

    def call_argument_span(self, node: ast.Call) -> SourceTextSpan:
        start, end = self.required_node_offsets(node)
        depth = 0
        for token in reversed(self.tokens_in_span(SourceTextSpan(start, end))):
            if (delimiter := source_token_delimiter_for_op(token)) is None:
                continue
            depth, matched = source_token_delimiter_advance_reverse_call_parens(delimiter, depth)
            if matched:
                return SourceTextSpan(self.token_position_offset(token.end), end - 1)
        raise ValueError('Call argument parentheses are unavailable')

    def function_parameter_span(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> SourceTextSpan:
        return SourceTextSpan((parentheses := self.function_parameter_parentheses(node)).start_offset + 1, parentheses.end_offset - 1)

    def function_signature_suffix_span(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> SourceTextSpan:
        parentheses = self.function_parameter_parentheses(node)
        annotation_end = next((self.required_node_offsets(declared_annotation)[1] for declared_annotation in declared_annotations(node)), parentheses.end_offset)
        function_end = self.required_node_offsets(node)[1]
        for token in self.tokens:
            if annotation_end <= self.token_position_offset(token.start) < function_end and token.type == tokenize.OP and (token.string == ':'):
                return SourceTextSpan(parentheses.start_offset, self.token_position_offset(token.end))
        raise ValueError(f'Cannot resolve signature colon for {node.name!r}')

    def function_parameter_parentheses(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> SourceTextSpan:
        function_start, function_end = self.byte_span_offsets(SourceByteSpan.require_node(node))
        indexed_tokens = tuple(((token, self.token_position_offset(token.start), self.token_position_offset(token.end)) for token in self.tokens if token.type != tokenize.ENDMARKER))
        if (definition_index := next((index for index, (token, start_offset, _end_offset) in enumerate(indexed_tokens) if token.type == tokenize.NAME and token.string == 'def' and (function_start <= start_offset < function_end)), None)) is None:
            raise ValueError(f'Cannot resolve parameter span for {node.name!r}')
        opening_offset = None
        depth = 0
        for token, start_offset, end_offset in indexed_tokens[definition_index + 1:]:
            if end_offset > function_end:
                break
            if token.type != tokenize.OP:
                continue
            if token.string == '(' and depth == 0:
                opening_offset = start_offset
            if token.string in '([{':
                depth += 1
            elif token.string in ')]}':
                depth -= 1
                if depth == 0 and opening_offset is not None:
                    return SourceTextSpan(start_offset=opening_offset, end_offset=end_offset)
        raise ValueError(f'Cannot resolve parameter closing for {node.name!r}')

    def node_span_offsets(self, span: SourceNodeSpan) -> tuple[int, int]:
        return self.line_span_offsets(self.node_start_line(span), span.end_line)

    def node_start_line(self, span: SourceNodeSpan) -> int:
        return span.decorator_policy.node_start_line(span.node, self)

    def node_line_span(self, span: SourceNodeSpan) -> SourceLineSpan:
        return SourceLineSpan(self.node_start_line(span), span.end_line)

    def statement_deletion_span(self, span: SourceLineSpan) -> SourceLineSpan:
        if not 1 <= span.start_line <= span.end_line <= len(self.lines):
            raise ValueError('Statement deletion span is outside source geometry')
        if any((line.strip() for line in self.lines[span.end_line:])):
            end_line = span.end_line
            while end_line < len(self.lines) and (not self.lines[end_line].strip()):
                end_line += 1
            return SourceLineSpan(span.start_line, end_line)
        start_line = span.start_line
        while start_line > 1 and (not self.lines[start_line - 2].strip()):
            start_line -= 1
        return SourceLineSpan(start_line, len(self.lines))

    def node_offsets(self, node: ast.AST) -> tuple[int, int] | None:
        return None if (span := SourceByteSpan.from_node(node)) is None or not span.fits_lines(self.lines) else self.byte_span_offsets(span)

    def required_node_offsets(self, node: ast.AST) -> tuple[int, int]:
        if (offsets := self.node_offsets(node)) is None:
            raise ValueError('AST node lacks source offsets')
        return offsets

    def target_span_offsets(self, target: AstTargetDigest) -> tuple[int, int]:
        return (self.line_offsets[target.line - 1], self.line_offsets[target.end_line] if target.end_line < len(self.line_offsets) else self.end_offset)

    def target_source_with_replacements(self, target: AstTargetDigest, replacements: Iterable[SourceTextSpanReplacement]) -> str:
        return self.source_with_replacements_in_span(*self.target_span_offsets(target), replacements)

    def line_indent(self, offset: int) -> str:
        line_start = self.source.rfind('\n', 0, offset) + 1
        if (line_end := self.source.find('\n', offset)) == -1:
            line_end = len(self.source)
        return (line := self.source[line_start:line_end])[:len(line) - len(line.lstrip())]

    def line_prefix(self, offset: int) -> str:
        return self.source[self.source.rfind('\n', 0, offset) + 1:offset]

    def source_with_replacements_in_span(self, span_start: int, span_end: int, replacements: Iterable[SourceTextSpanReplacement]) -> str:
        fragments = []
        cursor = span_start
        for replacement in self.replacements_in_span(span_start, span_end, replacements):
            fragments.extend((self.source[cursor:replacement.start_offset], replacement.replacement_source))
            cursor = replacement.end_offset
        fragments.append(self.source[cursor:span_end])
        return ''.join(fragments)

    def physical_edits(self, *, file_path: str, replacements: Iterable[SourceTextSpanReplacement], rationale: str='') -> tuple[PhysicalSourceEdit, ...]:
        return tuple((edit for edit, _window in self.physical_edit_projections(file_path=file_path, replacements=replacements, rationale=rationale)))

    def _line_start_insertion_line(self, replacement: SourceTextSpanReplacement) -> int | None:
        if replacement.start_offset != replacement.end_offset:
            return None
        for line_index, line_offset in enumerate(self.line_offsets):
            if replacement.start_offset == line_offset:
                return line_index + 1
        return len(self.lines) + 1 if replacement.start_offset == self.end_offset else None

    def line_number_for_offset(self, offset: int) -> int:
        line_number = 1
        for candidate_line, line_offset in enumerate(self.line_offsets, start=1):
            if line_offset > offset:
                break
            line_number = candidate_line
        return line_number

    def replacements_in_span(self, span_start: int, span_end: int, replacements: Iterable[SourceTextSpanReplacement]) -> tuple[SourceTextSpanReplacement, ...]:
        if not (target := SourceTextSpan(span_start, span_end)).is_within(SourceTextSpan(0, self.end_offset)):
            raise ValueError(f'Replacement target span must fit the source geometry: {span_start}:{span_end}')
        replacement_by_span: dict[SourceTextSpan, SourceTextSpanReplacement] = {}
        for replacement in replacements:
            if not replacement.is_within(target):
                raise ValueError(f'Offset replacement must fit its target span: {replacement.start_offset}:{replacement.end_offset} outside {span_start}:{span_end}')
            if (existing := replacement_by_span.get((replacement_span := SourceTextSpan(start_offset=replacement.start_offset, end_offset=replacement.end_offset)))) is None:
                replacement_by_span[replacement_span] = replacement
                continue
            if existing.replacement_source != replacement.replacement_source:
                raise PhysicalSourceEditConflictError(f'Offset replacements assign different source to the same span: {replacement.start_offset}:{replacement.end_offset}')
        ordered = sorted_tuple(replacement_by_span.values(), key=lambda item: (item.start_offset, item.end_offset))
        for first, second in pairwise(ordered):
            if first.overlaps(second):
                raise PhysicalSourceEditConflictError(f'Offset replacement spans overlap: {first.start_offset}:{first.end_offset} and {second.start_offset}:{second.end_offset}')
        return ordered

    def line_span_offsets(self, start_line: int, end_line: int) -> tuple[int, int]:
        if start_line > end_line:
            raise ValueError('Physical line span must be nonempty')
        return (self.line_anchor_offset(start_line), self.line_anchor_offset(end_line + 1))

@dataclass(frozen=True)
class SourceTargetEditor:
    sources: Mapping[str, str]
    target: AstTargetDigest
    first_line: int | None = None

    @property
    def file_lines(self) -> list[str]:
        return list(SourceTextGeometry(self.sources[self.target.file_path]).logical_lines)

    @property
    def start_line(self) -> int:
        return self.target.line if self.first_line is None else self.first_line

    @property
    def target_lines(self) -> list[str]:
        return self.file_lines[self.start_line - 1:self.target.end_line]

    def replacement_source(self, replacements: Iterable[SourceEditWindowABC]) -> str:
        lines = self.target_lines
        for window in reversed(self.ordered_windows(replacements)):
            replacement = window.physical_edit
            lines[replacement.start_line - self.start_line:replacement.end_line - self.start_line + 1] = list(replacement.replacement_lines)
        return ''.join(lines)

    def exact_text_replacement(self, replacement: SourceTextReplacement, *, rationale: str='') -> SourceSpanEdit:
        target_source = ''.join(self.target_lines)
        start_offset = replacement.exact_match_offset(target_source, subject=self.target.qualname)
        end_offset = start_offset + len(replacement.old_source)
        target_line_offsets = SourceTextGeometry(target_source).line_offsets
        start_index = self._line_index_for_offset(start_offset, target_line_offsets)
        end_index = self._line_index_for_offset(max(start_offset, end_offset - 1), target_line_offsets)
        span_source = ''.join(self.target_lines[start_index:end_index + 1])
        return SourceSpanEdit.from_replacement_lines(file_path=self.target.file_path, start_line=self.start_line + start_index, end_line=self.start_line + end_index, replacement_lines=SourceTargetEditor.source_lines(f'{span_source[:start_offset - target_line_offsets[start_index]]}{replacement.new_source}{span_source[end_offset - target_line_offsets[start_index]:]}'), rationale=rationale or f'Replace source text inside {self.target.qualname!r}.')

    def exact_text_patch(self, patch: SourceTextPatch, *, rationale: str='') -> PhysicalSourceEdit:
        return self.minimal_replacement_edit(patch.apply(''.join(self.target_lines), subject=self.target.qualname), rationale=rationale or f'Patch exact source text inside {self.target.qualname!r}.')

    def minimal_replacement_edit(self, replacement_source: str, *, rationale: str='') -> PhysicalSourceEdit:
        if replacement_source == ''.join((current_lines := tuple(self.target_lines))):
            raise ValueError('Target replacement leaves its source unchanged')
        replacement_lines = self.source_lines(replacement_source)
        prefix_count = 0
        for current_line, replacement_line in zip(current_lines, replacement_lines):
            if current_line != replacement_line:
                break
            prefix_count += 1
        suffix_count = 0
        unmatched_count = min(len(current_lines), len(replacement_lines)) - prefix_count
        while suffix_count < unmatched_count and current_lines[-suffix_count - 1] == replacement_lines[-suffix_count - 1]:
            suffix_count += 1
        return SourceLineSpan(start_line=self.start_line + prefix_count, end_line=self.start_line + len(current_lines) - suffix_count - 1).line_replacement(file_path=self.target.file_path, replacement_lines=replacement_lines[prefix_count:len(replacement_lines) - suffix_count], rationale=rationale)

    def ordered_windows(self, windows: Iterable[SourceEditWindowABC]) -> tuple[SourceEditWindowABC, ...]:
        ordered_windows = sorted_tuple(windows, key=lambda window: (window.physical_edit.start_line, window.physical_edit.end_line))
        previous_end = self.start_line - 1
        for window in ordered_windows:
            if (replacement := window.physical_edit).file_path != self.target.file_path:
                raise ValueError(f'Replacement file {replacement.file_path!r} does not match target file {self.target.file_path!r}')
            if replacement.start_line < self.start_line or replacement.end_line > self.target.end_line:
                raise ValueError(f'Replacement {replacement.start_line}:{replacement.end_line} is outside target {self.target.qualname!r}')
            if replacement.start_line <= previous_end:
                raise ValueError(f'Overlapping line replacements in {self.target.file_path!r} at line {replacement.start_line}')
            previous_end = replacement.end_line
        return ordered_windows

    def indentation_for_line(self, line_number: int) -> str:
        return (line := self.file_lines[line_number - 1])[:len(line) - len(line.lstrip())]

    @staticmethod
    def source_lines(source: str) -> tuple[str, ...]:
        if source and (not source.endswith(('\n', '\r'))):
            source = f'{source}\n'
        return tuple(source.splitlines(keepends=True))

    @staticmethod
    def _line_index_for_offset(offset: int, line_offsets: tuple[int, ...]) -> int:
        index = 0
        for candidate_index, line_offset in enumerate(line_offsets):
            if line_offset > offset:
                break
            index = candidate_index
        return index

@dataclass(frozen=True)
class SourceLineSpan:
    start_line: int
    end_line: int

    @classmethod
    def from_offsets(cls, geometry: SourceTextGeometry, start_offset: int, end_offset: int) -> Self:
        return cls(start_line=cls.line_number_for_offset(geometry, start_offset), end_line=cls.line_number_for_offset(geometry, max(start_offset, end_offset - 1)))

    @staticmethod
    def line_number_for_offset(geometry: SourceTextGeometry, offset: int) -> int:
        line_number = 1
        for index, line_offset in enumerate(geometry.line_offsets):
            if line_offset > offset:
                break
            line_number = index + 1
        return line_number

    def overlaps(self, other: SourceLineSpan) -> bool:
        return self.start_line <= other.end_line and other.start_line <= self.end_line

    def source_from(self, source: str) -> str:
        return ''.join(source.splitlines(keepends=True)[self.start_line - 1:self.end_line])

    def line_replacement(self, *, file_path: str, replacement_lines: tuple[str, ...], rationale: str='') -> PhysicalSourceEdit:
        return SourceInsertion(file_path=file_path, insertion_line=self.start_line, inserted_lines=replacement_lines, rationale=rationale) if self.start_line > self.end_line else SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=self.start_line, end_line=self.end_line, replacement_lines=replacement_lines, rationale=rationale)

    def line_deletion(self, *, file_path: str, rationale: str='') -> SourceSpanDeletion:
        return SourceSpanDeletion(file_path=file_path, span=self, rationale=rationale)

def _joined_rationales(rationales: Iterable[str]) -> str:
    return ' '.join(tuple(dict.fromkeys((item for item in rationales if item))))

@dataclass(frozen=True, kw_only=True)
class SourceRewriteDelta(ReplacementSource):
    operation: ClassVar[RewriteOperation] = RewriteOperation.REPLACE_TARGET
    rationale: str = ''
    contributors: tuple[SourceRewriteContributor, ...] = ()

@dataclass(frozen=True, kw_only=True)
class PlannedSourceRewrite(SourceRewriteDelta):
    target_id: str

@dataclass(frozen=True, kw_only=True)
class SimulatedSourceRewrite(SourceTargetSpan, SourceRewriteDelta):
    replacement_source: str = field()
    original_source: str = field()
    report_operation = property(lambda self: self.operation)

@dataclass(frozen=True)
class ResolvedSourceRewrite:
    rewrite: PlannedSourceRewrite
    target: AstTargetDigest

class PlannedRewriteConflictError(ValueError):

    def __init__(self, first: ResolvedSourceRewrite, second: ResolvedSourceRewrite) -> None:
        self.first = first
        self.second = second
        super().__init__(f'Conflicting planned rewrites overlap in {first.target.file_path!r}: {first.target.target_id!r} and {second.target.target_id!r}')

    def __reduce__(self) -> tuple[type[PlannedRewriteConflictError], tuple[ResolvedSourceRewrite, ResolvedSourceRewrite]]:
        return (type(self), (self.first, self.second))

@dataclass(frozen=True)
class PlannedRewriteSelectionAuthority:
    source_index: SourceIndex

    def resolved_rewrites(self, rewrites: Iterable[PlannedSourceRewrite]) -> tuple[ResolvedSourceRewrite, ...]:
        ordered = sorted_tuple(tuple((ResolvedSourceRewrite(rewrite=rewrite, target=self.required_target(rewrite)) for rewrite in self.coalesced_exact_rewrites(rewrites))), key=self.resolved_sort_key)
        self.require_disjoint(ordered)
        return ordered

    @staticmethod
    def coalesced_exact_rewrites(rewrites: Iterable[PlannedSourceRewrite]) -> tuple[PlannedSourceRewrite, ...]:
        rewrites_by_edit: dict[tuple[str, str], PlannedSourceRewrite] = {}
        for rewrite in rewrites:
            if (existing := rewrites_by_edit.get((edit_key := (rewrite.target_id, rewrite.replacement_source)))) is None:
                rewrites_by_edit[edit_key] = rewrite
                continue
            rewrites_by_edit[edit_key] = replace(existing, rationale=_joined_rationales((existing.rationale, rewrite.rationale)), contributors=SourceRewriteContributor.merge(existing.contributors, rewrite.contributors))
        return tuple(rewrites_by_edit.values())

    def select(self, rewrites: Iterable[PlannedSourceRewrite]) -> tuple[PlannedSourceRewrite, ...]:
        return tuple((item.rewrite for item in self.resolved_rewrites(rewrites)))

    def required_target(self, rewrite: PlannedSourceRewrite) -> AstTargetDigest:
        if (target := self.source_index.target_by_id.get(rewrite.target_id)) is None:
            raise KeyError(f'Unknown source-index target id: {rewrite.target_id}')
        return target

    @staticmethod
    def resolved_sort_key(item: ResolvedSourceRewrite) -> tuple[str, int, int, str]:
        return (item.target.file_path, item.target.line, -item.target.end_line, item.target.qualname)

    @classmethod
    def require_disjoint(cls, rewrites: tuple[ResolvedSourceRewrite, ...]) -> None:
        previous: ResolvedSourceRewrite | None = None
        for rewrite in rewrites:
            if previous is not None and cls.overlaps(previous.target, rewrite.target):
                raise PlannedRewriteConflictError(previous, rewrite)
            previous = rewrite

    @staticmethod
    def overlaps(first: AstTargetDigest, second: AstTargetDigest) -> bool:
        return first.file_path == second.file_path and first.line <= second.end_line and (second.line <= first.end_line)

@dataclass(frozen=True)
class CodemodSourceRevision(CodemodPayloadRecord):
    file_path: str
    source_hash: str | None

    @classmethod
    def capture(cls, sources_by_file_path: Mapping[str, str], *, required_paths: Iterable[str]=(), known_hashes: Mapping[str, str] | None=None) -> tuple[CodemodSourceRevision, ...]:
        return tuple((cls.from_sources(path, sources_by_file_path, known_hashes=known_hashes) for path in sorted(set(sources_by_file_path).union(required_paths))))

    @classmethod
    def from_sources(cls, file_path: str, sources_by_file_path: Mapping[str, str], *, known_hashes: Mapping[str, str] | None=None) -> CodemodSourceRevision:
        if (source := sources_by_file_path.get(file_path)) is None:
            source_hash: str | None = None
        else:
            source_hash = cached if known_hashes is not None and (cached := known_hashes.get(file_path)) is not None else cls.hash_source(source)
        return cls(file_path=file_path, source_hash=source_hash)
    hash_source = staticmethod(python_source_cache_signature)

    def matches_source(self, source: str | None) -> bool:
        return self.source_hash is None if source is None else self.source_hash == self.hash_source(source)

    def require_path_state(self, path: Path | None=None, *, encoding: str='utf-8') -> None:
        if not (source_path := (Path(self.file_path) if path is None else path)).exists():
            current_source = Repository.virtual_source_text(source_path) if path is None else None
        elif source_path.is_file():
            current_source = read_source_text(source_path, encoding=encoding)
        else:
            raise CodemodSourceRevisionError(f'Codemod source path is not a file: {source_path}')
        if not self.matches_source(current_source):
            raise CodemodSourceRevisionError(f'Codemod source changed after simulation: {self.file_path}')

class CodemodSourceRevisionError(ValueError):
    pass

def _enclosing_block_collector(_root: ast.AST, lines: Sequence[str], insertion_line: int, min_indent: int):
    headers: set[int] = set()

    def _record_block(node: ast.stmt) -> None:
        if node.lineno >= insertion_line:
            return
        if node.col_offset < min_indent and (insertion_line <= (end_lineno := (node.end_lineno or node.lineno)) + 1 or _gap_preserves_block(lines, end_lineno, insertion_line, node.col_offset)):
            headers.add(node.lineno)
        visit_children(node, _visit)

    def _visit(_node: ast.AST) -> None:
        match _node:
            case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.If() | ast.For() | ast.AsyncFor() | ast.While() | ast.With() | ast.AsyncWith() | ast.Try() | ast.TryStar() | ast.Match():
                _record_block(_node)
            case _:
                visit_children(_node, _visit)
    _visit(_root)
    return headers

def _insertion_indentation(inserted_lines: tuple[str, ...]) -> int:
    return min(indents) if (indents := tuple((len(line) - len(line.lstrip(' \t')) for line in inserted_lines if line.strip()))) else 0

def _gap_preserves_block(lines: Sequence[str], end_lineno: int, insertion_line: int, block_col_offset: int) -> bool:
    for line in lines[end_lineno:insertion_line - 1]:
        if not (stripped := line.lstrip(' \t')).strip():
            continue
        if not stripped.startswith('#') or len(line) - len(stripped) <= block_col_offset:
            return False
    return True
