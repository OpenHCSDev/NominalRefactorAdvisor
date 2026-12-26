from __future__ import annotations
from nominal_refactor_advisor.codemod_payload import PayloadValue
import os
import re
from abc import abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Self, cast
from nominal_refactor_advisor.codemod_paths import SourcePathResolutionAuthority
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord, IntegerPayloadValueCodec, OptionalStringArrayPayloadValueCodec, OptionalStringPayloadValueCodec, PayloadValueCodec, RequiredStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.source_index import AstTargetDigest, AstTargetNodeKind, SourceIndex, SourceTargetIdentity
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.source_operand_provenance import SourceOperandOrigin
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind

@dataclass(frozen=True)
class SourceRewriteTarget(SourceTargetIdentity[str | None], CodemodPayloadRecord):
    target_id: str | None = None
    qualname: str | None = codemod_payload_field(OptionalStringPayloadValueCodec(), field_name='target_qualname', default=None)
    file_path: str | None = None
    source_inputs: tuple[CodemodPayloadRecord, ...] = ()

    def __post_init__(self) -> None:
        if self.file_path is not None:
            object.__setattr__(self, 'file_path', os.fspath(self.file_path))

    @classmethod
    def from_semantic_target(cls, target: AstTargetDigest) -> Self:
        return cls(file_path=target.file_path, qualname=target.qualname)

    @classmethod
    def for_symbol(cls, file_path: str | os.PathLike[str], qualname: str) -> Self:
        return cls(file_path=os.fspath(file_path), qualname=qualname)

    @classmethod
    def from_evidence(cls, source_index: SourceIndex, evidence: SourceLocation) -> Self:
        return cls(target_id=enclosing.target_id) if (enclosing := source_index.targets_by_file.smallest_enclosing_target(evidence.file_path, evidence.line, evidence.line)) is not None else cls.for_symbol(evidence.file_path, evidence.symbol)

    def optional_file_path(self, source_index: SourceIndex) -> str | None:
        return None if self.file_path is None else SourcePathResolutionAuthority.from_source_index(self.file_path, source_index).required_path()

    def required_file_path(self, source_index: SourceIndex) -> str:
        if (file_path := self.optional_file_path(source_index)) is None:
            raise ValueError('Source rewrite target requires file_path')
        return file_path

    def optional_target_id(self, source_index: SourceIndex, *, eligible_target_ids: Iterable[str] | None=None) -> str | None:
        eligible_ids = set(eligible_target_ids) if eligible_target_ids is not None else None
        if self.target_id is not None:
            return self.target_id if self.target_id in source_index.target_by_id and (eligible_ids is None or self.target_id in eligible_ids) else None
        file_path = self.optional_file_path(source_index)
        return self._optional_module_target_id(source_index, eligible_ids, file_path) if self.qualname is None else None if len((matching_target_ids := [target.target_id for target in self.candidate_targets(source_index, file_path) if eligible_ids is None or target.target_id in eligible_ids])) != 1 else matching_target_ids[0]

    def _optional_module_target_id(self, source_index: SourceIndex, eligible_target_ids: set[str] | None, file_path: str | None) -> str | None:
        return None if file_path is None else None if len((matching_target_ids := [target.target_id for target in source_index.targets_by_file[file_path] if target.node_kind.is_module and (eligible_target_ids is None or target.target_id in eligible_target_ids)])) != 1 else matching_target_ids[0]

    def candidate_targets(self, source_index: SourceIndex, file_path: str | None) -> tuple[AstTargetDigest, ...]:
        return () if self.qualname is None else (() if file_path not in source_index.targets_by_file else tuple((target for target in source_index.targets_by_file[file_path] if target.qualname == self.qualname))) if file_path is not None else source_index.targets_by_qualname.tuple_for_key(self.qualname)

    def required_target_id(self, source_index: SourceIndex, *, eligible_target_ids: Iterable[str] | None=None) -> str:
        if (target_id := self.optional_target_id(source_index, eligible_target_ids=eligible_target_ids)) is not None:
            return target_id
        raise ValueError('Source rewrite target did not resolve to exactly one eligible source-index target')

    def of(self, snapshot, cls):
        NeedsInput.fail_if(self.file_path is None or self.qualname is None, 'a moved class needs its module and name', NeededInput.OPERATION)
        return cls.of_roots(snapshot, self.file_path, (self.qualname,))

class SourcePathPayloadValueCodec(RequiredStringPayloadValueCodec):

    def nested_records(self, value):
        return (SourceRewriteTarget(file_path=cast(str, self.serialize(value))),)

@dataclass(frozen=True)
class SourceRewriteReferences(CodemodPayloadRecord):

    def referenced_source_targets(self):
        return self.records_of_type(SourceRewriteTarget)

@dataclass(frozen=True)
class SourceRewriteTargetPreflightDetail(CodemodPayloadRecord):
    target: SourceRewriteTarget

@dataclass(frozen=True, kw_only=True)
class SourceRewriteTargetReference(SourceRewriteReferences):
    target: SourceRewriteTarget = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.FLATTENED_PAYLOAD_RECORD_VALUE_CODEC, record_type=SourceRewriteTarget), default_factory=SourceRewriteTarget)

@dataclass(frozen=True, kw_only=True)
class SourceRewritePlanItem(SourceRewriteTargetReference):
    rationale: str = ''

    def rationale_text(self, default: str) -> str:
        return self.rationale if self.rationale else default

    @classmethod
    @abstractmethod
    def operation_key(cls) -> str:
        raise NotImplementedError

@dataclass(frozen=True)
class CodemodTargetSelection:
    target_ids: tuple[str, ...]

    @property
    def is_empty(self):
        return not self.target_ids

    def digests(self, source_index):
        return tuple((source_index.target_by_id[target_id] for target_id in self.target_ids))

@dataclass(frozen=True)
class SelectionCountExpectation(CodemodPayloadRecord):
    omit_none_payload_values: ClassVar[bool] = True
    minimum: int | None = codemod_payload_field(IntegerPayloadValueCodec(), field_name='min', default=None)
    maximum: int | None = codemod_payload_field(IntegerPayloadValueCodec(), field_name='max', default=None)
    exact: int | None = None

    @classmethod
    def from_json_value(cls, value: PayloadValue) -> SelectionCountExpectation:
        expectation = super().from_json_value(value)
        expectation.validate_definition()
        return expectation

    @property
    def is_empty(self) -> bool:
        return self.minimum is None and self.maximum is None and (self.exact is None)

    def validate_definition(self) -> None:
        if self.minimum is not None and self.maximum is not None and (self.minimum > self.maximum):
            raise ValueError('selection_count min cannot exceed max')
        if self.exact is None:
            return
        if self.minimum is not None and self.exact < self.minimum:
            raise ValueError('selection_count exact cannot be less than min')
        if self.maximum is not None and self.exact > self.maximum:
            raise ValueError('selection_count exact cannot exceed max')

    def require_actual_count(self, actual_count: int) -> None:
        self.validate_definition()
        if self.exact is not None and actual_count != self.exact:
            raise ValueError(f'Selected-target operation expected exactly {self.exact} target(s), but selector resolved {actual_count}')
        if self.minimum is not None and actual_count < self.minimum:
            raise ValueError(f'Selected-target operation expected at least {self.minimum} target(s), but selector resolved {actual_count}')
        if self.maximum is not None and actual_count > self.maximum:
            raise ValueError(f'Selected-target operation expected at most {self.maximum} target(s), but selector resolved {actual_count}')

@dataclass(frozen=True)
class NodeKindArrayPayloadValueCodec(OptionalStringArrayPayloadValueCodec):

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> tuple[AstTargetNodeKind, ...]:
        return tuple((AstTargetNodeKind(value) for value in super().read(payload, field_name)))

    def serialize(self, value: object) -> PayloadValue:
        if not isinstance(value, (list, tuple)) or not all((isinstance(item, AstTargetNodeKind) for item in value)):
            raise TypeError('node-kind payload codec requires AstTargetNodeKind values')
        return tuple((item.value for item in value))

def _selectioncountpayloadvaluecodec_serialize(self, value: object) -> PayloadValue:
    if not isinstance(value, SelectionCountExpectation):
        raise TypeError('selection-count payload codec requires SelectionCountExpectation')
    return None if value.is_empty else value.to_payload()
SelectionCountPayloadValueCodec = PayloadValueCodec(_fn_serialize=_selectioncountpayloadvaluecodec_serialize, _fn_read=lambda self, payload, field_name: SelectionCountExpectation() if (value := payload.get(field_name)) is None else SelectionCountExpectation.from_json_value(value))

@dataclass(frozen=True, kw_only=True)
class DeclaredCallSelection:
    callee: SourceRewriteTarget = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC, record_type=SourceRewriteTarget))
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)

@dataclass(frozen=True)
class RegexPatternSet:
    patterns: tuple[re.Pattern[str], ...] = ()

    @classmethod
    def from_patterns(cls, patterns: Iterable[str]) -> RegexPatternSet:
        try:
            return cls(tuple((re.compile(pattern) for pattern in patterns)))
        except re.error as error:
            raise ValueError(f'Invalid selector regex pattern: {error}') from error

    def matches(self, value: str) -> bool:
        return True if not self.patterns else any((pattern.search(value) is not None for pattern in self.patterns))

@dataclass(frozen=True)
class CallSiteDigest:
    file_path: str
    line: int
    symbol: str
    enclosing_target_id: str | None = None

    @property
    def source_location(self):
        return SourceLocation(self.file_path, self.line, self.symbol)
