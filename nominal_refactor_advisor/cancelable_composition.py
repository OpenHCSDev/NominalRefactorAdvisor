from __future__ import annotations
from nominal_refactor_advisor.source_index import AstTargetDigest
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.source_index import SourceIndex
import ast
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce
from typing import ClassVar
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import FunctionDefinitionNode
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.semantic_match import Maybe
from nominal_refactor_advisor.taxonomy import AttributedStrEnum
@dataclass(frozen=True, kw_only=True)
class _ProductForward:
    carrier_name: str
    source_name: str
    field_names: tuple[str, ...]
    @classmethod
    def from_fields(cls, *, carrier_name, source_name, field_names): return Maybe.of(sorted_tuple(set(field_names))).filter(lambda unique_fields: len(unique_fields) >= 2).map(lambda unique_fields: cls(carrier_name=carrier_name, source_name=source_name, field_names=unique_fields)).unwrap_or_none()
    @classmethod
    def from_intersection(cls, packed, unpacked): return cls.from_fields(carrier_name=packed.carrier_name, source_name=packed.source_name, field_names=tuple(set(packed.field_names) & set(unpacked.product_fields)))

@dataclass(frozen=True, kw_only=True)
class _CancelableCompositionProjectionABC(ABC):
    load_bearing_bonus: int | None = None
    _fn_product_forward: object = None
    def product_forward(self, node: FunctionDefinitionNode) -> _ProductForward | None: return self._fn_product_forward(self, node)
    def __call__(self): return self

def __productpackforwardprojection_product_forward(self, node: FunctionDefinitionNode) -> _ProductForward | None:
    match node.body:
        case [ast.Return(value=ast.Call() as call)]: return product_forward_call_authority_product_forward((call))
        case _: return None
_ProductPackForwardProjection = _CancelableCompositionProjectionABC(load_bearing_bonus=25, _fn_product_forward=__productpackforwardprojection_product_forward)
def __packunpackforwardprojection_product_forward(self, node: FunctionDefinitionNode) -> _ProductForward | None:
    match node.body:
        case [ast.Assign(targets=[ast.Name(id=carrier_variable_name)], value=ast.Call() as pack_call), ast.Return(value=ast.expr() as returned_value)]:
            return Maybe.of(product_forward_call_authority_product_forward((pack_call))).combine(lambda _packed: ProductForwardFieldProjection.from_return_value(returned_value, carrier_variable_name), _ProductForward.from_intersection).unwrap_or_none()
        case _: return None
_PackUnpackForwardProjection = _CancelableCompositionProjectionABC(load_bearing_bonus=75, _fn_product_forward=__packunpackforwardprojection_product_forward)
class CancelableCompositionKind(AttributedStrEnum):
    PRODUCT_PACK_FORWARD = ('product_pack_forward', _ProductPackForwardProjection())
    PACK_UNPACK_FORWARD = ('pack_unpack_forward', _PackUnpackForwardProjection())
    _projection: _CancelableCompositionProjectionABC
    load_bearing_bonus = AliasProperty('_projection.load_bearing_bonus')
    def signal_for(self, authority: CancelableCompositionSignalTargetAuthority) -> CancelableCompositionSignal | None: return Maybe.of(self._projection.product_forward(authority.node)).map(lambda product: authority.cancelable_signal(self, product)).unwrap_or_none()
@dataclass(frozen=True, kw_only=True)
class CancelableCompositionSignal:
    qualname: str
    line: int
    end_line: int
    target_id: str
    file_path: str
    carrier_name: str
    source_name: str
    field_names: tuple[str, ...]
    composition_kind: CancelableCompositionKind
    covered_finding_ids: tuple[str, ...] = ()
    @property
    def field_count(self): return len(self.field_names)
    @property
    def covered_finding_count(self): return len(self.covered_finding_ids)
    @property
    def target_ids(self): return (self.target_id,)

@dataclass(frozen=True)
class CancelableCompositionSignalTargetAuthority:
    source_index: SourceIndex
    target: AstTargetDigest
    node: FunctionDefinitionNode
    def signal(self): return next(filter(lambda signal: signal is not None, (kind.signal_for(self) for kind in CancelableCompositionKind)), None)
    def cancelable_signal(self, composition_kind, product_forward): return CancelableCompositionSignal(target_id=self.target.target_id, file_path=self.target.file_path, qualname=self.target.qualname, line=self.target.line, end_line=self.target.end_line, composition_kind=composition_kind, carrier_name=product_forward.carrier_name, source_name=product_forward.source_name, field_names=product_forward.field_names, covered_finding_ids=self.source_index.finding_ids_for_target_id(self.target.target_id))

@dataclass(frozen=True)
class ProductForwardFieldProjection:
    source_name: str | None = None
    field_names: tuple[str, ...] = ()
    @classmethod
    def from_arguments(cls, arguments: Sequence[ast.expr], keywords: Sequence[ast.keyword]=(), *, source_name: str | None=None) -> ProductForwardFieldProjection | None:
        positional_projection = reduce(lambda projection, argument: projection.project(lambda fields: fields.with_positional_argument(argument)), arguments, Maybe.of(cls(source_name=source_name)))
        return reduce(lambda projection, keyword: projection.project(lambda fields: fields.with_keyword(keyword)), keywords, positional_projection).unwrap_or_none()
    @classmethod
    def from_return_value(cls, value: ast.AST, carrier_variable_name: str) -> ProductForwardFieldProjection | None:
        match value:
            case ast.Call(args=arguments, keywords=keywords): return cls.from_arguments(arguments, keywords, source_name=carrier_variable_name)
            case ast.Tuple(elts=arguments) | ast.List(elts=arguments): return cls.from_arguments(arguments, source_name=carrier_variable_name)
            case _: return None
    @property
    def product_fields(self) -> tuple[str, ...]: return sorted_tuple(set(self.field_names))
    def with_positional_argument(self, argument: ast.expr) -> ProductForwardFieldProjection | None: return Maybe.of(ExpressionReference.decoded(argument).attribute_projection).project(lambda projected: self.with_projected_field(*projected)).unwrap_or_none()
    def with_keyword(self, keyword: ast.keyword) -> ProductForwardFieldProjection | None:
        return Maybe.of(keyword.arg).combine(lambda _keyword_name: ExpressionReference.decoded(keyword.value).attribute_projection, lambda keyword_name, projected: (keyword_name, *projected)).filter(lambda projection: projection[0] == projection[2]).project(lambda projection: self.with_projected_field(projection[1], projection[2])).unwrap_or_none()
    def with_projected_field(self, candidate_source_name: str, field_name: str) -> ProductForwardFieldProjection | None:
        return Maybe.of(candidate_source_name).filter(lambda source_name: self.source_name in (None, source_name)).map(lambda source_name: ProductForwardFieldProjection(source_name=source_name, field_names=(*self.field_names, field_name))).unwrap_or_none()
    def product_forward(self, carrier_name: str) -> _ProductForward | None: return Maybe.of(self.source_name).project(lambda source_name: _ProductForward.from_fields(carrier_name=carrier_name, source_name=source_name, field_names=self.product_fields)).unwrap_or_none()
def product_forward_call_authority_product_forward(self: ast.Call):
    return Maybe.of(ExpressionReference.decoded(self.func).qualified_name).combine(lambda carrier_name: product_forward_call_authority_field_projection(self), lambda carrier_name, projection: projection.product_forward(carrier_name)).unwrap_or_none()

def product_forward_call_authority_field_projection(self: ast.Call):
    return ProductForwardFieldProjection.from_arguments(self.args, self.keywords)
