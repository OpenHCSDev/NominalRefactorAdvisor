"""Original source operands for native binary-operation obligations."""

from __future__ import annotations

import ast
from functools import cached_property

from nominal_refactor_advisor.captured_reference import (
    CapturedReferenceResolution,
    CompletedSourceOperation,
    SourceOperationAuthority,
)
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.product_flow import (
    BinaryResultValue,
    CompactFlowValue,
    CompactValueUse,
)


class NativeBinaryOperands(SourceOperationAuthority):
    """An original binary evaluation, not permission to invoke its protocols.

    The source index owns both operand reads and their activation/order. A
    captured left operand selects its protocol; unknown operands remain open.
    No operator is rewritten into a call or evaluated by this authority.
    """

    node = AliasProperty[ast.BinOp]("operation.node")

    @cached_property
    def reads(self) -> tuple[CompactFlowValue, CompactFlowValue]:
        match self.operation.event:
            case CompactValueUse(value=BinaryResultValue(inputs=(left, right))):
                return (
                    CompactFlowValue(self.context, left),
                    CompactFlowValue(self.context, right),
                )
            case _:
                raise ValueError("Binary operation has no retained original operands")

    def require_operation_kind(self) -> None:
        if not isinstance(self.operation.node, ast.BinOp) or not isinstance(
            self.operation.event, CompactValueUse
        ):
            raise TypeError("Binary operation requires its original expression production")
        previous = None
        for node, read in zip((self.node.left, self.node.right), self.reads, strict=True):
            original = self.environment.source.value_operation(read)
            if original.node is not node or read.context is not self.context:
                raise ValueError("Binary operand belongs to another source activation")
            position = read.use.position
            if not position.dominates(self.operation.position) or (
                previous is not None and not previous.dominates(position)
            ):
                raise ValueError("Binary operands have no original ordered completion")
            previous = position

    @cached_property
    def completed(self) -> CompletedSourceOperation:
        left, _ = self.operands
        completed = left.binary_operation_authority(self)
        if (
            completed.environment is not self.environment
            or completed.operation is not self.operation
        ):
            raise ValueError("Binary completion belongs to another original operation")
        completed.require_original_operation()
        return completed

    @cached_property
    def operands(self) -> tuple[CapturedReferenceResolution, CapturedReferenceResolution]:
        left, right = (
            self.environment.kernel._read_use(read.use, read.context, frozenset())
            for read in self.reads
        )
        left.require_closed()
        right.require_closed()
        return left, right
