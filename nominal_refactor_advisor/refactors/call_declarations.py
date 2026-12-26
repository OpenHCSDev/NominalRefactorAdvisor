from __future__ import annotations
import ast
from dataclasses import dataclass
from typing import cast
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord, codemod_payload_field
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation, SelectionCountPayloadValueCodec
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanDeletion
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind

@dataclass(frozen=True)
class ModuleCallDeclaration:
    statement: ast.Expr
    def __post_init__(self) -> None:
        if not isinstance(self.statement.value, ast.Call): raise TypeError('Module call declaration requires a call statement')
    @classmethod
    def from_statement(cls, statement: ast.stmt) -> ModuleCallDeclaration | None: return None if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call) else cls(statement=statement)
    @property
    def call(self) -> ast.Call: return cast(ast.Call, self.statement.value)
    @property
    def callee_qualname(self) -> str | None: return ExpressionReference.decoded(self.call.func).qualified_name
    @property
    def positional_argument_qualnames(self) -> tuple[str | None, ...]: return tuple((ExpressionReference.decoded(argument).qualified_name for argument in self.call.args))

@dataclass(frozen=True)
class ModuleCallDeclarationSelector(CodemodPayloadRecord):
    callee_qualname: str
    positional_argument_prefix: tuple[str, ...] = ()
    def declarations(self, module): return tuple((declaration for statement in module.body if (declaration := ModuleCallDeclaration.from_statement(statement)) is not None and self.matches(declaration)))
    def matches(self, declaration): return declaration.callee_qualname == self.callee_qualname and declaration.positional_argument_qualnames[:len(self.positional_argument_prefix)] == self.positional_argument_prefix

@dataclass(frozen=True, kw_only=True)
class DeleteModuleCallDeclarationsOperation(RefactorRecipeOperation):
    declaration_selector: ModuleCallDeclarationSelector = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.FLATTENED_PAYLOAD_RECORD_VALUE_CODEC, record_type=ModuleCallDeclarationSelector))
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)
    def source_edits(self, context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        _target_id, module_target = self.target_digest(context)
        module_target.require_kind(AstTargetNodeKind.MODULE, 'Module call declaration deletion requires a module target')
        file_path = module_target.file_path
        declarations = self.declaration_selector.declarations(context.module_nodes_by_file_path[file_path])
        self.selection_count.require_actual_count(len(declarations))
        source = context.sources_by_file_path[file_path]
        return tuple((SourceSpanDeletion.for_statement_node(file_path=file_path, source=source, statement=declaration.statement, rationale=self.rationale_text('Delete the selected module-level call declaration.')) for declaration in declarations))
