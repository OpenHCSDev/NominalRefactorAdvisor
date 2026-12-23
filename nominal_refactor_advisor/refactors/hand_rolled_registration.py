from __future__ import annotations
from dataclasses import dataclass
import ast
from abc import ABC, abstractmethod
from typing import ClassVar
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.subclass_lookup_family import _INIT_SUBCLASS_NAME, _FileMigrationProof, _is_docstring_stmt
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
_AUTOREGISTER_META_NAME = 'AutoRegisterMeta'
_AUTOREGISTER_META_MODULE = 'metaclass_registry'
_MUTATING_COLLECTION_METHODS = frozenset({'append', 'clear', 'extend', 'insert', 'pop', 'popitem', 'remove', 'reverse', 'setdefault', 'sort', 'update'})

def _is_super_init_subclass_call(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr=attr_name))) if attr_name == _INIT_SUBCLASS_NAME: return True
    return False

def _body_without_docstring_and_super(func: ast.FunctionDef) -> list[ast.stmt] | None: return None if not (body := [stmt for idx, stmt in enumerate(func.body) if not (idx == 0 and _is_docstring_stmt(stmt))]) or not _is_super_init_subclass_call(body[0]) else body[1:]

@dataclass(frozen=True)
class HandRolledRegistrationProof(_FileMigrationProof):
    migrated_root: str
    summary_text: str
    def rationale(self): return self.summary_text

class _HandRolledRegistryStrategy(ABC, metaclass=AutoRegisterMeta):
    __registry_key__ = 'strategy_name'
    strategy_name: ClassVar[str]
    @classmethod
    @abstractmethod
    def try_prove(cls, snapshot: CodemodSourceSnapshot, root_file_path: str, root_module: ast.Module, root_source: str, root_indexed: CompactIndexedClass, root_node: ast.ClassDef, init_sub: ast.FunctionDef, remaining_body: list[ast.stmt]) -> HandRolledRegistrationProof | None: ...

def _prove_hand_rolled_registration(snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget) -> HandRolledRegistrationProof:
    _target_id, digest, raw_node = snapshot.target_node_for_rewrite_target(target)
    root_file_path = digest.file_path
    NeedsInput.fail_if((root_module := snapshot.module_nodes_by_file_path.get(root_file_path)) is None or (root_source := snapshot.sources_by_file_path.get(root_file_path)) is None, f'source for {root_file_path} is unavailable', NeededInput.PROOF)
    if (target_node := (raw_node if isinstance(raw_node, ast.ClassDef) else None)) is None:
        for node in ast.walk(root_module):
            if isinstance(node, ast.ClassDef) and any((item is raw_node for item in node.body)):
                target_node = node
                break
    NeedsInput.fail_if(target_node is None, f'hand-rolled registration target must be a class or class method, got {type(raw_node).__name__}', NeededInput.PROOF)
    if any((kw.arg == 'metaclass' for kw in target_node.keywords)): raise NeedsInput(f'`{target_node.name}` already declares a custom metaclass; migrate registration in source', NeededInput.SOURCE_CHANGE)
    if (root_indexed := next((indexed for indexed in snapshot.compact_class_index.classes_by_symbol.values() if indexed.file_path == root_file_path and indexed.simple_name == target_node.name and (abs(indexed.line - target_node.lineno) <= 5)), None)) is None:
        raise NeedsInput(f'could not resolve `{target_node.name}` in compact class index', NeededInput.PROOF)
    if (init_sub := next((stmt for stmt in target_node.body if isinstance(stmt, ast.FunctionDef) and stmt.name == _INIT_SUBCLASS_NAME), None)) is None:
        raise NeedsInput(f'`{target_node.name}` does not define `__init_subclass__`; replace custom metaclass registry in source', NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(not (remaining_body := _body_without_docstring_and_super(init_sub)), f'`{target_node.name}.__init_subclass__` does not follow a simple `super()` + registration shape', NeededInput.SOURCE_CHANGE)
    for strategy in _HandRolledRegistryStrategy.__registry__.values():
        if (proof := strategy.try_prove(snapshot, root_file_path, root_module, root_source, root_indexed, target_node, init_sub, remaining_body)) is not None: return proof
    raise NeedsInput(f'`{target_node.name}.__init_subclass__` has custom registration side effects; replace with `AutoRegisterMeta` or `DeclaredFamily` in source', NeededInput.SOURCE_CHANGE)
@dataclass(frozen=True, kw_only=True)
class MigrateHandRolledRegistrationOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'migrate_hand_rolled_registration'
    target: SourceRewriteTarget
    def source_edits_from_snapshot(self, snapshot): return (proof := _prove_hand_rolled_registration(snapshot, self.target)).edits(snapshot, self.rationale_text(proof.rationale()))

class HandRolledRegistrationFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        target = SourceRewriteTarget.from_evidence(snapshot.source_index, finding.evidence[0])
        proof = _prove_hand_rolled_registration(snapshot, target)
        return self.prove_operation_for_finding(finding, snapshot, MigrateHandRolledRegistrationOperation(target=target), proof.rationale())
__all__ = ('HandRolledRegistrationFindingRecipeSynthesizer', 'HandRolledRegistrationProof', 'MigrateHandRolledRegistrationOperation')
