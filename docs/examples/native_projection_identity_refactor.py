"""Reuse inspected source by native identity; recheck each proposed declaration."""
from dataclasses import replace
import json
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation, InsertBeforeTargetOperation, RemoveImportNamesOperation
from nominal_refactor_advisor.codemod import CodemodPlanSequence, ReplaceDeclarationDecoratorsOperation, SourceRewriteTarget
module = SourceRewriteTarget(file_path='nominal_refactor_advisor/native_declarations.py')
PLAN = CodemodPlanSequence.from_operations((EnsureImportOperation(target=module, import_source='from functools import lru_cache'), EnsureImportOperation(target=module, import_source='from typing import cast'), ReplaceDeclarationDecoratorsOperation(target=replace(module, qualname='NativeDeclaration'), decorators_source='@dataclass(frozen=True, eq=False)'), InsertBeforeTargetOperation(target=replace(module, qualname='NativeDeclaration.qualified_name'), source='    def __hash__(self) -> int:\n        return id(self.declaration)\n\n    def __eq__(self, other: object) -> bool:\n        if type(self) is not type(other):\n            return NotImplemented\n        return self.declaration is cast(NativeDeclaration, other).declaration\n\n'), ReplaceDeclarationDecoratorsOperation(target=replace(module, qualname='NativeDeclaration.node'), decorators_source='@property\n@lru_cache(maxsize=None)'), RemoveImportNamesOperation(target=module, module_name='functools', import_names=('cached_property',))))
if __name__ == '__main__':
    print(json.dumps(json_report_object(PLAN), indent=2))
