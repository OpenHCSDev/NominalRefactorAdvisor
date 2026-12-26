"""Derive flow read summaries and preserve nominal non-call target facts."""
from dataclasses import replace
import json
from textwrap import dedent
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation
from nominal_refactor_advisor.refactors.target_deletion import DeleteClassAssignmentsOperation
from nominal_refactor_advisor.codemod import CodemodPlanSequence, InsertClassMemberOperation, PatchTargetOperation, ReplaceFunctionBodyOperation, SourceRewriteTarget, SourceTextReplacement
MODULE = SourceRewriteTarget(file_path='nominal_refactor_advisor/product_flow.py')

def target(name: str) -> SourceRewriteTarget:
    return replace(MODULE, qualname=name)

def remove(name: str, source: str) -> PatchTargetOperation:
    return PatchTargetOperation(target=target(name), replacements=(SourceTextReplacement(old_source=source, new_source=''),))
PLAN = CodemodPlanSequence.from_operations((EnsureImportOperation(target=MODULE, import_source='from itertools import chain'), DeleteClassAssignmentsOperation(target=target('CompactFunctionFlow'), assignment_names=('loaded_value_root_names',)), InsertClassMemberOperation(target=target('CompactFunctionFlow'), source=dedent('                @cached_property\n                def loaded_value_root_names(self) -> tuple[str, ...]:\n                    """Derive observed names from retained calls and value reads."""\n                    return tuple(sorted({\n                        reference.root_name\n                        for use in chain(\n                            self.callable_reference_uses,\n                            (call.target_use for call in self.calls),\n                        )\n                        if (reference := use.target.lexical_reference) is not None\n                    }))\n            ')), remove('_CompactFlowCollector.__init__', '        self.loaded_value_root_names: set[str] = set()\n'), remove('_CompactFlowCollector.collect', '            loaded_value_root_names=tuple(sorted(self.loaded_value_root_names)),\n'), remove('_CompactFlowCollector.visit_Call', '        target_reference = LexicalValueReference.from_expression(node.func)\n        if target_reference is not None:\n            self.loaded_value_root_names.add(target_reference.root_name)\n'), ReplaceFunctionBodyOperation(target=target('_CompactFlowCollector.visit_Attribute'), body_source=dedent('                if isinstance(node.ctx, (ast.Store, ast.Del)):\n                    reference = LexicalValueReference.from_expression(node)\n                    if reference is not None:\n                        self._record_mutation(reference, node)\n                    return\n                self.visit(node.value)\n                self.callable_reference_uses.append(self._callable_reference_use(node))\n            ')), ReplaceFunctionBodyOperation(target=target('_CompactFlowCollector.visit_Name'), body_source=dedent('                if isinstance(node.ctx, (ast.Store, ast.Del)):\n                    self._record_mutation(LexicalValueReference(node.id), node)\n                elif isinstance(node.ctx, ast.Load):\n                    self.callable_reference_uses.append(self._callable_reference_use(node))\n            '))))
if __name__ == '__main__':
    print(json.dumps(json_report_object(PLAN), indent=2))
