"""Observe actual compiled binary operands without executing their callbacks."""
import ast
import dis
import json
from pathlib import Path

from nominal_refactor_advisor.captured_reference import OpenCapturedReference
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.native_compilation import (
    NativeBinaryValue,
    NativeCreationBackend,
    NativeOperandStack,
    NativeSubscriptionValue,
)
from nominal_refactor_advisor.source_execution import SourceModuleExecution

backend = NativeCreationBackend.current()
root = Path(__file__).resolve().parent / 'cases/binary_production'
reports = []
for name, text in (
    ('division', 'result = left / right\n'),
    ('addition', 'result = left + right\n'),
    ('literal_operands', "result = 'left' / 'right'\n"),
    ('subscription', 'result = left[right]\n'),
):
    path = root / (name + '.py')
    code = compile(text, str(path), 'exec', dont_inherit=True)
    stack = NativeOperandStack(code=code)
    for instruction in backend.instructions(code):
        operation = backend.primitive_operations.get(instruction.opcode)
        stack.capture_instruction(instruction, operation)
    productions = [value for value in stack.values if isinstance(value, (NativeBinaryValue, NativeSubscriptionValue))]
    assert len(productions) == 1
    production = productions[0]
    assert len(production.inputs) == 2
    assert all(value.instruction_offset < production.instruction_offset for value in production.inputs)
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(path): text}, analysis_roots=(root,))
    parsed = snapshot.parsed_module_for_source_path(str(path))
    execution = SourceModuleExecution.from_module(parsed)
    expression = parsed.module.body[0].value
    captured = execution.capture_value(expression)
    assert isinstance(captured, OpenCapturedReference), 'Operand provenance admitted unknown execution'
    if name == 'subscription':
        assert isinstance(production, NativeSubscriptionValue)
        selector = 'subscription'
    else:
        assert isinstance(production, NativeBinaryValue)
        selector = dis._nb_ops[production.operator_argument][0]
    reports.append({
        'source': text.strip(),
        'production': type(production).__name__,
        'selector': selector,
        'original_operand_offsets': [value.instruction_offset for value in production.inputs],
        'operator_offset': production.instruction_offset,
        'source_result': type(captured).__name__,
    })
path = root / 'literal_complex.py'
text = 'result = 1 + 2j\n'
snapshot = CodemodSourceSnapshot.from_source_mapping({str(path): text}, analysis_roots=(root,))
parsed = snapshot.parsed_module_for_source_path(str(path))
execution = SourceModuleExecution.from_module(parsed)
result = execution.capture_value(parsed.module.body[0].value)
result.require_closed()
assert result.native_type is complex
reports.append({'source': text.strip(), 'source_result': type(result).__name__, 'native_type': result.native_type.__name__})
print(json.dumps(reports, indent=2))
