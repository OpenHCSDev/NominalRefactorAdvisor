"""Probe actual loader entry contents without claiming target object identity."""
import ast
import json
from pathlib import Path

from nominal_refactor_advisor.captured_reference import (
    CapturedNativeObject,
    NativeScalarPremise,
    NativeTypePremise,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.source_execution import SourceModuleExecution

root = Path(__file__).resolve().parent / 'cases' / 'loader_contents'
source_path = root / 'metadata.py'
snapshot = CodemodSourceSnapshot.from_source_mapping(
    {
        str(source_path): 'filename = __file__\n',
        str(root / 'rebound.py'): "__file__ = 'rebound.py'\nfilename = __file__\n",
        str(root / 'unknown.py'): '__file__ = replacement()\nfilename = __file__\n',
    }, analysis_roots=(root,)
)
parsed = snapshot.parsed_module_for_source_path(str(source_path))
execution = SourceModuleExecution.from_module(parsed)
entry = execution.entry
filename = entry.initial_entries['__file__']
assert filename.require_native_text() == str(source_path)
assert not filename.proves_same_object(CapturedNativeObject(str(source_path)))
assert filename.native_type is str
filename.require_release()

for value in ([], object(), 1.5):
    try:
        NativeScalarPremise(value)
    except TypeError:
        continue
    raise AssertionError('Nonprimitive contents admitted')

class ForeignText(str):
    pass
try:
    NativeScalarPremise(ForeignText('foreign'))
except TypeError:
    pass
else:
    raise AssertionError('Subclass protocol admitted')

try:
    NativeTypePremise(str).require_native_text()
except ValueError:
    pass
else:
    raise AssertionError('Type-only evidence acquired contents')

read = next(node for node in ast.walk(parsed.module) if isinstance(node, ast.Name) and node.id == '__file__')
captured = execution.capture(read)
assert captured.require_native_text() == str(source_path)
assert not captured.proves_same_object(CapturedNativeObject(str(source_path)))

rebindings = {}
for name in ('rebound', 'unknown'):
    module = snapshot.parsed_module_for_source_path(str(root / (name + '.py')))
    activation = SourceModuleExecution.from_module(module)
    original_read = next(node for node in ast.walk(module.module) if isinstance(node, ast.Name) and node.id == '__file__' and isinstance(node.ctx, ast.Load))
    result = activation.capture(original_read)
    try:
        contents = result.require_native_text()
    except ValueError:
        contents = None
    assert contents != str(root / (name + '.py')), 'Entry contents bypassed a source rebinding'
    if name == 'unknown':
        assert contents is None, 'Unknown replacement acquired loader contents'
    rebindings[name] = {'capture': type(result).__name__, 'contents': contents}

print(json.dumps({
    'entry': type(entry).__name__,
    'metadata_filename': filename.require_native_text(),
    'metadata_capture': type(filename).__name__,
    'original_source_read': type(captured).__name__,
    'identity_not_inferred': True,
    'nonprimitive_and_subclass_rejected': True,
    'type_only_contents_rejected': True,
    'rebindings': rebindings,
}, indent=2))
