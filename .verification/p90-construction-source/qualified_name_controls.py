"""Actual native/source construction inputs, exact baseline/candidate producers."""
from pathlib import Path
import sys
import nominal_refactor_advisor
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution
expected=Path(sys.argv[1]).resolve();mode=sys.argv[2]
assert Path(nominal_refactor_advisor.__file__).resolve().is_relative_to(expected)
out=Path(__file__).resolve().parent
for index,value in enumerate(('Renamed.Owner','',7,False,None,b'bytes')):
 path=out/f'qualified_case_{index}.py'
 text=f'class Owner:\n    __qualname__ = {value!r}\n'
 path.write_text(text)
 actual={'__name__':f'qualified_case_{index}'}
 valid=type(value) is str
 try:exec(compile(text,str(path),'exec'),actual)
 except TypeError:
  assert not valid
 else:
  assert valid and actual['Owner'].__qualname__==value
 module=SourceModule.from_source_path(path,text).parse()
 execution=SourceModuleExecution.from_module(module)
 entry=execution.class_entry(module.module.body[0])
 try:
  entry.type_dictionary.require_admitted(execution.initial)
  prefix=execution.required_prefix(execution.source.module_context,None)
  entry.type_dictionary.require_retained(execution.kernel,prefix)
 except ValueError as error:
  if type(value) is bytes:
   assert str(error)=='Native scalar contents remain unproved',error
   print('EXISTING_BYTES_SCALAR_REFUSAL_UNCHANGED',index,flush=True)
  else:
   assert mode=='candidate' and not valid,error
   assert str(error)=='Native text requires an exact Unicode value',error
   print('CANDIDATE_REJECTED_FINAL_NON_UNICODE_FIELD',index,type(value).__name__,flush=True)
 else:
  assert valid or mode=='baseline'
  print('VALID_SOURCE_CONSTRUCTION' if valid else 'BASELINE_FALSE_CONSTRUCTION_RETENTION',index,type(value).__name__,flush=True)
 assert path.read_text()==text
print('EXACT_PRODUCER',nominal_refactor_advisor.__file__,flush=True)
print('COMPLETE_NATIVE_QUALIFIED_NAME_FIELD_CONTROL',mode,flush=True)
