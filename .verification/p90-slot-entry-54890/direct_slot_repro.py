"""Exact historical/candidate producer; real normalized dictionary slot mismatch."""
from pathlib import Path
import sys
import ast
import nominal_refactor_advisor
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution, SourceClassEntry
expected=Path(sys.argv[1]).resolve();mode=sys.argv[2]
assert Path(nominal_refactor_advisor.__file__).resolve().is_relative_to(expected)
path=Path(__file__).resolve().parent/'query_repro_fixture.py'
text='class Owner:\n    marker = 7\n'
assert path.read_text()==text
actual: dict[str,object]={'__name__':'query_repro_fixture'}
exec(compile(text,str(path),'exec'),actual)
native_owner=actual['Owner'];assert isinstance(native_owner,type)
assert '__qualname__' not in native_owner.__dict__
module=SourceModule.from_source_path(path,text).parse()
execution=SourceModuleExecution.from_module(module)
node=module.module.body[0];assert isinstance(node,ast.ClassDef)
entry=execution.class_entry(node);assert isinstance(entry,SourceClassEntry)
namespace=entry.type_dictionary
qualname=namespace.member('__qualname__');assert qualname is not None
assert qualname.require_native_text()=='Owner'
prefix=execution.required_prefix(execution.source.module_context,None)
try:
 value=execution.kernel._namespace_resolution(namespace,'__qualname__',prefix,frozenset())
except ValueError as error:
 assert mode=='candidate',error
 assert str(error)=='Type dictionary construction effects remain unproved',error
 print('CANDIDATE_DIRECT_SLOT_REFUSES_UNPROVED_CONSTRUCTOR_STATE',flush=True)
else:
 if mode=='normalized':
  assert value is None
  print('NORMALIZED_CURRENT_SLOT_MATCHES_REAL_ABSENCE_NOT_BIRTH_QUALNAME',flush=True)
 else:
  assert mode=='baseline'
  assert value is not None
  assert value.require_native_text()=='Owner'
  print('BASELINE_FALSE_CURRENT_SLOT_QUALNAME_PRESENT_BUT_REAL_TYPE_DICT_ABSENT',flush=True)
print('REAL_NATIVE_NORMALIZATION_AND_EXACT_SOURCE_PRODUCER',nominal_refactor_advisor.__file__,flush=True)
