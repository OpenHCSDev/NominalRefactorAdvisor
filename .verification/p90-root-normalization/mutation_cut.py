"""A later class write must not reuse constructor state as current contents."""
from pathlib import Path
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution
out=Path(__file__).resolve().parent
path=out/'mutated_root.py';text='class Owner:\n    marker = 7\nOwner.marker = 8\n'
path.write_text(text)
actual={'__name__':'mutated_root'};exec(compile(text,str(path),'exec'),actual)
assert actual['Owner'].__dict__['marker']==8
module=SourceModule.from_source_path(path,text).parse();e=SourceModuleExecution.from_module(module)
namespace=e.class_entry(module.module.body[0]).type_dictionary
try:
 prefix=e.required_prefix(e.source.module_context,None)
 value=e.kernel._namespace_resolution(namespace,'marker',prefix,frozenset())
 value.require_closed()
except ValueError as error:
 print('LATER_CLASS_WRITE_OPEN_NOT_STALE_CONSTRUCTOR_VALUE',type(error).__name__,str(error),flush=True)
else:
 assert value.require_native_scalar()==8
 print('LATER_CLASS_WRITE_PROVED_ACTUAL_VALUE_8',flush=True)
