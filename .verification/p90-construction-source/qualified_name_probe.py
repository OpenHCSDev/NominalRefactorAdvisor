"""Real native constructor failure versus the source owner's input proof."""
from pathlib import Path
import ast
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution, SourceClassEntry
out=Path(__file__).resolve().parent
path=out/'invalid_qualname.py';text='class Owner:\n    __qualname__ = 7\n'
path.write_text(text)
try:exec(compile(text,str(path),'exec'),{'__name__':'invalid_qualname'})
except TypeError as error:print('ACTUAL_NATIVE_CONSTRUCTION_REFUSED',str(error),flush=True)
else:raise AssertionError('Native non-text qualname unexpectedly accepted')
module=SourceModule.from_source_path(path,text).parse()
execution=SourceModuleExecution.from_module(module)
node=module.module.body[0];assert isinstance(node,ast.ClassDef)
entry=execution.class_entry(node);assert isinstance(entry,SourceClassEntry)
try:
 entry.type_dictionary.require_admitted(execution.initial)
 prefix=execution.required_prefix(execution.source.module_context,None)
 entry.type_dictionary.require_retained(execution.kernel,prefix)
except ValueError as error:
 print('SOURCE_REFUSAL',type(error).__name__,str(error),flush=True)
else:print('SOURCE_ADMITTED_FAILED_CONSTRUCTOR_AND_RETENTION',flush=True)
