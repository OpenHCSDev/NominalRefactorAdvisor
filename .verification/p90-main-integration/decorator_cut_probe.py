"""Trace the real definition-application path; explicit premise is not default proof."""
from pathlib import Path
import ast
import traceback
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution, SourceClassEntry, SourceClassDecoratorApplication
from nominal_refactor_advisor.source_entry import NoninterferingSourceModuleEntryPremise
p=Path(__file__).resolve().parent/'decorator_cut_source.py'
text='def identity(cls):\n    local = cls\n    return local\n@identity\nclass Owner:\n    marker = 7\n'
p.write_text(text)
actual: dict[str,object]={'__name__':'decorator_cut_source'};exec(compile(text,str(p),'exec'),actual)
assert type(actual['Owner']) is type and actual['Owner'].__dict__['marker']==7
module=SourceModule.from_source_path(p,text).parse()
standard=SourceModuleExecution.from_module(module)
# This is an EXPLICIT conditional control, not an inferred activation premise.
entry=standard.entry
conditional=SourceModuleExecution(NoninterferingSourceModuleEntryPremise(standard.source,standard.initial,dict(entry.initial_entries),entry.builtins))
for label,execution in (('DEFAULT',standard),('EXPLICIT_NONINTERFERENCE_CONDITIONAL_ONLY',conditional)):
 try:
  node=module.module.body[1];assert isinstance(node,ast.ClassDef)
  owner=execution.class_entry(node);assert isinstance(owner,SourceClassEntry)
  application=owner.creation_results[1];assert isinstance(application,SourceClassDecoratorApplication)
  activation=application.callee.definition_application_activation(application)
  function=activation.activation
  # Use the original first body-store event, not a fabricated entry position
  # or the function's completed return/decorator-result boundary.
  cut=activation.callee.context.flow.mutations[0].position
  prefix=function.required_prefix(activation.callee.context,cut)
  prefix.require_admitted(execution.initial)
  print(label,'CANONICAL_CALLEE_BODY_FRAME',prefix.endpoint.frame is function.entry.frame,'RAW_CLASS_ARGUMENT',function.entry.initial_entries['cls'] is owner.created_result,flush=True)
  owner.type_dictionary.require_retained(function.kernel,prefix)
 except ValueError as error:
  print(label,'OPEN',type(error).__name__,str(error),flush=True)
  traceback.print_exc()
 else:print(label,'RETAINED_ONLY_NOT_CURRENT_DICTIONARY_OR_ACTIVATION_ACCEPTANCE',flush=True)
