"""Trace the real definition-application path; explicit premise is not default proof."""
from pathlib import Path
import ast
import traceback
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution, SourceClassEntry, SourceClassDecoratorApplication, SourceDefinitionFunctionActivation
from nominal_refactor_advisor.captured_reference import DefinitionApplicationPrefix, OpenCapturedReference, CapturedReferenceViolation, CapturedNativeObject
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
  assert isinstance(activation,SourceDefinitionFunctionActivation)
  function=activation.activation
  # Use the original first body-store event, not a fabricated entry position
  # or the function's completed return/decorator-result boundary.
  cut=activation.callee.context.flow.mutations[0].position
  prefix=function.required_prefix(activation.callee.context,cut)
  assert isinstance(prefix,DefinitionApplicationPrefix)
  prefix.require_admitted(execution.initial)
  print(label,'CANONICAL_CALLEE_BODY_FRAME',prefix.endpoint.frame is function.entry.frame,'RAW_CLASS_ARGUMENT',function.entry.initial_entries['cls'] is owner.created_result,flush=True)
  owner.type_dictionary.require_retained(function.kernel,prefix)
 except ValueError as error:
  print(label,'OPEN',type(error).__name__,str(error),flush=True)
  traceback.print_exc()
 else:
  other_activation=application.callee.definition_application_activation(application)
  assert isinstance(other_activation,SourceDefinitionFunctionActivation)
  for case,binding,kernel,argument_prefix in (
   ('non-application-prefix',activation,function.kernel,prefix.child),
   ('same-application-distinct-frame',other_activation,other_activation.activation.kernel,prefix),
  ):
   try:binding.require_argument_transport(owner.created_result,kernel,argument_prefix)
   except ValueError as error:
    assert str(error)=='Argument transport requires its original application frame',(case,error)
   else:raise AssertionError(case)
   print('ORIGINAL_ARGUMENT_FRAME_REFUSED',case,flush=True)
  for namespace in (execution.entry,OpenCapturedReference(CapturedReferenceViolation.UNPROVED_ACCESS),CapturedNativeObject(actual['Owner'])):
   try:namespace.require_class_argument_transport(owner,owner.created_result,function.kernel,prefix)
   except ValueError as error:
    assert str(error)=='Type dictionary has no original class argument transport',error
   else:raise AssertionError(('Default transport role admitted',namespace))
  print('MODULE_OPEN_AND_NATIVE_CAPTURES_HAVE_NO_CLASS_ARGUMENT_TRANSPORT',flush=True)
  print(label,'RETAINED_ONLY_NOT_CURRENT_DICTIONARY_OR_ACTIVATION_ACCEPTANCE',flush=True)
