"""Assert the already-retained first-store probe's narrow entry boundary.

Distinct assertion observer; do not retry the UNKNOWN transport_controls.py write.
"""
from pathlib import Path
import runpy
from nominal_refactor_advisor.source_execution import SourceModuleExecution
p=Path(__file__).resolve().parents[1]/'p90-main-integration/decorator_cut_probe.py'
g=runpy.run_path(str(p))
e=g['conditional'];owner=g['owner'];activation=g['activation'];f=g['function'];prefix=g['prefix']
assert prefix.endpoint.frame is f.entry.frame
assert prefix.endpoint.frame is not e.entry.frame
assert f.entry.initial_entries['cls'] is owner.created_result
owner.type_dictionary.require_retained(f.kernel,prefix)
print('ASSERT_ORIGINAL_APPLICATION_TRANSPORT_AND_CURRENT_SLOT_POSITIVE',flush=True)
def refuse(name,operation,expected=None):
 try:operation()
 except ValueError as error:
  if expected is not None:assert str(error)==expected,(name,error)
  print('ASSERT_OPEN',name,str(error),flush=True)
 else:raise AssertionError(name)
refuse('decorated-current-contents',lambda:owner.type_dictionary.require_available(f.kernel,prefix),'Post-construction class decoration effects remain unproved')
refuse('creator-kernel-is-not-callee',lambda:owner.type_dictionary.require_retained(e.kernel,prefix))
other=activation.callee.definition_application_activation(activation.application)
refuse('different-callee-kernel',lambda:owner.type_dictionary.require_retained(other.activation.kernel,prefix),'Argument transport requires its actual callee kernel')
foreign=SourceModuleExecution.from_module(g['module'])
refuse('foreign-admission',lambda:owner.type_dictionary.require_retained(foreign.kernel,prefix),'Source class belongs to a foreign native admission')
print('COMPLETE_ENTRY_BOUNDARY_ASSERTIONS_CONDITIONAL_NOT_DEFAULT_ACTIVATION_OR_INSTALLATION',flush=True)
