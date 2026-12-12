"""Real source birth/retention controls; current type contents must stay OPEN."""
from pathlib import Path
import ast
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution, SourceClassDictionaryBirth, SourceClassEntry
from nominal_refactor_advisor.captured_reference import NamespaceMemberInventory, CapturedReferenceRejection, CapturedReferenceViolation, CapturedNativeObject, OpenCapturedReference
out=Path(__file__).resolve().parent
path=out/'actual_class.py'
text='class Owner:\n    marker = 7\n\nalias = Owner\n'
path.write_text(text)
actual: dict[str,object]={'__name__':'actual_class'}
exec(compile(text,str(path),'exec'),actual)
native_owner=actual['Owner'];assert isinstance(native_owner,type)
module=SourceModule.from_source_path(path,text).parse()
execution=SourceModuleExecution.from_module(module)
node=next(node for node in module.module.body if isinstance(node,ast.ClassDef))
entry=execution.class_entry(node)
assert isinstance(entry,SourceClassEntry)
namespace=entry.type_dictionary
assert namespace is entry.type_dictionary
namespace.require_admitted(execution.initial)
assert namespace.captured_dictionary() is namespace
assert namespace.dictionary_namespace(execution.initial) is namespace
marker=namespace.member('marker');assert marker is not None
assert marker.require_native_scalar()==7
assert namespace.member('missing') is None
assert '__dict__' not in namespace.initial_names
assert '__dict__' in native_owner.__dict__
print('CANONICAL_SOURCE_COPY_BIRTH_NOT_NORMALIZED_DICTIONARY',flush=True)
try:
 SourceClassDictionaryBirth(entry).require_admitted(execution.initial)
except ValueError as error:
 assert str(error)=='Type dictionary requires its canonical class creator',error
else:raise AssertionError('Duplicate source dictionary owner admitted')
context=execution.source.module_context
prefix=execution.required_prefix(context,None)
namespace.require_retained(execution.kernel,prefix)
print('ACTUAL_CURRENT_FRAME_CLASS_REFERENCE_RETAINS_COPY_NOT_ANALYZER_ALIAS',flush=True)
namespace.require_available(execution.kernel,prefix)
current=NamespaceMemberInventory(execution.kernel,namespace,prefix)
observed_names=current.names
assert observed_names==frozenset(native_owner.__dict__)
assert current.__dict__['names'] is observed_names
assert current.names is observed_names
assert namespace.constructed_contents.names==observed_names
assert 'names' not in namespace.constructed_contents.__dict__
print('ANALYZER_VIEW_INVENTORY_CACHE_PRESERVED_ROOT_OBSERVATION_UNCACHED',flush=True)
assert current.member('__qualname__') is None
assert current.member('__init__') is None
assert execution.kernel._namespace_resolution(namespace,'__init__',prefix,frozenset()) is None
try:namespace.require_dictionary_contents_current(execution.initial)
except ValueError as error:
 assert str(error)=='Type dictionary contents require their actual execution cut',error
else:raise AssertionError('Initial admission substituted for actual execution cut')
print('NORMALIZED_ROOT_CURRENT_STATE_PROVED_WITH_ACTUAL_CUT_ONLY',flush=True)
assert path.read_text()==text
alias_path=out/'retained_alias.py'
alias_text=text+'Owner = None\n'
alias_path.write_text(alias_text)
alias_module=SourceModule.from_source_path(alias_path,alias_text).parse()
alias_execution=SourceModuleExecution.from_module(alias_module)
alias_node=next(node for node in alias_module.module.body if isinstance(node,ast.ClassDef))
alias_entry=alias_execution.class_entry(alias_node);assert isinstance(alias_entry,SourceClassEntry)
alias_namespace=alias_entry.type_dictionary
alias_prefix=alias_execution.required_prefix(alias_execution.source.module_context,None)
alias_namespace.require_retained(alias_execution.kernel,alias_prefix)
created=entry.created_result
assert created.proves_definition_argument_identity(created)
assert not created.proves_definition_argument_identity(alias_entry.created_result)
assert not created.proves_definition_argument_identity(CapturedNativeObject(native_owner))
assert not created.proves_definition_argument_identity(OpenCapturedReference(CapturedReferenceViolation.UNPROVED_ACCESS))
print('RAW_CLASS_IDENTITY_SAME_CREATION_ONLY_OTHER_CAPTURE_FAMILIES_UNPROVED',flush=True)
print('ORIGINAL_CLASS_NAME_REPLACED_ACTUAL_ALIAS_STILL_RETAINS_COPY',flush=True)
lost_path=out/'released_class.py'
lost_text=text+'Owner = None\nalias = None\n'
lost_path.write_text(lost_text)
lost_module=SourceModule.from_source_path(lost_path,lost_text).parse()
lost_execution=SourceModuleExecution.from_module(lost_module)
lost_node=next(node for node in lost_module.module.body if isinstance(node,ast.ClassDef))
lost_entry=lost_execution.class_entry(lost_node);assert isinstance(lost_entry,SourceClassEntry)
lost=lost_entry.type_dictionary
lost.require_admitted(lost_execution.initial)
try:lost_execution.required_prefix(lost_execution.source.module_context,None)
except CapturedReferenceRejection as error:
 assert error.violation is CapturedReferenceViolation.UNPROVED_EFFECTS,error
 assert str(error.__cause__)=='Object release has no proved independent retained reference',error
else:raise AssertionError('Last class release unexpectedly admitted by source prefix')
try:namespace.require_admitted(lost_execution.initial)
except ValueError as error:
 assert str(error)=='Source class belongs to a foreign native admission',error
else:raise AssertionError('Foreign initial admission accepted')
print('RELEASED_CLASS_AND_FOREIGN_ADMISSION_REFUSED',flush=True)
print('COMPLETE_SOURCE_BIRTH_RETENTION_NOT_GENERATED_INSTALLATION',flush=True)
