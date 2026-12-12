"""Actual native copy/lifetime controls; no fabricated source authority."""
import gc
import weakref
from nominal_refactor_advisor.native_compilation import NativeCreationBackend
backend=NativeCreationBackend.current()
backend.require_type_dictionary_copy()
original=object();replacement=object();prepared={'marker':original}
created=type('CopyControl',(),prepared)
view=type.__getattribute__(created,'__dict__')
assert view['marker'] is original
prepared['marker']=replacement;prepared['prepared_only']=replacement
assert view['marker'] is original and 'prepared_only' not in view
created.class_only=original
assert view['class_only'] is original and 'class_only' not in prepared
alias=created;alias.marker=replacement
assert view['marker'] is replacement
class Token:pass
token=Token();weak=weakref.ref(token)
held=type('RetainedCopy',(),{'token':token})
del token;gc.collect();assert weak() is held.token
del held;gc.collect();assert weak() is None
print('ACTUAL_COPY_ALIAS_MUTATION_AND_HEAP_TYPE_RETENTION',flush=True)
# Birth storage cannot stand in for normalized/current type state.
empty={};normalized=type('Normalized',(),empty)
assert '__dict__' not in empty and '__dict__' in normalized.__dict__
class SetName:
 def __set_name__(self,owner,name):owner.installed_by_callback=True
with_descriptor=type('WithDescriptor',(),{'field':SetName()})
assert with_descriptor.installed_by_callback
class HookBase:
 def __init_subclass__(cls):cls.installed_by_base=True
with_base=type('WithBase',(HookBase,),{})
assert with_base.installed_by_base
print('NORMALIZATION_AND_BOTH_CONSTRUCTION_CALLBACKS_CHANGE_POST_COPY_STATE',flush=True)
print('CONDITIONAL_NATIVE_LAW_NOT_GENERATED_INSTALLATION_OR_CURRENT_ABSENCE',flush=True)
