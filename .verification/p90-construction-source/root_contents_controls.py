"""Actual native/source root dictionary normalization; unknown values stay OPEN."""
from pathlib import Path
import ast
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution, SourceClassEntry
from nominal_refactor_advisor.captured_reference import NamespaceMemberInventory, OpenCapturedReference
out=Path(__file__).resolve().parent
cases={
 'plain':'class Owner:\n    marker = 7\n',
 'eq':'def equal(self, other):\n    return False\nclass Owner:\n    __eq__ = equal\n',
 'explicit':'class Owner:\n    __dict__ = 7\n    __weakref__ = 8\n    __hash__ = None\n',
 'new':'def allocate(cls):\n    pass\nclass Owner:\n    __new__ = allocate\n',
 'class_methods':'def subclass(cls):\n    pass\ndef item(cls, value):\n    pass\nclass Owner:\n    __init_subclass__ = subclass\n    __class_getitem__ = item\n',
 'init':'def initialize(self, item):\n    self.item = item\nclass Owner:\n    __init__ = initialize\n',
}
for name,text in cases.items():
 path=out/('root_'+name+'.py');path.write_text(text)
 actual: dict[str,object]={'__name__':'root_'+name};exec(compile(text,str(path),'exec'),actual)
 native=type.__getattribute__(actual['Owner'],'__dict__')
 module=SourceModule.from_source_path(path,text).parse()
 execution=SourceModuleExecution.from_module(module)
 node=next(node for node in module.module.body if isinstance(node,ast.ClassDef))
 entry=execution.class_entry(node);assert isinstance(entry,SourceClassEntry)
 dictionary=entry.type_dictionary
 prefix=execution.required_prefix(execution.source.module_context,None)
 dictionary.require_available(execution.kernel,prefix)
 inventory=NamespaceMemberInventory(execution.kernel,dictionary,prefix)
 assert inventory.names==frozenset(native), (name,inventory.names,frozenset(native))
 assert dictionary.member('__qualname__') is not None
 assert inventory.member('__qualname__') is None
 assert execution.kernel._namespace_resolution(dictionary,'__qualname__',prefix,frozenset()) is None
 for key in inventory.names:
  value=inventory.member(key)
  assert value is not None
  if isinstance(value,OpenCapturedReference):
   assert key in ('__dict__','__weakref__','__new__','__init_subclass__','__class_getitem__'),(name,key)
   assert not value.proves_same_object(value),('Analyzer cache identity is not generated-value proof',name,key)
  elif native[key] is None:
   assert value.require_native_scalar() is None,(name,key)
  elif key in ('marker','__dict__','__weakref__') and type(native[key]) is int:
   # Compiler metadata can carry type without scalar contents; do not promote
   # that unrelated evidence merely because the native oracle has an integer.
   assert value.require_native_scalar()==native[key],(name,key)
 if name=='init':
  value=inventory.member('__init__')
  original=dictionary.birth_contents.require_member('__init__')
  assert value is original and value.proves_same_object(original)
 else:assert inventory.member('__init__') is None
 print('ACTUAL_ROOT_CURRENT_NAMES_AND_NORMALIZED_SLOTS',name,len(inventory.names),flush=True)
# Layout inheritance is not guessed from dictionary shape.
text='class Parent:\n    pass\nclass Owner(Parent):\n    pass\n'
path=out/'root_inherited.py';path.write_text(text)
module=SourceModule.from_source_path(path,text).parse();execution=SourceModuleExecution.from_module(module)
inherited_node=module.module.body[1];assert isinstance(inherited_node,ast.ClassDef)
entry=execution.class_entry(inherited_node);assert isinstance(entry,SourceClassEntry)
prefix=execution.required_prefix(execution.source.module_context,None)
try:entry.type_dictionary.require_available(execution.kernel,prefix)
except ValueError as error:
 assert str(error)=='Native inherited type layout remains unproved',error
else:raise AssertionError('Unknown inherited layout admitted')
print('INHERITED_LAYOUT_REMAINS_OPEN',flush=True)
for name,text,reason in (
 ('cell','class Owner:\n    def method(self):\n        pass\n','Native type layout or cell update effects remain unproved'),
 ('decoration','def identity(cls):\n    return cls\n@identity\nclass Owner:\n    pass\n','Post-construction class decoration effects remain unproved'),
 ('module_fallback','class Owner:\n    del __module__\n','Native type module fallback remains unproved'),
):
 path=out/('root_open_'+name+'.py');path.write_text(text)
 module=SourceModule.from_source_path(path,text).parse();execution=SourceModuleExecution.from_module(module)
 node=next(node for node in module.module.body if isinstance(node,ast.ClassDef))
 entry=execution.class_entry(node);assert isinstance(entry,SourceClassEntry)
 namespace=entry.type_dictionary
 try:namespace.constructed_contents.require_closed()
 except ValueError as error:assert str(error)==reason,(name,error)
 else:raise AssertionError(('Unsupported native construction effects admitted',name))
 print('EXACT_CONSTRUCTION_BOUNDARY_OPEN',name,reason,flush=True)
print('COMPLETE_ROOT_DICTIONARY_NOT_DECORATOR_ACTIVATION_OR_GENERATED_INSTALLATION',flush=True)
