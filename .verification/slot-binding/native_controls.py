"""Real current CPython/Qt slot reads; a disposable child, no creation admission."""
from pathlib import Path
import hashlib
import sys
from nominal_refactor_advisor.native_compilation import NativeCreationBackend
from nominal_refactor_advisor.native_class_mro import NativeClassMroDeclaration

root = Path.cwd().resolve()
product = root/'nominal_refactor_advisor/native_compilation.py'
before = hashlib.sha256(product.read_bytes()).hexdigest()
backend = NativeCreationBackend.current()

# Ordinary classes/stdlib dictionary reads remain independent of slot semantics.
class Local:
    def method(self):
        return 1
owner = NativeClassMroDeclaration(Local)
slot = backend.type_constructor_slot(owner)
slot.require_current()
assert slot.declaration is owner and slot.backend is backend
storage = backend.type_dictionary_storage(owner)
assert storage is backend.type_dictionary_storage(owner)
assert storage['method'] is vars(Local)['method']
print('ACTUAL_SLOT_AND_DICTIONARY_IDENTITY', hex(slot.address), flush=True)
try:
    backend.type_constructor_slot(NativeClassMroDeclaration(1))
except TypeError as error:
    print('INVALID_OPERAND_NEEDS_ACTUAL_TYPE', str(error), flush=True)
else:
    raise RuntimeError('Invalid C API type operand accepted')

# Use the actual compiled Qt constructor. The Python-level restoration is NOT
# used as a native-slot restoration law. All mutation dies with this child.
from PySide6.QtCore import QObject
from pyqt_reactive.protocols.widget_adapters import PyQtWidgetMeta
meta = type(QObject)
selected = NativeClassMroDeclaration(meta)
original_descriptor = vars(meta)['__new__']
original = backend.type_constructor_slot(selected)
original.require_current()
consumer = backend.type_constructor_slot(NativeClassMroDeclaration(PyQtWidgetMeta))
print('ACTUAL_QT_AND_CONSUMER_SLOTS', hex(original.address), hex(consumer.address), flush=True)
def substitute(*args, **kwargs):
    raise RuntimeError('Read-only slot control must not invoke replacement')
try:
    meta.__new__ = staticmethod(substitute)
    changed = backend.type_constructor_slot(selected)
    assert changed.address != original.address
    try:
        original.require_current()
    except ValueError as error:
        print('REBOUND_NATIVE_SLOT_NEEDS_NEW_BINDING', str(error), flush=True)
    else:
        raise RuntimeError('Changed live slot matched original capture')
finally:
    meta.__new__ = original_descriptor
assert vars(meta)['__new__'] is original_descriptor
restored = backend.type_constructor_slot(selected)
assert restored.address != original.address
try:
    original.require_current()
except ValueError as error:
    print('PYTHON_DESCRIPTOR_RESTORED_NATIVE_SLOT_STILL_CHANGED', str(error), flush=True)
else:
    raise RuntimeError('Python descriptor restoration admitted old native slot')
restored.require_current()
assert before == hashlib.sha256(product.read_bytes()).hexdigest()
print('COMPLETE_ACTUAL_CURRENT_SLOT_BINDING_NOT_CALLBACK_OR_PRIVATE_STATE_PROOF', sys.version, flush=True)
