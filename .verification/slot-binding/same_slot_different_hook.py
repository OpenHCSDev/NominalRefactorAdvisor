"""Determine the boundary: slot-address equality is not callback semantics."""
from nominal_refactor_advisor.native_compilation import NativeCreationBackend
from nominal_refactor_advisor.native_class_mro import NativeClassMroDeclaration
from pyqt_reactive.protocols.widget_adapters import PyQtWidgetMeta
backend = NativeCreationBackend.current()
declaration = NativeClassMroDeclaration(PyQtWidgetMeta)
before = backend.type_constructor_slot(declaration)
descriptor = vars(PyQtWidgetMeta)['__new__']
def replacement(*args, **kwargs):
    raise RuntimeError('No class creation is part of this control')
try:
    PyQtWidgetMeta.__new__ = staticmethod(replacement)
    after = backend.type_constructor_slot(declaration)
    assert after.address == before.address
    assert vars(PyQtWidgetMeta)['__new__'] is not descriptor
    before.require_current()
    print('ACTUAL_PYQT_META_SAME_NATIVE_TRAMPOLINE_DIFFERENT_PYTHON_HOOK',hex(before.address),flush=True)
finally:
    PyQtWidgetMeta.__new__ = descriptor
assert vars(PyQtWidgetMeta)['__new__'] is descriptor
print('SLOT_READ_IS_NOT_CALLBACK_OR_CREATION_AUTHORITY',flush=True)
