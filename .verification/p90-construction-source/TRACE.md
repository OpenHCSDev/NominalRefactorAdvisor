# Read-only native construction source trace

Source URL: https://raw.githubusercontent.com/python/cpython/v3.14.8/Objects/typeobject.c
SHA256: fbfe5ac18847548ffd203a1b5e2d14f5464010c3cc6ecdc5adb790d4fd36ae8c
Downloaded original retained locally as typeobject-v3.14.8.c, not vendored into product/proof commit. Upstream source is not a native executing-binary identity, runtime/source activation or target-class result.

Determining cuts in this source:
- type_new_init4610: PyDict_Copy, type_new_get_slots, type_new_slots, allocation, then set_tp_dict. Copy birth precedes installation on the heap type and may precede slot-driven work.
- type_new_set_attrs4526: module/name/doc work, __new__ staticmethod conversion, __init_subclass__/__class_getitem__ classmethod conversion, slot descriptors/getsets, class/class-dictionary cell filling and removal.
- type_new_impl4647: set_attrs, PyType_Ready, fixup_slot_dispatchers, string-key check/warning, type_new_set_names, type_new_init_subclass, then returned type.
- Type readiness also supplies descriptor/doc/hash dictionary entries (e.g.8588/8595,8781/8796); constructor state cannot be obtained by merely relabeling the copy-birth keys.

Still required: full native field/slot transformation and callback-effect authority, plus real raw-class decorator argument retention at the consumer cut. No finite probe sample or inert MRO carrier supplies that proof. Current namespace/slot lookups stay OPEN.
