"""Native namespace additions, independent of any analyzed source class.

Keep eager and deferred annotation machinery visible: this module deliberately
has no future-annotations import. These native classes supply namespace names,
never a constructor, execution or availability receipt for a source class.
"""

import inspect
from dataclasses import fields, is_dataclass
from functools import cached_property

from nominal_refactor_advisor.native_declarations import DataclassRuntimeDeclaration


class _AnnotatedClassNamespace:
    _annotation_probe: object


class NativeClassNamespace:
    """Names Python and its standard dataclass decorator can supply implicitly."""

    @cached_property
    def ordinary_names(self) -> frozenset[str]:
        return frozenset(vars(_AnnotatedClassNamespace)) | frozenset(
            name for base in inspect.getmro(type) for name in vars(base)
        )

    @cached_property
    def dataclass_names(self) -> frozenset[str]:
        """A native maximal-generation profile, excluding its own field slots.

        Constructor/repr/order/hash/frozen/slots/weakref/match flags all enable
        additions; disabling them removes additions. This is a namespace-name
        bound for the current standard declaration, not a model of field values.
        """

        original_names = self.ordinary_names
        declaration = DataclassRuntimeDeclaration.DATACLASS.declaration
        enabled = {
            parameter.name: True
            for parameter in inspect.signature(declaration).parameters.values()
            if type(parameter.default) is bool
        }
        class _GeneratedNamespace:
            _annotation_probe: object

        generated = declaration(_GeneratedNamespace, **enabled)
        if not isinstance(generated, type) or not is_dataclass(generated):
            raise TypeError("Native dataclass declaration did not return its class")
        return (
            frozenset(vars(generated))
            - original_names
            - frozenset(member.name for member in fields(generated))
        )


NATIVE_CLASS_NAMESPACE = NativeClassNamespace()
