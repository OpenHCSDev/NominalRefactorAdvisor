from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence
from nominal_refactor_advisor.class_families.declarative import declare_record
from dataclasses import dataclass
from typing import Generic, TypeVar
ConstructorValueT = TypeVar('ConstructorValueT')
ConstructedRecordT = TypeVar('ConstructedRecordT')

ConstructorParameterField = declare_record('ConstructorParameterField', [('field_name', 'str'), ('parameter_name', 'str | None', None)], namespace={'source_name': property(lambda self: self.parameter_name or self.field_name), 'from_assignment': classmethod(lambda cls, *, field_name, parameter_names, value_references: cls(field_name) if field_name in parameter_names else next((cls(field_name, parameter_name) for parameter_name in parameter_names if parameter_name in value_references), None))})
ConstructorDerivedField = declare_record('ConstructorDerivedField', [('field_name', 'str'), ('resolver', 'Callable[[Mapping[str, ConstructorValueT]], ConstructorValueT]')], _bases=(Generic[ConstructorValueT],))
ConstructorConstant = declare_record('ConstructorConstant', [('field_name', 'str'), ('value', 'ConstructorValueT')], _bases=(Generic[ConstructorValueT],))

@dataclass(frozen=True)
class ConstructorVariantSpec(Generic[ConstructorValueT]):
    method_name: str
    parameters: tuple[str, ...]
    parameter_fields: tuple[ConstructorParameterField | str, ...] = ()
    derived_fields: tuple[ConstructorDerivedField[ConstructorValueT], ...] = ()
    constants: tuple[ConstructorConstant[ConstructorValueT], ...] = ()
    @property
    def projected_parameter_fields(self) -> tuple[ConstructorParameterField, ...]: return tuple((ConstructorParameterField(field) if isinstance(field, str) else field for field in self.parameter_fields or self.parameters))
    def derived_method(self) -> classmethod:
        def method(cls: type[ConstructedRecordT], *args: ConstructorValueT, **kwargs: ConstructorValueT) -> ConstructedRecordT:
            method_name, parameter_names = (self.method_name, self.parameters)
            if len(args) > len(parameter_names): raise TypeError(f'{method_name} received too many positional arguments')
            bound: dict[str, ConstructorValueT] = dict(zip(parameter_names, args, strict=False))
            if (unexpected := (set(kwargs) - set(parameter_names))):
                names = ', '.join(sorted(unexpected))
                raise TypeError(f'{method_name} received unexpected arguments: {names}')
            if (duplicate := (set(bound) & set(kwargs))):
                names = ', '.join(sorted(duplicate))
                raise TypeError(f'{method_name} received duplicate arguments: {names}')
            bound.update(kwargs)
            if (missing := tuple((name for name in parameter_names if name not in bound))):
                names = ', '.join(missing)
                raise TypeError(f'{method_name} missing required arguments: {names}')
            bound = bound
            field_values = {field.field_name: bound[field.source_name] for field in self.projected_parameter_fields}
            field_values.update({field.field_name: field.resolver(bound) for field in self.derived_fields})
            field_values.update({constant.field_name: constant.value for constant in self.constants})
            return cls(**field_values)
        method.__name__ = self.method_name
        method.__qualname__ = self.method_name
        return classmethod(method)
ConstructorVariantCatalog = declare_record('ConstructorVariantCatalog', [('variants', 'tuple[ConstructorVariantSpec[ConstructorValueT], ...]')], _bases=(Generic[ConstructorValueT],), namespace={'derived_methods': lambda self: tuple((variant.derived_method() for variant in self.variants))})
