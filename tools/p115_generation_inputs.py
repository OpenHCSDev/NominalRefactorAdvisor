"""Frozen ObjectState generator shapes used by P115 qualification recipes."""

from dataclasses import dataclass

from nominal_refactor_advisor.generated_binding_probe import ClassFrameProjection


@dataclass(frozen=True)
class GeneratorFrame:
    qualname: str
    projection: ClassFrameProjection


SECTION_CONFIG_GENERATOR = GeneratorFrame(
    "create_global_default_decorator.global_default_decorator.decorator",
    ClassFrameProjection(
        producer_local="actual_cls", export_local="lazy_class", registration_local="target_config_class"
    ),
)
ROOT_CONFIG_GENERATOR = GeneratorFrame(
    "_inject_multiple_fields_into_dataclass",
    ClassFrameProjection(
        producer_local="new_class", export_local="lazy_global_class", registration_local="target_class"
    ),
)
