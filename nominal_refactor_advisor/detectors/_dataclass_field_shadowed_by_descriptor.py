"""Detector for a dataclass field that an inherited property or abstract member hides."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.mapping_read_decode import dataclass_field_properties
from nominal_refactor_advisor.restated_fact_observations import (
    NestedClassSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_DESCRIPTOR_DECORATORS = frozenset({"property", "abstractmethod", "setter", "getter", "deleter"})
_CLASS_LEVEL_ANNOTATIONS = frozenset({"ClassVar", "InitVar"})


def _decorator_leaf(node: ast.expr) -> str:
    match node:
        case ast.Call(func=func):
            return _decorator_leaf(func)
        case ast.Attribute(attr=attr):
            return attr
        case ast.Name(id=name):
            return name
    return ""


def _dataclass_owns_fields(decorators: list[ast.expr]) -> bool:
    """Whether `@dataclass(slots=True)` makes each field a slot descriptor the class owns: the
    class attribute is the slot, not a deleted default, so an ancestor's property never shows."""

    return any(
        _decorator_leaf(decorator) == "dataclass"
        and isinstance(decorator, ast.Call)
        and any(
            keyword.arg == "slots" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for keyword in decorator.keywords
        )
        for decorator in decorators
    )


def _annotation_leaf(node: ast.expr) -> str:
    match node:
        case ast.Subscript(value=value):
            return _annotation_leaf(value)
        case ast.Constant(value=str(text)):
            return text.partition("[")[0].rpartition(".")[2]
    return _decorator_leaf(node)


@dataclass(frozen=True)
class ClassBindingSite(DetailNamedSite, RestatingSite):
    """One name a class body binds, and what binding it leaves on the class at runtime.

    `unbound_field` is a dataclass field with no default on a class without `slots=True`:
    `@dataclass` deletes its class attribute, so whatever an ancestor binds under the name is
    what the class carries. With `slots=True` the field is the class's own slot descriptor.
    `descriptor` is a property or abstract member, which wins over the instance `__dict__`
    or keeps the class abstract."""

    class_symbol: str
    unbound_field: bool
    descriptor: bool


@dataclass(frozen=True)
class ClassBindingModule(RestatingSiteModule):
    """Every class-body binding collected from one module."""

    sites: tuple[ClassBindingSite, ...]


class ClassBindingProjectionFamily(NestedClassSiteFamily[ClassBindingModule]):
    """Per-module projection of class-body bindings and the runtime binding each leaves."""

    item_type = ClassBindingModule

    @classmethod
    def class_sites(
        cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]
    ) -> Iterator[ClassBindingSite]:
        class_symbol = f"{parsed_module.module_name}.{'.'.join(qualname)}"
        deletes_field_attributes = any(
            _decorator_leaf(decorator) == "dataclass" for decorator in node.decorator_list
        ) and not _dataclass_owns_fields(node.decorator_list)

        def site(name: str, line: int, *, unbound_field: bool, descriptor: bool) -> ClassBindingSite:
            return ClassBindingSite(
                file_path=parsed_module.file_path,
                lineno=line,
                symbol=f"{class_symbol}.{name}",
                group=class_symbol,
                detail=(name,),
                class_symbol=class_symbol,
                unbound_field=unbound_field,
                descriptor=descriptor,
            )

        for statement in node.body:
            match statement:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                    if _annotation_leaf(annotation) in _CLASS_LEVEL_ANNOTATIONS:
                        yield site(name, statement.lineno, unbound_field=False, descriptor=False)
                    else:
                        yield site(
                            name,
                            statement.lineno,
                            unbound_field=deletes_field_attributes
                            and not dataclass_field_properties(statement)[0],
                            descriptor=False,
                        )
                case ast.Assign(targets=targets):
                    for target in targets:
                        if isinstance(target, ast.Name):
                            yield site(target.id, statement.lineno, unbound_field=False, descriptor=False)
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    yield site(
                        name,
                        statement.lineno,
                        unbound_field=False,
                        descriptor=any(
                            _decorator_leaf(decorator) in _DESCRIPTOR_DECORATORS
                            for decorator in statement.decorator_list
                        ),
                    )


@dataclass(frozen=True)
class ShadowedFieldSite:
    """A dataclass field whose class attribute is deleted, exposing an ancestor's descriptor."""

    field: ClassBindingSite
    descriptor: ClassBindingSite


def _shadowed_fields(
    class_index: CompactClassFamilyIndex, binding_modules: Sequence[ClassBindingModule]
) -> Iterator[ShadowedFieldSite]:
    bindings: dict[tuple[str, str], ClassBindingSite] = {}
    for module in binding_modules:
        for site in module.sites:
            bindings.setdefault((site.class_symbol, site.name), site)
    authority = class_index.declared_mro_authority
    for (class_symbol, name), field_site in sorted(bindings.items()):
        if not field_site.unbound_field or class_symbol not in class_index.classes_by_symbol:
            continue
        for ancestor in authority.lookup_prefix(class_symbol)[1:]:
            binding = bindings.get((ancestor.symbol, name))
            if binding is None:
                continue
            if binding.descriptor:
                yield ShadowedFieldSite(field_site, binding)
            if not binding.unbound_field:
                break


class DataclassFieldShadowedByDescriptorDetector(CompactClassIndexMultiProjectionDetector):
    """Detect a no-default dataclass field that an inherited property or abstract member hides."""

    detector_id = "dataclass_field_shadowed_by_descriptor"
    module_projection_families = (
        ClassBindingProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.DATACLASS_FIELD_SHADOWED_BY_DESCRIPTOR,
        "Dataclass field hidden by an inherited property or abstract member (FAIL-LOUD)",
        "A dataclass field with no default leaves no class attribute, because `@dataclass` "
        "deletes it, so an ancestor's property or abstract member under the same name is what "
        "the class carries: construction fails on a setter-less property, or the class stays "
        "abstract and cannot be instantiated.",
        "declare the shared fact on the base as what every member is: a field (members "
        "redeclare it as their own), or type the base's consumer by its receiver instead of "
        "declaring an abstract property",
        "dataclass member redeclaring as a no-default field a name its base declares as a "
        "property or abstract member",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        binding_modules = ClassBindingProjectionFamily.modules_in(projections_by_family)
        return [
            self.build_finding(
                f"`{site.field.symbol}` is a dataclass field with no default, so `@dataclass` "
                f"deletes its class attribute and `{site.descriptor.symbol}`, a property or "
                "abstract member, is what the class carries: construction assigns through a "
                "setter-less property or the class stays abstract.",
                (site.field.location, site.descriptor.location),
            )
            for site in _shadowed_fields(class_index, binding_modules)
        ]


__all__ = (
    "ClassBindingModule",
    "ClassBindingProjectionFamily",
    "ClassBindingSite",
    "DataclassFieldShadowedByDescriptorDetector",
    "ShadowedFieldSite",
)
