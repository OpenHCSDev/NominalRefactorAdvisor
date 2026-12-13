"""Detector for a dataclass field that an inherited property or abstract member hides."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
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


def _decorator_called_name(decorator: ast.expr) -> str:
    node_type = type(decorator)
    if node_type is ast.Name:
        assert isinstance(decorator, ast.Name)
        return decorator.id
    if node_type is ast.Attribute:
        assert isinstance(decorator, ast.Attribute)
        return decorator.attr
    if node_type is ast.Call:
        assert isinstance(decorator, ast.Call)
        func = decorator.func
        func_type = type(func)
        if func_type is ast.Name:
            assert isinstance(func, ast.Name)
            return func.id
        if func_type is ast.Attribute:
            assert isinstance(func, ast.Attribute)
            return func.attr
    return ExpressionReference.decoded(decorator).called_name


def _dataclass_owns_fields(decorators: list[ast.expr]) -> bool:
    """Whether `@dataclass(slots=True)` makes each field a slot descriptor the class owns: the
    class attribute is the slot, not a deleted default, so an ancestor's property never shows."""

    for decorator in decorators:
        if type(decorator) is not ast.Call:
            continue
        assert isinstance(decorator, ast.Call)
        if _decorator_called_name(decorator) != "dataclass":
            continue
        for keyword in decorator.keywords:
            if keyword.arg == "slots":
                val = keyword.value
                if type(val) is ast.Constant:
                    assert isinstance(val, ast.Constant)
                    if val.value is True:
                        return True
    return False


def _annotation_leaf(node: ast.expr) -> str:
    current: ast.expr = node
    while isinstance(current, ast.Subscript):
        current = current.value
    cur_type = type(current)
    if cur_type is ast.Name:
        assert isinstance(current, ast.Name)
        return current.id
    if cur_type is ast.Attribute:
        assert isinstance(current, ast.Attribute)
        return current.attr
    if cur_type is ast.Constant:
        assert isinstance(current, ast.Constant)
        if type(current.value) is str:
            return current.value.partition("[")[0].rpartition(".")[2]
    return ExpressionReference.decoded(current).called_name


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
    focused_report_local_only = False

    @classmethod
    def class_sites(
        cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]
    ) -> Iterator[ClassBindingSite]:
        class_symbol = f"{parsed_module.module_name}.{'.'.join(qualname)}"
        decorators = node.decorator_list
        has_dataclass = bool(decorators) and any(
            _decorator_called_name(decorator) == "dataclass" for decorator in decorators
        )
        deletes_field_attributes = has_dataclass and not _dataclass_owns_fields(decorators)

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
            stmt_type = type(statement)
            if stmt_type is ast.AnnAssign:
                assert isinstance(statement, ast.AnnAssign)
                target = statement.target
                if type(target) is ast.Name:
                    assert isinstance(target, ast.Name)
                    name = target.id
                    if _annotation_leaf(statement.annotation) in _CLASS_LEVEL_ANNOTATIONS:
                        yield site(name, statement.lineno, unbound_field=False, descriptor=False)
                    else:
                        yield site(
                            name,
                            statement.lineno,
                            unbound_field=deletes_field_attributes
                            and not dataclass_field_properties(statement)[0],
                            descriptor=False,
                        )
            elif stmt_type is ast.Assign:
                assert isinstance(statement, ast.Assign)
                for assign_target in statement.targets:
                    if type(assign_target) is ast.Name:
                        assert isinstance(assign_target, ast.Name)
                        yield site(assign_target.id, statement.lineno, unbound_field=False, descriptor=False)
            elif stmt_type is ast.FunctionDef or stmt_type is ast.AsyncFunctionDef:
                assert isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
                stmt_decorators = statement.decorator_list
                is_descriptor = bool(stmt_decorators) and any(
                    _decorator_called_name(decorator) in _DESCRIPTOR_DECORATORS
                    for decorator in stmt_decorators
                )
                yield site(
                    statement.name,
                    statement.lineno,
                    unbound_field=False,
                    descriptor=is_descriptor,
                )


@dataclass(frozen=True)
class ShadowedFieldSite:
    """A dataclass field whose class attribute is deleted, exposing an ancestor's descriptor."""

    field: ClassBindingSite
    descriptor: ClassBindingSite


def _shadowed_fields(
    class_index: CompactClassFamilyIndex,
    binding_modules: Sequence[ClassBindingModule],
    *,
    allowed_field_classes: frozenset[str] | None = None,
) -> Iterator[ShadowedFieldSite]:
    bindings: dict[tuple[str, str], ClassBindingSite] = {}
    for module in binding_modules:
        for site in module.sites:
            bindings.setdefault((site.class_symbol, site.name), site)
    authority = class_index.declared_mro_authority
    for (class_symbol, name), field_site in sorted(bindings.items()):
        if not field_site.unbound_field:
            continue
        if allowed_field_classes is not None and class_symbol not in allowed_field_classes:
            continue
        if class_symbol not in class_index.classes_by_symbol:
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
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_bindings = scope_context.target_items_by_family.get(
            ClassBindingProjectionFamily, ()
        )
        target_unbound = {
            site.class_symbol
            for mod in target_bindings
            for site in mod.sites  # type: ignore[attr-defined]
            if site.unbound_field
        }
        target_descriptors = {
            site.class_symbol
            for mod in target_bindings
            for site in mod.sites  # type: ignore[attr-defined]
            if site.descriptor
        }
        if not target_unbound and not target_descriptors:
            return {}
        class_index = scope_context.class_index
        authority = class_index.declared_mro_authority
        candidate_fields: set[str] = set(target_unbound)
        for descriptor_cls in target_descriptors:
            candidate_fields.update(class_index.descendant_symbols(descriptor_cls))
        if not candidate_fields:
            return {}
        needed_symbols: set[str] = set(candidate_fields)
        for field_cls in candidate_fields:
            if field_cls in class_index.classes_by_symbol:
                for ancestor in authority.lookup_prefix(field_cls)[1:]:
                    needed_symbols.add(ancestor.symbol)
        return {
            ClassBindingProjectionFamily: scope_context.module_names_for_symbols(
                needed_symbols
            )
        }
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

    def _finding_for_shadowed_site(self, site: ShadowedFieldSite) -> RefactorFinding:
        return self.build_finding(
            f"`{site.field.symbol}` is a dataclass field with no default, so `@dataclass` "
            f"deletes its class attribute and `{site.descriptor.symbol}`, a property or "
            "abstract member, is what the class carries: construction assigns through a "
            "setter-less property or the class stays abstract.",
            (site.field.location, site.descriptor.location),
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
            self._finding_for_shadowed_site(site)
            for site in _shadowed_fields(class_index, binding_modules)
        ]

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = [module for module in modules if includes_path(module.path)]
        if not target_modules:
            return []
        target_bindings = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(module, ClassBindingProjectionFamily)
        )
        target_unbound = {
            site.class_symbol
            for mod in target_bindings
            for site in mod.sites
            if site.unbound_field
        }
        target_descriptors = {
            site.class_symbol
            for mod in target_bindings
            for site in mod.sites
            if site.descriptor
        }
        if not target_unbound and not target_descriptors:
            return []
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        authority = class_index.declared_mro_authority
        candidate_fields: set[str] = set(target_unbound)
        for descriptor_cls in target_descriptors:
            candidate_fields.update(class_index.descendant_symbols(descriptor_cls))
        if not candidate_fields:
            return []
        needed_symbols: set[str] = set(candidate_fields)
        for field_cls in candidate_fields:
            if field_cls in class_index.classes_by_symbol:
                for ancestor in authority.lookup_prefix(field_cls)[1:]:
                    needed_symbols.add(ancestor.symbol)
        needed_files = {
            class_index.classes_by_symbol[sym].file_path
            for sym in needed_symbols
            if sym in class_index.classes_by_symbol
        }
        needed_modules = [module for module in modules if module.file_path in needed_files]
        binding_modules = tuple(
            projection
            for module in needed_modules
            for projection in collect_family_items(module, ClassBindingProjectionFamily)
        )
        findings = [
            self._finding_for_shadowed_site(site)
            for site in _shadowed_fields(
                class_index,
                binding_modules,
                allowed_field_classes=frozenset(candidate_fields),
            )
            if includes_path(Path(site.field.file_path))
            or includes_path(Path(site.descriptor.file_path))
        ]
        return self._normalize_findings(findings, config)


__all__ = (
    "ClassBindingModule",
    "ClassBindingProjectionFamily",
    "ClassBindingSite",
    "DataclassFieldShadowedByDescriptorDetector",
    "ShadowedFieldSite",
)
