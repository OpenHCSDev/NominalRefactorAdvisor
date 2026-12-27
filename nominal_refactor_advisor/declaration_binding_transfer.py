from __future__ import annotations
import ast
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_tools import ModuleAnnotationEvaluationMode, ParsedModule
from nominal_refactor_advisor.class_index import CompactNominalReference, ModuleNominalBindingAuthority, ModuleNominalBindingSnapshot
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelDeclarationIndex
from nominal_refactor_advisor.codemod_module_move_reports import ModuleMoveObstacle
from nominal_refactor_advisor.declaration_dependencies import ModuleBindingResolutionPhase, ModuleLexicalDependencyProjection, ModuleNameReferenceSurface, MovableDeclaration

@dataclass(frozen=True)
class DeclarationModuleBindingEnvironment:
    module: ParsedModule
    scope: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    @cached_property
    def annotation_mode(self) -> type[ModuleAnnotationEvaluationMode]: return ModuleAnnotationEvaluationMode.from_module(self.module.module)
    @cached_property
    def declaration_index(self) -> SourceTopLevelDeclarationIndex: return self.module.fact(SourceTopLevelDeclarationIndex)
    @cached_property
    def binding_authority(self) -> ModuleNominalBindingAuthority: return ModuleNominalBindingAuthority(self.module, declared_assignment_authority_names=frozenset((name for name in self.declaration_index.declarations_by_name if self.declaration_index.declaration_if_unambiguous(name) is not None)))
    @cached_property
    def snapshots(self) -> dict[ModuleBindingResolutionPhase, ModuleNominalBindingSnapshot]:
        lines = {phase: phase.snapshot_line_at(self.scope.lineno) for phase in ModuleBindingResolutionPhase}
        snapshots = self.binding_authority.snapshots_before(lines.values())
        return {phase: snapshots[line] for phase, line in lines.items()}
    def reference_for(self, surface: ModuleNameReferenceSurface) -> CompactNominalReference:
        if (name := surface.required_reference.id) in self.declaration_index.declarations_by_name and self.declaration_index.declaration_if_unambiguous(name) is None:
            raise ValueError(f'module dependency {name!r} has a rebound declaration; binding authority requires declaration-position evidence')
        return self.snapshots[surface.use.binding_phase(surface.binding_phase, eager_annotations=self.annotation_mode.annotations_execute_at_declaration)].reference_for((name,))

def declaration_module_binding_transfer_require_preserved(declaration: MovableDeclaration, *, _f_source: DeclarationModuleBindingEnvironment, _f_destination: DeclarationModuleBindingEnvironment) -> None:
    references = ModuleLexicalDependencyProjection.from_module(ast.Module(body=[declaration], type_ignores=[]))
    if (annotation_obstacle := ModuleMoveObstacle.for_annotation_evaluation(source_mode=_f_source.annotation_mode, destination_mode=_f_destination.annotation_mode, annotation_count=references.annotation_count)).is_present:
        raise ValueError(annotation_obstacle.message)
    for surface in references.name_surfaces: declaration_module_binding_transfer_require_reference_preserved(surface, surface, _f_source=_f_source, _f_destination=_f_destination)

def declaration_module_binding_transfer_require_reference_preserved(source_surface: ModuleNameReferenceSurface, destination_surface: ModuleNameReferenceSurface, *, _f_source: DeclarationModuleBindingEnvironment, _f_destination: DeclarationModuleBindingEnvironment) -> None:
    if not _f_source.reference_for(source_surface).shares_binding_with(_f_destination.reference_for(destination_surface)):
        raise ValueError(f'module dependency {source_surface.reference.id!r} has no shared binding authority at the source and destination')
