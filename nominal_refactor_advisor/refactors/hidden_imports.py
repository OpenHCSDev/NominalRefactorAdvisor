from __future__ import annotations
import ast
import re
from dataclasses import dataclass
from nominal_refactor_advisor.codemod_payload import StringArrayPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.foreign_family import ast_within
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.hidden_imports import HiddenImport, HiddenImportPlan, RuntimeBindings, known_import_targets
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.ast_tools import ParsedModule
_RELATIVE_FROM_RE = re.compile('^([ \\t]*from[ \\t]+)(\\.+[A-Za-z0-9_.]*)([ \\t]+import\\b)')

def _unconditional_external_local_imports(module: ParsedModule, known_module_names: frozenset[str], scope: RuntimeBindings) -> tuple[HiddenImport, ...]:
    candidates: list[HiddenImport] = []
    for hidden, candidate_targets in HiddenImport.collected_candidates(module):
        if (enclosing_fn := hidden.enclosing_function()) is None or hidden.statement not in enclosing_fn.body or known_import_targets(candidate_targets, known_module_names): continue
        try: hidden.require_static_promotable()
        except NeedsInput: continue
        candidates.append(hidden)
    return tuple(candidates)

@dataclass(frozen=True, kw_only=True)
class PromoteHiddenImportsOperation(RepositorySourceReprovedOperation):
    only: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        assert self.target.file_path is not None
        plan = snapshot.module_set.fact(HiddenImportPlan)
        only = frozenset(self.only) or None
        return plan.edits_for(self.target.file_path, self.rationale_text(f"Import {len([hidden for hidden in plan.accepted_in(self.target.file_path) if only is None or hidden.identity in only])} hidden import(s) at the module's top: none closes a load-time cycle."), only)

@dataclass(frozen=True, kw_only=True)
class PromoteLocalImportsOperation(RepositorySourceReprovedOperation):
    only: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        if (file_path := self.target.file_path) is None: raise ValueError('promote_local_imports requires file_path')
        plan = snapshot.module_set.fact(HiddenImportPlan)
        only = frozenset(self.only) or None
        in_repo = tuple((hidden for hidden in plan.accepted_in(file_path) if hidden.enclosing_function() is not None and (only is None or hidden.identity in only)))
        module = snapshot.parsed_module_for_source_path(file_path)
        scope = plan.scopes.get(module.module_name) or RuntimeBindings.of(module)
        if not (accepted := (*in_repo, *tuple((local for local in _unconditional_external_local_imports(module, snapshot.module_import_graph.known_module_names, scope) if only is None or local.identity in only)))):
            needs = tuple((refusal.need for refusal in plan.refused_in(file_path) if refusal.hidden.enclosing_function() is not None))
            raise NeedsInput('; '.join(map(str, needs)) or f'{file_path} has no promotable unconditional local imports', *(kind for need in needs for kind in need.needs))
        rationale = self.rationale_text(f'Promote {len(accepted)} unconditional local import(s) to module top.')
        moved = frozenset((local.statement for local in accepted))
        edits: list[NominalSourceEdit] = []
        current_scope = scope
        for local in accepted:
            edits.extend(local.source_edits(current_scope, moved, rationale))
            current_scope = current_scope.with_promoted(local.bindings)
        return tuple(edits)

@dataclass(frozen=True, kw_only=True)
class NormalizeRelativeImportsOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        if (file_path := self.target.file_path) is None: raise ValueError('normalize_relative_imports requires file_path')
        source_file = NeedsInput.require_some(snapshot.module_import_graph.source_file_for_path(file_path), f'{file_path!r} has no indexed package identity for relative-import resolution', NeededInput.PROOF)
        identity = source_file.module_path_identity
        parsed = snapshot.parsed_module_for_source_path(file_path)
        canonical_path = parsed.file_path
        source_lines = snapshot.sources_by_file_path[canonical_path].splitlines()
        edits: list[NominalSourceEdit] = []
        rationale = self.rationale_text(f'Normalize relative imports in {file_path!r} to absolute module paths.')
        for node in ast_within(ast.walk(parsed.module), ast.ImportFrom):
            if node.level <= 0: continue
            if (resolved := identity.resolve_import_from_module(imported_module=node.module, level=node.level)) is None:
                raise NeedsInput(f'{file_path}:{node.lineno} relative import cannot be resolved in package {identity.import_name!r}', NeededInput.PROOF)
            if (match := _RELATIVE_FROM_RE.match((line_text := source_lines[node.lineno - 1]))) is None:
                raise NeedsInput(f'{file_path}:{node.lineno} relative import header could not be matched safely', NeededInput.PROOF)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=canonical_path, start_line=node.lineno, end_line=node.lineno, replacement_lines=((line_text[:match.start(2)] + resolved + line_text[match.end(2):]).rstrip('\r\n') + '\n',), rationale=rationale))
        NeedsInput.fail_if(not edits, f'{file_path!r} has no relative imports to normalize', NeededInput.PROOF)
        return tuple(edits)
__all__ = ('NormalizeRelativeImportsOperation', 'PromoteHiddenImportsOperation', 'PromoteLocalImportsOperation')
