"""Move hidden/local imports to module top and normalize relative imports."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_payload import StringArrayPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.foreign_family import ImportFromStatement
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.hidden_imports import (
    HiddenImport,
    HiddenImportPlan,
    RuntimeBindings,
    known_import_targets,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.ast_tools import ParsedModule

_RELATIVE_FROM_RE = re.compile(r"^([ \t]*from[ \t]+)(\.+[A-Za-z0-9_.]*)([ \t]+import\b)")


def _unconditional_external_local_imports(
    module: ParsedModule,
    known_module_names: frozenset[str],
    scope: RuntimeBindings,
) -> tuple[HiddenImport, ...]:
    """Collect unconditional function-local imports of external modules that pass
    all LocalImport timing/shadowing proofs."""
    candidates: list[HiddenImport] = []
    for hidden, candidate_targets in HiddenImport.collected_candidates(module):
        enclosing_fn = hidden.enclosing_function()
        if enclosing_fn is None:
            continue
        if hidden.statement not in enclosing_fn.body:
            continue
        if known_import_targets(candidate_targets, known_module_names):
            continue
        try:
            hidden.require_static_promotable()
        except NeedsInput:
            continue
        candidates.append(hidden)
    return tuple(candidates)


@dataclass(frozen=True, kw_only=True)
class PromoteHiddenImportsOperation(RepositorySourceReprovedOperation):
    """Move each hidden import of the target module that the repository's plan
    accepts to the module's top: out of its `TYPE_CHECKING` guard, or out of
    its function. The plan is derived again on the state the operation applies
    to, so a stage sees every promotion an earlier stage made."""

    only: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    """The identities of the imports to move, when a change freed some of the
    module's imports and leaves the rest as they were; empty moves every one."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        plan = snapshot.module_set.fact(HiddenImportPlan)
        only = frozenset(self.only) or None
        accepted = [hidden for hidden in plan.accepted_in(self.target.file_path) if only is None or hidden.identity in only]
        return plan.edits_for(
            self.target.file_path,
            self.rationale_text(
                f"Import {len(accepted)} hidden import(s) at the module's top: none closes a load-time cycle."
            ),
            only,
        )


@dataclass(frozen=True, kw_only=True)
class PromoteLocalImportsOperation(RepositorySourceReprovedOperation):
    """Promote unconditional function-local imports to module top after proving
    load-time cycle freedom (via HiddenImportPlan for in-repo modules) and
    timing/shadowing safety (via LocalImport for both in-repo and external modules)."""

    only: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        file_path = self.target.file_path
        if file_path is None:
            raise ValueError("promote_local_imports requires file_path")
        plan = snapshot.module_set.fact(HiddenImportPlan)
        only = frozenset(self.only) or None
        in_repo = tuple(
            hidden
            for hidden in plan.accepted_in(file_path)
            if hidden.enclosing_function() is not None and (only is None or hidden.identity in only)
        )
        module = snapshot.parsed_module_for_source_path(file_path)
        scope = plan.scopes.get(module.module_name) or RuntimeBindings.of(module)
        known = snapshot.module_import_graph.known_module_names
        external = tuple(
            local
            for local in _unconditional_external_local_imports(module, known, scope)
            if only is None or local.identity in only
        )
        accepted: tuple[HiddenImport, ...] = (*in_repo, *external)
        if not accepted:
            needs = tuple(
                refusal.need
                for refusal in plan.refused_in(file_path)
                if refusal.hidden.enclosing_function() is not None
            )
            raise NeedsInput(
                "; ".join(map(str, needs)) or f"{file_path} has no promotable unconditional local imports",
                *(kind for need in needs for kind in need.needs),
            )
        rationale = self.rationale_text(
            f"Promote {len(accepted)} unconditional local import(s) to module top."
        )
        moved = frozenset(local.statement for local in accepted)
        edits: list[NominalSourceEdit] = []
        current_scope = scope
        for local in accepted:
            edits.extend(local.source_edits(current_scope, moved, rationale))
            current_scope = current_scope.with_promoted(local.bindings)
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class NormalizeRelativeImportsOperation(RepositorySourceReprovedOperation):
    """Rewrite all relative `from .foo import ...` statements in one module to
    explicit absolute imports resolved against the module's package identity."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        file_path = self.target.file_path
        if file_path is None:
            raise ValueError("normalize_relative_imports requires file_path")
        source_file = snapshot.module_import_graph.source_file_for_path(file_path)
        if source_file is None:
            raise NeedsInput(
                f"{file_path!r} has no indexed package identity for relative-import resolution",
                NeededInput.PROOF,
            )
        identity = source_file.module_path_identity
        parsed = snapshot.parsed_module_for_source_path(file_path)
        canonical_path = parsed.file_path
        source_text = snapshot.sources_by_file_path[canonical_path]
        source_lines = source_text.splitlines()
        edits: list[NominalSourceEdit] = []
        rationale = self.rationale_text(
            f"Normalize relative imports in {file_path!r} to absolute module paths."
        )
        for node in ImportFromStatement.within(ast.walk(parsed.module)):
            if node.level <= 0:
                continue
            resolved = identity.resolve_import_from_module(imported_module=node.module, level=node.level)
            if resolved is None:
                raise NeedsInput(
                    f"{file_path}:{node.lineno} relative import cannot be resolved in package {identity.import_name!r}",
                    NeededInput.PROOF,
                )
            line_text = source_lines[node.lineno - 1]
            match = _RELATIVE_FROM_RE.match(line_text)
            if match is None:
                raise NeedsInput(
                    f"{file_path}:{node.lineno} relative import header could not be matched safely",
                    NeededInput.PROOF,
                )
            new_line = line_text[: match.start(2)] + resolved + line_text[match.end(2) :]
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=canonical_path,
                    start_line=node.lineno,
                    end_line=node.lineno,
                    replacement_lines=(new_line.rstrip("\r\n") + "\n",),
                    rationale=rationale,
                )
            )
        if not edits:
            raise NeedsInput(
                f"{file_path!r} has no relative imports to normalize",
                NeededInput.PROOF,
            )
        return tuple(edits)


__all__ = (
    "NormalizeRelativeImportsOperation",
    "PromoteHiddenImportsOperation",
    "PromoteLocalImportsOperation",
)
