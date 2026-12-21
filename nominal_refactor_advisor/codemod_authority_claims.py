"""Authority-claim payload, proof-resolution, and preflight declarations."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record

from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    AuthorityClaimResolution,
    AuthorityProofEdge,
    AuthorityProofEdgeKind,
    SemanticAuthorityKind,
)
from nominal_refactor_advisor.source_index import (
    AstTargetDigest,
    SourceIndex,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import (
    CertificationLevel,
    ConfidenceLevel,
)


AuthorityClaimPayload = declare_member('AuthorityClaimPayload', field_name='authority_claims')


file_path: str = "<codemod-plan>"

line: int = 0

def authority_claim(recipe_id: str, claimed_symbol: str) -> SourceLocation:
    return SourceLocation(
        file_path,
        line,
        f"{recipe_id}:{claimed_symbol}",
    )


authority_claim_preflight_finding_detector_id: str = "unresolved_authority_claim"

def unresolved_resolution(
    recipe_id: str,
    resolution: AuthorityClaimResolution,
) -> RefactorFinding:
    discovery = resolution.discovery_required
    reason = (
        discovery.reason
        if discovery is not None
        else "authority claim is not resolved or declared"
    )
    return _finding(
        recipe_id=recipe_id,
        claimed_symbol=resolution.claim.claimed_symbol,
        summary=(
            f"Recipe `{recipe_id}` claims authority "
            f"`{resolution.claim.claimed_symbol}` but preflight status is "
            f"`{resolution.status.value}`: {reason}."
        ),
        evidence_symbol=resolution.claim.claimed_symbol,
    )

def _finding(
    *,
    recipe_id: str,
    claimed_symbol: str,
    summary: str,
    evidence_symbol: str,
) -> RefactorFinding:
    return RefactorFinding(
        pattern_id=PatternId.AUTHORITATIVE_SCHEMA,
        title="Unresolved authority claim",
        why=(
            "Authority-routing refactor plans must prove the named authority "
            "against the source graph or explicitly declare the new boundary."
        ),
        capability_gap=(
            "proof-carrying authority claim resolved by source-index target or "
            "declare_authority operation"
        ),
        relation_context=(
            "codemod plan asserts an authority boundary without an actionable "
            "source proof edge"
        ),
        confidence=ConfidenceLevel.HIGH,
        certification=CertificationLevel.CERTIFIED,
        detector_id=authority_claim_preflight_finding_detector_id,
        summary=summary,
        evidence=(
            authority_claim(
                recipe_id,
                evidence_symbol,
            ),
        ),
    )


SourceCreationConflictPreflightDetail = declare_record('SourceCreationConflictPreflightDetail', [('duplicate_source_paths', 'tuple[str, ...]'), ('existing_source_paths', 'tuple[str, ...]')], _bases=(CodemodPayloadRecord,))


AuthorityClaimContextPreflightDetail = declare_record('AuthorityClaimContextPreflightDetail', [('recipe_id', 'str')], _bases=(CodemodPayloadRecord,))


AuthorityClaimDeclarationPreflightDetail = declare_record('AuthorityClaimDeclarationPreflightDetail', [('recipe_id', 'str'), ('declaration_preflight', 'CodemodOperationPreflightReport')], _bases=(DataclassJsonReport,))


AuthorityClaimResolutionPreflightDetail = declare_record('AuthorityClaimResolutionPreflightDetail', [('recipe_id', 'str'), ('resolutions', 'tuple[AuthorityClaimResolution, ...]'), ('findings', 'tuple[RefactorFinding, ...]')], _bases=(DataclassJsonReport,))


def ast_target_authority_claim_from_target(
    target: AstTargetDigest,
    *,
    authority_kind: SemanticAuthorityKind | None = None,
) -> AuthorityClaim:
    return AuthorityClaim(
        claimed_symbol=target.name,
        authority_kind=authority_kind,
        file_path=target.file_path,
        qualname=target.qualname,
        authority_id=target.target_id,
    )


@dataclass(frozen=True)
class AuthorityClaimSourceIndexResolver:
    """Resolve codemod authority claims against current source-index targets."""

    source_index: SourceIndex
    declared_claims: tuple[AuthorityClaim, ...] = ()

    def resolve(self, claim: AuthorityClaim) -> AuthorityClaimResolution:
        candidates = self._candidate_targets(claim)
        searched_symbols = claim.searched_symbols
        if candidates:
            return AuthorityClaimResolution.from_proof_edges(
                claim,
                tuple(
                    AuthorityProofEdge(
                        edge_kind=AuthorityProofEdgeKind.SOURCE_INDEX_TARGET,
                        authority_id=target.target_id,
                        authority_kind=claim.authority_kind,
                        file_path=target.file_path,
                        line=target.line,
                        symbol=target.qualname,
                        detail="claim matched source-index AST target",
                    )
                    for target in candidates
                ),
                searched_symbols=searched_symbols,
                ambiguity_reason=(
                    "multiple source-index targets match the authority claim"
                ),
            )
        if any(
            claim.matches_declared_claim(declared_claim)
            for declared_claim in self.declared_claims
        ):
            return AuthorityClaimResolution.declared(
                claim,
                detail="recipe operation declares this authority boundary",
            )
        return AuthorityClaimResolution.unresolved(
            claim,
            searched_symbols=searched_symbols,
            reason="no source-index target or declaring operation matched the claim",
        )

    def _candidate_targets(self, claim: AuthorityClaim) -> tuple[AstTargetDigest, ...]:
        if claim.authority_id:
            target = self.source_index.target_by_id.get(claim.authority_id)
            if target is None:
                return ()
            return (
                (target,)
                if claim.matches_source_identity(
                    authority_id=target.target_id,
                    name=target.name,
                    file_path=target.file_path,
                    qualname=target.qualname,
                )
                else ()
            )
        symbols = claim.searched_symbols
        indexed_candidates = {
            target.target_id: target
            for symbol in symbols
            for target in self.source_index.targets_matching_symbol(symbol)
        }
        return tuple(
            target
            for target in indexed_candidates.values()
            if not target.node_kind.is_module
            and claim.matches_source_identity(
                authority_id=target.target_id,
                name=target.name,
                file_path=target.file_path,
                qualname=target.qualname,
            )
        )
