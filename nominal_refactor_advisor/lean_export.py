from __future__ import annotations
from nominal_refactor_advisor.codemod_payload import PayloadObject
import ast
from collections.abc import Mapping
from pathlib import Path
from nominal_refactor_advisor.detectors._base import high_confidence_spec
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
LEAN_EXPORT_SCHEMA = 'nominal_refactor_advisor.lean_export.v1'

class LeanExportError(ValueError):
    pass

def _object(value: object, context: str) -> PayloadObject:
    if isinstance(value, Mapping):
        return PayloadObject(value)
    raise LeanExportError(f'{context} must be a JSON object')

def _object_items(value: object, context: str) -> tuple[PayloadObject, ...]:
    if not isinstance(value, list):
        raise LeanExportError(f'{context} must be a JSON array')
    return tuple((_object(item, f'{context} item') for item in value))

def _required_string(row: PayloadObject, key: str) -> str:
    if key not in row:
        raise LeanExportError(f'Lean finding is missing {key!r}')
    value, context = (row[key], key)
    if isinstance(value, str):
        return value
    raise LeanExportError(f'{context} must be a string')

def _source_location(row: PayloadObject) -> SourceLocation:
    if 'line' not in row:
        raise LeanExportError("Lean evidence is missing 'line'")
    if not isinstance((line := row['line']), int) or isinstance(line, bool):
        raise LeanExportError('evidence line must be an integer')
    return SourceLocation(_required_string(row, 'file_path'), line, _required_string(row, 'symbol'))

def _evidence(row: PayloadObject) -> tuple[SourceLocation, ...]:
    if 'evidence' not in row:
        raise LeanExportError("Lean finding is missing 'evidence'")
    return tuple((_source_location(item) for item in _object_items(row['evidence'], 'finding evidence')))
_LEAN_REPEATED_STRUCTURAL_SIGNATURE_SPEC = high_confidence_spec(PatternId.NOMINAL_INTERFACE_WITNESS, 'Repeated Lean declaration signature should use a semantic abstraction', 'Exact Lean signature orbits indicate proof declarations are structurally confusable without a named semantic owner.', 'named Lean structure, typeclass, theorem schema, or bridge object that owns the repeated signature', 'Lean environment declaration-signature orbit', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.NORMALIZED_AST,))
_LEAN_REPEATED_STRUCTURAL_SIGNATURE_ID = 'lean_repeated_structural_signature'

def _build_lean_finding(row: PayloadObject) -> RefactorFinding:
    if (detector_id := _required_string(row, 'detector_id')) != _LEAN_REPEATED_STRUCTURAL_SIGNATURE_ID:
        raise LeanExportError(f'Unknown Lean finding detector_id: {detector_id!r}')
    if len((evidence := _evidence(row))) < 2:
        raise LeanExportError(f'{detector_id!r} requires at least two evidence declarations')
    return _LEAN_REPEATED_STRUCTURAL_SIGNATURE_SPEC.build(detector_id, _required_string(row, 'summary'), evidence)

def findings_from_lean_export_payload(payload: PayloadObject) -> list[RefactorFinding]:
    if (schema := _required_string(payload, 'schema')) != LEAN_EXPORT_SCHEMA:
        raise LeanExportError(f'Unsupported Lean advisor export schema: {schema!r}')
    if 'findings' not in payload:
        raise LeanExportError("Lean export is missing 'findings'")
    return sorted([_build_lean_finding(row) for row in _object_items(payload['findings'], 'findings')], key=lambda finding: (finding.pattern_id, finding.title, finding.summary))

def findings_from_lean_export_path(path: Path) -> list[RefactorFinding]:
    return findings_from_lean_export_payload(_object(ast.literal_eval(path.read_text()), 'Lean advisor export'))
