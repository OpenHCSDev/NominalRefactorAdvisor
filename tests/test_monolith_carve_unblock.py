from pathlib import Path

from nominal_refactor_advisor.new_type_errors import _format_introduced_type_errors
from nominal_refactor_advisor.query_verbs.slice import _semantic_extract_filename
from nominal_refactor_advisor.type_checker_session import TypeErrors


def test_relocated_type_errors_across_file_split_are_not_flagged_as_new(tmp_path: Path) -> None:
    monolith = tmp_path / "monolith.py"
    extracted = tmp_path / "extracted.py"

    base = TypeErrors(
        {
            str(monolith): (
                '100: Name "Iterator" is not defined  [name-defined]',
                '120: "Self" has no attribute "_x" (already defined on line 10)  [attr-defined]',
            )
        }
    )
    head = TypeErrors(
        {
            str(monolith): (),
            str(extracted): (
                '12: Name "Iterator" is not defined  [name-defined]',
                '34: "Self" has no attribute "_x" (already defined on line 4)  [attr-defined]',
            ),
        }
    )

    findings = _format_introduced_type_errors(head, base, tmp_path, {})
    assert findings == ()


def test_genuinely_new_and_duplicated_type_errors_still_flagged(tmp_path: Path) -> None:
    monolith = tmp_path / "monolith.py"
    extracted = tmp_path / "extracted.py"

    base = TypeErrors(
        {
            str(monolith): (
                '100: Name "Iterator" is not defined  [name-defined]',
            )
        }
    )
    head = TypeErrors(
        {
            str(monolith): (),
            str(extracted): (
                '12: Name "Iterator" is not defined  [name-defined]',
                '18: Name "Iterator" is not defined  [name-defined]',
                '25: Incompatible return value type (got "int", expected "str")  [return-value]',
            ),
        }
    )

    findings = _format_introduced_type_errors(head, base, tmp_path, {})
    assert len(findings) == 2
    assert findings[0].line == 18
    assert findings[1].line == 25


def test_semantic_extract_filename_camel_case_and_dedup() -> None:
    used: set[str] = {"class_index.py"}
    assert (
        _semantic_extract_filename(("LatentRosterObservation", "LatentRosterValue"), "class_index", 31, used)
        == "latent_roster_observation.py"
    )
    assert (
        _semantic_extract_filename(("_compact_init_attribute_calls",), "class_index", 72, used)
        == "compact_init_attribute_calls.py"
    )
    assert (
        _semantic_extract_filename(("LatentRosterObservation",), "class_index", 99, used)
        == "latent_roster_observation_scc99.py"
    )
