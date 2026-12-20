"""Verify ExtractSiblingPredicateHelperOperation empty default predicate_key codec round-trip."""

from __future__ import annotations

import pytest

from nominal_refactor_advisor.refactors.sibling_predicate import (
    ExtractSiblingPredicateHelperOperation,
)


def test_sibling_predicate_empty_default_roundtrip() -> None:
    codec = ExtractSiblingPredicateHelperOperation.payload_value_codec()
    op = ExtractSiblingPredicateHelperOperation.from_payload_fields(
        {
            "operation": "extract_sibling_predicate_helper",
            "file_path": "/tmp/example.py",
            "target_qualname": "Example",
            "predicate_key": "",
        }
    )
    payload = codec.serialize(op)
    assert isinstance(payload, dict)
    assert payload["predicate_key"] == ""
    rebuilt = ExtractSiblingPredicateHelperOperation.from_payload_fields(payload)
    assert rebuilt.predicate_key == ""


def test_sibling_predicate_explicit_key_roundtrip() -> None:
    codec = ExtractSiblingPredicateHelperOperation.payload_value_codec()
    op = ExtractSiblingPredicateHelperOperation.from_payload_fields(
        {
            "operation": "extract_sibling_predicate_helper",
            "file_path": "/tmp/example.py",
            "target_qualname": "Example",
            "predicate_key": "is_ready",
            "helper_name": "_check_ready",
        }
    )
    payload = codec.serialize(op)
    assert isinstance(payload, dict)
    assert payload["predicate_key"] == "is_ready"
    rebuilt = ExtractSiblingPredicateHelperOperation.from_payload_fields(payload)
    assert rebuilt.predicate_key == "is_ready"
    assert rebuilt.helper_name == "_check_ready"


def test_sibling_predicate_nonstring_rejected() -> None:
    with pytest.raises(ValueError):
        ExtractSiblingPredicateHelperOperation.from_payload_fields(
            {
                "operation": "extract_sibling_predicate_helper",
                "file_path": "/tmp/example.py",
                "target_qualname": "Example",
                "predicate_key": 123,
            }
        )
