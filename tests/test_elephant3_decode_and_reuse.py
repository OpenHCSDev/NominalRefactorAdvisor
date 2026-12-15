from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.analysis import AnalysisPathScope, DetectorConfig
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyBatch,
    ParsedModule,
    parse_python_module_roots,
)
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.diff_base_reuse import (
    unchanged_pure_compact_detector_findings,
)


@dataclass(frozen=True)
class _HeaderLikeRecord:
    checkout_root: str | None = None
    label: str = "ok"


def test_stream_needs_relocation_ignores_checkout_root_field_name(tmp_path: Path) -> None:
    relocation = CheckoutRelocation(tmp_path)
    plain_bytes = pickle.dumps(_HeaderLikeRecord(), protocol=pickle.HIGHEST_PROTOCOL)
    assert b"checkout_root" in plain_bytes
    assert not relocation.stream_needs_relocation(plain_bytes)
    assert relocation.load_bytes(plain_bytes) == _HeaderLikeRecord()

    target = tmp_path / "pkg" / "mod.py"
    portable_bytes, portable = relocation.portable_dumps((str(target), target))
    assert portable
    assert relocation.stream_needs_relocation(portable_bytes)

    other_root = tmp_path / "other_wt"
    other_relocation = CheckoutRelocation(other_root)
    restored = other_relocation.load_bytes(portable_bytes)
    assert restored == (str(other_root / "pkg" / "mod.py"), other_root / "pkg" / "mod.py")


def test_collected_family_batch_matches_batch_uses_signature_fast_path() -> None:
    a = CollectedFamilyBatch(items=("x",), content_signature="sig-1")
    b = CollectedFamilyBatch(items=("x",), content_signature="sig-1")
    c = CollectedFamilyBatch(items=("y",), content_signature="sig-2")
    d = CollectedFamilyBatch(items=("x",), content_signature=None)
    assert a.matches_batch(b)
    assert not a.matches_batch(c)
    assert a.matches_batch(d)
    assert d.matches_batch(a)
    assert not d.matches_batch(c)


def test_unchanged_pure_compact_skips_separately_parsed_identical_modules(
    tmp_path: Path,
) -> None:
    file_a = tmp_path / "a.py"
    file_b = tmp_path / "b.py"
    file_a.write_text("def alpha() -> int:\n    return 1\n", encoding="utf-8")
    file_b.write_text("def beta() -> int:\n    return 2\n", encoding="utf-8")

    base_mods = parse_python_module_roots((tmp_path,))
    head_mods = parse_python_module_roots((tmp_path,))
    assert head_mods[0] is not base_mods[0]

    scope = AnalysisPathScope(analysis_roots=(tmp_path,), report_roots=(file_a,))
    with patch.object(
        ParsedModule,
        "family_batch",
        side_effect=AssertionError("family_batch must not run on identical modules"),
    ):
        carried = unchanged_pure_compact_detector_findings(
            head_modules=head_mods,
            base_modules=base_mods,
            head_findings_raw=(),
            head_scope=scope,
            base_scope=scope,
            config=DetectorConfig(),
        )
    assert len(carried) > 0
