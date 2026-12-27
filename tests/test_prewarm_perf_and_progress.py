from __future__ import annotations

import ast
def _to_native_payload(obj):
    return obj.to_payload() if hasattr(obj, 'to_payload') else asdict(obj)


import pickle
from pathlib import Path
from unittest.mock import patch

import pytest

from nominal_refactor_advisor.analysis import StructuralProgress, _prewarm_compact_families
from nominal_refactor_advisor.ast_tools import PreSerializedCacheDigest, parse_python_module_roots
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from dataclasses import asdict
from nominal_refactor_advisor.product_flow import (
    CompactBindingTarget,
    CompactProductFlowModuleProjectionFamily,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_geometry import SourceByteSpan


def test_source_byte_span_and_compact_binding_target_are_slotted() -> None:
    span = SourceByteSpan(start_line_index=1, end_line_index=2, start_byte=10, end_byte=25)
    assert not hasattr(span, "__dict__")
    assert pickle.loads(pickle.dumps(span, protocol=pickle.HIGHEST_PROTOCOL)) == span
    encoded = _to_native_payload(span)
    assert SourceByteSpan.from_json_value(encoded) == span

    target = CompactBindingTarget("value")
    assert not hasattr(target, "__dict__")
    assert target.bound_name == "value"
    assert target.lexical_reference.root_name == "value"
    assert pickle.loads(pickle.dumps(target, protocol=pickle.HIGHEST_PROTOCOL)) == target


def test_fast_portable_cache_digest_cross_checkout_relocation(tmp_path: Path) -> None:
    checkout_a = tmp_path / "checkout_a"
    checkout_b = tmp_path / "checkout_b"
    (checkout_a / ".git").mkdir(parents=True)
    (checkout_b / ".git").mkdir(parents=True)
    mod_a = checkout_a / "pkg" / "sample.py"
    mod_a.parent.mkdir(parents=True)
    mod_a.write_text(
        "from pathlib import Path\n"
        "class Widget:\n"
        "    def run(self, x: int) -> int:\n"
        "        return x + 1\n"
        "def helper(w: Widget) -> int:\n"
        "    return w.run(2)\n",
        encoding="utf-8",
    )

    reloc_a = CheckoutRelocation(checkout_a)
    reloc_b = CheckoutRelocation(checkout_b)

    with ScanCache.scope():
        parsed = parse_python_module_roots((checkout_a,)).modules[0]
        for family in (
            CompactProductFlowModuleProjectionFamily,
            CompactModuleClassProjectionFamily,
        ):
            items = tuple(family.collect(parsed))
            digest = family.stable_cache_digest_for_checkout(items, reloc_a)
            assert isinstance(digest, PreSerializedCacheDigest)
            assert digest.portable is True
            assert str(checkout_a).encode("utf-8") not in digest.pickled_items

            # Decoding without a relocation must fail cleanly (never leak checkout: prefix).
            with pytest.raises(pickle.UnpicklingError):
                pickle.loads(digest.pickled_items)

            # Decoding under a different checkout rebases all file paths cleanly.
            restored = reloc_b.load_bytes(digest.pickled_items)
            assert isinstance(restored, tuple) and len(restored) == 1
            assert restored[0].file_path == str(checkout_b / "pkg" / "sample.py")
            if family is CompactModuleClassProjectionFamily:
                assert restored[0].classes[0].file_path == str(checkout_b / "pkg" / "sample.py")


def test_fast_portable_cache_digest_falls_back_when_root_in_string_literal(
    tmp_path: Path,
) -> None:
    checkout_a = tmp_path / "checkout_a"
    (checkout_a / ".git").mkdir(parents=True)
    mod_a = checkout_a / "literal_root.py"
    mod_a.write_text(
        f"DOC = {str(checkout_a) + '/nested/path'!r}\n"
        "def f() -> str:\n"
        "    return DOC\n",
        encoding="utf-8",
    )
    reloc_a = CheckoutRelocation(checkout_a)
    with ScanCache.scope():
        parsed = parse_python_module_roots((checkout_a,)).modules[0]
        items = tuple(CompactProductFlowModuleProjectionFamily.collect(parsed))
        # fast_portable_dumps must still produce a valid digest via fallback if needed
        digest = CompactProductFlowModuleProjectionFamily.stable_cache_digest_for_checkout(items, reloc_a)
        assert not digest.retains_syntax
        assert len(digest.signature) == 32


def test_prewarm_compact_families_publishes_progress(tmp_path: Path) -> None:
    import uuid
    nonce = uuid.uuid4().hex
    (tmp_path / ".git").mkdir()
    for idx in range(7):
        (tmp_path / f"mod_{idx}.py").write_text(
            f"# {nonce}\nclass C{idx}:\n    def m(self) -> int:\n        return {idx}\n",
            encoding="utf-8",
        )

    published: list[str] = []

    def _capture(self: StructuralProgress) -> None:
        published.append(self.step)

    with ScanCache.scope():
        modules = parse_python_module_roots((tmp_path,)).modules
        with patch.object(StructuralProgress, "publish", _capture):
            _prewarm_compact_families(
                modules,
                (CompactModuleClassProjectionFamily,),
                analysis_workers=1,
            )

    assert any(
        msg.startswith("Prewarming compact projections (1 family):") for msg in published
    ), f"Expected prewarm progress updates, got {published!r}"


def test_heavy_run_progress_suppresses_publish_in_forked_child() -> None:
    import os
    from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress

    r_fd, w_fd = os.pipe()
    previous_publisher = HeavyRunProgress._publisher
    previous_pid = HeavyRunProgress._publisher_pid
    try:
        def _send(progress: HeavyRunProgress) -> None:
            os.write(w_fd, (progress.description + "\n").encode("utf-8"))

        HeavyRunProgress.publish_through(_send)
        pid = os.fork()
        if pid == 0:
            try:
                StructuralProgress("from-child").publish()
            finally:
                os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        StructuralProgress("from-parent").publish()
        os.close(w_fd)
        w_fd = -1
        payload = os.read(r_fd, 4096).decode("utf-8")
        assert payload == "from-parent\n"
    finally:
        HeavyRunProgress._publisher = previous_publisher
        HeavyRunProgress._publisher_pid = previous_pid
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)
