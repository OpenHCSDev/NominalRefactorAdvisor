"""Regression tests for Step 0 anti-TOSEM flattener removal and #nra #126140 personal-model blockers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.class_index import build_compact_class_family_index
from nominal_refactor_advisor.codemod_payload import native_payload_object
from nominal_refactor_advisor.codemod_cli import snapshot_from_paths
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    lower_dynamic_classes_in_source,
    materialize_dynamic_factory_operation,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.subgraph_leverage import _hierarchy_component_names


def test_126140_bug1_hierarchy_component_names_stops_at_framework_root_hubs(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hubs.py").write_text(
        "class AutoRegisterMeta(type):\n"
        "    pass\n\n"
        "class DeclaredFamily(metaclass=AutoRegisterMeta):\n"
        "    pass\n\n"
        "class ContextMemoryPolicy(DeclaredFamily):\n"
        "    pass\n\n"
        "class UnifiedContextMemoryPolicy(ContextMemoryPolicy):\n"
        "    pass\n\n"
        "class SplitObservationScratchpadPolicy(ContextMemoryPolicy):\n"
        "    pass\n\n"
        "class UnrelatedLossTerm(DeclaredFamily):\n"
        "    pass\n\n"
        "class AutoNcmCycleLossTerm(UnrelatedLossTerm):\n"
        "    pass\n",
        encoding="utf-8",
    )
    with ScanCache.scope():
        idx = snapshot_from_paths((tmp_path,), include_tests=False).overlap_class_index
    comp = _hierarchy_component_names(idx, ("UnifiedContextMemoryPolicy",))
    assert "UnifiedContextMemoryPolicy" in comp
    assert "ContextMemoryPolicy" in comp
    assert "SplitObservationScratchpadPolicy" in comp
    assert "DeclaredFamily" not in comp
    assert "UnrelatedLossTerm" not in comp
    assert "AutoNcmCycleLossTerm" not in comp


def test_126140_bug2_multi_entry_declare_records_distinct_body_digests(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "knobs.py").write_text(
        "def declare_records(mod, specs):\n"
        "    return ()\n\n"
        "class KnobReceipt:\n"
        "    pass\n\n"
        "ChangedKnob, RefusedKnob = declare_records(__name__, {"
        "'ChangedKnob': ([('before', 'int')], {'_bases': (KnobReceipt,), 'accepted': lambda self: True, 'direction': lambda self: 'up'}), "
        "'RefusedKnob': ((('why', 'str'),), {'_bases': (KnobReceipt,), 'receipt': lambda self: self.why})"
        "})\n",
        encoding="utf-8",
    )
    with ScanCache.scope():
        idx = snapshot_from_paths((tmp_path,), include_tests=False).overlap_class_index
    changed = idx.class_for("pkg.knobs.ChangedKnob")
    refused = idx.class_for("pkg.knobs.RefusedKnob")
    assert changed is not None and refused is not None
    changed_names = {d.name for d in changed.body_declarations}
    refused_names = {d.name for d in refused.body_declarations}
    assert "before" in changed_names
    assert "accepted" in changed_names
    assert "why" in refused_names
    assert "receipt" in refused_names
    assert "before" not in refused_names
    assert "accepted" not in refused_names
    assert "direction" not in refused_names


def test_126140_bug3_register_member_preserves_extra_classmethod_lambdas() -> None:
    src = (
        "from uuid import uuid4\n\n"
        "def register_record(*a, **kw):\n"
        "    return lambda fn: fn\n\n"
        "@register_record('OperationIdentity', (('run_id', 'str'),), '__post_init__', "
        "fresh=classmethod(lambda cls: cls(uuid4().hex)), "
        "short_tag=lambda self: self.run_id[:8])\n"
        "def OperationIdentity(self) -> None:\n"
        "    if not self.run_id:\n"
        "        raise ValueError('empty run_id')\n"
    )
    lowered_src, lowered_names = lower_dynamic_classes_in_source(src, "timing.py", lower_all=True)
    assert lowered_names == ("OperationIdentity",)
    assert "def __post_init__(self) -> None:" in lowered_src
    assert "def fresh(cls):" in lowered_src
    assert "uuid4().hex" in lowered_src
    assert "def short_tag(self):" in lowered_src
    assert lowered_src.count("empty run_id") == 1


def test_126140_bug4_relative_target_file_and_tuple_dataclass_dict_key_payload(tmp_path: Path, monkeypatch) -> None:
    pkg = tmp_path / "practice"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "knobs.py"
    target.write_text(
        "def declare_record(*a, **kw):\n"
        "    return object\n\n"
        "Item = declare_record('Item', __name__, (('count', 'int'),))\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    with ScanCache.scope():
        snap = snapshot_from_paths((tmp_path,), include_tests=False)
        op = materialize_dynamic_factory_operation("practice/knobs.py")
        edits = op.source_edits_from_snapshot(snap)
    assert edits
    assert any("class Item" in "".join(getattr(e, "replacement_lines", ())) for e in edits)

    @dataclass(frozen=True)
    class _KeyPart:
        name: str

    @dataclass(frozen=True)
    class _CarrierWithTupleKeyDict:
        by_pair: dict[tuple[_KeyPart, ...], int] = field(default_factory=dict)

    carrier = _CarrierWithTupleKeyDict(by_pair={(_KeyPart("a"), _KeyPart("b")): 7})
    payload = native_payload_object(carrier)
    assert isinstance(payload["by_pair"], dict)
    assert len(payload["by_pair"]) == 1
