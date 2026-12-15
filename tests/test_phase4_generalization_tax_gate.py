from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.diff_compression_gate import (
    ChangedCodeSizeDelta,
    CrossRepoProdNetLoc,
    RepoProdLocDelta,
    detect_generalization_tax,
)
from nominal_refactor_advisor.ast_tools import ParsedModule


def _parse_mod(root: Path, rel: str, code: str) -> ParsedModule:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(code, encoding="utf-8")
    return ParsedModule(
        path=p,
        module_name=rel.removesuffix(".py").replace("/", "."),
        module=ast.parse(code),
        source=code,
    )


def test_flags_single_consumer_protocol_and_adapter_when_net_loc_grew(tmp_path: Path) -> None:
    mod_proto = _parse_mod(
        tmp_path,
        "core/interfaces.py",
        """from typing import Protocol

class RunnerProtocol(Protocol):
    def run(self, x: int) -> int: ...

class LegacyAdapter:
    def __init__(self, inner: object) -> None:
        self._inner = inner
    def run(self, x: int) -> int:
        return x
""",
    )
    mod_impl = _parse_mod(
        tmp_path,
        "core/impl.py",
        """from core.interfaces import RunnerProtocol

class OnlyRunner(RunnerProtocol):
    def run(self, x: int) -> int:
        return x + 1
""",
    )
    delta = ChangedCodeSizeDelta(
        loc_delta=18,
        ast_node_delta=45,
        class_delta=2,
        added_classes=(
            ("core/interfaces.py", "RunnerProtocol", 3),
            ("core/interfaces.py", "LegacyAdapter", 6),
        ),
    )
    records = detect_generalization_tax(
        delta,
        repo_root=tmp_path,
        head_modules=(mod_proto, mod_impl),
        changed_files=("core/interfaces.py", "core/impl.py"),
    )
    by_sym = {rec.symbol: rec for rec in records}
    assert "RunnerProtocol" in by_sym
    assert by_sym["RunnerProtocol"].abstraction_kind == "protocol_or_generic_base"
    assert by_sym["RunnerProtocol"].consumer_count == 1
    assert "LegacyAdapter" in by_sym
    assert by_sym["LegacyAdapter"].abstraction_kind == "adapter_wrapper"
    assert by_sym["LegacyAdapter"].consumer_count == 0


def test_clears_when_second_consumer_exists_in_with_sibling_repo(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    sibling = tmp_path / "sibling"
    primary.mkdir()
    sibling.mkdir()

    mod_proto = _parse_mod(
        primary,
        "pkg/proto.py",
        """from typing import Protocol

class SharedStore(Protocol):
    def get(self, key: str) -> str: ...
""",
    )
    mod_impl = _parse_mod(
        primary,
        "pkg/local_store.py",
        """from pkg.proto import SharedStore

class LocalStore(SharedStore):
    def get(self, key: str) -> str:
        return key
""",
    )
    (sibling / "remote_store.py").write_text(
        """class RemoteStore(SharedStore):
    def get(self, key: str) -> str:
        return key
""",
        encoding="utf-8",
    )

    delta = ChangedCodeSizeDelta(
        loc_delta=12,
        ast_node_delta=30,
        class_delta=1,
        added_classes=(("pkg/proto.py", "SharedStore", 3),),
    )
    records = detect_generalization_tax(
        delta,
        repo_root=primary,
        head_modules=(mod_proto, mod_impl),
        changed_files=("pkg/proto.py", "pkg/local_store.py"),
        context_roots=(sibling,),
    )
    assert records == ()


def test_clears_when_net_loc_or_cross_repo_net_loc_is_non_positive(tmp_path: Path) -> None:
    mod_proto = _parse_mod(
        tmp_path,
        "pkg/proto.py",
        """from typing import Protocol

class ThinProtocol(Protocol):
    def execute(self) -> None: ...
""",
    )
    delta = ChangedCodeSizeDelta(
        loc_delta=8,
        ast_node_delta=20,
        class_delta=1,
        added_classes=(("pkg/proto.py", "ThinProtocol", 3),),
    )
    cross_neg = CrossRepoProdNetLoc(
        primary_loc_delta=8,
        sibling_deltas=(RepoProdLocDelta(repo_name="sib", added_lines=0, deleted_lines=25),),
    )
    records = detect_generalization_tax(
        delta,
        repo_root=tmp_path,
        head_modules=(mod_proto,),
        changed_files=("pkg/proto.py",),
        cross_repo_net_loc=cross_neg,
    )
    assert records == ()
