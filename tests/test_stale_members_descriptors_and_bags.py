from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.stale_members import StaleReferences


def test_stale_members_allows_class_descriptor_attributes_and_catches_real_stale_reads(
    tmp_path: Path,
) -> None:
    src = tmp_path / "sample.py"
    src.write_text(
        """from functools import cached_property


class Policy:
    def allowed(self) -> int:
        return 1


class History:
    @cached_property
    def policy(self) -> Policy:
        return Policy()

    @property
    def label(self) -> str:
        return "ok"

    @classmethod
    def copy_cache(cls, target: "History", prev: "History") -> None:
        target.__dict__[History.policy.attrname] = prev.policy
        _ = History.policy.func
        _ = History.label.fget
        _ = prev.policy.missing_member
""",
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(src)
    reads = StaleReferences(idx).reads()
    expressions = [r.expression for r in reads]
    assert "History.policy.attrname" not in expressions
    assert "History.policy.func" not in expressions
    assert "History.label.fget" not in expressions
    assert "prev.policy.missing_member" in expressions


def test_stale_members_treats_argparse_and_simple_namespace_subclasses_as_open_ended(
    tmp_path: Path,
) -> None:
    src = tmp_path / "bags.py"
    src.write_text(
        """import argparse
import types


class CliArgs(argparse.Namespace):
    command: str


class BridgeArgs(CliArgs):
    thread: str


class DynamicBag(types.SimpleNamespace):
    fixed: int


class StrictModel:
    known: int = 1


def use(b: BridgeArgs, d: DynamicBag, s: StrictModel) -> tuple[object, object, object]:
    return (b.server, d.anything_goes, s.nonexistent)
""",
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(src)
    reads = StaleReferences(idx).reads()
    expressions = [r.expression for r in reads]
    assert "b.server" not in expressions
    assert "d.anything_goes" not in expressions
    assert "s.nonexistent" in expressions
