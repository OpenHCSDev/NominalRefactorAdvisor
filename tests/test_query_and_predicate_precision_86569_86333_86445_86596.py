from __future__ import annotations

import ast
from pathlib import Path
import argparse

from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
    RepeatedSiblingPredicateDetector,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.stale_members import StaleReferences
from nominal_refactor_advisor.query_verbs.structure import SymbolQueryVerb


def _write(tmp_path: Path, rel: str, code: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def test_setattr_only_class_still_reports_stale_member_reads_86569(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pkg/ctx.py",
        """
class ExecutingContext:
    def __init__(self, step_id: str) -> None:
        self.step_id = step_id

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)


class DynamicBag:
    def __getattr__(self, name: str) -> object:
        return name


def read_both(ctx: ExecutingContext, bag: DynamicBag) -> tuple[object, object]:
    return (ctx.runtime_source_binding_context_cache, bag.anything_goes)
""",
    )
    index = RepositoryQueryIndex.load(tmp_path, include_tests=True)
    stale = StaleReferences(index).reads()
    stale_members = {(row.receiver.rsplit(".", 1)[-1], row.member) for row in stale}
    assert ("ExecutingContext", "runtime_source_binding_context_cache") in stale_members
    assert ("DynamicBag", "anything_goes") not in stale_members


def test_self_and_typing_self_classmethod_return_resolves_for_base_and_subclass_86333(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "pkg/strategy.py",
        """
import typing
from typing import ClassVar


class BaseStrategy:
    materializes_consumed_outputs: ClassVar[bool] = False

    @classmethod
    def for_context(cls) -> typing.Self:
        return cls()


class SubStrategy(BaseStrategy):
    extra_flag: ClassVar[bool] = True


def use_strategies() -> tuple[bool, bool]:
    base_strat = BaseStrategy.for_context()
    sub_strat = SubStrategy.for_context()
    return (base_strat.materializes_consumed_outputs, sub_strat.extra_flag)
""",
    )
    index = RepositoryQueryIndex.load(tmp_path, include_tests=True)
    base_types = index.class_member_types("pkg.strategy.BaseStrategy")
    sub_types = index.class_member_types("pkg.strategy.SubStrategy")
    assert base_types["for_context"][0] == "pkg.strategy.BaseStrategy"
    assert sub_types["for_context"][0] == "pkg.strategy.SubStrategy"
    reads = [
        (site[0], index.resolve_access_receiver(site))
        for site in index.field_accesses_by_path[str(tmp_path / "pkg/strategy.py")]
        if site[0] in {"materializes_consumed_outputs", "extra_flag"}
    ]
    assert ("materializes_consumed_outputs", "pkg.strategy.BaseStrategy") in reads
    assert ("extra_flag", "pkg.strategy.SubStrategy") in reads


def test_repeated_predicate_across_parent_and_child_family_86445(tmp_path: Path) -> None:
    code = """
class OracleCopy:
    def __init__(self, indexed: list[int]) -> None:
        self.indexed = indexed

    def extend_oracle(self, ahead: list[int], offset: int) -> int:
        run = 0
        while run < len(ahead) and offset + run < len(self.indexed) and self.indexed[offset + run] == ahead[run]:
            run += 1
        return run


class ChooserCopy(OracleCopy):
    def extend_chooser(self, ahead: list[int], offset: int) -> int:
        run = 0
        while run < len(ahead) and offset + run < len(self.indexed) and self.indexed[offset + run] == ahead[run]:
            run += 1
        return run
"""
    file_path = _write(tmp_path, "pkg/replay.py", code)
    mod = ParsedModule(
        path=file_path,
        module_name="pkg.replay",
        module=ast.parse(code, filename=str(file_path)),
        source=code,
    )
    findings = RepeatedSiblingPredicateDetector()._findings_for_module(mod, DetectorConfig())
    assert len(findings) == 1
    assert "OracleCopy" in findings[0].summary
    assert "ChooserCopy.extend_chooser" in findings[0].summary


def test_symbol_source_surfaces_producer_and_mutation_callee_effects_86596(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "pkg/session.py",
        """
class CompiledArtifact:
    pass


class Session:
    def __init__(self) -> None:
        self.last_id = ""

    def compile_before_execution(self) -> CompiledArtifact:
        self.last_id = "fresh"
        return CompiledArtifact()

    def run_datasets(self) -> CompiledArtifact:
        fresh = self.compile_before_execution()
        return fresh
""",
    )
    index = RepositoryQueryIndex.load(tmp_path, include_tests=True)
    verb = SymbolQueryVerb()
    parser = argparse.ArgumentParser()
    verb.configure_parser(parser)
    args = parser.parse_args(["Session.run_datasets", "--source"])
    result = verb.execute_one(index, "Session.run_datasets", args)
    joined = result.text
    assert "callee effects" in joined
    assert "produces CompiledArtifact" in joined
    assert "mutates self.last_id" in joined
    effects = result.json_payload.get("callee_effects")
    assert isinstance(effects, list) and len(effects) == 1
    assert effects[0]["produces"] == "pkg.session.CompiledArtifact"
    assert effects[0]["mutates_self"] == ["last_id"]
