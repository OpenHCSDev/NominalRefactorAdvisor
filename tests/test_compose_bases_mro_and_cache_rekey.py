from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.compose_bases import ComposeBasesOperation
from nominal_refactor_advisor.source_index import (
    AstTargetDigest,
    AstTargetNodeIndex,
    AstTargetNodeKind,
    SourceIndexBuildAuthority,
    STABLE_ID_AUTHORITY,
)


def test_compose_bases_allows_semantically_equivalent_non_adjacent_mro(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "stores.py"
    mod.write_text(
        '''
class SingleFileStore:
    def single_method(self) -> int:
        return 1

class LockedStore:
    def locked_method(self) -> int:
        return 2

class DependentStateTier:
    def tier_rank(self) -> int:
        return 3

class StoreA(SingleFileStore, LockedStore, DependentStateTier):
    pass

class StoreB(SingleFileStore, LockedStore, DependentStateTier):
    pass
'''.lstrip(),
        encoding="utf-8",
    )
    op = ComposeBasesOperation(
        bases=("pkg.stores.SingleFileStore", "pkg.stores.DependentStateTier"),
        sources=(
            SourceRewriteTarget(file_path=str(mod), qualname="StoreA"),
            SourceRewriteTarget(file_path=str(mod), qualname="StoreB"),
        ),
        composite_name="DependentSingleFileStore",
        docstring="Composite store.",
        home_module="pkg.stores",
    )
    result = run_codemod((op,), pkg, apply=False)
    assert not result.applied and result.simulation is not None


def test_compose_bases_refuses_when_super_dispatch_changes(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "stores.py"
    mod.write_text(
        '''
class Base:
    def hook(self) -> list[str]:
        return ["Base"]

class Left(Base):
    def hook(self) -> list[str]:
        return ["Left", *super().hook()]

class Middle(Base):
    def hook(self) -> list[str]:
        return ["Middle", *super().hook()]

class Right(Base):
    def hook(self) -> list[str]:
        return ["Right", *super().hook()]

class ChildA(Left, Middle, Right):
    pass

class ChildB(Left, Middle, Right):
    pass
'''.lstrip(),
        encoding="utf-8",
    )
    op = ComposeBasesOperation(
        bases=("pkg.stores.Left", "pkg.stores.Right"),
        sources=(
            SourceRewriteTarget(file_path=str(mod), qualname="ChildA"),
            SourceRewriteTarget(file_path=str(mod), qualname="ChildB"),
        ),
        composite_name="LeftRight",
        docstring="Composite.",
        home_module="pkg.stores",
    )
    with pytest.raises(Exception) as exc_info:
        run_codemod((op,), pkg, apply=False)
    assert "super().hook" in str(exc_info.value) or "answered by" in str(exc_info.value)


def test_build_lazy_artifacts_rekeys_cross_worktree_cached_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = "class Foo:\n    pass\n"
    f_current = tmp_path / "wt_b" / "pkg" / "mod.py"
    f_current.parent.mkdir(parents=True)
    f_current.write_text(src, encoding="utf-8")
    f_other = str(tmp_path / "wt_a" / "pkg" / "mod.py")

    snap = CodemodSourceSnapshot.from_source_mapping({str(f_current): src})
    parsed = snap.parsed_module_for_source_path(str(f_current))
    stale_file_id = STABLE_ID_AUTHORITY.file_id(f_other)
    stale_digest = AstTargetDigest(
        target_id=STABLE_ID_AUTHORITY.ast_target_id(
            file_path=f_other,
            node_kind=AstTargetNodeKind.CLASS,
            qualname="Foo",
            line=1,
            end_line=2,
        ),
        file_id=stale_file_id,
        file_path=f_other,
        node_kind=AstTargetNodeKind.CLASS,
        name="Foo",
        qualname="Foo",
        line=1,
        end_line=2,
        parameters=(),
        decorators=(),
        base_names=(),
    )

    class _FakeBatch:
        items = (stale_digest,)

    monkeypatch.setattr(type(parsed), "family_batch", lambda self, _family: _FakeBatch())
    artifacts = SourceIndexBuildAuthority((parsed,), ()).build_lazy_artifacts()
    expected_file_id = STABLE_ID_AUTHORITY.file_id(str(f_current))
    expected_tid = STABLE_ID_AUTHORITY.ast_target_id(
        file_path=str(f_current),
        node_kind=AstTargetNodeKind.CLASS,
        qualname="Foo",
        line=1,
        end_line=2,
    )
    assert expected_tid in artifacts.source_index.target_by_id
    assert artifacts.source_index.target_by_id[expected_tid].file_id == expected_file_id
    node_idx = AstTargetNodeIndex.from_modules(artifacts.source_index, (parsed,))
    assert expected_tid in node_idx.nodes_by_target_id


def test_compose_bases_allows_order_independent_mro_membership_in_init_subclass(
    tmp_path: Path,
) -> None:
    """`tier in cls.__mro__` in `__init_subclass__` is order-independent and safe under compose-bases."""

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "stores.py"
    mod.write_text(
        """\
class TierBase:
    tiers = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        inherited = tuple(t for t in cls.tiers if t in cls.__mro__)
        cls._inherited = inherited


class TierA:
    pass


class Middle:
    def helper(self) -> int:
        return 1


class StoreBase:
    pass


class StoreOne(TierBase, StoreBase, Middle, TierA):
    pass


class StoreTwo(TierBase, StoreBase, Middle, TierA):
    pass
""",
        encoding="utf-8",
    )
    op = ComposeBasesOperation(
        bases=("pkg.stores.StoreBase", "pkg.stores.TierA"),
        sources=(
            SourceRewriteTarget(file_path=str(mod), qualname="StoreOne"),
            SourceRewriteTarget(file_path=str(mod), qualname="StoreTwo"),
        ),
        composite_name="CombinedStore",
        docstring="Combined store.",
        home_module="pkg.stores",
    )
    result = run_codemod((op,), pkg, apply=False)
    assert not result.applied and result.simulation is not None


def test_diff_base_splits_unlocked_cascade_and_ranks_by_estimated_loc(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from nominal_refactor_advisor.diff_base import (
        _finding_line,
        _split_unlocked_cascade_findings,
        finding_leverage_sort_key,
    )
    from nominal_refactor_advisor.models import (
        ImpactDelta,
        PatternId,
        SourceLocation,
    )

    base_src = """\
class BaseMixin:
    def shared(self):
        return 1

class ConsumerA(BaseMixin):
    pass

class ConsumerB(BaseMixin):
    pass
"""
    head_src = """\
class BaseMixin:
    def shared(self):
        return 1

class ConsumerA(BaseMixin):
    pass

class BrandNewMixin:
    def x(self):
        return 2

class Solo(BrandNewMixin):
    pass
"""
    f = str(tmp_path / "m.py")
    base_mod = CodemodSourceSnapshot.from_source_mapping({f: base_src}).parsed_module_for_source_path(f)
    head_mod = CodemodSourceSnapshot.from_source_mapping({f: head_src}).parsed_module_for_source_path(f)

    def _mk(pattern: PatternId, symbol: str, loc: int, line: int = 1):
        ev = SourceLocation(
            file_path=f,
            line=line,
            symbol=symbol,
        )
        return SimpleNamespace(
            pattern_id=pattern,
            detector_id=pattern.value,
            title=f"Finding {symbol}",
            summary=f"Summary {symbol}",
            evidence=(ev,),
            primary_evidence=ev,
            metrics=SimpleNamespace(
                impact_delta=ImpactDelta(
                    lower_bound_removable_loc=loc,
                    upper_bound_removable_loc=loc,
                ),
                estimated_removable_loc=lambda: loc,
                is_micro_split_candidate=lambda: False,
            ),
        )

    cascade_f = _mk(PatternId.SINGLE_CONSUMER_MIXIN, "m.BaseMixin", 10, line=1)
    regression_f = _mk(PatternId.SINGLE_CONSUMER_MIXIN, "m.BrandNewMixin", 10, line=9)
    gone_f = _mk(PatternId.SINGLE_CONSUMER_MIXIN, "m.OldMixin", 25, line=1)
    big_f = _mk(PatternId.SIBLING_METHOD_DUPLICATION, "m.BigDup", 120, line=1)

    remaining_new, cascades = _split_unlocked_cascade_findings(
        (cascade_f, regression_f),  # type: ignore[arg-type]
        (gone_f,),  # type: ignore[arg-type]
        base_modules=(base_mod,),
        head_modules=(head_mod,),
    )
    assert remaining_new == (regression_f,)
    assert cascades == (cascade_f,)

    # LOC-first ranking: 120 LOC single-file finding beats 10 LOC finding
    ordered = sorted((cascade_f, big_f), key=finding_leverage_sort_key)  # type: ignore[arg-type]
    assert ordered[0] is big_f
    assert "(~120 LOC)" in _finding_line(big_f)  # type: ignore[arg-type]
