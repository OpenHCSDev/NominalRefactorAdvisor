from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import (
    _find_parallel_class_merges,
    _find_stateful_leaf_enum_collapses,
)
from nominal_refactor_advisor.query_verbs.state_shapes import find_dto_overlap_clusters
from nominal_refactor_advisor.refactors.classitis_codemods import (
    CollapseStatefulLeavesToEnumOperation,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    MergeParallelClassesOperation,
)


def test_collapse_stateful_leaves_to_enum_rewrites_unions_ctors_isinstance_and_match(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    events = pkg / "events.py"
    events.write_text(
        """from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JobEvent:
    job_id: str


@dataclass(frozen=True)
class JobStarted(JobEvent):
    pass


@dataclass(frozen=True)
class JobFailed(JobEvent):
    reason: str
    retries: int = 0


@dataclass(frozen=True)
class JobCompleted(JobEvent):
    output: str
""",
        encoding="utf-8",
    )
    consumer = pkg / "consumer.py"
    consumer.write_text(
        """from __future__ import annotations

from typing import Union

from pkg.events import JobCompleted, JobEvent, JobFailed, JobStarted

AnyJobEvent = Union[JobStarted, JobFailed, JobCompleted]
PipeJobEvent = JobStarted | JobFailed | int


def make_events() -> list[JobStarted | JobFailed | JobCompleted]:
    return [
        JobStarted("j1"),
        JobFailed("j2", "boom", retries=2),
        JobCompleted(job_id="j3", output="ok"),
    ]


def is_terminal(ev: AnyJobEvent) -> bool:
    if isinstance(ev, (JobFailed, JobCompleted)):
        return True
    return not isinstance(ev, JobStarted)


def describe(ev: JobEvent) -> str:
    match ev:
        case JobStarted(jid):
            return f"start:{jid}"
        case JobFailed(reason=msg, retries=n):
            return f"fail:{msg}:{n}"
        case JobCompleted(_, out):
            return f"done:{out}"
    return "unknown"
""",
        encoding="utf-8",
    )

    # 1. Verify leverage discovery finds the stateful thin-leaf hierarchy even with Union/isinstance/match refs.
    idx = RepositoryQueryIndex.load(tmp_path)
    discovered = _find_stateful_leaf_enum_collapses(idx, (), ())
    assert [row.local_qualname for row in discovered] == ["JobEvent"]
    assert discovered[0].subclass_count == 3
    assert discovered[0].net_classes == -3

    # 2. Execute the codemod atomically.
    op = CollapseStatefulLeavesToEnumOperation(
        target=SourceRewriteTarget(file_path=str(events), qualname="JobEvent")
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    events_text = events.read_text(encoding="utf-8")
    consumer_text = consumer.read_text(encoding="utf-8")

    # Leaf classes deleted; JobEventKind Enum + parameterized JobEvent created with zero Any/cast.
    assert "class JobEventKind(Enum):" in events_text
    assert "JOB_STARTED = 'job_started'" in events_text
    assert "JOB_FAILED = 'job_failed'" in events_text
    assert "JOB_COMPLETED = 'job_completed'" in events_text
    assert "class JobStarted" not in events_text
    assert "class JobFailed" not in events_text
    assert "class JobCompleted" not in events_text
    assert "Any" not in events_text and "cast(" not in events_text
    assert "kind: JobEventKind" in events_text
    assert "reason: str | None = None" in events_text
    assert "retries: int = 0" in events_text
    assert "output: str | None = None" in events_text

    # Consumer annotations, constructors, isinstance, and match rewritten cleanly.
    assert "AnyJobEvent = JobEvent" in consumer_text
    assert "PipeJobEvent = JobEvent | int" in consumer_text
    assert "def make_events() -> list[JobEvent]:" in consumer_text
    assert "JobEvent(kind=JobEventKind.JOB_STARTED, job_id=\"j1\")" in consumer_text
    assert "JobEvent(kind=JobEventKind.JOB_FAILED, job_id=\"j2\", reason=\"boom\", retries=2)" in consumer_text
    assert "JobEvent(kind=JobEventKind.JOB_COMPLETED, job_id=\"j3\", output=\"ok\")" in consumer_text
    assert "JobEventKind.JOB_FAILED, JobEventKind.JOB_COMPLETED" in consumer_text
    assert "case JobEvent(kind=JobEventKind.JOB_STARTED, job_id=jid):" in consumer_text
    assert "case JobEvent(kind=JobEventKind.JOB_FAILED, reason=msg, retries=n):" in consumer_text
    assert "case JobEvent(kind=JobEventKind.JOB_COMPLETED, job_id=_, output=out):" in consumer_text

    # 3. Execute the rewritten modules at runtime to prove behavioral equivalence!
    ns_events: dict[str, object] = {}
    exec(compile(events_text, str(events), "exec"), ns_events)
    import sys
    import types

    pkg_mod = types.ModuleType("pkg")
    events_mod = types.ModuleType("pkg.events")
    events_mod.__dict__.update(ns_events)
    sys.modules["pkg"] = pkg_mod
    sys.modules["pkg.events"] = events_mod
    try:
        ns_consumer: dict[str, object] = {}
        exec(compile(consumer_text, str(consumer), "exec"), ns_consumer)
        make_events_fn = ns_consumer["make_events"]
        is_terminal_fn = ns_consumer["is_terminal"]
        describe_fn = ns_consumer["describe"]
        assert callable(make_events_fn) and callable(is_terminal_fn) and callable(describe_fn)
        evs = make_events_fn()
        assert [is_terminal_fn(e) for e in evs] == [False, True, True]
        assert [describe_fn(e) for e in evs] == ["start:j1", "fail:boom:2", "done:ok"]
    finally:
        sys.modules.pop("pkg.events", None)
        sys.modules.pop("pkg", None)


def test_collapse_stateful_leaves_supports_declared_family_and_refuses_too_many_fields(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "family.py").write_text(
        """class DeclaredFamily:
    def __init_subclass__(cls, *, affix: str | None = None, declared_name: str | None = None) -> None:
        super().__init_subclass__()
""",
        encoding="utf-8",
    )
    mod = pkg / "statuses.py"
    mod.write_text(
        """from __future__ import annotations

from dataclasses import dataclass
from pkg.family import DeclaredFamily


class TaskOutcome(DeclaredFamily, affix="Outcome"):
    pass


@dataclass(frozen=True)
class OkOutcome(TaskOutcome):
    value: int


@dataclass(frozen=True)
class ErrOutcome(TaskOutcome):
    error: str
""",
        encoding="utf-8",
    )

    op = CollapseStatefulLeavesToEnumOperation(
        target=SourceRewriteTarget(file_path=str(mod), qualname="TaskOutcome")
    )
    run_codemod((op,), paths=[tmp_path], apply=True)
    text = mod.read_text(encoding="utf-8")
    assert "class TaskOutcomeKind(Enum):" in text
    assert "OK = 'ok'" in text
    assert "ERR = 'err'" in text
    assert "@dataclass(frozen=True)" in text
    assert "class TaskOutcome:" in text
    assert "value: int | None = None" in text
    assert "error: str | None = None" in text

    # Also verify > 2 extra fields on a leaf is cleanly refused.
    fat = pkg / "fat.py"
    fat.write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class Base:
    x: int


@dataclass(frozen=True)
class LeafA(Base):
    a: int
    b: int
    c: int


@dataclass(frozen=True)
class LeafB(Base):
    d: int
""",
        encoding="utf-8",
    )
    with pytest.raises((ValueError, Exception), match="declares 3 extra fields"):
        run_codemod(
            (
                CollapseStatefulLeavesToEnumOperation(
                    target=SourceRewriteTarget(file_path=str(fat), qualname="Base")
                ),
            ),
            paths=[tmp_path],
            apply=False,
        )


def test_schema_superset_dto_merging_beyond_jaccard_075_and_optional_field_absorption(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    dtos = pkg / "dtos.py"
    dtos.write_text(
        """from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FullRecord:
    user_id: str
    thread_id: str
    created_at: float
    status: str = "open"
    priority: int = 0


@dataclass(frozen=True)
class SlimRecord:
    user_id: str
    thread_id: str
    created_at: float


@dataclass(frozen=True)
class TaggedRecord:
    user_id: str
    thread_id: str
    created_at: float
    tag: str = "default"
""",
        encoding="utf-8",
    )
    caller = pkg / "caller.py"
    caller.write_text(
        """from __future__ import annotations

from pkg.dtos import FullRecord, SlimRecord, TaggedRecord


def build_all() -> tuple[FullRecord, SlimRecord, TaggedRecord]:
    return (
        FullRecord(user_id="u1", thread_id="t1", created_at=1.0),
        SlimRecord(user_id="u2", thread_id="t2", created_at=2.0),
        TaggedRecord(user_id="u3", thread_id="t3", created_at=3.0, tag="vip"),
    )
""",
        encoding="utf-8",
    )

    # 1. Verify find_dto_overlap_clusters + _find_parallel_class_merges unlocks BOTH:
    #    - SlimRecord (clean superset at jaccard = 3/5 = 0.60 < 0.75!)
    #    - TaggedRecord (1 extra optional/defaulted field `tag: str = "default"`, jaccard = 3/6 = 0.50 < 0.75!)
    idx = RepositoryQueryIndex.load(tmp_path)
    clusters = find_dto_overlap_clusters(idx)
    assert len(clusters) == 1
    assert clusters[0].jaccard < 0.75

    merges = _find_parallel_class_merges(idx, (), (), clusters, ())
    assert len(merges) == 1
    assert merges[0].local_qualname == "FullRecord"
    assert set(merges[0].drop_short_names) == {"SlimRecord", "TaggedRecord"}

    # 2. Execute MergeParallelClassesOperation and verify `tag` is absorbed onto FullRecord!
    op = MergeParallelClassesOperation(
        target=SourceRewriteTarget(file_path=str(dtos), qualname="FullRecord"),
        duplicates=(
            SourceRewriteTarget(file_path=str(dtos), qualname="SlimRecord"),
            SourceRewriteTarget(file_path=str(dtos), qualname="TaggedRecord"),
        ),
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    dtos_text = dtos.read_text(encoding="utf-8")
    caller_text = caller.read_text(encoding="utf-8")
    assert "class SlimRecord" not in dtos_text
    assert "class TaggedRecord" not in dtos_text
    assert 'tag: str = "default"' in dtos_text
    assert "SlimRecord" not in caller_text
    assert "TaggedRecord" not in caller_text
    assert 'FullRecord(user_id="u3", thread_id="t3", created_at=3.0, tag="vip")' in caller_text
