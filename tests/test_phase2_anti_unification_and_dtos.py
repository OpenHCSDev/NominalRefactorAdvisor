from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.analysis import (
    _CrossModuleEdgeScope,
    _find_parallel_motif_clusters,
)
from nominal_refactor_advisor.query_verbs.state_shapes import (
    find_converter_chains,
    find_dto_overlap_clusters,
)
from nominal_refactor_advisor.refactor_frontier import (
    collect_horizontal_unification_candidates,
)


def _write_dto_and_motif_fixture(tmp_path: Path) -> Path:
    pkg = tmp_path / "demo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models_a.py").write_text(
        """from dataclasses import dataclass

@dataclass(frozen=True)
class JobSpec:
    job_id: str
    owner: str
    priority: int
    timeout_s: float
    region: str

@dataclass(frozen=True)
class ChildJobSpec(JobSpec):
    extra: str = ""
""",
        encoding="utf-8",
    )
    (pkg / "models_b.py").write_text(
        """from dataclasses import dataclass
from typing import TypedDict

@dataclass(frozen=True)
class JobRecord:
    job_id: str
    owner: str
    priority: int
    timeout_s: float
    status: str

class JobPayload(TypedDict):
    job_id: str
    owner: str
    priority: int
    timeout_s: float

def spec_to_record(spec) -> JobRecord:
    return JobRecord(
        job_id=spec.job_id,
        owner=spec.owner,
        priority=spec.priority,
        timeout_s=spec.timeout_s,
        status="queued",
    )
""",
        encoding="utf-8",
    )
    (pkg / "pipe_a.py").write_text(
        """def normalize(x): return x
def validate(x): return x
def serialize(x): return x
def audit_a(x): return x

def run_alpha(item):
    a = normalize(item)
    b = validate(a)
    c = serialize(b)
    return audit_a(c)
""",
        encoding="utf-8",
    )
    (pkg / "pipe_b.py").write_text(
        """def normalize(x): return x
def validate(x): return x
def serialize(x): return x
def audit_b(x): return x

def run_beta(item):
    a = normalize(item)
    b = validate(a)
    c = serialize(b)
    return audit_b(c)
""",
        encoding="utf-8",
    )
    return tmp_path


def test_dto_overlap_and_converter_chains_detected(tmp_path: Path) -> None:
    root = _write_dto_and_motif_fixture(tmp_path)
    index = RepositoryQueryIndex.load(root)

    overlaps = find_dto_overlap_clusters(index)
    assert overlaps, "Expected JobSpec / JobRecord / JobPayload overlap cluster"
    top = overlaps[0]
    joined = " ".join(top.classes)
    assert "JobSpec" in joined and "JobRecord" in joined
    assert "ChildJobSpec" not in joined, "MRO subclass should not be flagged as unrelated DTO overlap"
    assert top.jaccard >= 0.50
    assert top.estimated_removable_loc > 0

    converters = find_converter_chains(index)
    assert any(c.converter.endswith("spec_to_record") for c in converters)
    conv = next(c for c in converters if c.converter.endswith("spec_to_record"))
    assert set(conv.copied_fields) >= {"job_id", "owner", "priority", "timeout_s"}
    assert conv.estimated_removable_loc > 0


def test_motif_cluster_reports_anti_unification_holes_and_frontier_includes_dtos(
    tmp_path: Path,
) -> None:
    root = _write_dto_and_motif_fixture(tmp_path)
    index = RepositoryQueryIndex.load(root)

    motifs = _find_parallel_motif_clusters(
        index,
        (),
        target_filter="",
        min_ops=3,
        min_similarity=0.5,
        min_cluster=2,
        convergent_only=False,
        edge_scope=_CrossModuleEdgeScope,
    )
    assert motifs, "Expected run_alpha / run_beta motif cluster"
    row = motifs[0]
    assert row.estimated_removable_loc > 0
    holes_text = " ".join(row.differing_holes)
    assert "audit_a" in holes_text and "audit_b" in holes_text

    frontier_candidates = collect_horizontal_unification_candidates(index, limit=10)
    kinds = {c.kind for c in frontier_candidates}
    assert "dto_overlap" in kinds
    assert "converter_chain" in kinds
