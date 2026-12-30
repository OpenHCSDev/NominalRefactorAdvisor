from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from nominal_refactor_advisor.diff_compression_gate import (
    ChangedCodeSizeDelta,
    CrossRepoProdNetLoc,
    RepoProdLocDelta,
    compute_cross_repo_prod_net_loc,
    evaluate_compression_gate,
)
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.analysis import ParallelPathsQueryVerb
from nominal_refactor_advisor.query_verbs.shared_members import SharedMembersQueryVerb


def _make_parallel_paths_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    ParallelPathsQueryVerb.configure_example_parser(parser)
    args = parser.parse_args([])
    args.root_override = None
    return args


def _make_shared_members_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    SharedMembersQueryVerb.configure_example_parser(parser)
    return parser.parse_args([])


def test_parallel_paths_and_state_shapes_cross_repo_siblings(tmp_path: Path) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    (repo_a / "worker_a.py").write_text(
        """
from dataclasses import dataclass

@dataclass
class RunSpecA:
    job_id: str
    retries: int
    timeout_s: float
    endpoint: str

class AlphaRunner:
    def execute_job(self, payload: dict[str, int]) -> int:
        total = 0
        for key, value in payload.items():
            if value > 0:
                total += value
        return total + 1

    def validate_job(self, payload: dict[str, int]) -> bool:
        return bool(payload) and len(payload) > 0
""",
        encoding="utf-8",
    )
    (repo_b / "worker_b.py").write_text(
        """
from dataclasses import dataclass

@dataclass
class RunSpecB:
    job_id: str
    retries: int
    timeout_s: float
    endpoint: str

class BetaRunner:
    def execute_job(self, payload: dict[str, int]) -> int:
        total = 0
        for key, value in payload.items():
            if value > 0:
                total += value
        return total + 2

    def validate_job(self, payload: dict[str, int]) -> bool:
        return bool(payload) and len(payload) > 0

class GammaRunner:
    def execute_job(self, payload: dict[str, int]) -> int:
        total = 0
        for key, value in payload.items():
            if value > 0:
                total += value
        return total + 3

    def validate_job(self, payload: dict[str, int]) -> bool:
        return bool(payload) and len(payload) > 0
""",
        encoding="utf-8",
    )

    idx_a = RepositoryQueryIndex.load(repo_a, include_tests=False)
    idx_b = RepositoryQueryIndex.load(repo_b, include_tests=False)
    merged = idx_a.merge_with_siblings((idx_b,))
    assert len(merged.modules) == 2

    result = ParallelPathsQueryVerb.execute_for_siblings(
        idx_a,
        _make_parallel_paths_args(),
        (idx_b,),
    )
    assert result is not None
    rendered = result.text
    assert merged.relpath(str(repo_b / "worker_b.py")) == "repo_b/worker_b.py"
    assert result is not None
    assert "RunSpecA" in rendered and "RunSpecB" in rendered


def test_shared_members_cross_repo_siblings(tmp_path: Path) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    (repo_a / "svc_a.py").write_text(
        """
class ServiceA:
    host: str
    port: int
    timeout: float

    def connect(self) -> str:
        return f"{self.host}:{self.port}"

    def close(self) -> None:
        return None
""",
        encoding="utf-8",
    )
    (repo_b / "svc_b.py").write_text(
        """
class ServiceB:
    host: str
    port: int
    timeout: float

    def connect(self) -> str:
        return f"{self.host}:{self.port}"

    def close(self) -> None:
        return None
""",
        encoding="utf-8",
    )

    idx_a = RepositoryQueryIndex.load(repo_a, include_tests=False)
    idx_b = RepositoryQueryIndex.load(repo_b, include_tests=False)
    result = SharedMembersQueryVerb.execute_for_siblings(
        idx_a,
        _make_shared_members_args(),
        (idx_b,),
    )
    assert result is not None
    rendered = result.text
    assert "ServiceA" in rendered and "ServiceB" in rendered


def test_cross_repo_prod_net_loc_and_compression_gate(tmp_path: Path) -> None:
    sib = tmp_path / "sibling_consumer"
    sib.mkdir()
    subprocess.run(["git", "-C", str(sib), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(sib), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(sib), "config", "user.name", "Test"], check=True)

    prod_file = sib / "consumer.py"
    test_dir = sib / "tests"
    test_dir.mkdir()
    test_file = test_dir / "test_consumer.py"

    prod_file.write_text("\n".join(f"x_{i} = {i}" for i in range(40)) + "\n", encoding="utf-8")
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(sib), "add", "."], check=True)
    subprocess.run(["git", "-C", str(sib), "commit", "-q", "-m", "init"], check=True)

    # Delete 30 prod lines in sibling, add 50 test lines (tests must be ignored)
    prod_file.write_text("\n".join(f"x_{i} = {i}" for i in range(10)) + "\n", encoding="utf-8")
    test_file.write_text("\n".join(f"def test_{i}(): assert True" for i in range(50)) + "\n", encoding="utf-8")

    cross = compute_cross_repo_prod_net_loc(primary_loc_delta=10, context_roots=(sib,))
    assert cross is not None
    assert cross.sibling_deltas == (RepoProdLocDelta(repo_name="sibling_consumer", added_lines=0, deleted_lines=30),)
    assert cross.combined_net_loc == -20
    rendered_cross = "\n".join(cross.format_lines())
    assert "CROSS-REPO PROD NET LOC (-20 net prod LOC across 2 repo(s))" in rendered_cross

    # Primary repo added +10 LOC (e.g. shared helper), sibling deleted -30 LOC -> combined -20 passes gate!
    size_delta = ChangedCodeSizeDelta(
        loc_delta=10,
        ast_node_delta=30,
        class_delta=0,
    )
    verdict = evaluate_compression_gate(
        size_delta,
        min_net_reduction=15,
        certified_mdl_savings=12.0,
        gone_finding_count=1,
        cross_repo_net_loc=cross,
    )
    assert verdict.passed is True
    assert "Cross-repo combined prod net LOC: -20" in "\n".join(verdict.format_lines())
