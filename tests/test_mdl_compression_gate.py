"""Tests for MDL compression gate, uncompressed hierarchy split detection, and census ranking."""

from __future__ import annotations

import subprocess
from pathlib import Path

from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.diff_base import (
    DiffBaseReport,
    finding_leverage_sort_key,
    run_diff_base_analysis,
)
from nominal_refactor_advisor.diff_compression_gate import (
    ChangedCodeSizeDelta,
    evaluate_compression_gate,
    is_low_leverage_micro_finding,
)
from nominal_refactor_advisor.models import (
    RefactorFinding,
    SiblingOverrideStepMetrics,
    SourceLocation,
)
from nominal_refactor_advisor.patterns import PatternId


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    return repo


def _run_diff(
    target: Path,
    *,
    require_compression: bool = False,
    min_net_reduction: int | None = None,
) -> DiffBaseReport:
    return run_diff_base_analysis(
        (target,),
        base_ref="HEAD",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        cache_dir=None,
        use_parse_cache=False,
        analysis_workers=1,
        auto_context_root=False,
        require_compression=require_compression,
        min_net_reduction=min_net_reduction,
    )


def test_negative_mdl_additive_class_split_emits_new_finding(tmp_path: Path) -> None:
    """Reproduces the toad#2646 / agent-comms#5646 loophole:
    Adding a new intermediate base class to clear a 2-line no-op opt-out while
    increasing net LOC and net AST nodes must emit `uncompressed_hierarchy_split`
    as a NEW finding and fail `--fail-on-new`."""
    base_code = """\
class AppEffect:
    def apply_in_view(self, view: object) -> None:
        pass


class ScrollEffect(AppEffect):
    def apply_in_view(self, view: object) -> None:
        print("scroll", view)


class FocusEffect(AppEffect):
    def apply_in_view(self, view: object) -> None:
        print("focus", view)


class MetadataEffect(AppEffect):
    def apply_in_view(self, view: object) -> None:
        pass
"""
    # Gaming fix: add ViewEffect intermediate class just to delete MetadataEffect's 2-line pass.
    head_code = """\
class AppEffect:
    def describe(self) -> str:
        return self.__class__.__name__


class ViewEffect(AppEffect):
    def apply_in_view(self, view: object) -> None:
        raise NotImplementedError


class ScrollEffect(ViewEffect):
    def apply_in_view(self, view: object) -> None:
        print("scroll", view)


class FocusEffect(ViewEffect):
    def apply_in_view(self, view: object) -> None:
        print("focus", view)


class MetadataEffect(AppEffect):
    def describe(self) -> str:
        return "metadata"
"""
    repo = _init_git_repo(tmp_path, {"pkg/__init__.py": "", "pkg/effects.py": base_code})
    (repo / "pkg/effects.py").write_text(head_code, encoding="utf-8")

    report = _run_diff(repo / "pkg")
    assert report.structural_delta.loc_delta > 0
    assert report.structural_delta.ast_node_delta > 0
    assert report.structural_delta.class_delta > 0
    assert any(
        f.pattern_id == PatternId.UNCOMPRESSED_HIERARCHY_SPLIT
        for f in report.new_findings
    )
    assert not report.is_clean_pass()
    md = report.format_markdown()
    assert "net-LOC +" in md
    assert "net-AST +" in md


def test_subtractive_refactor_passes_compression_gate(tmp_path: Path) -> None:
    """A genuinely subtractive refactor reduces net LOC and AST nodes and passes
    --require-compression and --min-net-reduction."""
    base_code = """\
class WorkerA:
    def run(self, x: int) -> int:
        a = x + 1
        b = a * 2
        c = b - 3
        d = c + 4
        return d


class WorkerB:
    def run(self, x: int) -> int:
        a = x + 1
        b = a * 2
        c = b - 3
        d = c + 4
        return d


class WorkerC:
    def run(self, x: int) -> int:
        a = x + 1
        b = a * 2
        c = b - 3
        d = c + 4
        return d
"""
    head_code = """\
def _run_pipeline(x: int) -> int:
    return ((x + 1) * 2 - 3) + 4


class WorkerA:
    def run(self, x: int) -> int:
        return _run_pipeline(x)
"""
    repo = _init_git_repo(tmp_path, {"pkg/__init__.py": "", "pkg/workers.py": base_code})
    (repo / "pkg/workers.py").write_text(head_code, encoding="utf-8")

    report = _run_diff(
        repo / "pkg",
        require_compression=True,
        min_net_reduction=5,
    )
    assert report.structural_delta.loc_delta <= -5
    assert report.compression_gate is not None
    assert report.compression_gate.passed
    assert report.is_clean_pass()


def test_require_compression_fails_when_diff_inflates_loc(tmp_path: Path) -> None:
    """--require-compression fails when a diff inflates LOC and AST with zero MDL savings."""
    base_code = "def add(x: int, y: int) -> int:\n    return x + y\n"
    head_code = (
        "def add(x: int, y: int) -> int:\n"
        "    total = x + y\n"
        "    result = total + 0\n"
        "    return result\n"
    )
    repo = _init_git_repo(tmp_path, {"pkg/__init__.py": "", "pkg/math_ops.py": base_code})
    (repo / "pkg/math_ops.py").write_text(head_code, encoding="utf-8")

    report = _run_diff(
        repo / "pkg",
        require_compression=True,
    )
    assert report.compression_gate is not None
    assert not report.compression_gate.passed
    assert not report.is_clean_pass()
    assert "COMPRESSION GATE FAILED" in report.format_markdown()


def test_evaluate_compression_gate_certified_mdl_override() -> None:
    """Positive certified MDL savings satisfy --require-compression even if LOC is flat."""
    delta = ChangedCodeSizeDelta(
        loc_delta=0,
        ast_node_delta=0,
        class_delta=0,
    )
    verdict_fail = evaluate_compression_gate(delta, min_net_reduction=0, certified_mdl_savings=0.0)
    assert not verdict_fail.passed
    verdict_pass = evaluate_compression_gate(delta, min_net_reduction=0, certified_mdl_savings=12.5)
    assert verdict_pass.passed


def test_census_leverage_sort_demotes_micro_findings() -> None:
    """1-line no-ops and 2-sibling 1-line steps must sort below large multi-sibling families."""
    loc = SourceLocation(file_path="pkg/mod.py", line=10, symbol="MetadataEffect.apply_in_view")
    noop_finding = RefactorFinding(
        detector_id="base_classvar_discriminant_or_noop_optout",
        summary="no-op",
        evidence=(loc,),
        pattern_id=PatternId.BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT,
        title="MetadataEffect.apply_in_view",
        why="no-op",
        capability_gap="gap",
        relation_context="ctx",
    )
    micro_sibling = RefactorFinding(
        detector_id="sibling_override_step",
        summary="1-line step",
        evidence=(loc,),
        metrics=SiblingOverrideStepMetrics(
            declaring_symbol="pkg.Base",
            method_name="run",
            overrider_count=2,
            step_count=1,
        ),
        pattern_id=PatternId.SIBLING_OVERRIDE_STEP,
        title="2 siblings share 1 step",
        why="shared",
        capability_gap="gap",
        relation_context="ctx",
    )
    big_family = RefactorFinding(
        detector_id="sibling_override_step",
        summary="big family",
        evidence=(loc,),
        metrics=SiblingOverrideStepMetrics(
            declaring_symbol="pkg.BigBase",
            method_name="execute",
            overrider_count=12,
            step_count=6,
        ),
        pattern_id=PatternId.SIBLING_OVERRIDE_STEP,
        title="12 siblings share 6 steps",
        why="shared",
        capability_gap="gap",
        relation_context="ctx",
    )

    assert is_low_leverage_micro_finding(noop_finding)
    assert is_low_leverage_micro_finding(micro_sibling)
    assert not is_low_leverage_micro_finding(big_family)

    ranked = sorted(
        [noop_finding, micro_sibling, big_family],
        key=finding_leverage_sort_key,
    )
    assert ranked[0] is big_family


def test_cli_parses_compression_flags(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    args = CliArguments.from_argv(
        (str(pkg), "--diff-base", "origin/main", "--require-compression", "--min-net-reduction", "10")
    )
    assert args.args.require_compression is True
    assert args.args.min_net_reduction == 10


def test_noop_prescription_does_not_advise_additive_class_split(tmp_path: Path) -> None:
    """base_classvar_discriminant_or_noop_optout must warn against adding negative-MDL
    intermediate base/mixin classes."""
    code = """\
class BaseOp:
    def apply_in_view(self, view: object) -> None:
        print("base", view)


class OpA(BaseOp):
    def apply_in_view(self, view: object) -> None:
        print(view)


class OpB(BaseOp):
    def apply_in_view(self, view: object) -> None:
        print(view)


class NoopOp(BaseOp):
    def apply_in_view(self, view: object) -> None:
        pass
"""
    repo = _init_git_repo(tmp_path, {"pkg/__init__.py": "", "pkg/ops.py": code})
    from nominal_refactor_advisor.analysis import analyze_paths
    all_findings = analyze_paths((repo / "pkg",), config=DetectorConfig())
    noop_findings = [
        f for f in all_findings
        if f.pattern_id == PatternId.BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT
    ]
    assert noop_findings, "Expected base_classvar_discriminant_or_noop_optout finding"
    for f in noop_findings:
        assert "split the capability into a dedicated protocol/mixin" not in f.why
        assert "negative MDL" in f.why


def test_sqlite_semantic_hash_store_survives_disk_io_error(tmp_path: Path, monkeypatch: object) -> None:
    """SqliteSemanticHashStore._connect must absorb sqlite3.OperationalError (disk I/O error)
    and return cache-miss / skip-write rather than crashing workers with exit 256."""
    import sqlite3
    from nominal_refactor_advisor.cache_paths import SqliteSemanticHashStore

    store = SqliteSemanticHashStore(cache_dir=tmp_path / "sem", schema_version=1)
    def _boom(*args: object, **kwargs: object) -> object:
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(sqlite3, "connect", _boom)  # type: ignore[attr-defined]
    # Neither store_many nor load_many should crash
    store.store_many([("sig1", "hash1")])
    assert store.load_many(["sig1"]) == {}


def test_cache_prune_preserves_sqlite_wal_and_shm_files(tmp_path: Path) -> None:
    """_prune_root_files must never unlink .sqlite / .sqlite-wal / .sqlite-shm sidecars."""
    from nominal_refactor_advisor.cache_paths import AdvisorCacheRetention

    root = tmp_path / "cache"
    root.mkdir()
    keep_db = root / "semantic_hashes.sqlite"
    keep_wal = root / "semantic_hashes.sqlite-wal"
    keep_shm = root / "semantic_hashes.sqlite-shm"
    drop_bin = root / "old_entry.json"
    for f in (keep_db, keep_wal, keep_shm, drop_bin):
        f.write_bytes(b"x" * 1024)

    budget = AdvisorCacheRetention(cache_home=tmp_path)
    removed_count, _ = budget._prune_root_files(
        root,
        target_bytes=0,
        current_bytes=4096,
        target_files=0,
        current_files=4,
    )
    assert removed_count == 1
    assert not drop_bin.exists()
    assert keep_db.exists()
    assert keep_wal.exists()
    assert keep_shm.exists()


def test_heavy_client_falls_back_to_runs_here_on_stale_socket(tmp_path: Path, monkeypatch: object) -> None:
    """A stale/vanished Unix socket ([Errno 2] No such file or directory) must fall back
    to RunsHere instead of crashing the CLI."""
    from nominal_refactor_advisor.heavy_run_client import HeavyRunClient, RunsHere

    def _stale_connect(self: object, *, timeout: float) -> bool:
        raise FileNotFoundError(2, "No such file or directory", "/tmp/missing.sock")

    from types import SimpleNamespace
    from nominal_refactor_advisor.operation_receipts import ChildSearchPath, ReceiptJournal
    from nominal_refactor_advisor.runtime_layout import RuntimeRef
    monkeypatch.setattr(RuntimeRef, "running", classmethod(lambda cls: SimpleNamespace(manifest=None, root=ChildSearchPath.package_directory().parent)))  # type: ignore[attr-defined]
    monkeypatch.setattr(ReceiptJournal, "default", classmethod(lambda cls: ReceiptJournal(home=tmp_path / "ops")))  # type: ignore[attr-defined]
    monkeypatch.setattr(HeavyRunClient, "__post_init__", lambda self: None)  # type: ignore[attr-defined]
    monkeypatch.setattr(HeavyRunClient, "connect", _stale_connect)  # type: ignore[attr-defined]
    monkeypatch.setattr(HeavyRunClient, "disconnect", lambda self: None)  # type: ignore[attr-defined]
    from nominal_refactor_advisor.heavy_run_messages import CapturedSourceRequest
    req = CapturedSourceRequest(argv=(".",), code="test-code", reader_roots=())
    outcome = HeavyRunClient.outcome(req)
    assert isinstance(outcome, RunsHere)
    assert "socket failed" in outcome.reason


def test_compression_gate_blocks_local_helper_salami_slicing() -> None:
    """Local _helper LOC trim with GONE: 0 and classes +0 must fail --require-compression."""
    delta = ChangedCodeSizeDelta(loc_delta=-14, ast_node_delta=-42, class_delta=0)
    salami = evaluate_compression_gate(
        delta,
        min_net_reduction=0,
        certified_mdl_savings=0.0,
        gone_finding_count=0,
    )
    assert not salami.passed
    assert "zero structural compression" in salami.reason

    real_collapse = evaluate_compression_gate(
        delta,
        min_net_reduction=0,
        certified_mdl_savings=0.0,
        gone_finding_count=2,
    )
    assert real_collapse.passed
    assert real_collapse.gone_finding_count == 2

    owner_collapse = evaluate_compression_gate(
        ChangedCodeSizeDelta(loc_delta=-14, ast_node_delta=-42, class_delta=-1),
        min_net_reduction=10,
        certified_mdl_savings=0.0,
        gone_finding_count=0,
    )
    assert owner_collapse.passed
    assert owner_collapse.eliminated_class_count == 1


def test_frontier_demotes_single_file_small_tweaks_to_long_tail() -> None:
    """1-file tweaks under the impact floor must not be crowned HIGH-LEVERAGE."""
    from nominal_refactor_advisor.refactor_frontier import (
        RefactorPlanFrontier,
        build_refactor_plans,
    )

    tiny_single_file = RefactorFinding(
        detector_id="sibling_override_step",
        pattern_id=PatternId.SIBLING_OVERRIDE_STEP,
        title="Tiny local helper tweak",
        summary="3-line local helper",
        why="Small local overlap",
        capability_gap="Extract helper",
        relation_context="LocalBase",
        evidence=(
            SourceLocation(file_path="pkg/one.py", line=10, symbol="A.run"),
            SourceLocation(file_path="pkg/one.py", line=20, symbol="B.run"),
        ),
    )
    plans = build_refactor_plans([tiny_single_file], Path("/tmp/repo"))
    frontier = RefactorPlanFrontier.from_plans(plans)
    assert not frontier.frontier_slices
    assert len(frontier.long_tail_slices) == 1


def test_shared_members_demotes_coincidental_two_field_overlaps() -> None:
    """Coincidental 2-field overlaps must sort below multi-method overlaps."""
    from nominal_refactor_advisor.query_verbs.shared_members import Declaration, SharedBlock

    thin_fields = SharedBlock(
        location="pkg/a.py:1",
        classes=tuple(f"pkg.M{i}" for i in range(12)),
        declarations=(
            Declaration("name", "name: str", is_method=False),
            Declaration("title", "title: str", is_method=False),
        ),
        already_declared=(),
        command="nra ...",
    )
    multi_method = SharedBlock(
        location="pkg/b.py:1",
        classes=("pkg.RunnerA", "pkg.RunnerB", "pkg.RunnerC", "pkg.RunnerD"),
        declarations=(
            Declaration("prepare", "def prepare(self)", is_method=True),
            Declaration("execute", "def execute(self)", is_method=True),
            Declaration("teardown", "def teardown(self)", is_method=True),
        ),
        already_declared=(),
        command="nra ...",
    )
    ranked = sorted([thin_fields, multi_method], key=SharedBlock.leverage_sort_key)
    assert ranked[0] is multi_method
    assert thin_fields.leverage_sort_key()[0] == 1
    assert multi_method.leverage_sort_key()[0] == 0


def test_parallel_paths_demotes_local_motif_and_enriches_track_c_preview() -> None:
    """Same-class Track B motifs demote below cross-file motifs, and Track C omits <target_file>."""
    from nominal_refactor_advisor.query_verbs.analysis import _MotifClusterRow
    from nominal_refactor_advisor.query_verbs.state_shapes import (
        StateSlotGroup,
        _DeclaredStateClass,
        _LooseInstanceFields,
        _cluster_row,
    )

    local_motif = _MotifClusterRow(
        location="pkg/local.py:10",
        relation="SHARED_CALLER",
        relation_detail="same class",
        is_convergent=True,
        score=0.95,
        member_count=3,
        shared_ops=("a", "b", "c"),
        shared_loop_ops=(),
        sole_loop_kernels=(),
        members=(
            ("pkg.Local.m1", "pkg/local.py:10", ()),
            ("pkg.Local.m2", "pkg/local.py:20", ()),
            ("pkg.Local.m3", "pkg/local.py:30", ()),
        ),
        codemod_hint="nra query symbol pkg.Local.m1 --source",
    )
    cross_file_motif = _MotifClusterRow(
        location="pkg/a.py:10",
        relation="SHARED_CALLER",
        relation_detail="cross-file",
        is_convergent=True,
        score=0.80,
        member_count=3,
        shared_ops=("a", "b", "c"),
        shared_loop_ops=(),
        sole_loop_kernels=(),
        members=(
            ("pkg.a.Alpha.run", "pkg/a.py:10", ()),
            ("pkg.b.Beta.run", "pkg/b.py:20", ()),
            ("pkg.c.Gamma.run", "pkg/c.py:30", ()),
        ),
        codemod_hint="nra query symbol pkg.a.Alpha.run --source",
    )
    assert local_motif.is_local_only
    assert not cross_file_motif.is_local_only
    assert cross_file_motif.blast_radius_score > local_motif.blast_radius_score

    g1 = StateSlotGroup.of(
        owner="pkg.store.CacheState",
        form=_DeclaredStateClass,
        token="cache",
        slots=("cache_dir", "cache_ttl", "cache_size"),
        location="pkg/store.py:10",
        writers=("pkg.store.CacheState.__init__",),
        readers=("pkg.store.CacheState.get",),
    )
    g2 = StateSlotGroup.of(
        owner="pkg.worker.Worker",
        form=_LooseInstanceFields,
        token="cache",
        slots=("cache_dir", "cache_ttl", "cache_size"),
        location="pkg/worker.py:20",
        writers=("pkg.worker.Worker.reset",),
        readers=("pkg.worker.Worker.run", "pkg.worker.Worker.flush"),
    )
    result = _cluster_row("cache", [g1, g2])
    assert result is not None
    cluster, _groups = result
    assert "<target_file>" not in cluster.codemod_hint
    assert "pkg/store.py" in cluster.codemod_hint
    assert "removable LOC" in cluster.codemod_hint


def test_repo_compression_defaults_and_escape_hatch(tmp_path: Path) -> None:
    """[tool.nominal-refactor-advisor] require-compression defaults apply unless bypassed."""
    from nominal_refactor_advisor.diff_compression_gate import (
        load_repo_compression_defaults,
        resolve_compression_gate_args,
    )

    nested = tmp_path / "pkg" / "sub"
    nested.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[tool.nominal-refactor-advisor]\n"
        "require-compression = true\n"
        "min-net-reduction = 15\n",
        encoding="utf-8",
    )

    defaults = load_repo_compression_defaults(nested)
    assert defaults.require_compression is True
    assert defaults.min_net_reduction == 15

    req, min_red = resolve_compression_gate_args(
        start_path=nested,
        require_compression=False,
        min_net_reduction=None,
        allow_zero_compression=False,
    )
    assert req is True
    assert min_red == 15

    req_override, min_override = resolve_compression_gate_args(
        start_path=nested,
        require_compression=False,
        min_net_reduction=30,
        allow_zero_compression=False,
    )
    assert req_override is True
    assert min_override == 30

    req_bypass, min_bypass = resolve_compression_gate_args(
        start_path=nested,
        require_compression=True,
        min_net_reduction=20,
        allow_zero_compression=True,
    )
    assert req_bypass is False
    assert min_bypass is None


def test_agent_tasks_surfaces_leverage_verbs_and_compression_gate_upfront() -> None:
    """nra --help task catalog must lead with high-leverage discovery and compression gates."""
    from nominal_refactor_advisor.agent_tasks import GATE, UNDERSTAND, render_sections

    rendered = render_sections((UNDERSTAND, GATE))
    assert "nra query leverage ." in rendered
    assert "nra query parallel-paths ." in rendered
    assert "nra query shared-members ." in rendered
    assert "nra boundary ." in rendered
    assert "--require-compression" in rendered
    assert "nra fix --frontier --apply --drop-failing" in rendered
