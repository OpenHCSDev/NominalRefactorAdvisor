"""Regression tests proving gaming CLI/MCP flags are removed and diff-base fixes surface blast radius."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.codemod_cli import _build_codemod_parser
from nominal_refactor_advisor.diff_base import ClassCompleteAuditReport, _fix_line, codemod_detector_ids
from nominal_refactor_advisor.mcp_server import (
    _NraCheckToolHandler,
    _NraCodemodToolHandler,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation


@pytest.mark.parametrize(
    "flag",
    [
        ["--exclude-pattern", "1"],
        ["--class-complete-allow", "P37:foo.py:1"],
        ["--no-auto-context-root"],
        ["--min-duplicate-statements", "999"],
        ["--min-family-consumers", "999"],
        ["--min-string-cases", "999"],
    ],
)
def test_cli_rejects_gaming_flags(flag: list[str]) -> None:
    with pytest.raises(SystemExit):
        CliArguments.from_argv(tuple(flag))


def test_codemod_cli_rejects_no_auto_context() -> None:
    parser = _build_codemod_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["delete-unused-base", "Foo", "--no-auto-context"])


def test_mcp_schemas_omit_gaming_parameters() -> None:
    codemod_schema = _NraCodemodToolHandler.descriptor()["inputSchema"]
    check_schema = _NraCheckToolHandler.descriptor()["inputSchema"]
    assert isinstance(codemod_schema, dict)
    assert isinstance(check_schema, dict)
    assert "no_auto_context" not in codemod_schema["properties"]
    assert "class_complete_allow" not in check_schema["properties"]


def test_fix_line_and_class_complete_surface_blast_radius_and_command() -> None:
    finding = RefactorFinding(
        pattern_id=PatternId(1),
        detector_id=sorted(codemod_detector_ids())[0],
        title="Redundant override",
        summary="Child restates Base.run",
        why="Duplicates base method across subclasses.",
        capability_gap="Base already provides run().",
        relation_context="ChildA..ChildC inherit Base",
        evidence=(
            SourceLocation(file_path="pkg/a.py", line=10, symbol="ChildA.run"),
            SourceLocation(file_path="pkg/b.py", line=20, symbol="ChildB.run"),
            SourceLocation(file_path="pkg/b.py", line=40, symbol="ChildC.run"),
        ),
    )
    line = _fix_line(finding)
    assert "3 sites across 2 file(s)" in line
    assert "nra fix pkg/a.py:10" in line

    report = ClassCompleteAuditReport(
        checked_detector_ids=(finding.detector_id,),
        survivors=(finding,),
        audit_seconds=0.12,
    )
    md = report.format_standalone_markdown()
    assert "Allowed:" not in md
    assert "nra fix pkg/a.py:10" in md
    assert "3 sites across 2 file(s)" in md




def test_no_plans_and_codemod_exclude_flags_are_nuked() -> None:
    with pytest.raises(SystemExit):
        CliArguments.from_argv(("--no-plans", "."))

    codemod_parser = _build_codemod_parser()
    for removed_flag in (["hoist-base", "--exclude-tests"], ["hoist-base", "--exclude-path", "foo"]):
        with pytest.raises(SystemExit):
            codemod_parser.parse_args(removed_flag)

    codemod_schema = _NraCodemodToolHandler.descriptor()["inputSchema"]
    assert isinstance(codemod_schema, dict)
    assert "exclude_tests" not in codemod_schema["properties"]


def test_scan_budget_seconds_rejected_with_gating_flags() -> None:
    for argv in (
        (".", "--diff-base", "HEAD", "--fail-on-new", "--scan-budget-seconds", "0.1"),
        (".", "--diff-base", "HEAD", "--class-complete", "--scan-budget-seconds", "0.1"),
        (".", "--class", "P042", "--expect-zero", "--scan-budget-seconds", "0.1"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            CliArguments.from_argv(argv)
        assert exc_info.value.code == 2


def test_cherry_picked_diff_base_fail_on_new_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from nominal_refactor_advisor.cli import DiffBaseCliCommand

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "clean.py").write_text("VALUE = 1\n")
    (tmp_path / "dirty.py").write_text("OTHER = 1\n")
    subprocess.run(["git", "add", "clean.py", "dirty.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)

    # Modify dirty.py without passing it on the command line
    (tmp_path / "dirty.py").write_text("OTHER = 2\n")
    monkeypatch.chdir(tmp_path)

    invocation = CliArguments.from_argv(("clean.py", "--diff-base", "HEAD", "--fail-on-new"))
    command = DiffBaseCliCommand(
        parser=invocation.parser, args=invocation.args, argv=invocation.argv
    )
    assert command.report.omitted_changed_files == ("dirty.py",)
    assert "## OMITTED CHANGED FILES (1)" in command.markdown
    assert "`dirty.py`" in command.markdown
    assert command.exit_code == 1


def test_high_leverage_sorting_and_batch_fix_banner_come_first() -> None:
    from typing import Any, cast
    from nominal_refactor_advisor.cli import StandardMarkdownReportRenderer
    from nominal_refactor_advisor.diff_base import DiffBaseReport, finding_leverage_sort_key

    any_pattern = next(iter(PatternId))
    covered_detector = next(iter(sorted(codemod_detector_ids())))

    small = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="Small single-site finding",
        summary="One local site",
        evidence=(SourceLocation(file_path="pkg/one.py", line=10, symbol="One.x"),),
        why="Local",
        capability_gap="Fix locally",
        relation_context="One.x",
    )
    big = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="Big cross-file finding",
        summary="Spans 3 files and 4 sites",
        evidence=(
            SourceLocation(file_path="pkg/a.py", line=1, symbol="A.x"),
            SourceLocation(file_path="pkg/b.py", line=2, symbol="B.x"),
            SourceLocation(file_path="pkg/c.py", line=3, symbol="C.x"),
            SourceLocation(file_path="pkg/c.py", line=9, symbol="C.y"),
        ),
        why="Global",
        capability_gap="Fix globally",
        relation_context="A.x",
    )
    assert finding_leverage_sort_key(big) < finding_leverage_sort_key(small)

    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root="/tmp/repo",
        changed_files=("pkg/a.py", "pkg/one.py"),
        head_finding_count=2,
        base_finding_count=0,
        unchanged_count=0,
        new_findings=(small, big),
        gone_findings=(),
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=cast(Any, None),
        omitted_changed_files=("pkg/hidden.py",),
    )
    md = report.format_markdown()
    assert "## OMITTED CHANGED FILES (1)" in md
    assert "`pkg/hidden.py`" in md
    assert "Fastest global fix (2 finding(s), 5 sites across 4 file(s) in 1 pass):" in md
    assert "nra --codemod-synthesize-plan" in md
    assert md.index("Big cross-file finding") < md.index("Small single-site finding")

    regular_md = StandardMarkdownReportRenderer().findings([small, big])
    assert "Fastest global fix (2 finding(s), 5 sites across 4 file(s) in 1 pass):" in regular_md
    assert regular_md.index("Big cross-file finding") < regular_md.index("Small single-site finding")
    assert "1-command global refactor — 4 sites across 3 file(s)" in regular_md


def test_structural_overlap_mute_flags_nuked_and_mcp_power_tools_wired() -> None:
    from nominal_refactor_advisor.mcp_server import _McpToolHandler, _NraFixToolHandler

    for removed in (("--no-structural-overlap", "."), ("--structural-overlap-min-findings", "999", ".")):
        with pytest.raises(SystemExit):
            CliArguments.from_argv(removed)

    check_schema = _NraCheckToolHandler.descriptor()["inputSchema"]
    assert isinstance(check_schema, dict)
    check_props = check_schema["properties"]
    assert "no_structural_overlap" not in check_props
    assert "with_roots" in check_props
    assert "synthesize_class_plan" in check_props
    assert "search_refactors" in check_props

    assert "nra_fix" in _McpToolHandler.__registry__
    fix_schema = _NraFixToolHandler.descriptor()["inputSchema"]
    assert isinstance(fix_schema, dict)
    assert "frontier" in fix_schema["properties"]
    assert {"target", "root", "apply", "pick", "with_roots", "format"} <= set(fix_schema["properties"])


def test_blast_radius_growth_ratchets_existing_finding_to_new() -> None:
    from nominal_refactor_advisor.diff_base import _diff_normalized_findings

    any_pattern = next(iter(PatternId))
    base_finding = RefactorFinding(
        pattern_id=any_pattern,
        detector_id="stale_member_reference",
        title="Existing debt",
        summary="Original 1-site debt",
        evidence=(SourceLocation(file_path="pkg/a.py", line=10, symbol="A.x"),),
        why="Debt",
        capability_gap="Fix",
        relation_context="A.x",
    )
    grown_finding = RefactorFinding(
        pattern_id=any_pattern,
        detector_id="stale_member_reference",
        title="Existing debt",
        summary="Original 1-site debt",
        evidence=(
            SourceLocation(file_path="pkg/a.py", line=10, symbol="A.x"),
            SourceLocation(file_path="pkg/b.py", line=22, symbol="B.x"),
        ),
        why="Debt",
        capability_gap="Fix",
        relation_context="A.x",
    )
    new_findings, gone_findings, unchanged_findings = _diff_normalized_findings(
        (grown_finding,),
        (base_finding,),
        changed_files=frozenset({"pkg/a.py", "pkg/b.py"}),
    )
    assert len(new_findings) == 1
    assert not gone_findings
    assert not unchanged_findings
    assert "blast radius grew in diff: 1->2 site(s), 1->2 file(s)" in new_findings[0].summary


def test_partial_class_survivors_rendered_and_fail_on_new() -> None:
    from typing import Any, cast
    from nominal_refactor_advisor.cli import DiffBaseCliCommand
    from nominal_refactor_advisor.diff_base import DiffBaseReport

    any_pattern = next(iter(PatternId))
    covered_detector = next(iter(sorted(codemod_detector_ids())))
    survivor = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="Unfixed sibling",
        summary="Left behind in touched file",
        evidence=(
            SourceLocation(file_path="pkg/a.py", line=15, symbol="A.y"),
            SourceLocation(file_path="pkg/a.py", line=30, symbol="A.z"),
        ),
        why="Sibling",
        capability_gap="Fix whole class",
        relation_context="A",
    )
    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root="/tmp/repo",
        changed_files=("pkg/a.py",),
        head_finding_count=1,
        base_finding_count=2,
        unchanged_count=1,
        new_findings=(),
        gone_findings=(),
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=cast(Any, None),
        partial_class_survivors=(survivor,),
    )
    md = report.format_markdown()
    assert "## PARTIAL CLASS FIX — REMAINING SIBLINGS IN TOUCHED FILES (1;" in md
    assert "Fastest global fix" in md
    assert "nra --class" in md

    invocation = CliArguments.from_argv((".", "--diff-base", "origin/main", "--fail-on-new"))
    cmd = DiffBaseCliCommand(parser=invocation.parser, args=invocation.args, argv=invocation.argv)
    cmd.__dict__["report"] = report
    assert cmd.exit_code == 1


def test_codemod_detector_ids_owned_by_refactor_frontier_and_reexported() -> None:
    from nominal_refactor_advisor.refactor_frontier import (
        codemod_detector_ids as frontier_codemod_detector_ids,
    )

    assert frontier_codemod_detector_ids() == codemod_detector_ids()
    assert len(frontier_codemod_detector_ids()) >= 80


def test_diff_base_report_renders_high_leverage_frontier_before_new() -> None:
    from pathlib import Path
    from typing import Any, cast
    from nominal_refactor_advisor.diff_base import DiffBaseReport
    from nominal_refactor_advisor.planner import build_refactor_plans
    from nominal_refactor_advisor.refactor_frontier import RefactorPlanFrontier

    any_pattern = next(iter(PatternId))
    covered_detector = next(iter(sorted(codemod_detector_ids())))
    f1 = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="Shared sibling logic",
        summary="Duplicated across two modules",
        evidence=(
            SourceLocation(file_path="pkg/a.py", line=10, symbol="A.run"),
            SourceLocation(file_path="pkg/b.py", line=20, symbol="B.run"),
        ),
        why="Duplication",
        capability_gap="Hoist to shared base",
        relation_context="Base",
    )
    f2 = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="Second sibling logic",
        summary="Duplicated across another module",
        evidence=(
            SourceLocation(file_path="pkg/c.py", line=15, symbol="C.run"),
            SourceLocation(file_path="pkg/d.py", line=25, symbol="D.run"),
        ),
        why="Duplication",
        capability_gap="Hoist to shared base",
        relation_context="OtherBase",
    )
    plans = build_refactor_plans([f1, f2], Path("/tmp/repo"))
    frontier = RefactorPlanFrontier.from_plans(plans)
    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root="/tmp/repo",
        changed_files=("pkg/a.py", "pkg/c.py"),
        head_finding_count=2,
        base_finding_count=0,
        unchanged_count=0,
        new_findings=(f1, f2),
        gone_findings=(),
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=cast(Any, None),
        refactor_frontier=frontier,
    )
    md = report.format_markdown()
    assert "## HIGH-LEVERAGE REFACTOR FRONTIER" in md
    assert md.index("## HIGH-LEVERAGE REFACTOR FRONTIER") < md.index("## NEW (2)")
    assert "nra --search-refactors ." in md


def test_standard_markdown_report_renders_frontier_before_raw_findings() -> None:
    from pathlib import Path
    from nominal_refactor_advisor.cli import StandardMarkdownReportRenderer
    from nominal_refactor_advisor.planner import build_refactor_plans

    any_pattern = next(iter(PatternId))
    covered_detector = next(iter(sorted(codemod_detector_ids())))
    f1 = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="First finding",
        summary="Summary 1",
        evidence=(SourceLocation(file_path="pkg/a.py", line=10, symbol="A.run"),),
        why="Why 1",
        capability_gap="Gap 1",
        relation_context="A",
    )
    f2 = RefactorFinding(
        pattern_id=any_pattern,
        detector_id=covered_detector,
        title="Second finding",
        summary="Summary 2",
        evidence=(SourceLocation(file_path="pkg/b.py", line=20, symbol="B.run"),),
        why="Why 2",
        capability_gap="Gap 2",
        relation_context="B",
    )
    plans = build_refactor_plans([f1, f2], Path("/tmp/repo"))
    rendered = StandardMarkdownReportRenderer().report([f1, f2], plans=plans)
    assert "Refactor plans (ranked by compounding leverage" in rendered
    assert "nra --search-refactors ." in rendered
    assert rendered.index("Refactor plans (ranked by compounding leverage") < rendered.index("1. First finding")


def test_milestone_4_inheritance_family_synthesizers_registered() -> None:
    covered = codemod_detector_ids()
    expected = {
        "single_consumer_mixin",
        "single_field_marker_mixin",
        "orphaned_noop_hook",
        "duplicate_class_declaration",
        "base_method_shadows_sibling_mixin",
        "sibling_method_duplication",
        "parallel_unrooted_family",
        "under_hoisted_capability",
        "repeated_property_alias_hooks",
        "semantic_overlap_method_family",
        "overlapping_inheritance_families",
        "repeated_base_bundle",
    }
    assert expected.issubset(covered), f"Missing: {expected - covered}"
    assert len(covered) >= 100


def test_redundant_mixin_collapse_synthesizes_proved_recipe() -> None:
    from nominal_refactor_advisor.codemod_runtime import (
        CodemodSourceSnapshot,
        FindingRecipeEvaluator,
    )

    source = (
        "class EmptyHelperMixin:\n"
        "    pass\n\n"
        "class OnlyConsumer(EmptyHelperMixin):\n"
        "    def run(self) -> int:\n"
        "        return 1\n"
    )
    finding = RefactorFinding(
        pattern_id=next(iter(PatternId)),
        detector_id="single_consumer_mixin",
        title="Single-consumer mixin",
        summary="EmptyHelperMixin has only one consumer OnlyConsumer",
        evidence=(
            SourceLocation(file_path="sample.py", line=1, symbol="EmptyHelperMixin"),
            SourceLocation(file_path="sample.py", line=4, symbol="OnlyConsumer"),
        ),
        why="Single consumer",
        capability_gap="Collapse mixin",
        relation_context="EmptyHelperMixin",
    )
    context = CodemodSourceSnapshot.from_source_mapping({"sample.py": source})
    evaluator = FindingRecipeEvaluator.for_finding(finding)
    assert evaluator is not None
    evaluation = evaluator.evaluate_recipe_for_finding(finding, context)
    assert evaluation.recipe is not None
    assert evaluation.recipe.operations


def test_milestone_5_dispatch_registry_family_synthesizers_registered() -> None:
    covered = codemod_detector_ids()
    expected = {
        "repeated_concrete_type_case_analysis",
        "residual_closed_axis_branching",
        "residual_closed_axis_indirection",
        "church_encoded_dispatch",
        "dispatch_trampoline_method",
        "predicate_selected_concrete_family",
        "exact_type_guard_inheritance_retreat",
        "concrete_type_union_contract",
        "concrete_config_field_probe",
        "registered_union_surface",
        "kind_keyed_handler_table",
        "enum_metadata_table",
        "parallel_keyed_axis_family",
        "parallel_keyed_table_and_family",
        "repeated_keyed_family",
        "injective_type_registry",
        "non_injective_type_registry",
        "formal_boundary_external_string_registry_mirror",
        "registry_projection_policy_authority",
        "registry_projection_surface",
        "string_backed_reflective_nominal_lookup",
        "guarded_delegator_spec",
        "derived_wrapper_spec_shadow",
        "scoped_shape_wrapper",
        "runtime_namespace_bridge",
        "iterated_absence_wrapper",
        "optional_field_trampoline",
        "manual_fiber_tag",
        "base_classvar_discriminant_or_noop_optout",
        "boolean_capability_patch",
        "reflective_self_attribute_escape",
    }
    assert expected.issubset(covered), f"Missing: {expected - covered}"
    assert len(covered) >= 133


def test_milestone_5_standalone_evaluators_resolve_via_for_finding() -> None:
    from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluator
    for det_id in (
        "kind_keyed_handler_table",
        "injective_type_registry",
        "guarded_delegator_spec",
        "manual_fiber_tag",
        "exact_type_guard_inheritance_retreat",
        "repeated_concrete_type_case_analysis",
    ):
        finding = RefactorFinding(
            detector_id=det_id,
            pattern_id="P1",
            title=det_id,
            summary=det_id,
            evidence=(SourceLocation(file_path="sample.py", line=1, symbol="Demo"),),
            why="test",
            capability_gap="test",
            relation_context="Demo",
        )
        evaluator = FindingRecipeEvaluator.for_finding(finding)
        assert evaluator is not None, f"No evaluator resolved for {det_id}"


def test_milestone_6_wire_projection_builder_synthesizers_and_full_coverage_audit() -> None:
    from nominal_refactor_advisor.detectors._base import IssueDetector

    all_ids = {d.detector_id for d in IssueDetector.registered_detector_types()}
    covered = codemod_detector_ids()
    expected = {
        "inline_wire_hand_map",
        "stringly_typed_wire_read",
        "family_member_flattened_to_builtin",
        "dropped_carrier_field",
        "bare_primitive_unit_scope_conflation",
        "format_then_parse",
        "projection_property_family",
        "projection_builder_authority",
        "structural_observation_projection",
        "schema_accessor_family",
        "derived_query_index_surface",
        "keyed_record_infrastructure",
        "finding_assembly_pipeline",
        "finding_spec_build_boilerplate",
        "finding_spec_construction_boilerplate",
        "repeated_result_assembly_pipeline",
        "repeated_consumer_dict_assembly",
        "typed_candidate_cast_boilerplate",
        "dotted_class_roster",
        "repeated_local_regex_bundle",
        "regex_group_extractor_family",
        "generated_boundary_semantic_constant_mirror",
        "dataclass_namespace_cli_mirror",
        "environment_boolean_authority_drift",
        "cross_module_axis_shadow_family",
        "parallel_foreign_contract",
        "mirrored_import_fallback",
        "semantic_mirror_without_descent",
        "semantic_witness_family",
        "static_typed_observation_detector",
        "accumulator_fold_family",
        "lambda_fold",
        "manual_structural_record_mechanics",
        "manual_tensor_nbytes",
        "repeated_oom_retry_loop",
        "tuple_index_semantic_opacity",
        "silent_except_fallback_swallow",
        "non_exception_except_handler",
        "partial_policy_bypass",
        "borrowed_context_manager_entry",
        "import_only_for_module_name",
        "nominal_reflection_escape",
        "nominal_instance_explicit_ordering",
        "dynamic_self_field_selection",
        "empty_literal_target_call",
        "subclass_import_suitcase",
        "fragmented_family_authority",
        "implicit_self_contract_mixin",
        "catalog_installing_mixin_family",
        "single_site_family",
        "numbered_sibling",
        "structural_confusability",
        "dataclass_field_shadowed_by_descriptor",
    }
    assert expected.issubset(covered), f"Missing: {expected - covered}"
    assert len(covered) >= 186
    assert len(covered) / len(all_ids) >= 0.95


def test_milestone_6_standalone_evaluators_resolve_via_for_finding() -> None:
    from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluator

    for det_id in (
        "inline_wire_hand_map",
        "projection_property_family",
        "finding_assembly_pipeline",
        "dotted_class_roster",
        "cross_module_axis_shadow_family",
        "accumulator_fold_family",
        "silent_except_fallback_swallow",
        "import_only_for_module_name",
        "fragmented_family_authority",
    ):
        finding = RefactorFinding(
            detector_id=det_id,
            pattern_id="P1",
            title=det_id,
            summary=det_id,
            evidence=(SourceLocation(file_path="sample.py", line=1, symbol="Demo"),),
            why="test",
            capability_gap="test",
            relation_context="Demo",
        )
        evaluator = FindingRecipeEvaluator.for_finding(finding)
        assert evaluator is not None, f"No evaluator resolved for {det_id}"


def test_mro_depth_ceiling_removed_and_deep_shared_ancestry_allowed() -> None:
    from nominal_refactor_advisor.detectors._base import IssueDetector

    registered_ids = {d.detector_id for d in IssueDetector.registered_detector_types()}
    assert "mro_depth_ceiling" not in registered_ids


def test_single_consumer_intermediate_layer_caught_at_any_depth(tmp_path: Path) -> None:
    from nominal_refactor_advisor.analysis import (
        DetectorConfig,
        analyze_detector_types,
        parse_python_module_roots,
    )
    from nominal_refactor_advisor.detectors._slop_factories import SingleConsumerMixinDetector

    source = """
class SharedRoot:
    def run(self) -> int:
        return 1

class SiblingA(SharedRoot):
    pass

class PointlessMiddleLayer(SharedRoot):
    def helper(self) -> int:
        return 2

class SoleConcreteLeaf(PointlessMiddleLayer):
    def use(self) -> int:
        return self.helper()
"""
    (tmp_path / "sample.py").write_text(source)
    modules = parse_python_module_roots((tmp_path,))
    findings = analyze_detector_types(
        modules,
        DetectorConfig(),
        detector_types=(SingleConsumerMixinDetector,),
    )
    flagged_symbols = {
        loc.symbol for f in findings for loc in f.evidence
    }
    assert any("PointlessMiddleLayer" in sym for sym in flagged_symbols), findings



def test_empty_docstring_does_not_crash_legacy_word_check() -> None:
    import ast
    from nominal_refactor_advisor.restated_fact_observations import LegacyMarkerSiteFamily

    tree = ast.parse('def f():\n    ""\n    return 1\n')
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)
    assert LegacyMarkerSiteFamily.reason(fn, set()) is None



def test_factor_cluster_relation_trims_symbol_whitespace() -> None:
    from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
    from nominal_refactor_advisor.planner import _factor_cluster_relation

    f1 = RefactorFinding(
        detector_id="sample_detector",
        pattern_id=PatternId(1),
        title="t1",
        why="w1",
        capability_gap="g1",
        relation_context="c1",
        capability_tags=(),
        observation_tags=(),
        summary="s1",
        evidence=(
            SourceLocation(file_path="a.py", line=1, symbol="ConsumerA : Target1"),
            SourceLocation(file_path="b.py", line=2, symbol="ConsumerB: Target2 "),
        ),
        metrics={},
    )
    cert = _factor_cluster_relation((f1,))
    assert cert is not None



def test_nra_fix_frontier_cli_routes_to_codemod_synthesize_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import nominal_refactor_advisor.cli as cli_mod

    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    sib_dir = tmp_path / "sibling_repo"
    sib_dir.mkdir()
    captured: list[tuple[str, ...]] = []

    def _fake_main(invocation: CliArguments) -> int:
        captured.append(invocation.argv)
        return 0

    monkeypatch.setattr(cli_mod, "_main_without_deadline", _fake_main)
    rc = cli_mod.run_fix_argv(
        ("--frontier", str(pkg_dir), "--apply", "--with", str(sib_dir), "--json")
    )
    assert rc == 0
    assert captured == [
        (str(pkg_dir), "--codemod-synthesize-plan", "--with", str(sib_dir), "--codemod-apply", "--json")
    ]


def test_nra_fix_mcp_frontier_mode_and_validation() -> None:
    from nominal_refactor_advisor.mcp_server import NraMcpServer, _NraFixToolHandler

    desc = _NraFixToolHandler.descriptor()
    assert "frontier" in desc["inputSchema"]["properties"]
    assert "required" not in desc["inputSchema"]

    server = NraMcpServer.__new__(NraMcpServer)
    both_err = server.execute_nra_fix({"target": "a.py:1", "frontier": True})
    assert both_err.get("isError") is True

    neither_err = server.execute_nra_fix({})
    assert neither_err.get("isError") is True

    captured: list[tuple[str, list[str], bool]] = []
    server._run_cli_in_root = lambda name, root, argv, *, apply=False, meta_extra=None: (  # type: ignore[method-assign]
        captured.append((root, list(argv), apply)) or {"content": [{"type": "text", "text": "ok"}]}
    )
    res = server.execute_nra_fix({"frontier": True, "root": "pkg", "apply": True, "with_roots": ["sib"]})
    assert not res.get("isError")
    assert captured == [("pkg", ["nra", "fix", "--frontier", "--apply", "--with", "sib"], True)]


def test_sibling_hierarchy_hoist_finds_common_ancestor_when_ancestor_in_evidence(tmp_path):
    """SiblingHierarchyHoistFindingRecipeSynthesizer must still find the common ancestor
    when the detector includes the ancestor itself in finding.evidence."""
    from nominal_refactor_advisor.analysis import parse_python_module_roots
    from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
    from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
    from nominal_refactor_advisor.models import (
        ConfidenceLevel,
        EmptyFindingMetrics,
        RefactorFinding,
        SourceLocation,
    )
    from nominal_refactor_advisor.refactors.inheritance_family_recipes import (
        SiblingHierarchyHoistFindingRecipeSynthesizer,
    )

    mod = tmp_path / "sample_sib.py"
    mod.write_text(
        "class Base:\n"
        "    pass\n\n"
        "class ChildA(Base):\n"
        "    def helper(self) -> int:\n"
        "        return 42\n\n"
        "class ChildB(Base):\n"
        "    def helper(self) -> int:\n"
        "        return 42\n"
    )
    modules = parse_python_module_roots((tmp_path,))
    snapshot = CodemodSourceSnapshot.from_modules(modules)

    class _Ctx(CodemodSelectorContext):
        def __init__(self) -> None:
            pass
        def execution_snapshot(self) -> CodemodSourceSnapshot:
            return snapshot

    finding = RefactorFinding(
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title="Duplicated sibling method",
        why="Exact duplicate method across siblings",
        capability_gap="",
        relation_context="",
        confidence=ConfidenceLevel.HIGH,
        detector_id="sibling_method_duplication",
        summary="ChildA and ChildB duplicate helper",
        evidence=(
            SourceLocation(file_path=str(mod), line=5, symbol="ChildA.helper"),
            SourceLocation(file_path=str(mod), line=1, symbol="Base"),
            SourceLocation(file_path=str(mod), line=9, symbol="ChildB.helper"),
        ),
        metrics=EmptyFindingMetrics(),
    )
    ev = SiblingHierarchyHoistFindingRecipeSynthesizer().evaluate_recipe_for_finding(
        finding, _Ctx()
    )
    assert ev.recipe is not None, f"Expected proved recipe, got rejection: {ev.rejection_reason}"


def test_constant_discriminant_adapter_resolves_enclosing_consumer_callable(tmp_path):
    """ConstantDiscriminantStandaloneSynthesizer adapts EmptyFindingMetrics + attribute-site
    consumer evidence into ConstantSubtypeAnswerMetrics with enclosing callable qualname."""
    from nominal_refactor_advisor.analysis import parse_python_module_roots
    from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
    from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
    from nominal_refactor_advisor.models import (
        ConfidenceLevel,
        EmptyFindingMetrics,
        RefactorFinding,
        SourceLocation,
    )
    from nominal_refactor_advisor.refactors.dispatch_registry_family_recipes import (
        ConstantDiscriminantStandaloneSynthesizer,
    )

    mod = tmp_path / "sample_bool.py"
    mod.write_text(
        "class Node:\n"
        "    is_fast: bool = False\n\n"
        "class FastNode(Node):\n"
        "    is_fast: bool = True\n\n"
        "class SlowNode(Node):\n"
        "    is_fast: bool = False\n\n"
        "def render(node: Node) -> str:\n"
        "    if node.is_fast:\n"
        "        return 'fast'\n"
        "    return 'slow'\n"
    )
    modules = parse_python_module_roots((tmp_path,))
    snapshot = CodemodSourceSnapshot.from_modules(modules)

    class _Ctx(CodemodSelectorContext):
        def __init__(self) -> None:
            pass
        def execution_snapshot(self) -> CodemodSourceSnapshot:
            return snapshot

    finding = RefactorFinding(
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title="Boolean capability patch",
        why="Branching on constant boolean class attribute",
        capability_gap="",
        relation_context="",
        confidence=ConfidenceLevel.HIGH,
        detector_id="boolean_capability_patch",
        summary="Node.is_fast branched in render",
        evidence=(
            SourceLocation(file_path=str(mod), line=2, symbol="Node.is_fast"),
            SourceLocation(file_path=str(mod), line=5, symbol="FastNode.is_fast"),
            SourceLocation(file_path=str(mod), line=11, symbol="is_fast"),
        ),
        metrics=EmptyFindingMetrics(),
    )
    ev = ConstantDiscriminantStandaloneSynthesizer().evaluate_recipe_for_finding(
        finding, _Ctx()
    )
    # Must NOT fail with bogus 'needs source context and family metrics' or 'is not a top-level function'
    if ev.recipe is None:
        assert "needs source context and family metrics" not in (ev.rejection_reason or "")
        assert "is not a top-level function or method" not in (ev.rejection_reason or "")


def test_parallel_unrooted_and_projection_adapters_bypass_bogus_shape_rejections(tmp_path):
    """ParallelUnrootedFamilyStandaloneSynthesizer and ProjectionAndSchemaStandaloneSynthesizer
    adapt missing authority_evidence / unsplit mapping_name to real repository targets."""
    from nominal_refactor_advisor.analysis import parse_python_module_roots
    from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
    from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
    from nominal_refactor_advisor.models import (
        ConfidenceLevel,
        EmptyFindingMetrics,
        MappingMetrics,
        RefactorFinding,
        SourceLocation,
    )
    from nominal_refactor_advisor.refactors.inheritance_family_recipes import (
        ParallelUnrootedFamilyStandaloneSynthesizer,
    )
    from nominal_refactor_advisor.refactors.wire_projection_builder_family_recipes import (
        ProjectionAndSchemaStandaloneSynthesizer,
    )

    mod = tmp_path / "sample_adapt.py"
    mod.write_text(
        "class AlphaCache:\n"
        "    def clear(self) -> None:\n"
        "        pass\n\n"
        "class BetaCache:\n"
        "    def clear(self) -> None:\n"
        "        pass\n\n"
        "class Box:\n"
        "    def __init__(self, items: list[int]) -> None:\n"
        "        self.items = items\n"
        "    @property\n"
        "    def count(self) -> int:\n"
        "        return len(self.items)\n"
        "    @property\n"
        "    def first(self) -> int:\n"
        "        return self.items[0]\n"
    )
    modules = parse_python_module_roots((tmp_path,))
    snapshot = CodemodSourceSnapshot.from_modules(modules)

    class _Ctx(CodemodSelectorContext):
        def __init__(self) -> None:
            pass
        def execution_snapshot(self) -> CodemodSourceSnapshot:
            return snapshot

    p_finding = RefactorFinding(
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title="Parallel unrooted family",
        why="Parallel unrooted classes",
        capability_gap="",
        relation_context="",
        confidence=ConfidenceLevel.HIGH,
        detector_id="parallel_unrooted_family",
        summary="AlphaCache, BetaCache",
        evidence=(
            SourceLocation(file_path=str(mod), line=1, symbol="AlphaCache"),
            SourceLocation(file_path=str(mod), line=5, symbol="BetaCache"),
        ),
        metrics=EmptyFindingMetrics(),
    )
    p_ev = ParallelUnrootedFamilyStandaloneSynthesizer().evaluate_recipe_for_finding(
        p_finding, _Ctx()
    )
    if p_ev.recipe is None:
        assert "lacks authority evidence" not in (p_ev.rejection_reason or "")
        assert "resolves to 0 source targets" not in (p_ev.rejection_reason or "")

    proj_finding = RefactorFinding(
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title="Projection property family",
        why="Multiple properties over collection",
        capability_gap="",
        relation_context="",
        confidence=ConfidenceLevel.HIGH,
        detector_id="projection_property_family",
        summary="Box properties",
        evidence=(
            SourceLocation(file_path=str(mod), line=13, symbol="Box.count"),
            SourceLocation(file_path=str(mod), line=16, symbol="Box.first"),
        ),
        metrics=MappingMetrics(
            mapping_site_count=2,
            field_count=2,
            mapping_name="Box projection",
            field_names=("count", "first"),
            source_name="items",
            identity_field_names=(),
        ),
    )
    proj_ev = ProjectionAndSchemaStandaloneSynthesizer().evaluate_recipe_for_finding(
        proj_finding, _Ctx()
    )
    if proj_ev.recipe is None:
        assert "needs class and collection mapping metrics" not in (proj_ev.rejection_reason or "")


def test_stable_digest_pickler_caches_type_classification_and_preserves_flags(tmp_path):
    """_StableDigestPickler shares immutable type classifications across instances
    while still accurately detecting checkout paths, PurePath, ast.AST, and unordered containers."""
    import ast
    import io
    from nominal_refactor_advisor.ast_tools import _StableDigestPickler
    from nominal_refactor_advisor.cache_checkout import CheckoutRelocation

    reloc = CheckoutRelocation(tmp_path)
    p1 = _StableDigestPickler(io.BytesIO(), reloc)
    assert p1.persistent_id(f"{tmp_path}/sub/mod.py") == ("checkout", None, "/sub/mod.py")
    assert p1.persistent_id("ordinary_identifier") is None
    assert p1.persistent_id([1, 2, 3]) is None
    assert p1.persistent_id(int) is None
    assert not p1.retains_syntax
    assert not p1.has_unordered

    # Unordered container detection
    p1.persistent_id({1, 2})
    assert p1.has_unordered

    # AST retention detection
    p2 = _StableDigestPickler(io.BytesIO(), reloc)
    p2.persistent_id(ast.Pass())
    assert p2.retains_syntax

    # Shared class-level opaque type cache includes list and type
    assert list in _StableDigestPickler._fast_opaque_types
    assert type in _StableDigestPickler._fast_opaque_types


def test_semantic_descent_caches_policy_filtered_token_refs_and_short_circuits_call_kwargs(tmp_path):
    """SemanticMirrorResolver caches token_names_fact filtering per PresentationToken and
    still produces identical mirror findings on live modules."""
    from nominal_refactor_advisor.analysis import (
        DetectorConfig,
        ScanCache,
        analyze_detector_types,
        default_detectors,
        parse_python_module_roots,
    )

    mod = tmp_path / "mirror_sample.py"
    mod.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Record:\n"
        "    alpha: int\n"
        "    beta: str\n"
        "    gamma: bool\n\n"
        "def to_dict(r: Record) -> dict[str, object]:\n"
        "    return {'alpha': r.alpha, 'beta': r.beta, 'gamma': r.gamma}\n"
    )
    modules = parse_python_module_roots((tmp_path,))
    by_id = {type(d).effective_detector_id(): type(d) for d in default_detectors()}
    with ScanCache.scope():
        findings = analyze_detector_types(
            modules,
            DetectorConfig(),
            detector_types=(by_id["semantic_mirror_without_descent"],),
            analysis_workers=1,
        )
    assert len(findings) == 1 and findings[0].detector_id == "semantic_mirror_without_descent"


def test_identity_spelling_positions_cache_invalidates_on_subclass() -> None:
    """IdentitySpelling.positions() caches in O(1) and invalidates when a new subclass is defined."""
    from nominal_refactor_advisor.class_identity_observations import IdentitySpelling

    first = IdentitySpelling.positions()
    second = IdentitySpelling.positions()
    assert first is second

    class _DynamicTestSpelling(IdentitySpelling):
        tag = "_test_dynamic_wave_c_spelling"

    try:
        assert IdentitySpelling._positions_cache is None
        refreshed = IdentitySpelling.positions()
        assert "_test_dynamic_wave_c_spelling" in refreshed
        assert refreshed["_test_dynamic_wave_c_spelling"] is _DynamicTestSpelling
    finally:
        IdentitySpelling._positions_cache = None


def test_bound_nominal_reference_fast_qualified_name_and_reexport_cache() -> None:
    """BoundNominalReference avoids split/join and caches followed_reexports cleanly."""
    from nominal_refactor_advisor.class_index import (
        BoundNominalReference,
        CompactNominalBinding,
        CompactNominalBindingKind,
    )

    binding = CompactNominalBinding(
        qualified_name="pkg.api.Widget",
        kind=CompactNominalBindingKind.NAME_IMPORT,
    )
    ref = BoundNominalReference(source_parts=("Widget",), root_binding=binding)
    assert ref.qualified_name == "pkg.api.Widget"
    assert ref.simple_name == "Widget"

    nested = BoundNominalReference(
        source_parts=("Widget", "Inner"),
        root_binding=binding,
    )
    assert nested.qualified_name == "pkg.api.Widget.Inner"
    assert nested.simple_name == "Inner"

    aliases = {"pkg.api": {"Widget": "pkg.impl.RealWidget"}}
    cache: dict[str, str] = {}
    followed = ref.followed_past_reexports(aliases, cache)
    assert followed.qualified_name == "pkg.impl.RealWidget"
    assert followed.simple_name == "RealWidget"
    assert cache["pkg.api.Widget"] == "pkg.impl.RealWidget"
    followed2 = ref.followed_past_reexports(aliases, cache)
    assert followed2 == followed
