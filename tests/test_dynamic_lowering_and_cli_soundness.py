from __future__ import annotations

import argparse
import ast
import pickle
from pathlib import Path

from zmqruntime.messages import ExecutionRecord

from nominal_refactor_advisor.analysis_scope import AnalysisContextRootResolver
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.class_namespace import ClassNamespaceExecutionEvidence
from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
from nominal_refactor_advisor.codemod import snapshot_from_paths
from nominal_refactor_advisor.detectors._anti_cheat_seals import DynamicClassFactoryDetector
from nominal_refactor_advisor.heavy_run_envelope import SubmittedInputReceipt
from nominal_refactor_advisor.heavy_run_messages import CapturedSourceRequest
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import LiveRecordedRuntime, OperationJournal, ReapedRun
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    lower_dynamic_classes_in_source,
    materialize_dynamic_factory_operation,
)
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef


def test_sibling_package_roots_never_climbs_out_of_git_checkout_into_parent_git(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".git").mkdir(parents=True)
    other = home / "other_pkg"
    other.mkdir()
    (other / "__init__.py").write_text("x = 1\n")
    repo = home / "my_repo"
    (repo / ".git").mkdir(parents=True)
    pkg = repo / "my_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("y = 2\n")

    assert AnalysisContextRootResolver._sibling_package_roots(repo) == ()


def test_synthetic_class_def_supports_class_namespace_execution_evidence() -> None:
    tree = ast.parse(
        "@register_record('Specimen', (('prompt', 'str'), ('score', 'float', 1.0)), 'summary')\n"
        "def Specimen(self) -> str:\n"
        "    return f'{self.prompt}:{self.score}'\n"
    )
    synths = _synthetic_dynamic_class_defs(tree.body[0])
    assert len(synths) == 1
    ev = ClassNamespaceExecutionEvidence.from_class(synths[0])
    assert {"score", "summary"} <= ev.binding_names


def test_live_recorded_runtime_render_summary_evaluates_none_payload_cleanly(tmp_path: Path) -> None:
    layout = RuntimeLayout(tmp_path / "home", tmp_path / "bin")
    layout.operations.mkdir(parents=True)
    journal = OperationJournal(layout.operations)
    op_id = OperationIdentity.parse("9be0c8f7cbac431ea9599cbacbe4058c")
    op_dir = layout.operations / op_id.hex
    op_dir.mkdir(parents=True)
    running_rt = RuntimeRef.running()
    src_dir = ChildSearchPath.package_directory()
    (op_dir / "runtime").symlink_to(running_rt.root, target_is_directory=True)
    (op_dir / "source").symlink_to(src_dir, target_is_directory=True)
    receipt = ReapedRun(
        request=CapturedSourceRequest(
            argv=("--diff-base", "origin/main"),
            cwd=str(tmp_path),
            virtual_env="",
            code="deadbeef",
            operation=op_id,
            reader_roots=(tmp_path,),
        ),
        inputs=SubmittedInputReceipt(
            roots=(tmp_path,),
            module_count=1,
            source_bytes=64,
            workload_digest="abc123",
        ),
        record=ExecutionRecord(execution_id="exec-1", subject_id=op_id.hex, status="cancelled"),
    )
    with (op_dir / journal.RECEIPT_ARTIFACT).open("wb") as handle:
        pickle.dump(receipt, handle)

    binding = journal.recorded_runtime(op_id)
    assert isinstance(binding, LiveRecordedRuntime)
    summary = binding.render_summary(journal, op_id)
    assert summary["state"] == "ReapedRun"
    assert summary["outcome"] == "cancelled"


def test_stringified_pep593_annotated_extras_mark_metadata_classes_live(tmp_path: Path) -> None:
    mod = tmp_path / "forms.py"
    mod.write_text(
        "class KnobChoices:\n"
        "    def choices(self) -> tuple[str, ...]:\n"
        "        return ('a',)\n\n"
        "class TrulyDeadHelper:\n"
        "    def unused(self) -> int:\n"
        "        return 0\n\n"
        "@register_record('ArenaKnobsForm', (('custom_knob', 'Annotated[str | None, KnobChoices()]', None),), 'owner_set')\n"
        "def ArenaKnobsForm(self) -> str:\n"
        "    return str(self.custom_knob)\n"
    )
    (tmp_path / "use_form.py").write_text(
        "from forms import ArenaKnobsForm\n"
        "def build() -> ArenaKnobsForm:\n"
        "    return ArenaKnobsForm(custom_knob='x')\n"
    )
    idx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    LeverageQueryVerb.configure_parser(parser)
    args = parser.parse_args(["--fast-only", "--min-net-loc", "1", str(tmp_path)])
    res = LeverageQueryVerb._execute(idx, args)
    rendered = res.text
    assert "forms.TrulyDeadHelper" in rendered
    assert "forms.KnobChoices" not in rendered


def test_chained_abstractmethod_lambda_one_tuple_field_literal_inference_and_self_import() -> None:
    src = (
        "from __future__ import annotations\n"
        "Base = declare_member(DeclaredFamily, 'Base', __name__, render=classmethod(abstractmethod(lambda cls, elem: None)))\n"
        "Bare = declare_record('Bare', __name__, (('payload',), ('retries', None, 3), ('enabled', None, True)))\n"
        "@register_record('Node', (('val', 'int', 0),), 'clone')\n"
        "def Node(self) -> Self:\n"
        "    return self\n"
    )
    lowered, names = lower_dynamic_classes_in_source(src, "mod.py", lower_all=True)
    assert names == ("Base", "Bare", "Node")
    assert "@classmethod" in lowered and "@abstractmethod" in lowered
    assert "def render(cls, elem): ..." in lowered or "def render(cls, elem):\n        ..." in lowered
    assert "return None" not in lowered
    assert "payload: object" in lowered
    assert "retries: int = 3" in lowered
    assert "enabled: bool = True" in lowered
    assert "from typing import Self" in lowered


def test_importfrom_disambiguates_cross_module_dynamic_dependency(tmp_path: Path) -> None:
    other = tmp_path / "other.py"
    other.write_text("File = declare_record('File', __name__, (('other_id', 'int'),))\n")
    upstream = tmp_path / "terminal_tasks.py"
    upstream.write_text("File = declare_record('File', __name__, (('path', 'str'),))\n")
    consumer = tmp_path / "core.py"
    consumer.write_text(
        "from terminal_tasks import File\n"
        "@register_record('Holder', (('target', 'File'),), 'name')\n"
        "def Holder(self) -> str:\n"
        "    return self.target.path\n"
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    op = materialize_dynamic_factory_operation(str(consumer), "Holder")
    edits = op.source_edits_from_snapshot(snap)
    edited_files = {Path(e.file_path).name for e in edits}
    assert edited_files == {"terminal_tasks.py", "core.py"}


def test_dynamic_factory_recipe_synthesizer_coalesces_per_file_proof(tmp_path: Path) -> None:
    mod = tmp_path / "many.py"
    mod.write_text(
        "A = declare_record('A', __name__, (('x', 'int', 1),))\n"
        "B = declare_record('B', __name__, (('y', 'str', 'ok'),))\n"
        "C = declare_record('C', __name__, (('z', 'bool', True),))\n"
    )
    snap = snapshot_from_paths(tmp_path, auto_context=False)
    det = DynamicClassFactoryDetector()
    evals = []
    for idx, sym in enumerate(("A", "B", "C"), start=1):
        finding = RefactorFinding(
            detector_id="dynamic_class_factory",
            summary=f"Dynamic factory {sym}",
            evidence=(SourceLocation(file_path=str(mod), line=idx, symbol=sym),),
            pattern_id=PatternId.DYNAMIC_CLASS_FACTORY,
            title="Dynamic class factory",
            why="test",
            capability_gap="test",
            relation_context="test",
        )
        evals.append(det.evaluate_recipe_for_finding(finding, snap))
    assert all(ev.recipe is not None for ev in evals)
    assert evals[0] is evals[1] is evals[2]
