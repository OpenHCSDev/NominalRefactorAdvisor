from __future__ import annotations

from pathlib import Path
import pytest

from nominal_refactor_advisor.codemod_cli import AllRows, run_codemod, snapshot_from_paths
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb
from nominal_refactor_advisor.refactors.collapse_field_subset_mixin import (
    CollapseFieldSubsetMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)


def test_diamond_c3_mro_preserves_mixin_override_past_deferred_shared_root(tmp_path: Path) -> None:
    mod = tmp_path / "stores.py"
    mod.write_text(
        "class RootFile:\n"
        "    filename: str | None = None\n\n"
        "class GuardedStore(RootFile):\n"
        "    pass\n\n"
        "class ConnectorFile(RootFile):\n"
        "    \"\"\"Multi-line docstring so collapsing net-compresses LOC.\"\"\"\n"
        "    filename = 'grants.json'\n\n"
        "class CredsFile(GuardedStore, ConnectorFile):\n"
        "    pass\n\n"
        "class MainStore(GuardedStore, ConnectorFile):\n"
        "    pass\n",
        encoding="utf-8",
    )
    res = run_codemod(
        (
            CollapseFieldSubsetMixinOperation(
                target=SourceRewriteTarget(file_path=str(mod), qualname="ConnectorFile")
            ),
        ),
        paths=(tmp_path,),
        include_tests=False,
        apply=True,
    )
    assert res.classes_delta == -1
    rewritten = mod.read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(compile(rewritten, str(mod), "exec"), ns)
    assert ns["CredsFile"].filename == "grants.json"  # type: ignore[attr-defined]
    assert ns["MainStore"].filename == "grants.json"  # type: ignore[attr-defined]


def test_field_subset_refuses_multi_child_concrete_methods_and_exception_families(
    tmp_path: Path,
) -> None:
    mod = tmp_path / "presence.py"
    mod.write_text(
        "class ThreadStatus:\n"
        "    def require_publication(self) -> None:\n"
        "        raise RuntimeError('forbidden')\n\n"
        "class Unrestorable(ThreadStatus):\n"
        "    pass\n\n"
        "class Hidden(ThreadStatus):\n"
        "    pass\n\n"
        "class PublishingPresence:\n"
        "    def require_publication(self) -> None:\n"
        "        pass\n\n"
        "class Visible(PublishingPresence, ThreadStatus):\n"
        "    pass\n\n"
        "class Service(Unrestorable, PublishingPresence, Hidden):\n"
        "    pass\n\n"
        "class ModeError(Exception):\n"
        "    \"\"\"Nominal exception grouping across 3 subclasses.\"\"\"\n"
        "    pass\n\n"
        "class InvalidModeError(ModeError):\n"
        "    pass\n\n"
        "class UnknownModeError(ModeError):\n"
        "    pass\n\n"
        "class ActiveModeError(ModeError):\n"
        "    pass\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths((tmp_path,), include_tests=False)
    for target_name in ("PublishingPresence", "ModeError"):
        with pytest.raises(ValueError):
            RefactorRecipe(recipe_id=target_name, reason=target_name).with_operation(
                CollapseFieldSubsetMixinOperation(
                    target=SourceRewriteTarget(file_path=str(mod), qualname=target_name)
                )
            ).simulate(snap)

    idx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    plan = LeverageQueryVerb.collect_chain_plan(idx, limit=AllRows(), min_net_loc=-10)
    collapsed_targets = {st[2] for st in plan.steps if st[0] == "collapse-field-subset-mixin"}
    assert "PublishingPresence" not in collapsed_targets
    assert "ModeError" not in collapsed_targets


def test_collapse_mixin_refuses_activating_dormant_abstractmethod_on_abcmeta_target(
    tmp_path: Path,
) -> None:
    mod = tmp_path / "transcript.py"
    mod.write_text(
        "from abc import ABC, abstractmethod\n\n"
        "class TranscriptPageBounds:\n"
        "    @abstractmethod\n"
        "    def frames(self) -> tuple[str, ...]:\n"
        "        raise NotImplementedError\n\n"
        "class TranscriptHistorySource(ABC):\n"
        "    pass\n\n"
        "class TranscriptSource(TranscriptPageBounds, TranscriptHistorySource):\n"
        "    pass\n",
        encoding="utf-8",
    )
    snap = snapshot_from_paths((tmp_path,), include_tests=False)
    with pytest.raises(ValueError, match="without `ABCMeta`"):
        RefactorRecipe(recipe_id="abc", reason="abc").with_operation(
            CollapseSingleConsumerMixinOperation(
                target=SourceRewriteTarget(file_path=str(mod), qualname="TranscriptPageBounds")
            )
        ).simulate(snap)
