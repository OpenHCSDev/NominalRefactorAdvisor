from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_verbs.stale_members import StaleMembersQueryVerb
from nominal_refactor_advisor.refactors.module_history import (
    ReconcileGitDeclarationImportsOperation,
    discover_historical_declaration_moves,
)
from nominal_refactor_advisor.refactors.restated_bases import DropRestatedBasesOperation


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)


def _git_commit_all(repo: Path, message: str) -> str:
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=repo, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _snapshot_from_files(files: dict[Path, str]) -> CodemodSourceSnapshot:
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return CodemodSourceSnapshot.from_source_mapping(files)


# ---------------------------------------------------------------------------
# 85713: Role-filtered MRO & __bases__ observers
# ---------------------------------------------------------------------------
def test_drop_restated_base_allows_role_filtered_mro_and_bases_observers_85713(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    roles_py = pkg / "roles.py"
    snapshot = _snapshot_from_files(
        {
            pkg / "__init__.py": "",
            roles_py: """
class SourceSelectionRole:
    role_name: str = ""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._roles = tuple(
            base
            for base in cls.__mro__
            if issubclass(base, SourceSelectionRole) and "role_name" in base.__dict__
        )


class BaseMixin:
    def helper(self) -> int:
        return 1


class MidRole(SourceSelectionRole, BaseMixin):
    role_name = "mid"


class LeafRole(MidRole, BaseMixin):
    role_name = "leaf"


def collect_base_roles(cls: type) -> list[str]:
    found: list[str] = []
    for base in cls.__bases__:
        if base is object:
            continue
        if "role_name" in base.__dict__:
            found.append(base.__name__)
    return found
""".lstrip(),
        }
    )

    op = DropRestatedBasesOperation(
        target=SourceRewriteTarget(file_path=str(roles_py), qualname="LeafRole"),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert any("LeafRole(MidRole)" in "".join(edit.replacement_lines) for edit in edits)


def test_drop_restated_base_still_blocks_when_dropped_base_declares_checked_attr_85713(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    roles_py = pkg / "roles.py"
    snapshot = _snapshot_from_files(
        {
            pkg / "__init__.py": "",
            roles_py: """
class BaseWithTag:
    role_name = "base"


class Mid(BaseWithTag):
    pass


class Leaf(Mid, BaseWithTag):
    pass


def collect_base_roles(cls: type) -> list[str]:
    found: list[str] = []
    for base in cls.__bases__:
        if "role_name" in base.__dict__:
            found.append(base.__name__)
    return found
""".lstrip(),
        }
    )

    op = DropRestatedBasesOperation(
        target=SourceRewriteTarget(file_path=str(roles_py), qualname="Leaf"),
    )
    with pytest.raises(ValueError):
        op.source_edits_from_snapshot(snapshot)


# ---------------------------------------------------------------------------
# 85592: Declared-config schema_type.__bases__ observer (is_dataclass & union)
# ---------------------------------------------------------------------------
def test_drop_restated_base_ignores_dataclass_guarded_and_union_typed_bases_readers_85592(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    cfg_py = pkg / "config_service.py"
    snapshot = _snapshot_from_files(
        {
            pkg / "__init__.py": "",
            cfg_py: """
from dataclasses import dataclass, is_dataclass


@dataclass
class SchemaA:
    x: int = 1


@dataclass
class SchemaB:
    y: int = 2


class PlainBase:
    pass


class PlainMid(PlainBase):
    pass


class PlainLeaf(PlainMid, PlainBase):
    pass


def describe_schema(schema_type: type) -> tuple[type, ...]:
    if not is_dataclass(schema_type):
        return ()
    return schema_type.__bases__


def describe_union(schema_type: type[SchemaA | SchemaB]) -> tuple[type, ...]:
    return schema_type.__bases__
""".lstrip(),
        }
    )

    op = DropRestatedBasesOperation(
        target=SourceRewriteTarget(file_path=str(cfg_py), qualname="PlainLeaf"),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert any("PlainLeaf(PlainMid)" in "".join(edit.replacement_lines) for edit in edits)


def test_drop_restated_base_still_blocks_dataclass_guarded_reader_for_dataclass_leaf_85592(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    cfg_py = pkg / "config_service.py"
    snapshot = _snapshot_from_files(
        {
            pkg / "__init__.py": "",
            cfg_py: """
from dataclasses import dataclass, is_dataclass


@dataclass
class BaseCfg:
    a: int = 1


@dataclass
class MidCfg(BaseCfg):
    b: int = 2


@dataclass
class LeafCfg(MidCfg, BaseCfg):
    c: int = 3


def describe_schema(schema_type: type) -> tuple[type, ...]:
    if not is_dataclass(schema_type):
        return ()
    return schema_type.__bases__
""".lstrip(),
        }
    )

    op = DropRestatedBasesOperation(
        target=SourceRewriteTarget(file_path=str(cfg_py), qualname="LeafCfg"),
    )
    with pytest.raises(ValueError):
        op.source_edits_from_snapshot(snapshot)


# ---------------------------------------------------------------------------
# 84960: Expose unresolved imported names against --with sibling providers
# ---------------------------------------------------------------------------
def test_stale_members_reports_unresolved_imports_across_with_sibling_84960(
    tmp_path: Path,
) -> None:
    provider_repo = tmp_path / "provider_repo"
    consumer_repo = tmp_path / "consumer_repo"
    (provider_repo / "sdk").mkdir(parents=True)
    (consumer_repo / "app").mkdir(parents=True)

    (provider_repo / "sdk" / "__init__.py").write_text("")
    (provider_repo / "sdk" / "api.py").write_text("class CurrentSymbol:\n    pass\n")
    (provider_repo / "sdk" / "new_home.py").write_text("class MovedSymbol:\n    pass\n")

    (consumer_repo / "app" / "__init__.py").write_text("")
    (consumer_repo / "app" / "client.py").write_text(
        "from sdk.api import CurrentSymbol, MovedSymbol\n"
    )

    consumer_index = RepositoryQueryIndex.load(consumer_repo)
    provider_index = RepositoryQueryIndex.load(provider_repo)
    args = argparse.Namespace(in_subtrees=(), limit=ResultLimit.parse("0"))
    result = StaleMembersQueryVerb.execute_for_siblings(
        consumer_index, args, (provider_index,)
    )
    assert result.json_payload["unresolved_imports_total"] == 1
    assert result.json_payload["unresolved_imports"][0]["module"] == "sdk.api"
    assert result.json_payload["unresolved_imports"][0]["name"] == "MovedSymbol"
    assert "[UNRESOLVED IMPORTED NAMES] (1):" in result.text
    assert "from sdk.api import MovedSymbol" in result.text


# ---------------------------------------------------------------------------
# 84991: Historical declaration move discovery -> ReconcileGitDeclarationImportsOperation
# ---------------------------------------------------------------------------
def test_discover_historical_declaration_moves_and_reconcile_imports_84991(
    tmp_path: Path,
) -> None:
    provider_repo = tmp_path / "provider_repo"
    consumer_repo = tmp_path / "consumer_repo"
    (provider_repo / "sdk").mkdir(parents=True)
    (consumer_repo / "app").mkdir(parents=True)

    _init_git_repo(provider_repo)
    (provider_repo / "sdk" / "__init__.py").write_text("")
    (provider_repo / "sdk" / "old_mod.py").write_text(
        "class MovedConfig:\n    pass\n\nclass Ambiguous:\n    pass\n"
    )
    before_rev = _git_commit_all(provider_repo, "initial declarations")

    # Move MovedConfig to new_mod.py; declare Ambiguous in two places (must be skipped)
    (provider_repo / "sdk" / "old_mod.py").write_text("VALUE = 1\n")
    (provider_repo / "sdk" / "new_mod.py").write_text(
        "class MovedConfig:\n    pass\n\nclass Ambiguous:\n    pass\n"
    )
    (provider_repo / "sdk" / "other_mod.py").write_text("class Ambiguous:\n    pass\n")
    after_rev = _git_commit_all(provider_repo, "move MovedConfig to new_mod")

    (consumer_repo / "app" / "__init__.py").write_text("")
    (consumer_repo / "app" / "use.py").write_text(
        "from sdk.old_mod import MovedConfig, Ambiguous\n"
    )

    files = {
        p: p.read_text()
        for root in (consumer_repo, provider_repo)
        for p in sorted(root.rglob("*.py"))
    }
    snapshot = CodemodSourceSnapshot.from_source_mapping(files)
    moves = discover_historical_declaration_moves(
        snapshot,
        repository=provider_repo,
        before_revision=before_rev,
        after_revision=after_rev,
    )
    assert len(moves) == 1
    assert moves[0].before.name == "MovedConfig"
    assert moves[0].before.module.path == "sdk/old_mod.py"
    assert moves[0].after.module.path == "sdk/new_mod.py"

    op = ReconcileGitDeclarationImportsOperation.from_unresolved_imports(
        snapshot,
        caller_root=str(consumer_repo),
        repository=provider_repo,
        before_revision=before_rev,
        after_revision=after_rev,
    )
    assert op.moves == moves
