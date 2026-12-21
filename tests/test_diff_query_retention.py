"""Verify QueryRetentionPolicy preserves diff query semantics while trimming memory."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.diff_base import (
    _diff_query_retention_policy,
    _newly_orphaned_attribute_read_findings,
    _newly_written_index_findings,
)
from nominal_refactor_advisor.query_index import (
    QueryRetentionPolicy,
    RepositoryQueryIndex,
)


def _write_repo(root: Path, files: dict[str, str]) -> ParsedModuleSet:
    modules = []
    for rel_path, source in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
        mod_name = rel_path[:-3].replace("/", ".").removesuffix(".__init__")
        modules.append(
            ParsedModule(
                path=target,
                module_name=mod_name,
                source=source,
                module=ast.parse(source, filename=str(target)),
            )
        )
    return ParsedModuleSet(tuple(modules))


def test_retention_policy_preserves_identity_and_trims_unchanged_modules(tmp_path: Path) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/unchanged.py": (
            "class Box:\n"
            "    def __init__(self) -> None:\n"
            "        self.value = 1\n"
            "    def read(self) -> int:\n"
            "        return self.value\n"
        ),
        "pkg/changed.py": (
            "from pkg.unchanged import Box\n"
            "def use(box: Box) -> int:\n"
            "    return box.missing_attr\n"
        ),
    }
    head_modules = _write_repo(tmp_path, files)
    changed_abs = str((tmp_path / "pkg/changed.py").resolve())
    unchanged_abs = str((tmp_path / "pkg/unchanged.py").resolve())
    retention = QueryRetentionPolicy(full_paths=frozenset((changed_abs,)))

    full_index = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=True, use_cache=False)
    trimmed_index = RepositoryQueryIndex.from_inputs(
        tmp_path, include_tests=True, use_cache=False, retention=retention
    )

    assert trimmed_index.captured_identity() == full_index.captured_identity()
    unchanged_summary = trimmed_index._summaries[unchanged_abs]
    assert unchanged_summary.source_text.text == ""
    assert unchanged_summary.references == ()
    assert unchanged_summary.call_sites == ()
    assert all(site[3] == "write" for site in unchanged_summary.field_accesses)
    assert trimmed_index._summaries[changed_abs].source_text.text == files["pkg/changed.py"]
    assert head_modules.modules


def test_retention_policy_matches_full_index_diff_findings(tmp_path: Path) -> None:
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"
    base_files = {
        "pkg/__init__.py": "",
        "pkg/api.py": (
            "class Config:\n"
            "    old_flag: int = 1\n"
            "def configure(*, legacy: bool = False) -> None:\n"
            "    pass\n"
        ),
        "pkg/caller.py": (
            "from pkg.api import Config, configure\n"
            "def run(cfg: Config) -> int:\n"
            "    configure(legacy=True)\n"
            "    return cfg.old_flag\n"
        ),
    }
    head_files = {
        "pkg/__init__.py": "",
        "pkg/api.py": (
            "class Config:\n"
            "    new_flag: int = 1\n"
            "def configure() -> None:\n"
            "    pass\n"
        ),
        "pkg/caller.py": base_files["pkg/caller.py"],
    }
    base_modules = _write_repo(base_root, base_files)
    head_modules = _write_repo(head_root, head_files)
    changed_files = ("pkg/api.py",)
    retention = _diff_query_retention_policy(head_root, head_modules, base_modules, changed_files)

    full_index = RepositoryQueryIndex.from_inputs(head_root, include_tests=True, use_cache=False)
    trimmed_index = RepositoryQueryIndex.from_inputs(
        head_root, include_tests=True, use_cache=False, retention=retention
    )

    assert _newly_orphaned_attribute_read_findings(
        head_modules, base_modules, index=trimmed_index, changed_files=changed_files
    ) == _newly_orphaned_attribute_read_findings(
        head_modules, base_modules, index=full_index, changed_files=changed_files
    )
    assert _newly_written_index_findings(
        head_modules, base_modules, index=trimmed_index, changed_files=changed_files, renamed={}
    ) == _newly_written_index_findings(
        head_modules, base_modules, index=full_index, changed_files=changed_files, renamed={}
    )
